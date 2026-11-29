"""Live race commentary with Gemini, chunk by chunk "as if live".

Modes:
  vlm       the model watches each new chunk (audio removed; condition `ticker` = as broadcast,
            `masked` = bottom running-order band blacked out) + race card + its own commentary so far
  pipeline  text only: race card + new order-stream readings + commentary so far; --stream PATH = a real order
            stream (B-real; the job label must not be stub-oracle), omitted = official checkpoint orders
            (B-oracle; job pipeline:stub-oracle)
  hybrid    hybrid:ticker / hybrid:masked = the vlm job's chunk plus the same order-stream readings as pipeline
            jobs (--stream or the stub oracle), with a prompt paragraph saying the feed is an automatic estimate
Stream gate: non-realtime, chunk [a, b) shows readings with a < t_video <= b (no vision latency); with --realtime,
a dispatch at video time t shows the readings not shown to an earlier call and not past the window end that exist by
t: t_available <= t when the stream carries t_available (measured; at least t_video + 2/60 s), else
t_video <= t - --vision-latency-s (assumed; required for a realtime --stream); the stub oracle reveals each checkpoint
order at the first horse's crossing of that checkpoint (t_video_first), and at FIN the full finishing order appears
as the winner crosses (oracle upper bound).
The window runs from --pre-s before the official start to --post-s after the official winner time (no replay).

Backends (--backend): gemini = Gemini API direct (GEMINI_API_KEY; chunk as MP4 with VideoMetadata fps by default),
openrouter = OpenRouter Chat Completions with data_collection deny, pinned to Google Vertex for google/* models
(OPENROUTER_API_KEY; chunk as JPEG frames at --fps by default, because OpenRouter documents no fps control for video).
Other OpenRouter models: --provider-only SLUGS (required), --zdr, --reasoning-effort (omit = no reasoning field),
--price-in / --price-out USD per 1M tokens (budget pre-checks; the cost charged is usage.cost).
--input video|frames overrides the chunk form.

Usage (from commentary/):
  uv run python -I run.py estimate --race 1-20261107-04 --jobs vlm:ticker,vlm:masked [--backend openrouter]
  uv run python -I run.py probe [--backend gemini|openrouter]   (key present, account / tier check)
  uv run python -I run.py stub-stream --race R OUT.jsonl
  uv run python -I run.py verify RUN_DIR [--no-recut] [--max-recut N]
      exit 0 PASS, 1 FAIL (a record does not hold), 3 PARTIAL (records hold, run unfinished or schedule not covered)
  uv run python -I run.py run RUN_DIR --race R --jobs vlm:ticker,vlm:masked,pipeline:stub-oracle
      [--backend gemini|openrouter] [--input video|frames] [--stream PATH] [--mock] [--budget-usd 1.0]
      [--model ID] [--chunk-s 2.5] [--fps 4] [--chunk-index K] [--resume] [--no-save-media]
      [--realtime queue|latest|overlap] [--vision-latency-s S (required: realtime --stream without t_available)]
      [--mock-latency-s S --mock-jitter-s J] [--provider-only a,b] [--zdr] [--reasoning-effort E]
      [--price-in P --price-out P] [--image-tokens N (budget pre-check)] [--tiles 2x2] [--confidence]
  --realtime replays each job against a wall clock (realtime.py): frames of vlm / hybrid jobs are all cut first, then
  chunk k becomes available when its end has been "seen"; lag, coverage and history staleness are measured, not
  assumed. Realtime runs cannot be resumed. Extra records: realtime/<stem>.cuts.json (frames jobs) and a realtime
  block per request/call (with a feed block for pipeline / hybrid jobs). A --stream run keeps the race's rows in
  RUN_DIR/<race>.order-stream.jsonl.
  Every run dir gets code/ (snapshot + SHA256SUMS), requests/, responses/ (+ .runN.attemptM.json for failed
  attempts), media/, config.json, env.txt (uv pip freeze), metrics.json and manifest.json (also on failure,
  Ctrl-C or SIGTERM). Guards (reused dir, resume settings/code, chunk range) run before any write or preflight.

Output per job in RUN_DIR: <race>.<mode>.<condition>.jsonl, one line per non-empty utterance:
  {race_key, source "model:<model>:<mode>:<condition>", t_video, text, input, chunk, t_chunk_start, t_chunk_end,
   latency_s}; "chunk" (not "k": the claim schema uses k for ranks)
  t_video = t_chunk_end + latency_s (the moment the line would be spoken live; with --realtime the wall-clock
  emission time in video coordinates, plus policy, chunks, skipped, dispatch/response wall, queue_wait_s, lag_s,
  history_n, history_last_t). calls/<same>.jsonl keeps every
  request (request id, provider, usage, cost, latency, raw reply). Keys are read from the environment or ~/.env and
  never printed or stored.
"""

import argparse
import csv
import inspect
import io
import json
import logging
import math
import os
import platform
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import llm
import prompt
import racecard
import realtime
os.environ.setdefault("ONAIR_ROOT", str(racecard.ROOT))  # snapshot replays (subprocesses) read these tables
import repro
import systems
import video
from systems import base as sysbase

log = logging.getLogger("commentary")
MAX_INLINE_BYTES = 19_000_000
DEFAULT_INPUT = {"gemini": "video", "openrouter": "frames"}
MODES = ("vlm", "pipeline", "hybrid")
VISUAL = ("vlm", "hybrid")  # jobs that send the chunk's media
STREAM_MODES = ("pipeline", "hybrid")  # jobs that send order-stream readings
STUB_LABEL = "stub-oracle"
MIN_T_AVAILABLE_LAG_S = 2 / 60  # the vision pipeline reads frame k+2 of a 60 fps source
T_ROUND_S = 0.001 + 1e-9  # stream times are stored rounded to the millisecond
NON_GOOGLE_IMAGE_TOKENS = 2700  # budget pre-check tokens per still for models without a Gemini token count


SYS_SCHEMA_NAME = "race_call"  # json_schema name of sys jobs (the "commentary" name made OpenAI replies run on)


def is_sys(mode):
    return mode.startswith("sys:")


def sys_name(mode):
    return mode[4:]


def any_sys(jobs):
    """jobs: --jobs text or parsed (mode, cond) pairs."""
    if isinstance(jobs, str):
        return any(j.strip().startswith("sys:") for j in jobs.split(","))
    return any(is_sys(m) for m, _ in jobs)


def job_stem(race_key, mode, cond):
    """<race>.<mode>.<cond>; sys:<name> jobs: <race>.sys-<name>.<cond>."""
    return f"{race_key}.{mode.replace(':', '-')}.{cond}"


def parse_jobs(s):
    jobs = []
    for j in s.split(","):
        if j.strip().startswith("sys:"):  # sys:<name>:<ticker|masked>
            parts = j.strip().split(":")
            if len(parts) != 3 or not systems.NAME_RE.fullmatch(parts[1]) or parts[2] not in video.CONDITIONS:
                raise SystemExit(f"bad job {j!r}; sys jobs are sys:<plugin name>:<{'|'.join(video.CONDITIONS)}>")
            jobs.append((f"sys:{parts[1]}", parts[2]))
            continue
        mode, _, cond = j.strip().partition(":")
        if mode in VISUAL and cond not in video.CONDITIONS:
            raise SystemExit(f"{mode} condition must be one of {video.CONDITIONS}: {j}")
        if mode not in MODES or not cond or ":" in cond:
            raise SystemExit(f"bad job {j!r}; use vlm:ticker, vlm:masked, hybrid:ticker, hybrid:masked, "
                             "pipeline:<stream-label>, sys:<name>:<ticker|masked>")
        jobs.append((mode, cond))
    return jobs


def source_label(model, mode, condition):
    return f"model:{model}:{mode}:{condition}"


def job_visual(mode, args=None):
    """The job sends stills or clips cut from the race video (vlm, hybrid, sys systems whose instance, with the job's
    --sys-opt, has needs_frames)."""
    return mode in VISUAL or (is_sys(mode) and make_system(mode, args)[1].needs_frames)


def job_stream(mode, args=None):
    """The job reads the order stream (pipeline, hybrid, sys systems whose instance has needs_feed)."""
    return mode in STREAM_MODES or (is_sys(mode) and make_system(mode, args)[1].needs_feed)


def sys_source(name, model, condition):
    """Line `source` of a sys job: sys:<name>:<model>:<condition> (model "none" for systems without an LLM)."""
    return f"sys:{name}:{model or 'none'}:{condition}"


def input_label(mode, args, stream=None):
    if is_sys(mode):  # frames@<fps>fps (systems that see video) or text, + the stream when the system reads one
        obj = make_system(mode, args)[1]
        out = f"frames@{args.fps:g}fps" if obj.needs_frames else "text"
        return out + ((f"+stream:{stream}" if stream else "+stream") if obj.needs_feed else "")
    return input_label_of(mode, args.input, args.fps, stream, args.tiles if mode in VISUAL else None,
                          labelled=True)


def input_label_of(mode, media_input, fps, stream=None, tiles=None, labelled=False):
    """Line `input`: frames@4fps, frames@1.2fps+tiles2x2, frames@4fps+stream:real, text+stream:oracle. labelled=False
    gives the labels of runs made before config.json recorded input_labels (text, frames@4fps, frames@4fps+stream)."""
    if not labelled:
        return "text" if mode == "pipeline" else f"{media_input}@{fps:g}fps" + ("+stream" if mode == "hybrid" else "")
    out = "text" if mode == "pipeline" else f"{media_input}@{fps:g}fps" + (f"+tiles{tiles}" if tiles else "")
    return out + ((f"+stream:{stream}" if stream else "+stream") if mode in STREAM_MODES else "")


def recorded_input_label(cfg, mode):
    """The `input` label a run wrote: config.json input_labels, else the label of older runs."""
    return (cfg.get("input_labels") or {}).get(mode) or input_label_of(mode, cfg["input"], cfg["fps"])


def read_stream(path, race_key):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return sorted((r for r in rows if r.get("race_key") == race_key), key=lambda r: r["t_video"])


def stream_lines(path, race_key):
    """The race's lines of an order-stream file, verbatim and in file order (the copy kept in the run dir)."""
    return "".join(x + "\n" for x in Path(path).read_text().splitlines()
                   if x.strip() and json.loads(x).get("race_key") == race_key)


def stream_window(rows, a, b, first):
    """Readings that exist by chunk end b and are new since a (the first chunk also takes earlier ones)."""
    return [r for r in rows if (first or r["t_video"] > a) and r["t_video"] <= b]


def gate_cut(b, t_dispatch, latency_s):
    """Latest reading time a realtime call may see: a reading of frame time t exists from t + latency_s on, and a call
    never sees past the end b of the window it is about. t_dispatch = schedule start + dispatch wall time."""
    return round(min(b, t_dispatch - latency_s), 3)


def gate_kind(rows):
    """t_available when every reading carries the video time its vision result existed, else vision_latency."""
    have = {"t_available" in r for r in rows}
    if have == {True, False}:
        raise SystemExit("some order-stream rows carry t_available and some do not; use one kind per stream")
    return "t_available" if have == {True} else "vision_latency"


def stream_latency(args, kind="vision_latency"):
    """Vision latency of the realtime stream gate: --vision-latency-s (assumed) for a real --stream, 0 for the stub
    oracle, None when the rows carry t_available (measured)."""
    if kind == "t_available":
        return None
    if not args.stream:
        return 0.0
    return args.vision_latency_s


def stream_tag(args, kind):
    """Stream kind of a run: oracle (stub), t_available (measured availability) or real (assumed latency)."""
    return "oracle" if not args.stream else "t_available" if kind == "t_available" else "real"


def early_t_available(rows):
    """t_video of rows whose t_available is not a number or comes before t_video + 2/60 s (the vision pipeline reads
    frame k+2; 1 ms rounding allowed)."""
    return [r["t_video"] for r in rows if isinstance(r["t_available"], bool)
            or not isinstance(r["t_available"], (int, float))
            or r["t_available"] < r["t_video"] + MIN_T_AVAILABLE_LAG_S - T_ROUND_S]


def check_stream(args, rows):
    """Checks that need the stream rows (also realtime_matrix's pre-check). Returns the gate kind."""
    kind = gate_kind(rows)
    if kind == "t_available":
        bad = early_t_available(rows)
        if bad:
            raise SystemExit(f"t_available not a number or earlier than t_video + 2/60 s (the pipeline reads frame "
                             f"k+2) at t_video {bad[:5]}; nothing sent")
        if args.vision_latency_s is not None:
            raise SystemExit("the stream carries t_available (measured); --vision-latency-s does not apply")
    elif args.realtime and args.stream and args.vision_latency_s is None:
        raise SystemExit("realtime --stream without t_available needs --vision-latency-s (the assumed vision latency, "
                         "s); nothing is assumed by default")
    return kind


def gate_feed(rows, shown, b, t_dispatch, kind, latency_s):
    """Indices of the readings a realtime call for window [., b) dispatched at video time t_dispatch may see, not in
    shown (shown to an earlier call), in t_video order, and the t_video bound: never past b; a reading exists from
    t_available on (kind t_available), else from t_video + latency_s."""
    if kind == "t_available":
        upto = round(b, 3)
        return [i for i, r in enumerate(rows) if i not in shown and r["t_video"] <= upto
                and r["t_available"] <= t_dispatch], upto
    upto = gate_cut(b, t_dispatch, latency_s)
    return [i for i, r in enumerate(rows) if i not in shown and r["t_video"] <= upto], upto


def stream_gate(args, kind="vision_latency"):
    """How the readings reach the model (config.json stream.gate; also in the manifest)."""
    oracle = ("stub oracle: each checkpoint order is revealed at the first horse's crossing of the checkpoint "
              "(t_video_first); at FIN the full finishing order appears as the winner crosses (oracle upper bound)")
    if not args.realtime:
        return {"kind": "chunk_end", "basis": "oracle" if not args.stream else "none",
                "rule": "chunk [a, b): readings with a < t_video <= b (the first chunk also takes earlier ones); no "
                        "vision latency", "latency_s": 0.0,
                **({"t_available": "present, not used outside --realtime"} if kind == "t_available" else {}),
                **({"oracle": oracle} if not args.stream else {})}
    if kind == "t_available":
        return {"kind": "t_available", "basis": "measured", "rule": "realtime dispatch at video time t (schedule start "
                "+ dispatch wall) for window [a, b): readings with t_available <= t and t_video <= b not shown to an "
                "earlier call", "latency_s": None, "latency_from": "t_available of each row (measured)"}
    return {"kind": "vision_latency", "basis": "assumed" if args.stream else "oracle",
            "rule": "realtime dispatch at video time t (schedule start + dispatch wall) for window [a, b): readings "
                    "with t_video <= min(b, t - latency_s) not shown to an earlier call",
            "latency_s": stream_latency(args, kind),
            "latency_from": "--vision-latency-s (assumed)" if args.stream else oracle}


def load_prompts(mode, args):
    """Templates and hashes of a job's prompt set (frames / text, --confidence, --tiles for frames jobs)."""
    return prompt.load(mode, media=args.input if mode in VISUAL else "text", confidence=args.confidence,
                       tiles=bool(args.tiles) and mode in VISUAL)


def stub_stream(race_key, timeline=racecard.PROCESSED / "checkpoint_timeline.csv"):
    """Official checkpoint orders at each checkpoint's first-horse video time (t_video_first; at FIN the full finishing
    order appears as the winner crosses). An ORACLE (upper bound) for comparison and plumbing."""
    with open(timeline, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["race_key"] == race_key and not r["duplicate_of"]]
    return [{"race_key": race_key, "t_video": float(r["t_video_first"]), "shot": "unknown",
             "order": [int(x) for x in r["order"].split()], "finish_line": r["checkpoint"] == "FIN",
             "stub": f"official order at {r['checkpoint']} (oracle)"} for r in rows]


def sha256_file(path):
    return repro.sha256_file(path)


def chunk_media(race, a, b, condition, args, media_dir):
    """Cut the chunk into media_dir and read it back. Returns (media, record): record has the cut parameters and,
    per part, sha256 / size / source frame index and time. Files stay only when --save-media (the default)."""
    media_dir.mkdir(parents=True, exist_ok=True)
    src, probe = race["video_path"], race["source"]["probe"]
    if args.input == "video":
        clip = media_dir / "chunk.mp4"
        cmd = video.cut_chunk(src, clip, a, b, condition, args.clip_fps, args.crf)
        files = [(clip, {"src_time_range": [a, b]})]
        cut = {"clip_fps": args.clip_fps, "crf": args.crf}
    else:
        frames, cmd = video.cut_frames(src, media_dir, a, b, condition, args.fps, args.jpeg_quality,
                                       probe["fps"], probe["start"])
        files = [(f["path"], {k: f[k] for k in ("src_frame", "src_time", "pts", "time_base", "n")}) for f in frames]
        cut = {"fps": args.fps, "quality": args.jpeg_quality, "src_fps": probe["fps"], "src_start": probe["start"],
               "offsets": video.frame_offsets(a, b, args.fps, probe["fps"])}
        if getattr(args, "tiles", None):  # zoomed quadrants of the last frame, after the frames
            tiles, tcmd = video.cut_tiles(src, media_dir, a, b, condition, args.fps, args.tiles, args.jpeg_quality,
                                          probe["fps"], probe["start"], tuple(probe["size"]))
            files += [(t["path"], {k: t[k] for k in ("tile", "box", "src_frame", "src_time", "pts", "time_base", "n")})
                      for t in tiles]
            cut["tiles"] = {"grid": args.tiles, "boxes": [t["box"] for t in tiles], "ffmpeg_args": path_template(
                tcmd, src, media_dir)}
    data = [p.read_bytes() for p, _ in files]
    parts = [{"i": i, "file": p.name, "mime": "video/mp4" if args.input == "video" else "image/jpeg",
              "sha256": llm.sha256_bytes(d), "bytes": len(d), **extra}
             for i, ((p, extra), d) in enumerate(zip(files, data, strict=True))]
    if not args.save_media:
        for p, _ in files:
            p.unlink()
    media = ({"kind": "video", "data": data[0], "seconds": b - a} if args.input == "video"
             else {"kind": "frames", "data": data, "seconds": b - a})
    size = llm.media_summary(media)["bytes"]
    if size * 4 / 3 > MAX_INLINE_BYTES:  # base64 for OpenRouter; same 20 MB bound on the Gemini side
        raise RuntimeError(f"chunk [{a}, {b}) is {size} bytes; inline limit is about 20 MB")
    record = {"kind": media["kind"], "saved": args.save_media, "a": a, "b": b, "condition": condition,
              "cut": {**cut, "ffmpeg_args": path_template(cmd, src, media_dir)}, "parts": parts}
    return media, record


def path_template(cmd, src, media_dir):
    """ffmpeg arguments with the source as {SRC} and output paths as {OUT} (no machine paths in the record)."""
    return ["{SRC}" if x == str(src) else "{OUT}" if x.startswith(str(media_dir)) else x for x in map(str, cmd[1:])]


def frame_parts(parts):
    """The still frames of a media record (zoomed tiles, flagged "tile", come after them)."""
    return [p for p in parts if "tile" not in p]


def price_of(args):
    """(input, output) USD per 1M tokens: --price-in / --price-out for a model not in llm.PRICES, else its list price."""
    if getattr(args, "price_in", None) is not None:
        return (args.price_in, args.price_out)
    return llm.price(args.model)


def image_tokens_of(args):
    """Tokens per still for the budget pre-check: --image-tokens, else the Gemini count for Google models (Gemini API:
    --media-resolution; OpenRouter cannot set it, so the Gemini 3 default, 1120) and a conservative 2700 otherwise."""
    if getattr(args, "image_tokens", None) is not None:
        return args.image_tokens
    if args.backend == "gemini":
        return llm.IMAGE_TOKENS[args.media_resolution]
    return llm.IMAGE_TOKENS["high"] if args.model.startswith("google/") else NON_GOOGLE_IMAGE_TOKENS


def out_tokens_of(args):
    """Output tokens per call for the budget pre-check: the max_tokens cap when the model may reason (effort above
    minimal / none / omit) or has no list price (--price-in), else the usual short line (120)."""
    effort = reasoning_effort(args) if args.backend == "openrouter" else args.thinking_level
    if args.price_in is not None or effort not in (None, "minimal", "none"):
        return llm.MAX_OUTPUT_TOKENS
    return OUT_TOKENS_SHORT


OUT_TOKENS_SHORT = 120


def estimate_call(args, mode, system, context, turn, media):
    chars, out = len(system) + len(context) + len(turn), out_tokens_of(args)
    if mode not in VISUAL:
        u = llm.estimate_tokens(chars, out_tokens=out)
    elif media["kind"] == "video":
        u = llm.estimate_tokens(chars, media["seconds"], args.fps, args.media_resolution, out_tokens=out)
    else:
        u = llm.estimate_tokens(chars, n_images=len(media["data"]), image_tokens=image_tokens_of(args), out_tokens=out)
    return llm.cost_usd(args.model, u, price_of(args))


def load_done(path):
    """Completed calls from an earlier attempt, keyed by chunk bounds (a failed request is never written)."""
    if not path.exists():
        return {}
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return {(c["t_chunk_start"], c["t_chunk_end"]): c for c in rows}


def run_job(backend, race, mode, condition, args, out_dir, budget, feed_rows=None, job_metrics=None, inp=None):
    """One race x mode x condition. Returns metrics; writes out_dir files as it goes.
    With --resume, chunks already in calls/<stem>.jsonl are replayed from that file (no request, history kept)."""
    templates, _ = load_prompts(mode, args)
    card = race_card_for(race, args)
    t0, t1 = video.race_window(race, args.pre_s, args.post_s)
    chunks = list(enumerate(video.schedule(t0, t1, args.chunk_s)))
    if args.chunk_index is not None:  # single-chunk probe; history starts empty; files keep the schedule index
        chunks = [chunks[args.chunk_index]]
    stem = f"{race['race_key']}.{mode}.{condition}"
    req_dir, resp_dir = out_dir / "requests" / stem, out_dir / "responses" / stem
    req_dir.mkdir(parents=True, exist_ok=True)
    resp_dir.mkdir(parents=True, exist_ok=True)
    src, inp = source_label(args.model, mode, condition), inp or input_label(mode, args)
    said, lines_out, calls, n_resumed, used_t = [], 0, [], 0, set()
    (out_dir / "calls").mkdir(parents=True, exist_ok=True)
    done = load_done(out_dir / "calls" / f"{stem}.jsonl") if args.resume else {}
    written = set()  # chunk bounds whose call row is in the rewritten calls file
    out_f = open(out_dir / f"{stem}.jsonl", "w", encoding="utf-8")
    calls_f = open(out_dir / "calls" / f"{stem}.jsonl", "w", encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="chunks-", dir=out_dir))
    try:
        for k, (a, b) in chunks:
            if (a, b) in done:
                rec = {**done[(a, b)], "k": k, "resumed": True}
                budget["spent"] += rec["cost_usd"]
                n_resumed += 1
                lines_out += write_call(rec, mode, race, src, inp, said, calls, calls_f, out_f, used_t)
                written.add((a, b))
                log.info("%s k=%d [%.2f, %.2f) resumed from an earlier attempt", stem, k, a, b)
                continue
            feed = media = media_rec = None
            if mode in STREAM_MODES:
                feed = prompt.feed_text(stream_window(feed_rows, a, b, k == chunks[0][0]), race["start_offset_s"])
            tc = time.perf_counter()
            if mode in VISUAL:
                mdir = (out_dir / "media" / stem if args.save_media else tmp) / f"{k:03d}"
                media, media_rec = chunk_media(race, a, b, condition, args, mdir)
                if args.save_media:
                    media_rec["dir"] = str(mdir.relative_to(out_dir))
            cut_s = time.perf_counter() - tc
            n_frames = len(frame_parts(media_rec["parts"])) if media and media["kind"] == "frames" else None
            system, context, turn = prompt.build(mode, templates, card,
                                                 prompt.history_text(said, args.max_history), a, b,
                                                 race["start_offset_s"], feed, n_frames, args.fps)
            est = estimate_call(args, mode, system, context, turn, media)
            if budget["spent"] + est > budget["limit"]:
                raise RuntimeError(f"budget stop before {stem} chunk {k}: spent {budget['spent']:.4f} + est {est:.4f}"
                                   f" > {budget['limit']}")
            req_file, resp_file = req_dir / f"{k:03d}.json", resp_dir / f"{k:03d}.json"
            repro.write_json(req_file, {"job": stem, "chunk": k, "t_chunk_start": a, "t_chunk_end": b,
                                        "backend": getattr(backend, "name", type(backend).__name__),
                                        "request": backend.request_record(system, context, turn, media),
                                        "media": media_rec})
            budget["in_flight"] = {"job": stem, "chunk": k, "request_file": str(req_file.relative_to(out_dir))}
            def may_resend(flagged, est=est):  # a flagged reply is re-sent only if the worst case fits the budget
                return budget["spent"] + est + flagged_charge(flagged, est, args.model, price_of(args)) <= \
                    budget["limit"]

            try:
                r = backend.generate(system, context, turn, media, **flag_control(backend, None, may_resend))
            except BaseException as e:  # keep what the provider said for each failed attempt, then stop
                write_attempts(resp_dir, k, getattr(e, "attempts", None) or [], budget.get("run_attempt", 1))
                sent = llm.maybe_billed(e)
                if sent is not None:  # reached the server, no usable reply: charge the estimate, never retry
                    outcome, err = llm.SENT, sent.get("error")
                elif not isinstance(e, Exception):  # Ctrl-C / SIGTERM mid-request: billed until proven otherwise
                    outcome, err = llm.INTERRUPTED, f"{type(e).__name__}: {e}"[:300]
                else:
                    outcome = None
                if outcome is not None:  # kept even if a resume later completes the chunk
                    budget["spent"] += est
                    budget["new"] = budget.get("new", 0.0) + est
                    with open(out_dir / "maybe_billed.jsonl", "a") as f:
                        f.write(json.dumps({"job": stem, "chunk": k, "run_attempt": budget.get("run_attempt", 1),
                                            "outcome": outcome, "est_cost_usd": round(est, 6), "error": err,
                                            "request_file": str(req_file.relative_to(out_dir))}) + "\n")
                fc = flagged_charge(getattr(e, "attempts", None), est, args.model, price_of(args))
                if fc is not None:  # flagged attempts before the error (usage.cost, list price x usage, estimate)
                    budget["spent"] += fc
                    budget["new"] = budget.get("new", 0.0) + fc
                    append_maybe_billed(out_dir, {"job": stem, "chunk": k, "run_attempt": budget.get("run_attempt", 1),
                                                  "outcome": llm.FLAGGED, "est_cost_usd": round(fc, 6),
                                                  "error": "flagged attempts before the error",
                                                  "request_file": str(req_file.relative_to(out_dir))})
                raise
            cost = call_cost(r, args.model, est, price_of(args))  # the reply exists, so the call is paid: charge it
            budget["spent"] += cost
            budget["new"] = budget.get("new", 0.0) + cost
            n_calls_before = len(calls)
            try:
                write_attempts(resp_dir, k, r.get("attempts_log") or [], budget.get("run_attempt", 1))
                resp_file.write_text(r["raw_response"], encoding="utf-8")
                rec = call_row(k, a, b, r, cost, est, cut_s, media, len(system) + len(context) + len(turn),
                               req_file.relative_to(out_dir), resp_file.relative_to(out_dir), media_rec,
                               args.confidence, flagged_charge(r.get("attempts_log"), est, args.model, price_of(args)))
                if mode in STREAM_MODES:
                    rec["feed"] = feed
                lines_out += write_call(rec, mode, race, src, inp, said, calls, calls_f, out_f, used_t)
                written.add((a, b))
            except BaseException as e:  # paid reply, record not (fully) written: keep the cost in maybe_billed
                if len(calls) == n_calls_before:
                    with open(out_dir / "maybe_billed.jsonl", "a") as f:
                        f.write(json.dumps({"job": stem, "chunk": k, "run_attempt": budget.get("run_attempt", 1),
                                            "outcome": llm.COMPLETED_UNRECORDED, "est_cost_usd": round(cost, 6),
                                            "cost_source": cost_source(r), "request_id": r.get("response_id"),
                                            "error": f"{type(e).__name__}: {e}"[:300],
                                            "request_file": str(req_file.relative_to(out_dir))}) + "\n")
                raise
            budget.pop("in_flight", None)
            log.info("%s k=%d [%.2f, %.2f) %.2fs $%.5f %s", stem, k, a, b, r["latency_s"], cost,
                     llm.parse_commentary(r["raw_text"])[0][:90])
    finally:
        # paid rows from earlier attempts are never dropped: rows not yet replayed when the job stopped are
        # appended (lines too, through the same writer, so verify re-derives the files in this order)
        for ab in sorted(set(done) - written):
            rec = {**done[ab], "resumed": True}
            budget["spent"] += rec["cost_usd"]
            n_resumed += 1
            lines_out += write_call(rec, mode, race, src, inp, said, calls, calls_f, out_f, used_t)
            written.add(ab)
        out_f.close()
        calls_f.close()
        for p in sorted(tmp.rglob("*"), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()
        tmp.rmdir()
        m = job_summary(stem, src, inp, chunks, calls, n_resumed, lines_out, t0, t1)
        if job_metrics is not None:
            job_metrics.append(m)
    return m


def call_row(k, a, b, r, cost, est, cut_s, media, prompt_chars, req_rel, resp_rel, media_rec, confidence=False,
             flag_cost=None):
    """One completed call as logged in calls/<stem>.jsonl (with --confidence: the parsed confidence, None if absent)."""
    _, parsed = llm.parse_commentary(r["raw_text"])
    return {"k": k, "t_chunk_start": a, "t_chunk_end": b, "request_id": r["response_id"],
            "model_version": r["model_version"], "provider": r.get("provider"),
            "finish_reason": r["finish_reason"], "service_tier": r.get("service_tier"), "usage": r["usage"],
            "cost_usd": round(cost, 6), "cost_source": cost_source(r), "est_cost_usd": round(est, 6),
            "latency_s": r["latency_s"], "attempts": r["attempts"],
            "attempts_log": [{x: v for x, v in at.items() if x != "body"} for at in r.get("attempts_log") or []],
            "response_kind": r.get("response_kind"), "cut_s": round(cut_s, 3),
            "media": llm.media_summary(media),
            "prompt_chars": prompt_chars, "json_ok": parsed,
            **({"confidence": llm.parse_confidence(r["raw_text"])} if confidence else {}), "raw_text": r["raw_text"],
            "request_file": str(req_rel), "response_file": str(resp_rel),
            "media_sha256": [x["sha256"] for x in media_rec["parts"]] if media_rec else [],
            **({"flagged": True} if r.get("flagged") else {}),
            **({"flagged_attempts": len(r["flagged_costs"]), "flagged_attempt_cost_usd": round(flag_cost or 0.0, 6),
                "flag_resends": r.get("flag_resends", 0)} if r.get("flagged_costs") else {}),
            **({"resend_refused": r["resend_refused"]} if r.get("resend_refused") else {})}


def append_maybe_billed(out_dir, row):
    with open(out_dir / "maybe_billed.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def history_view(said, max_history):
    """The history lines prompt.history_text(said, max_history) shows."""
    return said[-max_history:] if max_history is not None else said


def run_realtime_job(backend, race, mode, condition, args, out_dir, budget, feed_rows=None, job_metrics=None,
                     inp=None):
    """One job replayed against a wall clock (policies in realtime.py). Frames jobs (vlm, hybrid) cut every chunk before
    the clock starts. Stream jobs (pipeline, hybrid) show at each dispatch the readings up to gate_cut (never one from
    after dispatch time - vision latency, nor past the window end) not shown to an earlier call of the job.
    Worker threads only call backend.generate; all accounting and file writes happen in this thread, in
    emission order. A failed call stops dispatching; calls in flight are awaited and recorded before the error is
    raised. On Ctrl-C / SIGTERM the calls in flight are charged as "interrupted; may be billed"."""
    policy, run_attempt = args.realtime, budget.get("run_attempt", 1)
    visual, shown_rows = mode in VISUAL, set()
    kind = gate_kind(feed_rows) if feed_rows is not None else None
    lat = stream_latency(args, kind)
    templates, _ = load_prompts(mode, args)
    card = race_card_for(race, args)
    t0, t1 = video.race_window(race, args.pre_s, args.post_s)
    sched = video.schedule(t0, t1, args.chunk_s)
    start, avail = sched[0][0], realtime.available(sched)
    stem = f"{race['race_key']}.{mode}.{condition}"
    req_dir, resp_dir = out_dir / "requests" / stem, out_dir / "responses" / stem
    for d in (req_dir, resp_dir, out_dir / "calls", out_dir / "realtime"):
        d.mkdir(parents=True, exist_ok=True)
    src, inp = source_label(args.model, mode, condition), inp or input_label(mode, args)
    said, calls, used_t, n_lines = [], [], set(), [0]
    in_flight, pending, cond, got = {}, [], threading.Condition(), []
    flock, halted = threading.RLock(), threading.Event()  # halted: the job stopped, no more flag re-sends
    clock, wall = None, {"precut_s": None, "wall_s": None}
    out_f = open(out_dir / f"{stem}.jsonl", "w", encoding="utf-8")
    calls_f = open(out_dir / "calls" / f"{stem}.jsonl", "w", encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="chunks-", dir=out_dir))

    def note_in_flight():
        budget["in_flight"] = [{"job": stem, "chunk": k, "request_file": str(f["req_file"].relative_to(out_dir))}
                               for k, f in sorted(in_flight.items())] or None

    def charge(k, f, outcome, cost, err, extra=None, add=True):
        if add:  # add=False: the cost is already in the budget
            budget["spent"] += cost
            budget["new"] = budget.get("new", 0.0) + cost
        append_maybe_billed(out_dir, {"job": stem, "chunk": k, "run_attempt": run_attempt, "outcome": outcome,
                                      "est_cost_usd": round(cost, 6), **(extra or {}), "error": err,
                                      "request_file": str(f["req_file"].relative_to(out_dir))})

    def committed():
        """Spend plus what the calls in flight may still cost: their estimate and their flagged attempts so far."""
        with flock:
            fl = list(in_flight.values())
        return budget["spent"] + sum(x["est"] + (flagged_charge(list(x["attempts"]), x["est"], args.model,
                                                                price_of(args)) or 0.0) for x in fl)

    def worker(k, system, context, turn, media, extra):
        r = err = None
        try:
            r = backend.generate(system, context, turn, media, **extra)
        except BaseException as e:  # handed to the main thread with its attempt log
            err = e
        with cond:  # the reply's wall time is taken under the lock: queue order = emission order
            pending.append((k, clock.now(), r, err))
            cond.notify_all()

    def dispatch(ks, now):
        j, f = ks[-1], {}
        a, b = sched[ks[0]][0], sched[j][1]
        dw = round(now, 3)
        pool, pick, sent, tiles, media, media_rec = [], [], [], [], None, None
        if visual:
            parts = {k: list(zip(cut[k][1]["parts"], cut[k][0]["data"], strict=True)) for k in ks}
            pool = [(k, part, data) for k in ks for part, data in parts[k] if "tile" not in part]
            pick = realtime.subsample(len(pool), max(len(frame_parts(cut[k][1]["parts"])) for k in ks))
            sent = [pool[x] for x in pick]
            tiles = [(j, part, data) for part, data in parts[j] if "tile" in part]  # the newest frame's tiles
            media = {"kind": "frames", "data": [d for _, _, d in sent + tiles], "seconds": b - a}
            media_rec = {"kind": "frames", "saved": args.save_media, "a": a, "b": b, "condition": condition,
                         "chunks": ks, "frames_available": len(pool), "pick": pick,
                         "parts": [{**part, "i": n, "chunk": k, "chunk_part": part["i"],
                                    **({"dir": cut[k][1]["dir"]} if args.save_media else {})}
                                   for n, (k, part, _) in enumerate(sent + tiles)]}
        feed = feed_rec = None
        if feed_rows is not None:  # readings that exist at video time start + dw and were not shown before
            td = round(start + dw, 3)
            new, upto = gate_feed(feed_rows, shown_rows, b, td, kind, lat)
            feed = prompt.feed_text([feed_rows[i] for i in new], race["start_offset_s"])
            feed_rec = {"gate": kind, "latency_s": lat, "t_dispatch": td, "cut": upto,
                        "t_video": [feed_rows[i]["t_video"] for i in new]}
        shown = history_view(said, args.max_history)
        fps = args.fps if len(ks) == 1 else len(sent) / (b - a)  # turn text: one picture every (b - a) / n s
        system, context, turn = prompt.build(mode, templates, card, prompt.history_text(said, args.max_history), a, b,
                                             race["start_offset_s"], feed, len(sent) if visual else None, fps)
        est = estimate_call(args, mode, system, context, turn, media)
        req_file = req_dir / f"{j:03d}.json"
        with flock:  # budget check and reservation in one step: a re-send check never misses this call
            reserved = committed() - budget["spent"]
            if budget["spent"] + reserved + est > budget["limit"]:
                raise RuntimeError(f"budget stop before {stem} chunk {j}: spent {budget['spent']:.4f} + in flight "
                                   f"{reserved:.4f} + est {est:.4f} > {budget['limit']}")
            n_in = len(in_flight)
            f.update(est=est, req_file=req_file, attempts=[])  # attempts: the call's own log
            in_flight[j] = f
        try:
            block = {"policy": policy, "chunks": ks, "skipped": ks[:-1], "available_wall": avail[j],
                     "dispatch_wall": dw, "queue_wait_s": round(dw - avail[j], 3), "n_prior": len(calls),
                     "history_n": len(shown),
                     "history_last_t": round(max(t for t, _ in shown) + race["start_offset_s"], 3) if shown else None,
                     "in_flight": n_in, "frames_available": len(pool), "frames_sent": len(sent),
                     **({"tiles_sent": len(tiles)} if tiles else {}),
                     **({"feed": feed_rec} if feed_rec is not None else {})}
            repro.write_json(req_file, {"job": stem, "chunk": j, "t_chunk_start": a, "t_chunk_end": b,
                                        "backend": getattr(backend, "name", type(backend).__name__),
                                        "request": backend.request_record(system, context, turn, media),
                                        "media": media_rec, "realtime": block})
        except BaseException:  # nothing sent: release the reservation
            with flock:
                in_flight.pop(j, None)
            raise
        f.update(block=block, a=a, b=b, media=media, media_rec=media_rec,
                 prompt_chars=len(system) + len(context) + len(turn), cut_s=sum(cut[k][2] for k in ks) if visual else 0.0)
        note_in_flight()
        extra = flag_control(backend, f["attempts"],
                             lambda flagged: not halted.is_set() and committed() <= budget["limit"])
        th = threading.Thread(target=worker, args=(j, system, context, turn, media, extra), daemon=True,
                              name=f"realtime-{stem}-{j}")
        try:
            th.start()
        except Exception:  # the thread could not be created: nothing sent, nothing to charge or wait for
            with flock:
                in_flight.pop(j, None)
            note_in_flight()
            raise  # any other BaseException (Ctrl-C inside start()): the call stays in flight, charged worst case
        if feed_rec is not None:  # shown to a call that was sent
            shown_rows.update(new)

    def done(k):
        with flock:
            in_flight.pop(k, None)
        note_in_flight()

    def handle(k, resp_wall, r, err):
        f = in_flight[k]  # popped only once charged or recorded: a stop before that charges it as in flight
        resp_file = resp_dir / f"{k:03d}.json"
        if err is not None:
            write_attempts(resp_dir, k, getattr(err, "attempts", None) or [], run_attempt)
            sent = llm.maybe_billed(err)
            if sent is not None:
                charge(k, f, llm.SENT, f["est"], sent.get("error"))
            elif not isinstance(err, Exception):
                charge(k, f, llm.INTERRUPTED, f["est"], f"{type(err).__name__}: {err}"[:300])
            fc = flagged_charge(getattr(err, "attempts", None), f["est"], args.model, price_of(args))
            if fc is not None:
                charge(k, f, llm.FLAGGED, fc, "flagged attempts before the error")
            done(k)
            raise err
        cost = call_cost(r, args.model, f["est"], price_of(args))
        budget["spent"] += cost
        budget["new"] = budget.get("new", 0.0) + cost
        n_before = len(calls)
        try:
            write_attempts(resp_dir, k, r.get("attempts_log") or [], run_attempt)
            resp_file.write_text(r["raw_response"], encoding="utf-8")
            rec = call_row(k, f["a"], f["b"], r, cost, f["est"], f["cut_s"], f["media"], f["prompt_chars"],
                           f["req_file"].relative_to(out_dir), resp_file.relative_to(out_dir), f["media_rec"],
                           args.confidence, flagged_charge(r.get("attempts_log"), f["est"], args.model,
                                                           price_of(args)))
            rw, dw = round(resp_wall, 3), f["block"]["dispatch_wall"]
            t_emit = round(start + rw, 3)
            rec["latency_s"], rec["backend_latency_s"] = round(rw - dw, 3), r["latency_s"]
            rec["realtime"] = {**f["block"], "response_wall": rw, "latency_s": rec["latency_s"], "t_emit": t_emit,
                               "lag_s": round(t_emit - f["b"], 3)}
            n_lines[0] += write_call(rec, mode, race, src, inp, said, calls, calls_f, out_f, used_t)
        except BaseException as e:  # paid reply, record not (fully) written
            if len(calls) == n_before:
                charge(k, f, llm.COMPLETED_UNRECORDED, cost, f"{type(e).__name__}: {e}"[:300],
                       {"cost_source": cost_source(r), "request_id": r.get("response_id")}, add=False)
            done(k)
            raise
        done(k)
        log.info("%s k=%d chunks %s lag %.2fs latency %.2fs in flight %d %s", stem, k, f["block"]["chunks"],
                 rec["realtime"]["lag_s"], rec["latency_s"], len(in_flight), llm.parse_commentary(r["raw_text"])[0][:80])

    try:
        tc, cut = time.perf_counter(), []
        for k, (a, b) in enumerate(sched if visual else []):
            mdir = (out_dir / "media" / stem if args.save_media else tmp) / f"{k:03d}"
            tk = time.perf_counter()
            media, rec = chunk_media(race, a, b, condition, args, mdir)
            if args.save_media:
                rec["dir"] = str(mdir.relative_to(out_dir))
            cut.append((media, rec, time.perf_counter() - tk))
        if visual:
            wall["precut_s"] = round(time.perf_counter() - tc, 3)
            repro.write_json(out_dir / "realtime" / f"{stem}.cuts.json",
                             {"job": stem, "policy": policy, "chunk_s": args.chunk_s, "schedule": sched,
                              "available_wall": avail, "precut_s": wall["precut_s"], "chunks": [c[1] for c in cut]})
            log.info("%s: %d chunks cut in %.1fs; replay starts (%s)", stem, len(sched), wall["precut_s"], policy)
        else:
            log.info("%s: %d chunks, text job; replay starts (%s, stream gate %s, latency %s)", stem, len(sched),
                     policy, kind, lat)
        clock, next_k, stop = realtime.Clock(), 0, None
        while True:
            with cond:
                got.extend(pending)
                pending.clear()
                now = clock.now()
            while got:
                item = got.pop(0)
                try:
                    handle(*item)
                except Exception as e:  # stop dispatching; keep collecting the calls in flight
                    stop = stop or e
            ks = realtime.next_window(policy, next_k, avail, now, len(in_flight)) if stop is None else None
            if ks is not None:
                try:
                    dispatch(ks, now)
                except Exception as e:
                    stop = e
                next_k = ks[-1] + 1
                continue
            if not in_flight and (stop is not None or next_k >= len(sched)):
                break
            timeout = None
            if stop is None and next_k < len(sched) and (policy == "overlap" or not in_flight):
                timeout = max(0.0, avail[next_k] - clock.now())
            with cond:
                if not pending:
                    cond.wait(timeout)
        wall["wall_s"] = round(clock.now(), 3)
        if stop is not None:
            raise stop
        budget.pop("in_flight", None)
    except BaseException as e:
        halted.set()  # first: workers still running through the records phase must not re-send
        if in_flight:  # replies drained but not recorded, then calls still in flight: billed until proven otherwise
            with cond:
                late = pending[:]
                pending.clear()
            for k, _, r, err in got + late:
                with flock:
                    f = in_flight.pop(k, None)
                if f is None:
                    continue
                if r is not None:
                    charge(k, f, llm.COMPLETED_UNRECORDED, call_cost(r, args.model, f["est"], price_of(args)),
                           f"{type(e).__name__}: {e}"[:300], {"cost_source": cost_source(r),
                                                              "request_id": r.get("response_id")})
                elif llm.maybe_billed(err) is not None:
                    charge(k, f, llm.SENT, f["est"], llm.maybe_billed(err).get("error"))
                elif not isinstance(err, Exception):
                    charge(k, f, llm.INTERRUPTED, f["est"], f"{type(err).__name__}: {err}"[:300])
                fc = flagged_charge(getattr(err, "attempts", None), f["est"], args.model, price_of(args))
                if r is None and fc is not None:
                    charge(k, f, llm.FLAGGED, fc, "flagged attempts before the error")
            for k, f in sorted(in_flight.items()):
                charge(k, f, llm.INTERRUPTED, f["est"], f"run stopped with the call in flight: {type(e).__name__}"[:300])
                tried = list(f["attempts"])  # the worker's own log: flagged attempts already billed
                write_attempts(resp_dir, k, tried, run_attempt)
                fc = flagged_charge(tried, f["est"], args.model, price_of(args))
                if fc is not None:
                    charge(k, f, llm.FLAGGED, fc, "flagged attempts of a call in flight when the run stopped")
        if clock is not None and wall["wall_s"] is None:
            wall["wall_s"] = round(clock.now(), 3)
        raise
    finally:
        out_f.close()
        calls_f.close()
        for p in sorted(tmp.rglob("*"), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()
        tmp.rmdir()
        m = job_summary(stem, src, inp, list(enumerate(sched)), calls, 0, n_lines[0], t0, t1)
        shown = {k for c in calls for k in c["realtime"]["chunks"]}
        m["complete"] = shown == set(range(len(sched)))
        g1f = checkpoint_times(race["race_key"]).get("G1F")
        m["realtime"] = realtime.summary(calls, policy, args.chunk_s, sched, race["start_offset_s"],
                                         race["finish_video_s"], g1f, wall["precut_s"], wall["wall_s"])
        if job_metrics is not None:
            job_metrics.append(m)
    return m


# ---------------------------------------------------------------------------------------------------------------------
# sys:<name> jobs (baseline system plugins, systems/base.py)

SYS_DIR = "sys"  # RUN_DIR/sys/<stem>.cuts.json: the stills cut for a sys job


def systems_config(jobs, args):
    """config.json `systems`: per sys job the plugin, its options and the sha256 of its code and prompt files."""
    out = {}
    for m, _ in jobs:
        if not is_sys(m) or m in out:
            continue
        cls, obj = make_system(m, args)
        here = Path(__file__).resolve().parent
        out[m] = {"name": sys_name(m), "params": obj.params, "uses_llm": obj.uses_llm,
                  "needs_frames": obj.needs_frames, "needs_feed": obj.needs_feed,
                  "code_sha256": sha256_file(inspect.getfile(cls)),
                  "prompt_sha256": {f: sha256_file(here / "prompts" / "systems" / f) for f in obj.prompt_files}}
    return out


def race_view(race, args, t0, t1):
    keys = ("date", "race_no", "distance_m", "class", "weather", "going", "moisture_pct", "post_time")
    runners = [{k: v for k, v in r.items() if k != "win_odds" or not args.no_odds} for r in race["runners"]]
    # window end (official winner time + post_s) stays in the harness: (t0, None) would tell when the race ends
    return sysbase.RaceView(race_key=race["race_key"], card={"race_key": race["race_key"],
                                                             **{k: race[k] for k in keys}, "runners": runners},
                            card_text=race_card_for(race, args), start_offset_s=race["start_offset_s"],
                            window=(t0, None), field=tuple(r["no"] for r in race["runners"]))


def chunk_frames(k, media, rec):
    """Frame objects of a cut chunk (stills only), oldest first."""
    return [sysbase.Frame(t_video=round(p["src_time"], 3), jpeg=d, sha256=p["sha256"], chunk=k,
                          src_frame=p["src_frame"])
            for p, d in zip(rec["parts"], media["data"], strict=True) if "tile" not in p]


def message_images(messages):
    return [p["data"] for m in messages if isinstance(m.get("content"), list) for p in m["content"]
            if p["type"] == "image"]


def message_chars(messages, tools=None):
    n = sum(len(p.get("text") or "") for m in messages for p in
            (m["content"] if isinstance(m.get("content"), list) else [{"text": m.get("content") or ""}]))
    n += sum(len(json.dumps(m.get("tool_calls"))) for m in messages if m.get("tool_calls"))
    return n + (len(json.dumps(tools)) if tools else 0)


class SysCtx:
    """The ctx a plugin step gets (systems/base.Ctx). Rounds go through eng.send_round (live: backend + records;
    replay: the logged replies); images must be stills shown so far or ctx.crop results."""

    def __init__(self, eng, race, condition, step, n_step, ks, window, t_dispatch, frames, shown, feed, history,
                 params, has_stream=False):
        self._eng, self.race, self.condition, self.step, self.n_step = eng, race, condition, step, n_step
        self.has_stream = has_stream
        self.chunks, self.window, self.t_dispatch = ks, window, t_dispatch
        self.frames, self._shown, self.feed = frames, shown, feed
        self.history, self.params = list(history), dict(params)
        self.exchanges, self.crops, self.paid, self.sent = [], [], [], []
        self.failed = None  # first harness error inside ctx.call / ctx.crop: re-raised after step() even if caught
        self.precommitted = []  # fallback / colour lines fixed before the first ctx.call (may go out at emit_by)

    def all_frames(self, since_t=None):
        return [f for f in self._shown if since_t is None or f.t_video > since_t]

    def feed_text(self, rows=None):
        return prompt.feed_text(self.feed if rows is None else rows, self.race.start_offset_s)

    def call(self, system, turn, images=(), schema=None, tools=None, on_tool=None, max_rounds=1, tag="", context="",
             max_tokens=None):
        x = len(self.exchanges)

        def send(messages, tools_, choice, schema_, max_tokens_, rnd):
            return self._guard(self._eng.send_round, self, x, rnd, messages, tools_, choice, schema_, max_tokens_,
                               tag)

        res = sysbase.run_exchange(send, system, context, turn, images, schema, tools, on_tool, max_rounds,
                                   max_tokens)
        res.record = {"x": x, "tag": tag, "n_rounds": len(res.rounds), "text": res.text, "json_ok": res.json_ok,
                      "flagged": res.flagged, "cost_usd": res.cost_usd, "latency_s": res.latency_s,
                      "rounds": res.rounds}
        self.exchanges.append(res.record)
        return res

    def crop(self, jpeg, box, scale=1.0):
        return self._guard(self._eng.crop, self, jpeg, box, scale)

    def precommit_fallback(self, line):
        """Fix a fallback / colour line before the step's first ctx.call: only such lines may be emitted at
        StepResult.emit_by (their text cannot depend on a late reply)."""
        return self._guard(self._precommit, line)

    def _precommit(self, line):
        if self.exchanges or self.paid:
            raise RuntimeError("precommit_fallback after the step's first ctx.call")
        d = line.to_dict()
        if d["kind"] not in sysbase.CAPPABLE_KINDS:
            raise ValueError(f"only {sysbase.CAPPABLE_KINDS} lines can be precommitted, not {d['kind']}")
        self.precommitted.append(d)
        return line

    def _guard(self, fn, *a):
        """Run a harness operation; after a harness error nothing more is sent and step() re-raises it."""
        if self.failed is not None:
            raise self.failed
        try:
            return fn(*a)
        except BaseException as e:
            self.failed = e
            raise


def register_frames(images, ks, cut):
    """Add the stills of chunks ks (cut: [(frames, cut record)]) to the registry (first chunk wins on equal bytes)."""
    for k in ks:
        fr, rec = cut[k]
        for f, p in zip(fr, frame_parts(rec["parts"]), strict=True):
            images.frames.setdefault(f.sha256, {"chunk": k, "file": p["file"], "dir": rec.get("dir"),
                                                "src_frame": f.src_frame, "t_video": f.t_video})


def mark_precommitted(res, pre):
    """Mark the step's fallback / colour lines: precommitted True when the line was fixed before the first ctx.call
    (in order, each precommitted line once), False otherwise; only True lines are emitted at emit_by."""
    left = list(pre)
    if not left:  # nothing precommitted: no line may be capped, rows stay as before
        return
    for ln in res["lines"]:
        if ln["kind"] in sysbase.CAPPABLE_KINDS:
            hit = next((i for i, p in enumerate(left) if p == {k: v for k, v in ln.items() if k != "precommitted"}),
                       None)
            ln["precommitted"] = hit is not None
            if hit is not None:
                left.pop(hit)


def check_step_bounds(res, td):
    """emit_by may not lie before the dispatch. next_dispatch_at / hold_s past the window end are not refused: plugins
    do not see the end (RaceView.window), and sys_next caps the wait at the last chunk, so nothing can stall."""
    if res["emit_by"] is not None and res["emit_by"] < td:
        raise ValueError(f"emit_by {res['emit_by']} before the dispatch time {td}")


class SysImages:
    """Registry of the images a job may send: stills cut for it (shown up to the current step) and crops."""

    def __init__(self):
        self.frames, self.crops = {}, {}

    def ref(self, ctx, data):
        h = llm.sha256_bytes(data)
        f = self.frames.get(h)
        if f is not None:
            if f["chunk"] > ctx.step:
                raise ValueError(f"step {ctx.step}: image {h[:12]} is a still of chunk {f['chunk']} (not shown yet)")
            return {"sha256": h, "source": "frame", **f}
        if h in self.crops:
            return {"sha256": h, "source": "crop", **self.crops[h]}
        raise ValueError(f"step {ctx.step}: image {h[:12]} is neither a still shown to the system nor a ctx.crop "
                         "result")


class SysLive:
    """Live rounds: budget check, request record, backend.chat, cost, response record (as run_job does per call)."""

    def __init__(self, backend, args, out_dir, budget, stem, media_dir):
        self.backend, self.args, self.out_dir, self.budget, self.stem = backend, args, out_dir, budget, stem
        self.req_dir, self.resp_dir = out_dir / "requests" / stem, out_dir / "responses" / stem
        self.media_dir, self.images = media_dir, SysImages()

    def rel(self, p):
        return str(p.relative_to(self.out_dir))

    def register(self, ks, cut):
        register_frames(self.images, ks, cut)

    def crop(self, ctx, jpeg, box, scale):
        src = self.images.ref(ctx, jpeg)  # only shown stills or earlier crops
        out = sysbase.crop_jpeg(jpeg, box, scale)
        h = llm.sha256_bytes(out)
        rec = {"of": src["sha256"], "box": [int(v) for v in box], "scale": scale}
        if self.args.save_media:
            f = self.media_dir / "crops" / f"{h}.jpg"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(out)
            rec["file"] = self.rel(f)
        self.images.crops.setdefault(h, rec)
        ctx.crops.append({"sha256": h, **rec})
        return out

    def send_round(self, ctx, x, rnd, messages, tools, choice, schema, max_tokens, tag):
        args, budget = self.args, self.budget
        name = f"{ctx.step:03d}.x{x}.r{rnd}"
        refs = [self.images.ref(ctx, b) for b in message_images(messages)]
        out_tok = max_tokens or out_tokens_of(args)
        est = llm.cost_usd(args.model, llm.estimate_tokens(message_chars(messages, tools), out_tokens=out_tok,
                                                           n_images=len(refs), image_tokens=image_tokens_of(args)),
                           price_of(args))
        if budget["spent"] + est > budget["limit"]:
            raise RuntimeError(f"budget stop before {self.stem} step {ctx.step} exchange {x} round {rnd}: spent "
                               f"{budget['spent']:.4f} + est {est:.4f} > {budget['limit']}")
        req_file, resp_file = self.req_dir / f"{name}.json", self.resp_dir / f"{name}.json"
        repro.write_json(req_file, {"job": self.stem, "chunk": ctx.step, "exchange": x, "round": rnd, "tag": tag,
                                    "t_chunk_start": ctx.window[0], "t_chunk_end": ctx.window[1],
                                    "backend": getattr(self.backend, "name", type(self.backend).__name__),
                                    "request": self.backend.chat_record(messages, tools, choice, schema, max_tokens),
                                    "images": refs})
        budget["in_flight"] = {"job": self.stem, "chunk": ctx.step, "exchange": x, "round": rnd,
                               "request_file": self.rel(req_file)}
        run_attempt = budget.get("run_attempt", 1)

        def may_resend(flagged):
            return budget["spent"] + est + flagged_charge(flagged, est, args.model, price_of(args)) <= budget["limit"]

        try:
            r = self.backend.chat(messages, tools, choice, schema, max_tokens,
                                  **flag_control(self.backend, None, may_resend))
        except BaseException as e:  # as run_job: keep the provider's bodies, charge what may be billed, stop
            write_attempts(self.resp_dir, name, getattr(e, "attempts", None) or [], run_attempt)
            sent = llm.maybe_billed(e)
            outcome = (llm.SENT if sent is not None else llm.INTERRUPTED if not isinstance(e, Exception) else None)
            if outcome is not None:
                budget["spent"] += est
                budget["new"] = budget.get("new", 0.0) + est
                append_maybe_billed(self.out_dir, {"job": self.stem, "chunk": ctx.step, "exchange": x, "round": rnd,
                                                   "run_attempt": run_attempt, "outcome": outcome,
                                                   "est_cost_usd": round(est, 6),
                                                   "error": sent.get("error") if sent is not None else
                                                   f"{type(e).__name__}: {e}"[:300],
                                                   "request_file": self.rel(req_file)})
            fc = flagged_charge(getattr(e, "attempts", None), est, args.model, price_of(args))
            if fc is not None:
                budget["spent"] += fc
                budget["new"] = budget.get("new", 0.0) + fc
                append_maybe_billed(self.out_dir, {"job": self.stem, "chunk": ctx.step, "exchange": x, "round": rnd,
                                                   "run_attempt": run_attempt, "outcome": llm.FLAGGED,
                                                   "est_cost_usd": round(fc, 6),
                                                   "error": "flagged attempts before the error",
                                                   "request_file": self.rel(req_file)})
            raise
        cost = call_cost(r, args.model, est, price_of(args))
        budget["spent"] += cost
        budget["new"] = budget.get("new", 0.0) + cost
        ctx.paid.append(cost)  # charged; kept in maybe_billed if the step's record is never written
        write_attempts(self.resp_dir, name, r.get("attempts_log") or [], run_attempt)
        resp_file.write_text(r["raw_response"], encoding="utf-8")
        fl = flagged_charge(r.get("attempts_log"), est, args.model, price_of(args))
        out = {"request_file": self.rel(req_file), "response_file": self.rel(resp_file),
               "request_id": r["response_id"], "model_version": r["model_version"], "provider": r.get("provider"),
               "finish_reason": r["finish_reason"], "usage": r["usage"], "cost_usd": round(cost, 6),
               "cost_source": cost_source(r), "est_cost_usd": round(est, 6), "latency_s": r["latency_s"],
               "attempts": r["attempts"],
               "attempts_log": [{k: v for k, v in at.items() if k != "body"} for at in r.get("attempts_log") or []],
               "images": [x_["sha256"] for x_ in refs], "text": r["raw_text"], "tool_calls": r.get("tool_calls") or [],
               "flagged": bool(r.get("flagged")),
               **({"flagged_attempts": len(r["flagged_costs"]), "flagged_attempt_cost_usd": round(fl or 0.0, 6),
                   "flag_resends": r.get("flag_resends", 0)} if r.get("flagged_costs") else {}),
               **({"resend_refused": r["resend_refused"]} if r.get("resend_refused") else {})}
        ctx.sent += [x_["sha256"] for x_ in refs if x_["sha256"] not in ctx.sent]
        budget.pop("in_flight", None)
        return out


def step_result_dict(res):
    """The logged form of a StepResult (validated: Line kinds, numbers, JSON-serialisable meta)."""
    if not isinstance(res, sysbase.StepResult):
        raise TypeError(f"System.step returned {type(res).__name__}, not StepResult")
    lines = []
    for ln in res.lines:
        if not isinstance(ln, sysbase.Line):
            raise TypeError(f"StepResult.lines holds {type(ln).__name__}, not Line")
        lines.append(ln.to_dict())
    for k in ("next_dispatch_at", "hold_s", "emit_by"):
        v = getattr(res, k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v < 0):
            raise ValueError(f"StepResult.{k} must be a number >= 0 or None, got {v!r}")
    out = {"lines": lines, "next_dispatch_at": None if res.next_dispatch_at is None else round(res.next_dispatch_at, 3),
           "hold_s": None if res.hold_s is None else round(res.hold_s, 3),
           "emit_by": None if res.emit_by is None else round(res.emit_by, 3), "meta": res.meta}
    return json.loads(json.dumps(out, ensure_ascii=False))  # meta must be JSON


SYS_TOKEN_SUM = ("prompt_token_count", "candidates_token_count", "thoughts_token_count")


def sys_step_row(k, n_step, ks, a, b, td, frames, feed_rec, history, ctx, res, cls_name):
    rounds = [r for x in ctx.exchanges for r in x["rounds"]]
    mv = sorted({str(r.get("model_version")) for r in rounds})
    return {"k": k, "n_step": n_step, "chunks": ks, "t_chunk_start": a, "t_chunk_end": b, "t_dispatch": td,
            "system": cls_name, "frames_available": len(frames), "frames_sent": len(ctx.sent),
            "media_sha256": ctx.sent, "feed": feed_rec, "history_n": len(history),
            "exchanges": ctx.exchanges, "crops": ctx.crops, **res, "precommitted": ctx.precommitted,
            "silent": not any(ln["kind"] in sysbase.EMITTED_KINDS and ln["text"].strip() for ln in res["lines"]),
            **({"flagged": True} if ctx.exchanges and all(x["flagged"] for x in ctx.exchanges) else {}),
            "n_rounds": len(rounds), "cost_usd": round(sum(r["cost_usd"] for r in rounds), 6),
            "est_cost_usd": round(sum(r["est_cost_usd"] for r in rounds), 6),
            "usage": {t: sum((r["usage"] or {}).get(t) or 0 for r in rounds) for t in SYS_TOKEN_SUM},
            "attempts_log": [a_ for r in rounds for a_ in r.get("attempts_log") or [] if a_.get("outcome") == llm.FLAGGED],
            "attempts": 1 + sum((r.get("attempts") or 1) - 1 for r in rounds),
            "flag_resends": sum(r.get("flag_resends") or 0 for r in rounds),
            "model_version": mv[0] if len(mv) == 1 else ",".join(mv) if mv else None,
            "provider": ",".join(sorted({str(r.get("provider")) for r in rounds})) or None}


def write_sys_step(rec, race, src, inp, history, calls, calls_f, out_f, used_t):
    """Log one step; its claim / fallback / colour lines with text become commentary lines (emission time: realtime
    t_emit, else window end + step latency; fallback / colour lines precommitted before the step's first ctx.call at
    min(that, StepResult.emit_by), flagged emit_capped, since their text cannot depend on a late reply; +1 ms per tie)
    and join the history. Returns the number of lines. The next dispatch still waits for the step to return (one step
    in flight)."""
    calls_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    calls_f.flush()
    calls.append(rec)
    rt, b = rec.get("realtime"), rec["t_chunk_end"]
    t0, n = (rt["t_emit"] if rt else round(b + rec["latency_s"], 3)), 0
    for ln in rec["lines"]:
        text = ln["text"].strip()
        if ln["kind"] not in sysbase.EMITTED_KINDS or not text:
            continue
        cap = rec.get("emit_by")
        capped = cap is not None and ln["kind"] in sysbase.CAPPABLE_KINDS and ln.get("precommitted") and cap < t0
        t = cap if capped else t0
        while t in used_t:
            t = round(t + 0.001, 3)
        used_t.add(t)
        history.append((t, text, ln["kind"]))
        line = {"race_key": race["race_key"], "source": src, "t_video": t, "text": text, "input": inp,
                "chunk": rec["k"], "t_chunk_start": rec["t_chunk_start"], "t_chunk_end": b,
                "latency_s": rec["latency_s"], "kind": ln["kind"], **({"emit_capped": True} if capped else {})}
        if rt:
            line.update({x: rt[x] for x in REALTIME_LINE_KEYS}, lag_s=round(t - b, 3))
        for key in ("confidence", "state"):
            if key in ln:
                line[key] = ln[key]
        out_f.write(json.dumps(line, ensure_ascii=False) + "\n")
        n += 1
    out_f.flush()
    return n


def last_content_t(calls):
    """Window end of the newest step that spoke (as vlm rows' history_last_t: content time, not emission)."""
    return max((c["t_chunk_end"] for c in calls if any(ln["kind"] in sysbase.EMITTED_KINDS and ln["text"].strip()
                                                         for ln in c["lines"])), default=None)


def sys_next(policy, res, start, b, emit_wall=None, latency_s=0.0, last=None):
    """When the next step may go: realtime dynamic -> wall time (None = no constraint); offline -> video time (chunk
    ends before it are skipped). Both from max(next_dispatch_at, emission + hold_s), capped at `last` (the last chunk's
    availability: wall time realtime, its end offline)."""
    nda, hold = res["next_dispatch_at"], res["hold_s"]
    if policy == "dynamic":
        c = [x for x in (None if nda is None else nda - start, None if hold is None else emit_wall + hold)
             if x is not None]
    elif policy is None:
        c = [x for x in (nda, None if hold is None else b + latency_s + hold) if x is not None]
    else:
        return None
    if not c:
        return None
    return round(min(max(c), last) if last is not None else max(c), 3)


def run_sys_job(backend, race, mode, condition, args, out_dir, budget, feed_rows=None, job_metrics=None, inp=None):
    """One sys:<name> job: the plugin's step(ctx) at each dispatch, offline (a step at each chunk end; a hold or
    next_dispatch_at skips the chunk ends before it, simulated emission = chunk end + step latency) or --realtime
    queue | latest | dynamic (one step in flight, wall clock as run_realtime_job). Stills are cut for every chunk
    first (systems that see video). The step runs in this thread; every LLM round is logged and charged by SysLive."""
    cls, obj = make_system(mode, args)
    policy, name = args.realtime, sys_name(mode)
    t0, t1 = video.race_window(race, args.pre_s, args.post_s)
    sched = video.schedule(t0, t1, args.chunk_s)
    start, avail = sched[0][0], realtime.available(sched)
    stem = job_stem(race["race_key"], mode, condition)
    for d in ("requests", "responses"):
        (out_dir / d / stem).mkdir(parents=True, exist_ok=True)
    (out_dir / "calls").mkdir(parents=True, exist_ok=True)
    (out_dir / SYS_DIR).mkdir(parents=True, exist_ok=True)
    src = sys_source(name, args.model if obj.uses_llm else None, condition)
    inp = inp or input_label(mode, args)
    kind = gate_kind(feed_rows) if feed_rows is not None else None
    lat = stream_latency(args, kind) if policy else None
    eng = SysLive(backend, args, out_dir, budget, stem, out_dir / "media" / stem)
    view = race_view(race, args, t0, t1)
    calls, history, used_t, n_lines, shown_rows = [], [], set(), 0, set()
    wall = {"precut_s": None, "wall_s": None}
    out_f = open(out_dir / f"{stem}.jsonl", "w", encoding="utf-8")
    calls_f = open(out_dir / "calls" / f"{stem}.jsonl", "w", encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="chunks-", dir=out_dir))
    clock = None
    try:
        cut = []
        if obj.needs_frames:
            tc = time.perf_counter()
            for k, (a, b) in enumerate(sched):
                mdir = (out_dir / "media" / stem if args.save_media else tmp) / f"{k:03d}"
                media, rec = chunk_media(race, a, b, condition, args, mdir)
                if args.save_media:
                    rec["dir"] = str(mdir.relative_to(out_dir))
                cut.append((chunk_frames(k, media, rec), rec))
            wall["precut_s"] = round(time.perf_counter() - tc, 3)
        repro.write_json(out_dir / SYS_DIR / f"{stem}.cuts.json",
                         {"job": stem, "system": name, "policy": policy, "chunk_s": args.chunk_s, "schedule": sched,
                          "available_wall": avail, "precut_s": wall["precut_s"], "chunks": [c[1] for c in cut]})
        log.info("%s: %d chunks (%s), system %s, %s", stem, len(sched),
                 f"cut in {wall['precut_s']}s" if cut else "no video", name, policy or "offline")
        clock = realtime.Clock() if policy else None
        next_k, n_step, nxt = 0, 0, None
        while next_k < len(sched):
            if policy:
                now = clock.now()
                ks = realtime.next_window(policy, next_k, avail, now, 0, nxt)
                if ks is None:
                    time.sleep(max(0.0, max(avail[next_k], nxt or 0.0) - clock.now()) + 0.0005)
                    continue
                dw = round(now, 3)
                td = round(start + dw, 3)
            else:
                j = next_k
                while j + 1 < len(sched) and nxt is not None and sched[j][1] < nxt - 1e-9:
                    j += 1
                ks, td = list(range(next_k, j + 1)), sched[j][1]
            j = ks[-1]
            a, b = sched[ks[0]][0], sched[j][1]
            frames = [f for k in ks for f in cut[k][0]] if cut else []
            shown = [f for k in range(j + 1) for f in cut[k][0]] if cut else []
            feed, feed_rec = [], None
            if feed_rows is not None:
                if policy:
                    new, upto = gate_feed(feed_rows, shown_rows, b, td, kind, lat)
                    feed_rec = {"gate": kind, "latency_s": lat, "t_dispatch": td, "cut": upto}
                else:  # stream_window over the step's window
                    new = [i for i, r in enumerate(feed_rows) if (n_step == 0 or r["t_video"] > a) and r["t_video"] <= b]
                    feed_rec = {"gate": "chunk_end"}
                feed = [feed_rows[i] for i in new]
                feed_rec["t_video"] = [r["t_video"] for r in feed]
            hist = [(t, x, kd) for t, x, kd in history]
            ctx = SysCtx(eng, view, condition, j, n_step, ks, (a, b), td, frames, shown, feed, hist, obj.params,
                         feed_rows is not None)
            ts = time.perf_counter()
            if obj.needs_frames:  # stills join the registry as they are shown: membership is the causality check
                eng.register(ks, cut)
            try:
                res = step_result_dict(obj.step(ctx))
                if ctx.failed is not None:  # a harness error the plugin caught
                    raise ctx.failed
                check_step_bounds(res, td)
                mark_precommitted(res, ctx.precommitted)
            except BaseException as e:  # rounds already paid stay accounted (their records exist, the step's not)
                if ctx.paid:
                    append_maybe_billed(out_dir, {"job": stem, "chunk": j, "run_attempt": budget.get("run_attempt", 1),
                                                  "outcome": llm.COMPLETED_UNRECORDED,
                                                  "est_cost_usd": round(sum(ctx.paid), 6),
                                                  "error": f"step failed: {type(e).__name__}: {e}"[:300],
                                                  "request_file": None})
                raise
            step_s = round(time.perf_counter() - ts, 3)
            if feed_rec is not None:
                shown_rows.update(new)
            rec = sys_step_row(j, n_step, ks, a, b, td, frames, feed_rec, history, ctx, res, name)
            rec["step_s"] = step_s
            if policy:
                rw = round(clock.now(), 3)
                rec["latency_s"] = round(rw - dw, 3)
                rec["realtime"] = {"policy": policy, "chunks": ks, "skipped": ks[:-1], "available_wall": avail[j],
                                   "dispatch_wall": dw, "queue_wait_s": round(dw - avail[j], 3), "n_prior": len(calls),
                                   "history_n": len(hist), "history_last_t": last_content_t(calls),
                                   "in_flight": 0, "frames_available": len(frames), "frames_sent": len(ctx.sent),
                                   **({"not_before_wall": nxt} if policy == "dynamic" else {}),
                                   "response_wall": rw, "latency_s": rec["latency_s"], "t_emit": round(start + rw, 3),
                                   "lag_s": round(start + rw - b, 3)}
            else:  # as vlm rows: the model's latency (sum over the step's rounds), not the step's wall time
                rec["latency_s"] = round(sum(r["latency_s"] or 0.0 for x in ctx.exchanges for r in x["rounds"]), 3)
            try:
                n_lines += write_sys_step(rec, race, src, inp, history, calls, calls_f, out_f, used_t)
            except BaseException as e:
                if len(calls) == 0 or calls[-1] is not rec:
                    append_maybe_billed(out_dir, {"job": stem, "chunk": j, "run_attempt": budget.get("run_attempt", 1),
                                                  "outcome": llm.COMPLETED_UNRECORDED, "est_cost_usd": rec["cost_usd"],
                                                  "error": f"{type(e).__name__}: {e}"[:300], "request_file": None})
                raise
            nxt = sys_next(policy, res, start, b, rec["realtime"]["response_wall"] if policy else None,
                           rec["latency_s"], avail[-1] if policy else sched[-1][1])
            log.info("%s step %d chunks %s%s $%.5f %s", stem, n_step, ks,
                     f" lag {rec['realtime']['lag_s']:.2f}s" if policy else "", rec["cost_usd"],
                     " | ".join(f"{ln['kind']}: {ln['text'][:60]}" for ln in res["lines"]))
            next_k, n_step = j + 1, n_step + 1
        wall["wall_s"] = round(clock.now(), 3) if clock else None
    except BaseException:
        if clock is not None and wall["wall_s"] is None:
            wall["wall_s"] = round(clock.now(), 3)
        raise
    finally:
        out_f.close()
        calls_f.close()
        for p in sorted(tmp.rglob("*"), reverse=True):
            p.rmdir() if p.is_dir() else p.unlink()
        tmp.rmdir()
        m = sys_job_summary(stem, src, inp, name, obj.params, sched, calls, n_lines, t0, t1)
        if policy:
            g1f = checkpoint_times(race["race_key"]).get("G1F")
            m["realtime"] = realtime.summary(calls, policy, args.chunk_s, sched, race["start_offset_s"],
                                             race["finish_video_s"], g1f, wall["precut_s"], wall["wall_s"])
        if job_metrics is not None:
            job_metrics.append(m)
    return m


def sys_job_summary(stem, src, inp, name, params, sched, calls, n_lines, t0, t1):
    ex = [x for c in calls for x in c["exchanges"]]
    rounds = [r for x in ex for r in x["rounds"]]
    kinds = [ln["kind"] for c in calls for ln in c["lines"]]
    lat = sorted(c["latency_s"] for c in calls)
    shown = {k for c in calls for k in c["chunks"]}
    return {"job": stem, "source": src, "input": inp, "system": name, "params": params,
            "complete": shown == set(range(len(sched))), "n_chunks": len(sched), "n_calls": len(calls),
            "n_steps": len(calls), "n_exchanges": len(ex), "n_rounds": len(rounds),
            "n_tool_rounds": sum(bool(r.get("tool_results")) for r in rounds), "n_lines": n_lines,
            "lines_by_kind": {k: kinds.count(k) for k in sysbase.KINDS},
            "flagged_calls": sum(bool(x["flagged"]) for x in ex),
            "json_fail": sum(x["json_ok"] is False for x in ex), "tokens": billed_tokens(calls),
            "cost_usd": round(sum(c["cost_usd"] for c in calls), 6),
            "latency_s": {"p50": round(statistics.median(lat), 3) if lat else None,
                          "p90": lat[int(0.9 * (len(lat) - 1))] if lat else None, "max": lat[-1] if lat else None},
            "window": [t0, t1]}


def checkpoint_times(race_key, timeline=racecard.PROCESSED / "checkpoint_timeline.csv"):
    """{checkpoint: video time of the first horse} from the official checkpoint timeline (S1F, 3C, G3F, 4C, G1F, FIN)."""
    with open(timeline, newline="", encoding="utf-8") as f:
        return {r["checkpoint"]: float(r["t_video_first"]) for r in csv.DictReader(f) if r["race_key"] == race_key}


def cost_source(r):
    if r.get("flagged"):
        return "flagged attempts (usage.cost, else the estimate)"
    return "provider" if r.get("cost_usd") is not None else "list-price x usage"


def flagged_charge(attempts, est, model=None, prices=None):
    """Charge for the flagged attempts of a call (None: none flagged): each one's usage.cost, else list price x its
    usage, else the call estimate."""
    fl = [a for a in attempts or [] if a.get("outcome") == llm.FLAGGED]
    if not fl:
        return None
    tot = 0.0
    for a in fl:
        if a.get("cost_usd") is not None:
            tot += a["cost_usd"]
        elif a.get("usage") and model is not None:
            tot += llm.cost_usd(model, a["usage"], prices)
        else:
            tot += est
    return tot


def flag_control(backend, log, may_resend):
    """generate() keywords of the OpenRouter backend: caller-owned attempt log and the budget check for re-sends."""
    if not isinstance(backend, llm.OpenRouterBackend):
        return {}
    return {"may_resend": may_resend, **({"log": log} if log is not None else {})}


def call_cost(r, model, est, prices=None):
    """Charged cost of a call that returned: the reply (known_cost; nothing when every try was flagged) plus its
    flagged attempts (flagged_charge)."""
    fc = flagged_charge(r.get("attempts_log"), est, model, prices) or 0.0
    return fc if r.get("flagged") else known_cost(r, model, est, prices) + fc


def known_cost(r, model, est, prices=None):
    """Provider cost, else list price (prices: --price-in / --price-out) x reported usage, else the pre-call estimate."""
    if r.get("cost_usd") is not None:
        return float(r["cost_usd"])
    try:
        return llm.cost_usd(model, r["usage"], prices)
    except (KeyError, TypeError, ValueError):
        return est


def write_attempts(resp_dir, k, attempts, run_attempt=1):
    """Failed attempts (they carry a body: HTTP error, 200 with an error choice, transport error), one file each,
    named per run attempt so a resumed run that retries the same chunk does not overwrite earlier ones."""
    pre = k if isinstance(k, str) else f"{k:03d}"  # sys rounds: <k>.x<n>.r<r>
    for at in attempts:
        if "body" in at:
            repro.write_json(resp_dir / f"{pre}.run{run_attempt}.attempt{at['attempt']}.json", at)


def reply_stats(calls):
    """Reply quality of a job: flagged calls (no reply), and over the replies: JSON parse rate, share with text after
    the JSON (trailing_text), replies stopped at max_tokens, completion tokens (output + reasoning)."""
    rep = [c for c in calls if not c.get("flagged")]
    comp = sorted((c["usage"].get("candidates_token_count") or 0) + (c["usage"].get("thoughts_token_count") or 0)
                  for c in rep if c.get("usage"))
    share = lambda n: round(n / len(rep), 4) if rep else None
    return {"flagged_calls": len(calls) - len(rep), "n_replies": len(rep),
            "json_ok_rate": share(sum(bool(c["json_ok"]) for c in rep)),
            "trailing_text_share": share(sum(bool(llm.trailing_text(c["raw_text"])) for c in rep)),
            "max_tokens_hits": sum(str(c.get("finish_reason")).lower() in ("length", "max_tokens") for c in rep),
            "completion_tokens": {"p50": comp[len(comp) // 2] if comp else None,
                                  "p90": comp[int(0.9 * (len(comp) - 1))] if comp else None,
                                  "max": comp[-1] if comp else None}}


TOKEN_KEYS = ("prompt_token_count", "candidates_token_count", "thoughts_token_count")


def billed_tokens(calls):
    """Token sums over every billed attempt: each reply's usage plus the usage of its flagged attempts."""
    return {k: sum((c["usage"].get(k) or 0) + sum(((a.get("usage") or {}).get(k) or 0)
                                                  for a in c.get("attempts_log") or [] if a.get("outcome") == llm.FLAGGED)
                   for c in calls) for k in TOKEN_KEYS}


def job_summary(stem, src, inp, chunks, calls, n_resumed, lines_out, t0, t1):
    """n_empty / json_fail count replies (flagged calls have none: flagged_calls)."""
    lat = [c["latency_s"] for c in calls]
    rep = [c for c in calls if not c.get("flagged")]
    return {"job": stem, "source": src, "input": inp, "complete": len(calls) == len(chunks),
            "n_chunks": len(chunks), "n_calls": len(calls),
            "n_resumed": n_resumed, "n_lines": lines_out, "n_empty": sum(not c["text"] for c in rep),
            "json_fail": sum(not c["json_ok"] for c in rep), **reply_stats(calls), "tokens": billed_tokens(calls),
            "cost_usd": round(sum(c["cost_usd"] for c in calls), 6),
            "latency_s": {"p50": round(statistics.median(lat), 3) if lat else None,
                          "p90": round(sorted(lat)[int(0.9 * (len(lat) - 1))], 3) if lat else None,
                          "max": max(lat) if lat else None},
            "window": [t0, t1]}


REALTIME_LINE_KEYS = ("policy", "chunks", "skipped", "dispatch_wall", "response_wall", "queue_wait_s", "history_n",
                      "history_last_t")


def write_call(rec, mode, race, src, inp, said, calls, calls_f, out_f, used_t):
    """Log one completed call; a non-empty reply becomes a commentary line and joins the history. Returns 0/1.
    t_video is kept unique within a file (+1 ms on a tie) so claims can be joined back to their line."""
    text, _ = llm.parse_commentary(rec["raw_text"])
    calls_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    calls_f.flush()
    calls.append({**rec, "text": text})
    if not text:
        return 0
    a, b, rt = rec["t_chunk_start"], rec["t_chunk_end"], rec.get("realtime")
    said.append((b - race["start_offset_s"], text))
    t = round(rt["t_emit"] if rt else b + rec["latency_s"], 3)  # realtime: wall-clock emission in video time
    while t in used_t:
        t = round(t + 0.001, 3)
    used_t.add(t)
    line = {"race_key": race["race_key"], "source": src, "t_video": t, "text": text, "input": inp,
            "chunk": rec["k"], "t_chunk_start": a, "t_chunk_end": b, "latency_s": rec["latency_s"]}
    if rt:
        line.update({x: rt[x] for x in REALTIME_LINE_KEYS}, lag_s=round(t - b, 3))
    if "confidence" in rec:  # --confidence runs: re-derived from the raw reply
        line["confidence"] = llm.parse_confidence(rec["raw_text"])
    out_f.write(json.dumps(line, ensure_ascii=False) + "\n")
    out_f.flush()
    return 1


RESUME_KEYS = ("race_key", "jobs", "model", "backend", "input", "chunk_s", "pre_s", "post_s", "fps", "clip_fps", "crf",
               "jpeg_quality", "chunk_index", "max_history", "odds_on_card", "prompt_sha256", "stream", "save_media",
               "source", "data_files", "backend_config", "thinking_level", "media_resolution", "ffmpeg", "base_url",
               "realtime", "mock_latency", "list_prices_per_1M", "tiles", "confidence", "schema_name")
DATA_FILES = ("video_index.csv", "video_alignment.csv", "records/races.csv", "records/runners.csv", "cap_colors.csv")


def race_card_for(race, args):
    return racecard.race_card(race, odds=not args.no_odds)


def estimate(race, jobs, args):
    """Offline cost estimate per job: real prompt text sizes, history grown by ~75 chars per earlier chunk."""
    t0, t1 = video.race_window(race, args.pre_s, args.post_s)
    chunks = video.schedule(t0, t1, args.chunk_s)
    card = race_card_for(race, args)
    out = []
    for mode, cond in jobs:
        if is_sys(mode):  # the plugin's per-step guess (System.est_per_step) x the expected number of steps
            _, obj = make_system(mode, args)
            e = {**sysbase.System.est_per_step, **obj.est_per_step}
            one = llm.cost_usd(args.model, llm.estimate_tokens(e["prompt_chars"], out_tokens=e["out_tokens"],
                                                               n_images=e["images"], image_tokens=image_tokens_of(args)),
                               price_of(args)) if obj.uses_llm else 0.0
            if getattr(args, "realtime", None) == "dynamic":  # one step per (latency + hold), at most one per chunk
                period = max(args.chunk_s, e["latency_s"] + e["hold_s"])
                n_steps = min(len(chunks), math.ceil((t1 - t0) / period))
                basis = f"dynamic: window / max(chunk_s, latency_s + hold_s) = {t1 - t0:.1f} / {period:g} (assumed)"
            else:
                n_steps, basis = len(chunks), "one step per chunk end (upper bound)"
            out.append({"job": f"{mode}:{cond}", "input": input_label(mode, args), "n_chunks": len(chunks),
                        "n_steps": n_steps, "steps_from": basis,
                        "cost_usd": round(one * e["calls"] * n_steps, 4), "per_step": e})
            continue
        templates, _ = load_prompts(mode, args)
        n_tiles = len(video.tile_boxes((1920, 1080), args.tiles)) if args.tiles and mode in VISUAL else 0
        cost = 0.0
        for k, (a, b) in enumerate(chunks):
            hist = "x" * (75 * k)
            feed = "[0:00.0] view side: 1, 2, 3, 4, 5, 6, 7, 8, 9" if mode in STREAM_MODES else None
            media, n = None, None
            if mode in VISUAL:
                n = max(1, round((b - a) * args.fps))
                media = ({"kind": "video", "data": b"", "seconds": b - a} if args.input == "video"
                         else {"kind": "frames", "data": [b""] * (n + n_tiles), "seconds": b - a})
            s, c, t = prompt.build(mode, templates, card, hist, a, b, race["start_offset_s"], feed,
                                   n if media and media["kind"] == "frames" else None, args.fps)
            cost += estimate_call(args, mode, s, c, t, media)
        out.append({"job": f"{mode}:{cond}", "input": input_label(mode, args), "n_chunks": len(chunks),
                    "cost_usd": round(cost, 4)})
    return out


def env_text():
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}",
             f"ffmpeg {video.ffmpeg_version()}"]
    for pkg in ("google-genai", "imageio-ffmpeg"):
        try:
            lines.append(f"{pkg} {version(pkg)}")
        except Exception:
            lines.append(f"{pkg} not installed")
    return "\n".join(lines) + "\n"


def reasoning_effort(args):
    """OpenRouter reasoning.effort: --reasoning-effort (omit = no reasoning field: None), else --thinking-level."""
    e = getattr(args, "reasoning_effort", None)
    if e is None:
        return args.thinking_level
    return None if e == "omit" else e


def openrouter_routing(args):
    """Keyword arguments of llm.OpenRouterBackend for this run: reasoning effort, provider routing, reply schema."""
    return {"reasoning_effort": reasoning_effort(args),
            "provider": llm.openrouter_provider(getattr(args, "provider_only", None), getattr(args, "zdr", False)),
            **({"schema": llm.SCHEMA_CONFIDENCE} if getattr(args, "confidence", False) else {}),
            "schema_name": getattr(args, "schema_name", llm.DEFAULT_SCHEMA_NAME)}


def gemini_kwargs(args):
    return {"schema": llm.SCHEMA_CONFIDENCE} if getattr(args, "confidence", False) else {}


def make_backend(args):
    if args.mock:  # records the request the real backend would send (built offline with a dummy key)
        shape = (llm.OpenRouterBackend("mock-no-key", args.model, **openrouter_routing(args))
                 if args.backend == "openrouter" else
                 llm.GeminiBackend("mock-no-key", args.model, args.fps, args.media_resolution, args.thinking_level,
                                   **gemini_kwargs(args)))
        return llm.MockBackend(args.model, args.fps, args.media_resolution, record_as=shape,
                               latency_s=args.mock_latency_s, jitter_s=args.mock_jitter_s, confidence=args.confidence)
    key_name = llm.KEY_NAMES[args.backend]
    key = llm.load_api_key(name=key_name)
    if not key:
        raise SystemExit(f"{key_name} not set (environment or ~/.env); nothing sent")
    if args.backend == "gemini" and os.environ.get("GOOGLE_GENAI_USE_VERTEXAI"):
        raise SystemExit("GOOGLE_GENAI_USE_VERTEXAI is set: this run targets the Gemini API, unset it; nothing sent")
    base = llm.api_base(args.backend)
    if base != llm.DEFAULT_BASES[args.backend] and not getattr(args, "allow_custom_base", False):
        raise SystemExit(f"{llm.BASE_ENV[args.backend]}={base} is not the default endpoint; "
                         "pass --allow-custom-base to use it; nothing sent")
    if args.backend == "openrouter":
        return llm.OpenRouterBackend(key, args.model, **openrouter_routing(args))
    return llm.GeminiBackend(key, args.model, args.fps, args.media_resolution, args.thinking_level,
                             **gemini_kwargs(args))


VERTEX_PRIVACY = ("OpenRouter -> Google Vertex only, data_collection deny (no training); Google Safety Retention: "
                  "prompts flagged by safety classifiers may be kept up to 90 days for abuse monitoring (OpenRouter "
                  "docs, guides/features/zdr)")


def backend_config(args):
    if args.backend == "openrouter":
        route = openrouter_routing(args)
        prov, effort = route["provider"], route["reasoning_effort"]
        privacy = VERTEX_PRIVACY if prov["only"] == ["google-vertex"] else \
            f"OpenRouter -> {', '.join(prov['only'])} only, data_collection deny (providers that may train on data excluded)"
        privacy += ("; zdr true: zero-data-retention endpoints only (guides/routing/provider-selection)" if prov.get("zdr")
                    else "" if prov["only"] == ["google-vertex"] else
                    "; zdr not requested: the provider's own retention policy applies")
        return {"endpoint": f"{llm.api_base('openrouter')}/chat/completions", "provider_routing": prov,
                "schema_name": route["schema_name"],
                "privacy": privacy, "reasoning_effort": effort,
                "reasoning_param": {"effort": effort} if effort is not None else "omitted (no reasoning field)",
                "reasoning_from": "--reasoning-effort" if getattr(args, "reasoning_effort", None) is not None
                else "--thinking-level", "media_resolution": "provider default (not settable)",
                "fps_control": "frames extracted locally" if args.input == "frames" else "none documented"}
    return {"endpoint": f"{llm.api_base('gemini')} (google-genai SDK, explicit base, vertexai=False)",
            "sdk_endpoint_env_ignored": llm.sdk_endpoint_env(), "service_tier": "default (standard)",
            "thinking_level": args.thinking_level, "media_resolution": args.media_resolution,
            "fps_control": "VideoMetadata.fps" if args.input == "video" else "frames extracted locally"}


class Terminated(KeyboardInterrupt):
    """SIGTERM, raised so the run records its manifest like Ctrl-C does."""


def run_guards(args, jobs):
    """Checks that need no race data (also realtime_matrix's pre-check); they run before anything is read or written."""
    if (args.mock_latency_s or args.mock_jitter_s) and not args.mock:
        raise SystemExit("--mock-latency-s / --mock-jitter-s need --mock")
    if args.mock_latency_s < 0 or args.mock_jitter_s < 0:
        raise SystemExit("--mock-latency-s / --mock-jitter-s must be >= 0")
    labels = [c for m, c in jobs if m == "pipeline"]
    sys_guards(args, jobs)
    if args.stream and not any(job_stream(m, args) for m, _ in jobs):
        raise SystemExit("--stream is read only by pipeline / hybrid jobs and sys systems that read the feed; none in "
                         "--jobs")
    if args.stream and STUB_LABEL in labels:
        raise SystemExit(f"pipeline:{STUB_LABEL} is the official-checkpoint stub; with --stream name the job after the "
                         "stream (e.g. pipeline:orderstream)")
    if not args.stream and any(c != STUB_LABEL for c in labels):
        raise SystemExit(f"without --stream pipeline jobs read the official-checkpoint stub: name them "
                         f"pipeline:{STUB_LABEL}, or pass --stream")
    if args.vision_latency_s is not None:
        if args.vision_latency_s < 0:
            raise SystemExit("--vision-latency-s must be >= 0")
        if not any(job_stream(m, args) for m, _ in jobs):
            raise SystemExit("--vision-latency-s needs a pipeline or hybrid job (or a sys system that reads the feed)")
        if not args.stream:
            raise SystemExit("--vision-latency-s applies to a real --stream; the stub oracle is revealed at its "
                             "checkpoint times")
        if not args.realtime:
            raise SystemExit("--vision-latency-s needs --realtime (non-realtime runs show each chunk's readings at "
                             "its end)")
    check_tiles(args, jobs)
    if args.realtime:
        if args.chunk_index is not None:
            raise SystemExit("--realtime replays the whole schedule; drop --chunk-index")
        if any(job_visual(m, args) for m, _ in jobs) and args.input != "frames":
            raise SystemExit("--realtime supports vlm jobs with --input frames only (hybrid jobs too; pipeline jobs "
                             "are text)")
        if args.realtime == "dynamic" and not all(is_sys(m) for m, _ in jobs):
            raise SystemExit("--realtime dynamic is for sys:<name> jobs (it follows StepResult.next_dispatch_at)")
    oracle_guard(args, jobs)


def sys_params(args, name):
    """--sys-opt items for system `name`: key=value applies to every sys job, name.key=value to that system only;
    values are JSON when they parse, else strings."""
    out = {}
    for item in getattr(args, "sys_opt", None) or []:
        k, _, v = item.partition("=")
        tgt, dot, key = k.rpartition(".")
        if dot and tgt != name:
            continue
        try:
            val = json.loads(v)
        except ValueError:
            val = v
        out[key if dot else k] = val
    return out


def make_system(mode, args):
    """(System class, instance with the job's --sys-opt params); SystemExit on a bad plugin or option."""
    try:
        cls = systems.load(sys_name(mode))
        return cls, cls(sys_params(args, sys_name(mode)))
    except (ValueError, TypeError) as e:
        raise SystemExit(f"{mode}: {e}") from None


def sys_guards(args, jobs):
    """Checks of sys:<name> jobs (no data read): the plugin loads and takes its options; OpenRouter (or mock with the
    OpenRouter record shape) only; one step in flight (no overlap); no resume, chunk probe, tiles or --confidence."""
    opts = getattr(args, "sys_opt", None) or []
    for item in opts:
        k, eq, _ = item.partition("=")
        if not eq or not k or not re.fullmatch(r"([a-z][a-z0-9_]*\.)?[A-Za-z_][A-Za-z0-9_]*", k):
            raise SystemExit(f"--sys-opt {item!r}: use key=value or <system>.key=value")
    if not any_sys(jobs):
        if opts:
            raise SystemExit("--sys-opt needs a sys:<name> job")
        return
    names = {sys_name(m) for m, _ in jobs if is_sys(m)}
    for item in opts:
        tgt = item.partition("=")[0].rpartition(".")[0]
        if tgt and tgt not in names:
            raise SystemExit(f"--sys-opt {item!r}: no job sys:{tgt}:<cond>")
    if args.backend != "openrouter":
        raise SystemExit("sys:<name> jobs run on --backend openrouter (with --mock for offline runs)")
    if getattr(args, "realtime", None) == "overlap":
        raise SystemExit("sys:<name> jobs keep state between steps: one step in flight (queue, latest or dynamic), "
                         "not overlap")
    if getattr(args, "resume", False):
        raise SystemExit("sys:<name> runs cannot be resumed; start a new dir")
    if getattr(args, "chunk_index", None) is not None:
        raise SystemExit("sys:<name> jobs replay the whole schedule; drop --chunk-index")
    if args.tiles:
        raise SystemExit("--tiles is for vlm / hybrid jobs; sys systems crop with ctx.crop")
    if args.confidence:
        raise SystemExit("--confidence is for vlm / pipeline / hybrid prompts; sys systems define their own reply")
    if any(make_system(m, args)[1].needs_frames for m, _ in jobs if is_sys(m)) and args.input != "frames":
        raise SystemExit("sys:<name> jobs that see the video need --input frames")


def oracle_guard(args, jobs):
    """hybrid jobs and sys jobs that read the order stream need --stream PATH or --oracle-stream (the official-checkpoint
    stub, oracle upper bound); pipeline jobs opt in by the stub-oracle label."""
    oracle = getattr(args, "oracle_stream", False)
    need = [f"{m}:{c}" for m, c in jobs if m == "hybrid" or (is_sys(m) and make_system(m, args)[1].needs_feed)]
    if need and not args.stream and not oracle:
        raise SystemExit(f"{', '.join(need)} read(s) the order stream: pass --stream PATH, or --oracle-stream for the "
                         "official-checkpoint stub (oracle upper bound); nothing is chosen by default")
    if oracle and (args.stream or not need):
        raise SystemExit("--oracle-stream selects the official-checkpoint stub for hybrid jobs and sys jobs that read "
                         "the order stream; it needs such a job and no --stream (pipeline jobs: pipeline:stub-oracle)")


def check_tiles(args, jobs):
    if args.tiles and not any(m in VISUAL for m, _ in jobs):
        raise SystemExit("--tiles needs a vlm or hybrid job")
    if args.tiles and args.input != "frames":
        raise SystemExit("--tiles needs --input frames (crops are cut as stills)")


def cmd_run(args):
    out_dir = Path(args.run_dir).resolve()
    jobs = parse_jobs(args.jobs)
    run_guards(args, jobs)
    race = racecard.load_race(args.race)
    need_video = any(job_visual(m, args) for m, _ in jobs)
    race["source"] = source_info(race, need_video)
    if need_video and race["source"]["probe"]["size"] != [1920, 1080]:
        raise SystemExit(f"{race['video_path'].name} is {race['source']['probe']['size']}; "
                         "the ticker band assumes 1920x1080")
    n_sched = len(video.schedule(*video.race_window(race, args.pre_s, args.post_s), args.chunk_s))
    if args.chunk_index is not None and not 0 <= args.chunk_index < n_sched:
        raise SystemExit(f"--chunk-index {args.chunk_index} out of range: the schedule has {n_sched} chunks")
    data_files = {f: sha256_file(racecard.PROCESSED / f) for f in DATA_FILES}
    feed_rows, stream_info, stub_path, stream_copy, kind = None, None, None, None, None
    if any(job_stream(m, args) for m, _ in jobs):
        if args.stream:
            feed_rows = read_stream(args.stream, args.race)
            stream_copy = (f"{args.race}.order-stream.jsonl", stream_lines(args.stream, args.race))
            stream_info = {"path": str(Path(args.stream).resolve()), "sha256": sha256_file(args.stream),
                           "n_rows": len(feed_rows), "copy": stream_copy[0],
                           "copy_sha256": llm.sha256_bytes(stream_copy[1].encode("utf-8"))}
        else:
            feed_rows = stub_stream(args.race)
            data_files["checkpoint_timeline.csv"] = sha256_file(racecard.PROCESSED / "checkpoint_timeline.csv")
            stub_path = out_dir / f"{args.race}.stub-oracle-stream.jsonl"
            stream_info = {"path": str(stub_path), "stub": "official checkpoint orders (oracle; plumbing only)",
                           "n_rows": len(feed_rows)}
        if not feed_rows:
            raise SystemExit(f"no order-stream rows for {args.race}")
        kind = check_stream(args, feed_rows)
        stream_info["gate"] = stream_gate(args, kind)
    # every guard runs before anything is written to out_dir and before any paid preflight (run_guards above)
    old_cfg = read_config(out_dir)
    old_rt = old_cfg is not None and old_cfg.get("realtime")
    if args.resume and (args.realtime or old_rt):
        raise SystemExit("realtime runs cannot be resumed; start a new dir")
    if args.realtime:
        data_files["checkpoint_timeline.csv"] = sha256_file(racecard.PROCESSED / "checkpoint_timeline.csv")
    if args.resume and not (out_dir / "config.json").exists():
        raise SystemExit(f"--resume: no config.json in {out_dir}")
    if (out_dir / "config.json").exists() and not args.resume:  # any earlier attempt, even one with 0 calls
        raise SystemExit(f"{out_dir} was already used by a run (config.json present); use --resume or a new run dir")
    code_dir = out_dir / "code"
    if args.resume:
        if not (code_dir / "SHA256SUMS").exists():
            raise SystemExit(f"--resume: {out_dir} has no code snapshot (made before snapshots); use a new run dir")
        old, now = repro.read_sums(code_dir / "SHA256SUMS"), repro.code_hashes()
        if old != now:
            changed = sorted(k for k in {*old, *now} if old.get(k) != now.get(k))
            raise SystemExit(f"--resume: code differs from the snapshot: {changed}")
    cfg = {"race_key": args.race, "video_id": race["video_id"], "start_offset_s": race["start_offset_s"],
           "win_time_s": race["win_time_s"], "jobs": [f"{m}:{c}" for m, c in jobs], "model": args.model,
           "backend": "mock" if args.mock else args.backend, "backend_config": backend_config(args),
           "input": args.input, "chunk_s": args.chunk_s, "pre_s": args.pre_s, "post_s": args.post_s,
           "fps": args.fps, "clip_fps": args.clip_fps, "crf": args.crf, "jpeg_quality": args.jpeg_quality,
           "save_media": args.save_media, "preflight": None, "chunk_index": args.chunk_index,
           "thinking_level": args.thinking_level, "media_resolution": args.media_resolution,
           "base_url": llm.api_base(args.backend), "max_history": args.max_history, "odds_on_card": not args.no_odds,
           "audio": "removed (source audio is the human commentary)", "ticker_band_xyxy": video.TICKER_BAND,
           "tiles": args.tiles, "confidence": args.confidence, "schema_name": args.schema_name,
           "input_labels": {m: input_label(m, args, stream_tag(args, kind) if job_stream(m, args) else None)
                            for m in sorted({m for m, _ in jobs})},
           "budget_estimate": {"image_tokens": image_tokens_of(args), "out_tokens": out_tokens_of(args),
                               "image_tokens_from": "--image-tokens" if args.image_tokens is not None else "default"},
           "budget_usd": args.budget_usd, "list_prices_per_1M": price_of(args),
           "price_source": "--price-in / --price-out" if args.price_in is not None else "llm.PRICES",
           "realtime": args.realtime,
           "mock_latency": {"latency_s": args.mock_latency_s, "jitter_s": args.mock_jitter_s} if args.mock else None,
           "prompt_sha256": {prompt.prompt_set(m, args.input): load_prompts(m, args)[1]
                             for m in sorted({m for m, _ in jobs}) if not is_sys(m)},
           "sys_opt": getattr(args, "sys_opt", None) or [], "systems": systems_config(jobs, args),
           "oracle_stream": bool(getattr(args, "oracle_stream", False)),
           "source": race["source"], "data_files": data_files, "ffmpeg": video.ffmpeg_version(),
           "stream": stream_info, "media_transport": "inline (base64 data URL on OpenRouter)", "files_uploaded": 0,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    cfg = json.loads(json.dumps(cfg, default=str))
    if args.resume:
        old = old_cfg
        diff = [k for k in RESUME_KEYS if old.get(k) != cfg.get(k)]
        if diff:
            raise SystemExit(f"--resume: settings differ from {out_dir / 'config.json'}: {diff}")
    backend = make_backend(args)
    ok, pre = backend.preflight()
    if not ok:  # gemini: paid tier only (free-tier inputs may be used for training); openrouter: paid credits
        raise SystemExit(f"preflight failed ({pre.get('check')}: {pre.get('code')} {pre.get('status')}"
                         f" is_free_tier={pre.get('is_free_tier')}); nothing else sent")
    # from here on out_dir is written
    out_dir.mkdir(parents=True, exist_ok=True)
    file_log = logging.FileHandler(out_dir / "run.log")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True,
                        handlers=[file_log, logging.StreamHandler()])
    try:
        return _run_logged(args, out_dir, jobs, race, cfg, pre, backend, feed_rows, stub_path, code_dir, stream_copy)
    finally:  # later log lines in this process must not land in a finished run's run.log
        logging.getLogger().removeHandler(file_log)
        file_log.close()


def read_config(out_dir):
    """config.json of an earlier attempt (None if absent); a malformed one stops the run before anything is written."""
    p = out_dir / "config.json"
    if not p.exists():
        return None
    try:
        cfg = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        raise SystemExit(f"{p} is unreadable ({type(e).__name__}); use a new run dir") from None
    if not isinstance(cfg, dict):
        raise SystemExit(f"{p} is not a JSON object; use a new run dir")
    return cfg


def previous_attempt(out_dir):
    """What the last attempt left behind, recorded when a run is resumed."""
    man = json.loads((out_dir / "manifest.json").read_text()) if (out_dir / "manifest.json").exists() else {}
    met = json.loads((out_dir / "metrics.json").read_text()) if (out_dir / "metrics.json").exists() else {}
    return {"status": man.get("status") or met.get("status"), "in_flight": man.get("in_flight"),
            "attempt_cost_usd": met.get("this_attempt_cost_usd")}


def _run_logged(args, out_dir, jobs, race, cfg, pre, backend, feed_rows, stub_path, code_dir, stream_copy=None):
    command = f"cd {Path(__file__).resolve().parent} && uv run python -I {' '.join(sys.argv)}\n"
    if args.resume:
        cfg = json.loads((out_dir / "config.json").read_text())
        with open(out_dir / "resumes.jsonl", "a") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "preflight": pre,
                                "previous_attempt": previous_attempt(out_dir),
                                "pip_freeze_sha256": llm.sha256_bytes(repro.pip_freeze().encode())}) + "\n")
        with open(out_dir / "command.txt", "a") as f:
            f.write(command)
    else:
        cfg["preflight"] = pre
        if stub_path is not None:
            stub_path.write_text("".join(json.dumps(r) + "\n" for r in feed_rows))
        if stream_copy is not None:
            (out_dir / stream_copy[0]).write_text(stream_copy[1], encoding="utf-8")
        repro.snapshot_code(code_dir)
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        (out_dir / "env.txt").write_text(env_text() + "\n## uv pip freeze\n" + repro.pip_freeze())
        (out_dir / "command.txt").write_text(command)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    pre_all = preflight_cost(out_dir, cfg)  # every attempt's preflight, this one included
    budget = {"limit": args.budget_usd, "spent": pre_all + maybe_billed_cost(out_dir), "new": pre.get("cost_usd") or 0.0,
              "run_attempt": 1 + len(read_jsonl(out_dir / "resumes.jsonl"))}
    metrics, status, interrupt = [], "done", None
    main = threading.current_thread() is threading.main_thread()  # signal handlers only work there
    phase, deferred = {"records": False}, []

    def on_signal(signum, frame):  # jobs phase: stop like Ctrl-C; records phase: finish the records first
        if phase["records"]:
            deferred.append(signum)
        elif signum == signal.SIGTERM:
            raise Terminated(f"signal {signum}")
        else:
            raise KeyboardInterrupt

    prev = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)} if main else {}
    try:
        if main:
            signal.signal(signal.SIGTERM, on_signal)
            signal.signal(signal.SIGINT, on_signal)
        try:
            for mode, cond in jobs:
                inp = recorded_input_label(cfg, mode)  # as written in config.json (older runs: their labels)
                if is_sys(mode):
                    run_sys_job(backend, race, mode, cond, args, out_dir, budget,
                                feed_rows if job_stream(mode, args) else None, job_metrics=metrics, inp=inp)
                elif args.realtime:
                    run_realtime_job(backend, race, mode, cond, args, out_dir, budget,
                                     feed_rows if mode in STREAM_MODES else None, job_metrics=metrics, inp=inp)
                else:
                    run_job(backend, race, mode, cond, args, out_dir, budget, feed_rows, job_metrics=metrics, inp=inp)
        except BaseException as e:
            phase["records"] = True  # first statement: a signal from here on waits for the records
            if isinstance(e, Exception):
                status = f"failed: {type(e).__name__}: {e}"
            else:  # Ctrl-C / SIGTERM: still record what was paid for, then re-raise
                status, interrupt = f"interrupted: {type(e).__name__}", e
        phase["records"] = True
        if status != "done":
            log.error(status)
        calls_cost, mb_cost = sum(c["cost_usd"] for c in read_calls(out_dir)), maybe_billed_cost(out_dir)
        total = calls_cost + mb_cost + pre_all
        (out_dir / "metrics.json").write_text(json.dumps(
            {"status": status, "total_cost_usd": round(total, 6), "calls_cost_usd": round(calls_cost, 6),
             "maybe_billed_cost_usd": round(mb_cost, 6), "preflight_cost_usd": round(pre_all, 6),
             "this_attempt_cost_usd": round(budget["new"], 6), "in_flight": budget.get("in_flight"),
             "jobs": metrics}, indent=2))
        log.info("status %s, total cost $%.4f", status, total)
        for h in logging.getLogger().handlers:
            h.flush()
        write_manifest(out_dir, args, cfg, status, started, budget.get("in_flight"))
    finally:  # restore even if writing the records failed; a handler of None is restored as the default
        for sig, h in prev.items():
            signal.signal(sig, h if h is not None else
                          (signal.default_int_handler if sig == signal.SIGINT else signal.SIG_DFL))
    if interrupt is not None:
        raise interrupt
    if deferred:
        if signal.SIGTERM in deferred:
            raise Terminated(f"signal {signal.SIGTERM} while writing the run records")
        raise KeyboardInterrupt("SIGINT while writing the run records")
    return 0 if status == "done" else 1


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def preflight_cost(out_dir, cfg):
    """Preflight spend over all attempts (config.json for the first, resumes.jsonl for the others)."""
    tot = (cfg.get("preflight") or {}).get("cost_usd") or 0.0
    for r in read_jsonl(out_dir / "resumes.jsonl"):
        tot += (r.get("preflight") or {}).get("cost_usd") or 0.0
    return tot


def maybe_billed_cost(out_dir):
    """Estimated cost of requests that reached the server but returned no usable reply (all attempts)."""
    return sum(r.get("est_cost_usd") or 0.0 for r in read_jsonl(out_dir / "maybe_billed.jsonl"))


def job_stems(cfg):
    return [(m, c, job_stem(cfg["race_key"], m, c)) for m, c in parse_jobs(",".join(cfg["jobs"]))]


def source_info(race, need_video):
    """Which video and alignment the run used; with video jobs also the MP4 sha256 and its stream facts."""
    info = {"video_id": race["video_id"], "path": str(race["video_path"]), "alignment": race["alignment"],
            "video_index": race["video_index_row"]}
    if need_video:
        info.update(sha256=sha256_file(race["video_path"]), bytes=race["video_path"].stat().st_size,
                    probe=video.probe_source(race["video_path"]))
    return info


def read_calls(out_dir):
    rows = []
    for p in sorted((out_dir / "calls").glob("*.jsonl")):
        rows += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return rows


def write_manifest(out_dir, args, cfg, status, started, in_flight=None):
    calls = read_calls(out_dir)
    lat = sorted(c["latency_s"] for c in calls)
    attempts = [json.loads(x) for x in (out_dir / "resumes.jsonl").read_text().splitlines()] \
        if (out_dir / "resumes.jsonl").exists() else []
    tok = billed_tokens(calls)
    lines = sum(1 for _, _, stem in job_stems(cfg) if (out_dir / f"{stem}.jsonl").exists()
                for x in (out_dir / f"{stem}.jsonl").read_text().splitlines() if x.strip())
    calls_cost, pre_cost, mb_cost = sum(c["cost_usd"] for c in calls), preflight_cost(out_dir, cfg), \
        maybe_billed_cost(out_dir)
    manifest = {
        "run_dir": str(out_dir.resolve()), "created": cfg.get("created"), "this_attempt_started": started,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": status, "attempts": 1 + len(attempts),
        "model": cfg["model"], "model_versions": sorted({str(c.get("model_version")) for c in calls}),
        "providers": sorted({str(c.get("provider")) for c in calls}), "backend": cfg["backend"],
        "routing": cfg["backend_config"], "stream_gate": (cfg.get("stream") or {}).get("gate"),
        "cli_args": {k: v for k, v in vars(args).items() if k != "fn"},
        "argv": sys.argv,
        "in_flight": in_flight,
        "totals": {"calls": len(calls), "lines": lines, "cost_usd": round(calls_cost + mb_cost + pre_cost, 6),
                   "calls_cost_usd": round(calls_cost, 6), "maybe_billed_cost_usd": round(mb_cost, 6),
                   "maybe_billed_requests": len(read_jsonl(out_dir / "maybe_billed.jsonl")),
                   "preflight_cost_usd": round(pre_cost, 6),
                   "tokens": tok, "latency_s": {"p50": round(statistics.median(lat), 3) if lat else None,
                                                "p90": lat[int(0.9 * (len(lat) - 1))] if lat else None,
                                                "max": lat[-1] if lat else None}},
        "source": {k: cfg["source"].get(k) for k in ("video_id", "path", "sha256", "bytes", "probe", "alignment")},
        "code_sha256": repro.read_sums(out_dir / "code" / "SHA256SUMS")
        if (out_dir / "code" / "SHA256SUMS").exists() else None,
        "nondeterminism": repro.NONDETERMINISM,
        **({"realtime_note": realtime.NOTE} if cfg.get("realtime") else {}),
        "verify": f"cd {Path(__file__).resolve().parent} && uv run python -I run.py verify {out_dir.resolve()}",
        "files": repro.file_table(out_dir),
    }
    repro.write_json(out_dir / "manifest.json", manifest)
    return manifest


def rebuild_lines(rd, cfg, mode, cond, calls):
    """Commentary lines re-derived from the saved calls with the same writer the run used."""
    race = {"race_key": cfg["race_key"], "start_offset_s": cfg["start_offset_s"]}
    src, inp = source_label(cfg["model"], mode, cond), recorded_input_label(cfg, mode)
    out = io.StringIO()
    used, said, sink = set(), [], []
    for rec in calls:
        write_call(rec, mode, race, src, inp, said, sink, io.StringIO(), out, used)
    return out.getvalue()


def request_context(request):
    """Context text (race card + history) of a recorded request: OpenRouter body, Gemini contents or plain mock."""
    if "body" in request:
        return request["body"]["messages"][1]["content"][0]["text"]
    if "contents" in request:
        return request["contents"][0]["parts"][0]["text"]
    return request["context"]


def request_turn(request):
    """Turn text (feed, window, reply format) of a recorded request: OpenRouter body, Gemini contents or plain mock."""
    if "body" in request:
        return request["body"]["messages"][1]["content"][-1]["text"]
    if "contents" in request:
        return request["contents"][0]["parts"][-1]["text"]
    return request["turn"]


def stream_rows_of(rd, cfg):
    """(rows, problem) of the order stream a run used: the stub or --stream copy in the run dir (manifest-hashed; the
    copy also against config), else the original --stream path against its config sha256. Rows with t_available must
    all carry it, each at least t_video + 2/60 s."""
    st, race = cfg.get("stream") or {}, cfg["race_key"]
    if st.get("stub"):
        path, want = rd / f"{race}.stub-oracle-stream.jsonl", None
    elif st.get("copy"):
        path, want = rd / st["copy"], st.get("copy_sha256")
    else:
        path, want = Path(st.get("path") or ""), st.get("sha256")
    if not path.is_file():
        return None, {"stream": str(path), "reason": "missing"}
    if want and sha256_file(path) != want:
        return None, {"stream": str(path), "reason": "sha256 differs from config.json"}
    try:
        rows = read_stream(path, race)
    except (ValueError, KeyError, TypeError) as e:
        return None, {"stream": str(path), "reason": f"unreadable: {type(e).__name__}"}
    try:
        kind = gate_kind(rows)
    except SystemExit as e:
        return None, {"stream": str(path), "reason": str(e)}
    early = early_t_available(rows) if kind == "t_available" else []
    if early:  # the rule the run applied before sending anything, re-checked on the recorded rows
        return None, {"stream": str(path), "reason": "t_available earlier than t_video + 2/60 s", "t_video": early[:5]}
    return rows, None


def rebuilt_turn(rd, cfg, mode, a, b, feed, n_frames, fps):
    """The turn text the run's own prompt snapshot gives for this window and feed."""
    media = cfg["input"] if mode in VISUAL else "text"
    try:
        tpl, _ = prompt.load(mode, prompt_dir=rd / "code" / "prompts", media=media,
                             confidence=bool(cfg.get("confidence")), tiles=bool(cfg.get("tiles")) and mode in VISUAL)
    except OSError:  # snapshot incomplete (the SHA256SUMS check reports it): no turn text to compare
        return None
    return prompt.build(mode, tpl, "", "", a, b, cfg["start_offset_s"], feed, n_frames, fps)[2]


FEED_CHECK = "feed = order-stream readings that existed at each dispatch (none from the future)"


def check_feeds_realtime(rd, cfg, mode, stem, disp, rows, check):
    """Each dispatch showed exactly the readings the gate gives at its dispatch time (gate_feed: not shown before,
    never past the window end, existing by then: t_available or t_video + latency), and the request's turn text is the
    snapshot prompt with that feed."""
    gate = cfg["stream"]["gate"]
    start, kind, lat = schedule_of(cfg)[0][1][0], gate.get("kind", "vision_latency"), gate["latency_s"]
    bad, shown, leaks = [], set(), []
    for d in disp:
        rt, k = d["realtime"], d["chunk"]
        fr = rt.get("feed")
        a, b = d["t_chunk_start"], d["t_chunk_end"]
        td = round(start + rt["dispatch_wall"], 3)
        new, upto = gate_feed(rows, shown, b, td, kind, lat)
        shown.update(new)
        if fr is None:
            bad.append([k, "no feed record"])
        else:
            existed = {r["t_video"] for r in rows if r["t_video"] <= b and (
                r["t_available"] <= td if kind == "t_available" else r["t_video"] <= round(td - lat, 3))}
            if any(t not in existed for t in fr["t_video"]):
                leaks.append(k)
            if [fr.get("gate"), fr["latency_s"], fr.get("t_dispatch"), fr["cut"]] != [kind, lat, td, upto]:
                bad.append([k, "gate record differs from the dispatch time and window end"])
            if fr["t_video"] != [rows[i]["t_video"] for i in new]:
                bad.append([k, "readings shown differ from the gated stream"])
        n = len(frame_parts(d["media"]["parts"])) if mode in VISUAL else None
        fps = cfg["fps"] if len(rt["chunks"]) == 1 or n is None else n / (b - a)
        feed = prompt.feed_text([rows[i] for i in new], cfg["start_offset_s"])
        if request_turn(d["request"]) != rebuilt_turn(rd, cfg, mode, a, b, feed, n, fps):
            bad.append([k, "request turn text is not the snapshot prompt with the gated feed"])
    check(f"{stem}: {FEED_CHECK}", "fail" if bad or leaks else "pass",
          {"dispatches": len(disp), "gate": kind, "latency_s": lat, "rows": len(rows), "leaks": leaks,
           "problems": bad[:20]})


def check_feeds(rd, cfg, mode, stem, calls, planned, rows, check):
    """Non-realtime: each call's feed = the readings of its chunk (stream_window), and the request turn text is the
    snapshot prompt with that feed."""
    first, bad = planned[0][0] if planned else None, []
    for c in calls:
        a, b = c["t_chunk_start"], c["t_chunk_end"]
        feed = prompt.feed_text(stream_window(rows, a, b, c["k"] == first), cfg["start_offset_s"])
        if c.get("feed") != feed:
            bad.append([c["k"], "call feed differs from the stream window"])
            continue
        try:
            req = json.loads((rd / c["request_file"]).read_text())
        except (OSError, ValueError):
            bad.append([c["k"], "request record unreadable"])
            continue
        m = req.get("media")
        n = len(frame_parts(m["parts"])) if m and m.get("kind") == "frames" else None
        if request_turn(req["request"]) != rebuilt_turn(rd, cfg, mode, a, b, feed, n, cfg["fps"]):
            bad.append([c["k"], "request turn text is not the snapshot prompt with the feed"])
    check(f"{stem}: feed = order-stream readings of each chunk", "fail" if bad else "pass",
          {"calls": len(calls), "rows": len(rows), "problems": bad[:20]})


def verify_realtime(rd, cfg, mode, cond, stem, calls, planned, run_status, check, stream_rows=None):
    """Realtime job checks: dispatch plan vs policy and wall times, each request's history = the lines emitted before
    its dispatch, the gated feed (pipeline / hybrid), sent frames = the planned subsample of the pre-cut chunks (vlm /
    hybrid). Returns the cut records of the chunks shown by completed calls ({"chunk", "media"}) for the saved-media
    and re-cut checks."""
    sched, policy = [ab for _, ab in planned], cfg["realtime"]
    disp, unreadable = [], []
    for p in sorted((rd / "requests" / stem).glob("*.json")):
        try:
            disp.append(json.loads(p.read_text()))
        except ValueError:
            unreadable.append(p.name)
    if unreadable:
        check(f"{stem}: request records readable", "fail", {"unreadable": unreadable})
    disp.sort(key=lambda d: d["chunk"])
    plan, rows, missing, never = realtime.check_plan(policy, sched, disp, calls)
    gap = missing or never
    check(f"{stem}: dispatch plan follows the {policy} policy and covers the schedule",
          "fail" if plan or (gap and run_status == "done") else "partial" if gap else "pass",
          {"chunks": len(sched), "dispatches": len(disp), "problems": plan[:20], "chunks_never_shown": never[:40],
           "dispatched_without_reply": missing})
    check(f"{stem}: call rows match their dispatch; wall times consistent", "fail" if rows else "pass",
          {"calls": len(calls), "problems": rows[:20]})
    race = {"race_key": cfg["race_key"], "start_offset_s": cfg["start_offset_s"]}
    src, inp = source_label(cfg["model"], mode, cond), recorded_input_label(cfg, mode)
    said, upto, used = [], [0], set()
    for rec in calls:  # the history as the run built it: lines in emission order
        write_call(rec, mode, race, src, inp, said, [], io.StringIO(), io.StringIO(), used)
        upto.append(len(said))
    tpl_path, bad = rd / "code" / "prompts" / "context.txt", []
    tpl = tpl_path.read_text(encoding="utf-8") if tpl_path.is_file() else ""
    head, has_hist, tail = tpl.partition("$history")
    sep = head.rpartition("$race_card")[2]
    for d in disp if has_hist else []:
        rt, k = d["realtime"], d["chunk"]
        if rt["n_prior"] > len(calls):
            bad.append([k, "n_prior beyond the recorded calls"])
            continue
        prior = said[:upto[rt["n_prior"]]]
        view = history_view(prior, cfg["max_history"])
        last = round(max(t for t, _ in view) + cfg["start_offset_s"], 3) if view else None
        if not request_context(d["request"]).endswith(sep + prompt.history_text(prior, cfg["max_history"]) + tail):
            bad.append([k, "request history is not the lines emitted before dispatch"])
        if rt["history_n"] != len(view) or rt["history_last_t"] != last:
            bad.append([k, "history_n / history_last_t"])
    check(f"{stem}: request history = lines emitted before dispatch", "fail" if bad or not has_hist else "pass",
          {"requests": len(disp), "problems": bad[:20]} if has_hist else "code/prompts/context.txt has no $history")
    if mode in STREAM_MODES and stream_rows is not None:
        check_feeds_realtime(rd, cfg, mode, stem, disp, stream_rows, check)
    if mode not in VISUAL:
        return []
    cuts_path = rd / "realtime" / f"{stem}.cuts.json"
    if not cuts_path.is_file():  # the job stopped before or during the pre-cut (or never started)
        check(f"{stem}: pre-cut record present", "partial" if run_status != "done" else "fail",
              {"missing": str(cuts_path.relative_to(rd)), "dispatches": len(disp)})
        if disp:
            check(f"{stem}: sent frames = planned subsample of the pre-cut chunks", "fail", "no pre-cut record")
        return []
    check(f"{stem}: pre-cut record present", "pass")
    cuts = json.loads(cuts_path.read_text())["chunks"]
    dk, bad, shown = {d["chunk"]: d for d in disp}, [], set()
    for c in calls:
        d = dk.get(c["k"])
        if d is None:
            continue  # reported by the call-row check
        m, ks = d["media"], d["realtime"]["chunks"]
        pool = [(k, p) for k in ks for p in frame_parts(cuts[k]["parts"])]
        pick = realtime.subsample(len(pool), max(len(frame_parts(cuts[k]["parts"])) for k in ks))
        want = [(k, p["sha256"], p["src_frame"]) for k, p in (pool[x] for x in pick)] + \
            [(ks[-1], p["sha256"], p["src_frame"]) for p in cuts[ks[-1]]["parts"] if "tile" in p]
        got = [(p["chunk"], p["sha256"], p["src_frame"]) for p in m["parts"]]
        if m["chunks"] != ks or m["pick"] != pick or got != want or [m["a"], m["b"]] != [c["t_chunk_start"],
                                                                                         c["t_chunk_end"]] \
                or c["media_sha256"] != [p["sha256"] for p in m["parts"]] \
                or any([cuts[k]["a"], cuts[k]["b"]] != list(sched[k]) for k in ks):
            bad.append(c["k"])
        shown.update(ks)
    check(f"{stem}: sent frames = planned subsample of the pre-cut chunks", "fail" if bad else "pass",
          {"calls": len(calls), "bad": bad[:20]})
    return [{"chunk": k, "media": cuts[k]} for k in sorted(shown)]


def schedule_of(cfg):
    """The chunk schedule a run was asked to cover, rebuilt from its config."""
    race = {"start_offset_s": cfg["start_offset_s"], "finish_video_s": round(cfg["start_offset_s"] + cfg["win_time_s"], 3)}
    t0, t1 = video.race_window(race, cfg["pre_s"], cfg["post_s"])
    chunks = list(enumerate(video.schedule(t0, t1, cfg["chunk_s"])))
    return [chunks[cfg["chunk_index"]]] if cfg.get("chunk_index") is not None else chunks


RT_RESPONSE_KEYS = ("response_wall", "latency_s", "t_emit", "lag_s")


class ReplayMismatch(Exception):
    pass


class SysReplay:
    """Rounds answered from the logged records (run.py verify): the rebuilt request record must equal the logged one."""

    def __init__(self, rd, cfg, stem, shape):
        self.rd, self.cfg, self.stem, self.shape = rd, cfg, stem, shape
        self.images, self.row, self.problems = SysImages(), None, []

    def problem(self, ctx, what):
        self.problems.append([ctx.step, what])

    def crop(self, ctx, jpeg, box, scale):
        src = self.images.ref(ctx, jpeg)
        out = sysbase.crop_jpeg(jpeg, box, scale)
        h = llm.sha256_bytes(out)
        rec = {"of": src["sha256"], "box": [int(v) for v in box], "scale": scale}
        if self.cfg.get("save_media"):
            rec["file"] = f"media/{self.stem}/crops/{h}.jpg"
        self.images.crops.setdefault(h, rec)
        ctx.crops.append({"sha256": h, **rec})
        return out

    def send_round(self, ctx, x, rnd, messages, tools, choice, schema, max_tokens, tag):
        try:
            logged = self.row["exchanges"][x]["rounds"][rnd]
        except (IndexError, KeyError):
            raise ReplayMismatch(f"exchange {x} round {rnd} not in the log") from None
        refs = [self.images.ref(ctx, b)["sha256"] for b in message_images(messages)]
        rec = self.shape.chat_record(messages, tools, choice, schema, max_tokens)
        if self.cfg.get("backend") == "mock":
            rec = {**rec, "mock": True}
        try:
            req = json.loads((self.rd / logged["request_file"]).read_text())
        except (OSError, ValueError, KeyError) as e:
            raise ReplayMismatch(f"exchange {x} round {rnd}: request record unreadable ({type(e).__name__})") from None
        if json.loads(json.dumps(rec, ensure_ascii=False)) != req.get("request"):
            self.problem(ctx, f"exchange {x} round {rnd}: rebuilt request differs from the logged request")
        if refs != logged.get("images") or req.get("tag") != tag or [req.get("exchange"), req.get("round")] != [x, rnd]:
            self.problem(ctx, f"exchange {x} round {rnd}: images / tag / numbering differ")
        ctx.sent += [h for h in refs if h not in ctx.sent]
        return {k: v for k, v in logged.items() if k not in ("round", "tool_choice", "tool_results",
                                                              "tool_calls_ignored")}


def replay_shape(cfg):
    """The OpenRouter request shape the run recorded (no key; nothing is sent)."""
    bc = cfg["backend_config"]
    return llm.OpenRouterBackend("verify-no-key", cfg["model"], reasoning_effort=bc.get("reasoning_effort"),
                                 provider=bc.get("provider_routing"), schema_name=cfg.get("schema_name"),
                                 base_url=cfg.get("base_url"))


def replay_frames(rd, cfg, cuts, tmp):
    """Frames per chunk from the saved media (sha256-checked), else re-cut from the source MP4."""
    out = []
    for k, rec in enumerate(cuts):
        parts = frame_parts(rec["parts"])
        if rec.get("dir") and all((rd / rec["dir"] / p["file"]).is_file() for p in parts):
            data = [(rd / rec["dir"] / p["file"]).read_bytes() for p in parts]
        else:
            c = rec["cut"]
            fr, _ = video.cut_frames(Path(cfg["source"]["path"]), Path(tmp) / f"{k:03d}", rec["a"], rec["b"],
                                     rec["condition"], c["fps"], c["quality"], c["src_fps"], c["src_start"])
            data = [Path(f["path"]).read_bytes() for f in fr]
        if [llm.sha256_bytes(d) for d in data] != [p["sha256"] for p in parts]:
            raise ReplayMismatch(f"chunk {k}: stills differ from the recorded sha256")
        out.append(chunk_frames(k, {"data": data}, {"parts": parts}))
    return out


def cmd_sys_replay(args):
    """Re-run a sys job's plugin step by step from the run's records (used by `verify` from the code snapshot): the
    same inputs (stills, gated feed rows, history, dispatch times) and the logged replies must give the same requests,
    crops and step results. Prints a JSON report; exit 0 all equal, 1 otherwise."""
    rd = Path(args.run_dir).resolve()
    cfg = json.loads((rd / "config.json").read_text())
    (mode, cond), = parse_jobs(args.job)
    stem = job_stem(cfg["race_key"], mode, cond)
    calls = read_jsonl(rd / "calls" / f"{stem}.jsonl")
    scfg = cfg["systems"][mode]
    obj = systems.load(sys_name(mode))(scfg["params"])
    race = racecard.load_race(cfg["race_key"])
    ns = argparse.Namespace(no_odds=not cfg.get("odds_on_card", True))
    t0, t1 = video.race_window(race, cfg["pre_s"], cfg["post_s"])
    view = race_view(race, ns, t0, t1)
    eng = SysReplay(rd, cfg, stem, replay_shape(cfg))
    cuts = json.loads((rd / SYS_DIR / f"{stem}.cuts.json").read_text())["chunks"]
    rows = None
    if scfg.get("needs_feed"):
        rows, problem = stream_rows_of(rd, cfg)
        if problem:
            print(json.dumps({"stem": stem, "replayed": 0, "problems": [[None, f"stream: {problem}"]]}))
            return 1
    src = sys_source(scfg["name"], cfg["model"] if scfg.get("uses_llm") else None, cond)
    inp = recorded_input_label(cfg, mode)
    history, used, n = [], set(), 0
    with tempfile.TemporaryDirectory(prefix="sys-replay-") as tmp:
        try:
            cut = replay_frames(rd, cfg, cuts, tmp)
        except (ReplayMismatch, RuntimeError, OSError) as e:
            print(json.dumps({"stem": stem, "replayed": 0, "problems": [[None, f"frames: {e}"[:300]]]}))
            return 1
        for c in calls:
            ks, j = c["chunks"], c["k"]
            frames = [f for k in ks for f in cut[k]] if cut else []
            shown = [f for k in range(j + 1) for f in cut[k]] if cut else []
            feed = []
            if c.get("feed") is not None:
                want = list(c["feed"]["t_video"])
                feed = [r for r in rows if r["t_video"] in want]
                if [r["t_video"] for r in feed] != want:
                    eng.problems.append([j, "feed rows of the log not found in the stream"])
            if cut:
                register_frames(eng.images, ks, [(fr, cuts[k]) for k, fr in enumerate(cut)])
            ctx = SysCtx(eng, view, cond, j, c["n_step"], ks, (c["t_chunk_start"], c["t_chunk_end"]), c["t_dispatch"],
                         frames, shown, feed, list(history), obj.params, rows is not None)
            eng.row = c
            try:
                res = step_result_dict(obj.step(ctx))
                if ctx.failed is not None:
                    raise ctx.failed
                mark_precommitted(res, ctx.precommitted)
            except ReplayMismatch as e:
                eng.problems.append([j, str(e)])
                break
            except Exception as e:
                eng.problems.append([j, f"step raised {type(e).__name__}: {e}"[:300]])
                break
            got = {"lines": res["lines"], "next_dispatch_at": res["next_dispatch_at"], "hold_s": res["hold_s"],
                   "emit_by": res["emit_by"], "precommitted": ctx.precommitted, "meta": res["meta"],
                   "exchanges": json.loads(json.dumps(ctx.exchanges, ensure_ascii=False)),
                   "crops": ctx.crops, "media_sha256": ctx.sent}
            for k, v in got.items():
                if c.get(k) != v:
                    eng.problems.append([j, f"step result differs: {k}"])
            write_sys_step(c, race, src, inp, history, [], io.StringIO(), io.StringIO(), used)
            n += 1
    print(json.dumps({"stem": stem, "steps": len(calls), "replayed": n, "problems": eng.problems[:30]}))
    return 0 if not eng.problems and n == len(calls) else 1


def check_sys_plan(cfg, sched, calls):
    """(problems, chunks never shown) of a sys job's dispatches: realtime -> realtime.check_plan on the step rows plus
    the dynamic not-before rule; offline -> a step at each chunk end, skipping only chunk ends before the previous
    step's next_dispatch_at / emission + hold_s."""
    policy, start = cfg.get("realtime"), sched[0][0]
    early = [[c["k"], "emit_by before the dispatch"] for c in calls
             if c.get("emit_by") is not None and c["emit_by"] < c["t_dispatch"]]
    if policy:
        disp = [{"chunk": c["k"], "t_chunk_start": c["t_chunk_start"], "t_chunk_end": c["t_chunk_end"],
                 "realtime": {k: v for k, v in c["realtime"].items() if k not in RT_RESPONSE_KEYS}} for c in calls]
        plan, rows, missing, never = realtime.check_plan(policy, sched, disp, calls)
        plan += rows + [[k, "no call row"] for k in missing] + early
        for i, c in enumerate(calls):
            if round(start + c["realtime"]["dispatch_wall"], 3) != c["t_dispatch"]:
                plan.append([c["k"], "t_dispatch != schedule start + dispatch wall"])
            if c["realtime"]["history_last_t"] != last_content_t(calls[:i]):
                plan.append([c["k"], "history_last_t"])
            if c["n_step"] != i:
                plan.append([c["k"], f"n_step {c['n_step']} is not the row index {i}"])
            if policy == "dynamic":
                p = calls[i - 1] if i else None
                want = sys_next(policy, p, start, p["t_chunk_end"], p["realtime"]["response_wall"],
                                last=realtime.available(sched)[-1]) if p else None
                if c["realtime"].get("not_before_wall") != want:
                    plan.append([c["k"], "not_before_wall differs from the previous step's next_dispatch_at / hold"])
        return plan, never
    plan, nxt, nt = early, 0, None
    for i, c in enumerate(calls):
        if c["n_step"] != i:
            plan.append([c["k"], f"n_step {c['n_step']} is not the row index {i}"])
        j = nxt
        while j + 1 < len(sched) and nt is not None and sched[j][1] < nt - 1e-9:
            j += 1
        if c["chunks"] != list(range(nxt, j + 1)) or c["k"] != j or c["t_dispatch"] != sched[j][1] or \
                [c["t_chunk_start"], c["t_chunk_end"]] != [sched[nxt][0], sched[j][1]]:
            plan.append([c["k"], f"step window {c['chunks']} is not the planned {list(range(nxt, j + 1))}"])
            return plan, []
        nt = sys_next(None, c, start, c["t_chunk_end"], latency_s=c["latency_s"], last=sched[-1][1])
        nxt = j + 1
    return plan, list(range(nxt, len(sched)))


def verify_sys_job(rd, cfg, mode, cond, stem, planned, run_status, check, stream_rows, args):
    """Checks of a sys:<name> job: dispatch plan, rounds vs raw responses and request records, step cost sums, lines
    re-derived, gated feed, stills (saved and re-cut), crops, and the step-by-step replay from the code snapshot."""
    try:
        calls = read_jsonl(rd / "calls" / f"{stem}.jsonl")
    except ValueError as e:
        check(f"{stem}: calls file readable", "fail", f"{type(e).__name__}: {str(e)[:200]}")
        return
    scfg = (cfg.get("systems") or {}).get(mode) or {}
    sched = [tuple(ab) for _, ab in planned]
    rules = snapshot_rules(rd, mode, cond)  # the dispatch and line rules of the code the run was made with
    name = f"{stem}: steps follow the {cfg.get('realtime') or 'offline'} plan and cover the schedule"
    if "error" in rules:
        check(name, "fail", rules)
    else:
        plan, never = rules["plan"], rules["never"]
        check(name, "fail" if plan or (never and run_status == "done") else "partial" if never else "pass",
              {"chunks": len(sched), "steps": len(calls), "problems": plan[:20], "chunks_never_shown": never[:40],
               "rules": "code snapshot"})
    bad, lost, sums = [], [], []
    for c in calls:
        rounds = [r for x in c["exchanges"] for r in x["rounds"]]
        if abs(c["cost_usd"] - round(sum(r["cost_usd"] for r in rounds), 6)) > 1e-6:
            sums.append(c["k"])
        for x in c["exchanges"]:
            for r in x["rounds"]:
                where = [c["k"], x["x"], r["round"]]
                try:
                    body = (rd / r["response_file"]).read_text(encoding="utf-8")
                    req = json.loads((rd / r["request_file"]).read_text())
                except (OSError, ValueError, KeyError):
                    lost.append(where)
                    continue
                try:
                    if r.get("flagged"):
                        ok = r["text"] == "" and llm.is_flagged((json.loads(body).get("choices") or [{}])[0])
                    else:
                        ok = llm.response_content(body) == r["text"] and llm.response_tool_calls(body) == r["tool_calls"]
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    ok = False
                if not ok or [x.get("sha256") for x in req.get("images") or []] != r["images"]:
                    bad.append(where)
    check(f"{stem}: raw responses hold the logged rounds (text, tool calls)", "fail" if bad or lost or sums else "pass",
          {"steps": len(calls), "rounds": sum(len(x["rounds"]) for c in calls for x in c["exchanges"]),
           "mismatch": bad[:20], "missing_files": lost[:20], "cost_sum_mismatch": sums[:20]})
    line_path = rd / f"{stem}.jsonl"
    name = f"{stem}: commentary lines re-derived byte-identical (code snapshot)"
    if not line_path.is_file():
        check(name, "partial" if not calls and run_status != "done" else "fail", "line file missing")
    elif "error" in rules:
        check(name, "fail", rules)
    else:
        check(name, "pass" if rules["lines_sha256"] == sha256_file(line_path) else "fail")
    if scfg.get("needs_feed") and stream_rows is not None:
        fb, shown = [], set()
        start = sched[0][0]
        gate = (cfg.get("stream") or {}).get("gate") or {}
        for i, c in enumerate(calls):
            a, b = c["t_chunk_start"], c["t_chunk_end"]
            if cfg.get("realtime"):
                kind, lat = gate.get("kind", "vision_latency"), gate.get("latency_s")
                new, upto = gate_feed(stream_rows, shown, b, c["t_dispatch"], kind, lat)
                shown.update(new)
                want = {"gate": kind, "latency_s": lat, "t_dispatch": c["t_dispatch"], "cut": upto}
            else:
                new = [x for x, r in enumerate(stream_rows) if (i == 0 or r["t_video"] > a) and r["t_video"] <= b]
                want = {"gate": "chunk_end"}
            want["t_video"] = [stream_rows[x]["t_video"] for x in new]
            if c.get("feed") != want or (cfg.get("realtime") and round(start + c["realtime"]["dispatch_wall"], 3)
                                         != c["t_dispatch"]):
                fb.append(c["k"])
        check(f"{stem}: {FEED_CHECK}", "fail" if fb else "pass", {"steps": len(calls), "bad": fb[:20]})
    if scfg.get("needs_frames"):
        cuts_path = rd / SYS_DIR / f"{stem}.cuts.json"
        if not cuts_path.is_file():
            check(f"{stem}: still cut record present", "partial" if run_status != "done" else "fail")
        else:
            cuts = json.loads(cuts_path.read_text())["chunks"]
            cut_ok = len(cuts) == len(sched) and all([x["a"], x["b"]] == list(sched[k]) for k, x in enumerate(cuts))
            check(f"{stem}: still cut record covers the schedule", "pass" if cut_ok else "fail",
                  {"chunks": len(cuts), "planned": len(sched)})
            if cfg.get("save_media"):
                mb = [(k, p["file"]) for k, x in enumerate(cuts) for p in x["parts"]
                      if not (rd / x.get("dir", "") / p["file"]).is_file()
                      or sha256_file(rd / x.get("dir", "") / p["file"]) != p["sha256"]]
                mb += [(c["k"], cr.get("file")) for c in calls for cr in c["crops"]
                       if not cr.get("file") or not (rd / cr["file"]).is_file()
                       or sha256_file(rd / cr["file"]) != cr["sha256"]]
                check(f"{stem}: saved stills and crops match their sha256", "fail" if mb else "pass",
                      {"chunks": len(cuts), "crops": sum(len(c["crops"]) for c in calls), "bad": mb[:20]})
            else:
                check(f"{stem}: saved stills and crops match their sha256", "skipped", "run used --no-save-media")
            name = f"{stem}: stills re-cut from source MP4 bit-exact"
            src_mp4 = Path(cfg["source"]["path"])
            if args.no_recut or args.max_recut == 0:
                check(name, "skipped", "--no-recut" if args.no_recut else "--max-recut 0")
            elif not src_mp4.is_file() or sha256_file(src_mp4) != cfg["source"]["sha256"]:
                check(name, "fail", {"source": str(src_mp4), "reason": "missing or sha256 differs"})
            else:
                step = 1 if args.max_recut is None else max(1, len(cuts) // args.max_recut)
                sample = list(enumerate(cuts))[::step][:args.max_recut]
                rb = []
                with tempfile.TemporaryDirectory(prefix="verify-") as tmp:
                    for k, x in sample:
                        cu = x["cut"]
                        try:
                            fr, _ = video.cut_frames(src_mp4, Path(tmp) / f"{k:03d}", x["a"], x["b"], x["condition"],
                                                     cu["fps"], cu["quality"], cu["src_fps"], cu["src_start"])
                            if [(sha256_file(f["path"]), f["src_frame"]) for f in fr] != \
                                    [(p["sha256"], p["src_frame"]) for p in x["parts"]]:
                                rb.append(k)
                        except Exception as e:
                            rb.append([k, f"{type(e).__name__}: {str(e)[:120]}"])
                check(name, "fail" if rb else "pass", {"recut_chunks": len(sample), "of": len(cuts), "bad": rb})
    name = f"{stem}: steps replayed from the code snapshot give the logged requests, crops and lines"
    snap = rd / "code" / "run.py"
    if not snap.is_file():
        check(name, "fail", "no code snapshot")
        return
    try:
        p = subprocess.run([sys.executable, "-I", "-B", str(snap), "sys-replay", str(rd), "--job", f"{mode}:{cond}"],
                           capture_output=True, text=True, cwd=rd / "code", timeout=3600)
    except subprocess.TimeoutExpired:
        check(name, "fail", "replay did not finish within 3600 s")
        return
    try:
        rep = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        check(name, "fail", {"rc": p.returncode, "stderr": p.stderr[-600:]})
        return
    done = rep.get("replayed") == len(calls) and not rep.get("problems")
    check(name, "pass" if done and p.returncode == 0 else "fail",
          {"steps": len(calls), "replayed": rep.get("replayed"), "problems": rep.get("problems")})


# Run with the run's code snapshot (python -I -B, snapshot dir first on sys.path), so a run is checked with the dispatch
# and line rules it was made under: check_sys_plan and write_sys_step of the snapshot. argv: code dir, run dir, job.
SNAPSHOT_RULES = r"""
import hashlib, io, json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import run
rd, (mode, cond) = Path(sys.argv[2]), run.parse_jobs(sys.argv[3])[0]
cfg = json.loads((rd / "config.json").read_text())
stem = run.job_stem(cfg["race_key"], mode, cond)
calls = run.read_jsonl(rd / "calls" / f"{stem}.jsonl")
plan, never = run.check_sys_plan(cfg, [tuple(ab) for _, ab in run.schedule_of(cfg)], calls)
scfg = cfg["systems"][mode]
src = run.sys_source(scfg["name"], cfg["model"] if scfg.get("uses_llm", True) else None, cond)
race, out, used = {"race_key": cfg["race_key"], "start_offset_s": cfg["start_offset_s"]}, io.StringIO(), set()
for c in calls:
    run.write_sys_step(c, race, src, run.recorded_input_label(cfg, mode), [], [], io.StringIO(), out, used)
print(json.dumps({"plan": plan, "never": never,
                  "lines_sha256": hashlib.sha256(out.getvalue().encode("utf-8")).hexdigest()}))
"""


def snapshot_rules(rd, mode, cond):
    """{plan, never, lines_sha256} from the run's code snapshot (SNAPSHOT_RULES), or {"error": ...}."""
    snap = rd / "code"
    if not (snap / "run.py").is_file():
        return {"error": "no code snapshot"}
    try:
        p = subprocess.run([sys.executable, "-I", "-B", "-c", SNAPSHOT_RULES, str(snap), str(rd), f"{mode}:{cond}"],
                           capture_output=True, text=True, cwd=snap, timeout=600)
        return json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        return {"error": "snapshot rule check did not finish within 600 s"}
    except (ValueError, IndexError):
        return {"error": f"snapshot rule check failed (rc {p.returncode})", "stderr": p.stderr[-600:]}


VERIFY_EXIT = {"PASS": 0, "FAIL": 1, "PARTIAL": 3}  # 2 is argparse's usage error
SHAPE = (KeyError, TypeError, AttributeError, ValueError, IndexError)


def cmd_verify(args):
    """Re-hash the run against its manifest, check schedule coverage, re-derive outputs from raw responses and
    re-cut media from the MP4. Result PASS (exit 0), FAIL (1: a record does not hold) or PARTIAL (3: records hold
    but the run did not finish or did not cover its schedule). Skipped checks are reported as such."""
    if args.max_recut is not None and args.max_recut < 0:
        raise SystemExit("--max-recut must be >= 0")
    rd = Path(args.run_dir).resolve()
    checks, info, flagged_total = [], {}, [0]

    def check(name, status, detail=None):
        checks.append({"check": name, "status": status, **({"detail": detail} if detail is not None else {})})

    def finish(run_status=None, extra=()):
        st = [c["status"] for c in checks]
        result = "FAIL" if "fail" in st else "PARTIAL" if "partial" in st else "PASS"
        report = {"run_dir": str(rd.resolve()), "result": result, "run_status": run_status,
                  "flagged_calls": flagged_total[0],
                  "skipped": [c["check"] for c in checks if c["status"] == "skipped"],
                  "extra_files": list(extra), "checks": checks, "info": info}
        print(json.dumps(report, indent=1))
        return VERIFY_EXIT[result]

    try:
        man = json.loads((rd / "manifest.json").read_text())
        cfg = json.loads((rd / "config.json").read_text())
    except (OSError, ValueError) as e:
        check("manifest.json and config.json readable", "fail", str(e)[:300])
        return finish()
    if not isinstance(man, dict) or not isinstance(cfg, dict):
        check("manifest.json and config.json are objects", "fail")
        return finish()
    run_status = man.get("status")
    check("run finished (manifest status done)", "pass" if run_status == "done" else "partial", run_status)
    if man.get("in_flight"):
        info["request without a saved response when the run stopped"] = man["in_flight"]
    if cfg.get("realtime"):
        info["realtime"] = realtime.NOTE
    try:
        missing, changed, extra = repro.check_files(rd, man["files"])
        check("files match manifest sha256", "fail" if missing or changed else "pass",
              {"files": len(man["files"]), "missing": missing[:20], "changed": changed[:20]})
    except SHAPE as e:
        check("files match manifest sha256", "fail", f"manifest files table unusable: {type(e).__name__}: {e}"[:300])
        extra = []
    check("no files outside the manifest", "warn" if extra else "pass", {"extra": len(extra)})
    sums_path = rd / "code" / "SHA256SUMS"
    sums = repro.read_sums(sums_path) if sums_path.exists() else {}
    bad = [rel for rel, h in sums.items() if not (rd / "code" / rel).exists() or sha256_file(rd / "code" / rel) != h]
    check("code snapshot matches its SHA256SUMS", "pass" if sums and not bad else "fail",
          {"files": len(sums), "bad": bad})
    now = repro.code_hashes()
    info["current commentary/ code vs snapshot"] = "identical" if now == sums else \
        sorted(k for k in {*now, *sums} if now.get(k) != sums.get(k))
    ff = video.ffmpeg_version()
    info["ffmpeg now vs run"] = "identical" if ff == cfg.get("ffmpeg") else {"now": ff, "run": cfg.get("ffmpeg")}
    try:
        planned = schedule_of(cfg)
    except SHAPE as e:
        check("schedule rebuilt from config", "fail", f"{type(e).__name__}: {e}")
        return finish(run_status, extra[:50])
    def verify_job(mode, cond, stem):
        calls_path = rd / "calls" / f"{stem}.jsonl"
        try:
            calls = read_jsonl(calls_path)
        except ValueError as e:
            check(f"{stem}: calls file readable", "fail", f"{type(e).__name__}: {str(e)[:200]}")
            return
        if cfg.get("realtime"):  # the dispatch plan replaces the fixed schedule
            shown = verify_realtime(rd, cfg, mode, cond, stem, calls, planned, run_status, check, stream_rows)
        else:
            have = {(c["t_chunk_start"], c["t_chunk_end"]) for c in calls}
            want = {(a, b) for _, (a, b) in planned}
            absent = sorted(k for k, ab in planned if ab not in have)
            unplanned = sorted(have - want)
            cover = "fail" if unplanned or (absent and run_status == "done") else "partial" if absent else "pass"
            check(f"{stem}: calls cover the schedule", cover,
                  {"planned": len(planned), "calls": len(calls), "missing_chunks": absent[:40],
                   "unplanned": unplanned})
        bad, lost, broken = [], [], []
        for c in calls:
            path = rd / c.get("response_file", "")
            if "response_file" not in c or not path.is_file():
                lost.append(c["k"])
                continue
            try:
                content = llm.response_content(path.read_text(encoding="utf-8"))
            except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                broken.append(c["k"])
                continue
            if content != c["raw_text"] or (cfg.get("confidence") and ("confidence" not in c or
                                                                       c["confidence"] != llm.parse_confidence(content))):
                bad.append(c["k"])
        check(f"{stem}: raw responses hold the logged replies", "fail" if bad or lost or broken else "pass",
              {"calls": len(calls), "mismatch": bad, "missing_files": lost, "unparseable": broken})
        flagged = [c for c in calls if c.get("flagged")]
        if flagged:  # every try flagged: a failed call with no text, its last body the provider's flagged error
            wrong = []
            for c in flagged:
                try:
                    body = json.loads((rd / c["response_file"]).read_text(encoding="utf-8"))
                    ok = c["raw_text"] == "" and llm.is_flagged((body.get("choices") or [{}])[0])
                except (OSError, ValueError, AttributeError, IndexError):
                    ok = False
                if not ok:
                    wrong.append(c["k"])
            flagged_total[0] += len(flagged)
            check(f"{stem}: flagged calls are failed calls without a line", "fail" if wrong else "pass",
                  {"flagged_calls": len(flagged), "chunks": [c["k"] for c in flagged], "not_flagged_body": wrong})
        line_path = rd / f"{stem}.jsonl"
        name = f"{stem}: commentary lines re-derived byte-identical"
        if not line_path.is_file() and not calls and run_status != "done":
            check(name, "partial", "job not started")  # the run stopped in an earlier job
        elif not line_path.is_file():
            check(name, "fail", "line file missing")
        else:
            same = rebuild_lines(rd, cfg, mode, cond, calls) == line_path.read_text(encoding="utf-8")
            check(name, "pass" if same else "fail")
        req_files = sorted((rd / "requests" / stem).glob("*.json"))
        answered = {Path(c.get("request_file", "")).name for c in calls}
        unanswered = [p.name for p in req_files if p.name not in answered]
        if unanswered:
            info[f"{stem}: requests without a completed call"] = unanswered
        if mode in STREAM_MODES and stream_rows is not None and not cfg.get("realtime"):
            check_feeds(rd, cfg, mode, stem, calls, planned, stream_rows, check)
        if mode not in VISUAL:
            check(f"{stem}: media checks", "skipped", "text-only job")
            return
        reqs, bad_req = [], []
        for p in req_files if not cfg.get("realtime") else []:
            if p.name in answered:
                try:
                    reqs.append(json.loads(p.read_text()))
                except ValueError:
                    bad_req.append(p.name)
        if bad_req:
            check(f"{stem}: request records readable", "fail", {"unreadable": bad_req})
        reqs = shown if cfg.get("realtime") else [r for r in reqs if r.get("media")]  # realtime: pre-cut chunks shown
        if not cfg.get("save_media"):
            check(f"{stem}: saved media match the sent sha256", "skipped", "run used --no-save-media")
        else:
            bad = []
            for r in reqs:
                for p in r["media"]["parts"]:
                    f = rd / r["media"].get("dir", "") / p["file"]
                    if not f.is_file() or sha256_file(f) != p["sha256"]:
                        bad.append((r["chunk"], p["file"], "missing" if not f.is_file() else "sha256"))
            check(f"{stem}: saved media match the sent sha256", "fail" if bad else "pass",
                  {"chunks": len(reqs), "bad": bad[:20]})
        name = f"{stem}: media re-cut from source MP4 bit-exact"
        if args.no_recut or args.max_recut == 0 or not reqs:
            check(name, "skipped", "--no-recut" if args.no_recut else "--max-recut 0" if args.max_recut == 0
                  else "no completed media chunks")
            return
        src = Path(cfg["source"]["path"])
        if not src.is_file() or sha256_file(src) != cfg["source"]["sha256"]:
            check(name, "fail", {"source": str(src), "reason": "missing" if not src.is_file() else "sha256 differs"})
            return
        step = 1 if args.max_recut is None else max(1, len(reqs) // args.max_recut)
        sample = reqs[::step][:args.max_recut]
        bad, errors = [], {}
        with tempfile.TemporaryDirectory(prefix="verify-") as tmp:
            for r in sample:
                m, cut = r["media"], r["media"]["cut"]
                try:
                    if m["kind"] == "frames":
                        frames, _ = video.cut_frames(src, Path(tmp) / f"{r['chunk']:03d}", m["a"], m["b"],
                                                     m["condition"], cut["fps"], cut["quality"], cut["src_fps"],
                                                     cut["src_start"])
                        if cut.get("tiles"):
                            frames += video.cut_tiles(src, Path(tmp) / f"{r['chunk']:03d}", m["a"], m["b"],
                                                      m["condition"], cut["fps"], cut["tiles"]["grid"], cut["quality"],
                                                      cut["src_fps"], cut["src_start"],
                                                      tuple(cfg["source"]["probe"]["size"]))[0]
                        got = [(sha256_file(f["path"]), f["src_frame"], f.get("box")) for f in frames]
                        want_parts = [(p["sha256"], p["src_frame"], p.get("box")) for p in m["parts"]]
                    else:
                        clip = Path(tmp) / f"{r['chunk']:03d}.mp4"
                        video.cut_chunk(src, clip, m["a"], m["b"], m["condition"], cut["clip_fps"], cut["crf"])
                        got, want_parts = [sha256_file(clip)], [m["parts"][0]["sha256"]]
                except Exception as e:  # a failed re-cut is a failed check, not a crash
                    errors[r["chunk"]] = f"{type(e).__name__}: {str(e)[:200]}"
                    continue
                if got != want_parts:
                    bad.append(r["chunk"])
        check(name, "fail" if bad or errors else "pass",
              {"recut_chunks": len(sample), "of": len(reqs), "bad_chunks": bad, "errors": errors})
    try:
        stems = job_stems(cfg)
    except (*SHAPE, SystemExit) as e:
        check("jobs listed in config.json", "fail", f"{type(e).__name__}: {e}"[:300])
        stems = []
    stream_rows = None
    if any(m in STREAM_MODES or (cfg.get("systems") or {}).get(m, {}).get("needs_feed") for m, _, _ in stems):
        try:
            stream_rows, problem = stream_rows_of(rd, cfg)
        except SHAPE as e:
            stream_rows, problem = None, f"{type(e).__name__}: {e}"[:300]
        check("order-stream rows readable and match config.json", "fail" if problem else "pass",
              problem or {"rows": len(stream_rows)})
    for mode, cond, stem in stems:
        try:
            if is_sys(mode):
                verify_sys_job(rd, cfg, mode, cond, stem, planned, run_status, check, stream_rows, args)
                continue
            verify_job(mode, cond, stem)
        except (*SHAPE, SystemExit, subprocess.TimeoutExpired) as e:  # wrong shape / refusal: a failed check
            check(f"{stem}: records well-formed", "fail", f"{type(e).__name__}: {e}"[:300])
    return finish(run_status, extra[:50])


def cmd_estimate(args):
    jobs = parse_jobs(args.jobs)
    check_tiles(args, jobs)
    race = racecard.load_race(args.race)
    rows = estimate(race, jobs, args)
    for r in rows:
        print(json.dumps(r))
    print(json.dumps({"total_cost_usd": round(sum(r["cost_usd"] for r in rows), 4), "backend": args.backend,
                      "model": args.model, "input": args.input, "fps": args.fps,
                      "media_resolution": args.media_resolution, "chunk_s": args.chunk_s,
                      "image_tokens": image_tokens_of(args), "out_tokens": out_tokens_of(args)}))
    return 0


def cmd_probe(args):
    key_name = llm.KEY_NAMES[args.backend]
    key = llm.load_api_key(name=key_name)
    if not key:
        print(f"{key_name} missing")
        return 2
    if args.backend == "gemini" and os.environ.get("GOOGLE_GENAI_USE_VERTEXAI"):
        print("GOOGLE_GENAI_USE_VERTEXAI is set; unset it to probe the Gemini API")
        return 2
    if llm.api_base(args.backend) != llm.DEFAULT_BASES[args.backend]:
        print(f"{llm.BASE_ENV[args.backend]} redirects to {llm.api_base(args.backend)}; unset it to probe")
        return 2
    if args.backend == "openrouter":
        b = llm.OpenRouterBackend(key, args.model)
    else:
        b = llm.GeminiBackend(key, args.model)
        print(json.dumps({"model": b.check_model()}, default=str))
    ok, detail = b.preflight()
    print(json.dumps({"preflight_ok": ok, **detail}, default=str))
    return 0 if ok else 3


def cmd_stub(args):
    rows = stub_stream(args.race)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} rows -> {args.out}")
    return 0


def finish_args(a):
    """Backend-dependent defaults and checks."""
    if getattr(a, "backend", None) is None:
        return a
    a.model = a.model or llm.DEFAULT_MODELS[a.backend]
    if (a.backend == "openrouter") != ("/" in a.model):
        raise SystemExit(f"model {a.model!r} does not fit backend {a.backend} (OpenRouter ids are <vendor>/<model>, "
                         "e.g. google/<model>)")
    if hasattr(a, "price_in"):  # run, estimate
        finish_price(a)
    if hasattr(a, "reasoning_effort"):  # run, estimate
        finish_reasoning(a)
    if hasattr(a, "provider_only"):  # run
        finish_routing(a)
    if getattr(a, "image_tokens", None) is not None and a.image_tokens <= 0:
        raise SystemExit("--image-tokens must be > 0")
    if hasattr(a, "input"):
        a.input = a.input or DEFAULT_INPUT[a.backend]
    if getattr(a, "fps", None) is not None and not 0 < a.fps <= 24:
        raise SystemExit("--fps must be in (0, 24]")
    return a


def finish_price(a):
    """List price from llm.PRICES, or --price-in / --price-out for a model it does not list (never both)."""
    if (a.price_in is None) != (a.price_out is None):
        raise SystemExit("--price-in and --price-out go together")
    try:
        known = llm.price(a.model)
    except KeyError:
        known = None
    if known is not None and a.price_in is not None:
        raise SystemExit(f"{a.model} has list prices {known} in llm.PRICES; drop --price-in / --price-out")
    if known is None and a.price_in is None:
        raise SystemExit(f"no list price for {a.model}; known: {sorted(llm.PRICES)}; for another model pass "
                         "--price-in and --price-out (USD per 1M tokens, from the OpenRouter endpoint list)")
    if a.price_in is not None and not (a.price_in > 0 and a.price_out > 0):
        raise SystemExit("--price-in / --price-out must be > 0 (they drive the budget pre-checks)")


def finish_reasoning(a):
    """--reasoning-effort (OpenRouter only) replaces --thinking-level for the reasoning field; default minimal."""
    if a.reasoning_effort is not None and a.backend != "openrouter":
        raise SystemExit("--provider-only / --zdr / --reasoning-effort are OpenRouter routing flags "
                         "(--backend openrouter)")
    if a.reasoning_effort is not None and a.thinking_level is not None:
        raise SystemExit("--reasoning-effort sets the OpenRouter reasoning field; drop --thinking-level")
    if a.reasoning_effort is None and a.thinking_level is None:
        a.thinking_level = "minimal"


def finish_routing(a):
    """OpenRouter provider routing: --provider-only defaults to google-vertex for google/* models and is required
    otherwise; --schema-name names the json_schema (OpenRouter only; default commentary, race_call with sys jobs)."""
    if a.schema_name is None:
        jobs = [j.strip() for j in (getattr(a, "jobs", "") or "").split(",") if j.strip()]
        n_sys = sum(j.startswith("sys:") for j in jobs)
        if a.backend == "openrouter" and n_sys and n_sys < len(jobs):
            raise SystemExit(f"sys jobs default to --schema-name {SYS_SCHEMA_NAME}, the others to "
                             f"{llm.DEFAULT_SCHEMA_NAME}: with both kinds in --jobs pass --schema-name")
        a.schema_name = SYS_SCHEMA_NAME if a.backend == "openrouter" and n_sys else llm.DEFAULT_SCHEMA_NAME
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", a.schema_name):
        raise SystemExit("--schema-name must be 1-64 letters, digits, _ or -")
    if a.backend != "openrouter" and a.schema_name != llm.DEFAULT_SCHEMA_NAME:
        raise SystemExit("--schema-name is an OpenRouter flag (the Gemini API schema has no name)")
    if a.backend != "openrouter":
        if a.provider_only is not None or a.zdr:
            raise SystemExit("--provider-only / --zdr / --reasoning-effort are OpenRouter routing flags "
                             "(--backend openrouter)")
        return
    only = [x.strip() for x in (a.provider_only or "").split(",") if x.strip()]
    if not only and not a.model.startswith("google/"):
        raise SystemExit(f"--provider-only is required for {a.model} (comma list of OpenRouter provider slugs; "
                         "google/* models default to google-vertex)")
    a.provider_only = only or list(llm.OPENROUTER_PROVIDER["only"])


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def backend_args(sp):
        sp.add_argument("--backend", default="gemini", choices=llm.BACKENDS)
        sp.add_argument("--model", help="default: gemini-3.5-flash-lite (gemini), google/gemini-3.5-flash-lite "
                                        "(openrouter)")

    def common(sp):
        sp.add_argument("--race", required=True)
        sp.add_argument("--jobs", default="vlm:ticker,vlm:masked,pipeline:stub-oracle")
        backend_args(sp)
        sp.add_argument("--input", choices=["video", "frames"], help="default: video (gemini), frames (openrouter)")
        sp.add_argument("--chunk-s", type=float, default=2.5)
        sp.add_argument("--pre-s", type=float, default=2.5)
        sp.add_argument("--post-s", type=float, default=2.0)
        sp.add_argument("--fps", type=float, default=4.0, help="frames per second the model sees (max 24)")
        sp.add_argument("--media-resolution", default="high", choices=sorted(llm.FRAME_TOKENS))
        sp.add_argument("--no-odds", action="store_true")
        sp.add_argument("--price-in", type=float, help="USD per 1M input tokens, for a model not in llm.PRICES "
                                                       "(budget pre-checks; the cost charged is usage.cost)")
        sp.add_argument("--price-out", type=float, help="USD per 1M output tokens (incl. reasoning), with --price-in")
        sp.add_argument("--tiles", choices=sorted(video.TILE_GRIDS), help="vlm / hybrid frames jobs: also send the "
                        "last frame of each window as zoomed quadrants (2x2 = four 960x540 crops, no scaling)")
        sp.add_argument("--confidence", action="store_true", help="ask for a 0..1 confidence with each line "
                        "(calls and line rows get `confidence`, null when missing or invalid)")
        sp.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"],
                        help="Gemini thinking_level / OpenRouter reasoning.effort (default minimal)")
        sp.add_argument("--reasoning-effort", choices=llm.REASONING_EFFORTS,
                        help="OpenRouter reasoning.effort instead of --thinking-level; omit = no reasoning field "
                             "(models without reasoning)")
        sp.add_argument("--image-tokens", type=int, help="budget pre-check tokens per still (default: Gemini count, "
                        f"1120 at high, for Google models; {NON_GOOGLE_IMAGE_TOKENS} otherwise)")
        sp.add_argument("--sys-opt", action="append", metavar="KEY=VALUE",
                        help="sys:<name> jobs: plugin option (JSON value, else string); <name>.KEY=VALUE for one "
                             "system only; repeatable")

    sp = sub.add_parser("run")
    sp.add_argument("run_dir")
    common(sp)
    sp.add_argument("--stream", help="order-stream JSONL for pipeline / hybrid jobs; omitted = oracle stub from "
                                     "official checkpoints")
    sp.add_argument("--oracle-stream", action="store_true",
                    help="hybrid jobs and sys:<name> jobs that read the order stream, without --stream: use the "
                         "official-checkpoint stub (oracle upper bound); required then (pipeline jobs opt in by the "
                         "stub-oracle label)")
    sp.add_argument("--mock", action="store_true", help="offline mock backend; nothing is sent")
    sp.add_argument("--budget-usd", type=float, default=1.0)
    sp.add_argument("--provider-only", help="OpenRouter provider.only, comma list of provider slugs (default "
                                            "google-vertex for google/* models, required otherwise)")
    sp.add_argument("--zdr", action="store_true", help="OpenRouter provider.zdr true: zero-data-retention endpoints only")
    sp.add_argument("--schema-name", help="OpenRouter response_format json_schema name (default commentary; "
                                          f"{SYS_SCHEMA_NAME} with sys:<name> jobs)")
    sp.add_argument("--clip-fps", type=float, default=24.0)
    sp.add_argument("--crf", type=int, default=23)
    sp.add_argument("--jpeg-quality", type=int, default=3, help="ffmpeg -q:v for frames (2 best .. 31 worst)")
    sp.add_argument("--max-history", type=int, default=60)
    sp.add_argument("--chunk-index", type=int, help="run only this chunk of each job (0-based; a routing probe)")
    sp.add_argument("--resume", action="store_true", help="reuse completed chunks in RUN_DIR (same settings required)")
    sp.add_argument("--realtime", choices=realtime.POLICIES,
                    help="replay against a wall clock: queue, latest or overlap; see realtime.py")
    sp.add_argument("--vision-latency-s", type=float,
                    help="--realtime with a --stream without t_available (required there): the assumed latency, a "
                         "reading of frame time t is shown from t + this on")
    sp.add_argument("--mock-latency-s", type=float, default=0.0, help="--mock only: seconds per call")
    sp.add_argument("--mock-jitter-s", type=float, default=0.0, help="--mock only: +- uniform jitter per call")
    sp.add_argument("--allow-custom-base", action="store_true",
                    help="allow $OPENROUTER_API_BASE / $GEMINI_API_BASE to redirect a real (non-mock) run")
    sp.add_argument("--no-save-media", dest="save_media", action="store_false",
                    help="do not keep the sent JPEG/MP4 bytes under RUN_DIR/media (hashes are still recorded)")
    sp.set_defaults(fn=cmd_run)
    sp = sub.add_parser("estimate")
    common(sp)
    sp.add_argument("--realtime", choices=realtime.POLICIES, help="sys jobs: dynamic estimates the expected number "
                                                                   "of steps instead of one per chunk end")
    sp.set_defaults(fn=cmd_estimate)
    sp = sub.add_parser("probe")
    backend_args(sp)
    sp.set_defaults(fn=cmd_probe)
    sp = sub.add_parser("verify", help="check a run dir against its manifest and re-cut media from the source")
    sp.add_argument("run_dir")
    sp.add_argument("--no-recut", action="store_true", help="skip re-cutting media from the source MP4")
    sp.add_argument("--max-recut", type=int, help="re-cut at most this many chunks per job (evenly spaced)")
    sp.set_defaults(fn=cmd_verify)
    sp = sub.add_parser("sys-replay", help="re-run a sys job's steps from its records (called by verify from the "
                                           "run's code snapshot); prints a JSON report")
    sp.add_argument("run_dir")
    sp.add_argument("--job", required=True, help="sys:<name>:<condition>")
    sp.set_defaults(fn=cmd_sys_replay)
    sp = sub.add_parser("stub-stream")
    sp.add_argument("--race", required=True)
    sp.add_argument("out")
    sp.set_defaults(fn=cmd_stub)
    return p


def parse_args(argv=None):
    """Parsed and finished arguments (backend defaults, price and routing checks); SystemExit on a bad command."""
    return finish_args(parser().parse_args(argv))


def check_run_argv(argv):
    """A `run` command line parsed and checked by the guards that need no data, as cmd_run would (nothing is read,
    sent or written). Returns the args; SystemExit on a refusal."""
    a = parse_args(argv)
    if a.cmd != "run":
        raise SystemExit(f"not a run command: {a.cmd}")
    run_guards(a, parse_jobs(a.jobs))
    return a


def main(argv=None):
    a = parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
