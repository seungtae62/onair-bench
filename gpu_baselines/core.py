"""Shared core of the GPU streaming baselines (B2 LiveCC-7B-Instruct, B6 Proact-VL): races, pre-encoded frames behind a
causal guard, the wall / simulated clock, the queue replay loop, line assembly and harness-compatible outputs.

Clock and causality. Clip time 0 = race window start t0 on the video clock (window = official start - 2.5 s to the
official winner time + 2 s, as commentary/run.py). Frame i of a pre-encoded clip (preencode.py) is the latest source
frame at or before t0 + i / FPS and becomes available at clip time i / FPS. Turn k covers [a_k, b_k) on the clip clock
and is dispatched once b_k has passed (commentary/realtime.py: a chunk is available at its end); policy queue = one
turn at a time, every turn in order, lag grows when compute > turn length. A turn reads only its own frames and only
frames with t <= now: TurnFrames raises CausalityError otherwise and logs every access in the turn row.
  wall clock: time.monotonic since the replay start; the race plays while the model computes (the brief's replay).
  sim clock:  virtual time advanced by each turn's measured compute time (perf_counter); same queue schedule, same
              inputs, same emission formula (dispatch = max(b_k, previous response), response = dispatch + compute),
              no idle waiting. Equivalent to wall for KV-cache models under queue (a turn's input never depends on
              timing); compute may differ slightly because the GPU never idles between turns.

Outputs per variant dir (harness layout: src/scoring/score_run.py scores <race>.*.jsonl, commentary/realtime.py
metrics and check_plan read calls/):
  <race>.<system>.<cond>.jsonl        commentary lines (commentary/run.py write_call schema + t_line_start, kind,
                                      turns, close; assembly rule notes/metrics_spec.md section 7)
  calls/<race>.<system>.<cond>.jsonl  one row per turn: dispatch / response wall, latency, tokens, raw text, frames
  metrics.json (jobs[].realtime = realtime.summary), manifest.json, config.json, prompts/
"""

import csv
import hashlib
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "commentary"))
import racecard  # noqa: E402
import realtime  # noqa: E402

PRE_S, POST_S = 2.5, 2.0  # race window, as commentary/run.py (--pre-s / --post-s defaults)
FPS = 2  # both models are trained on 2 fps
TURN_S = 1.0
POLICY = "queue"
CONDITIONS = ("ticker", "masked")
EXCLUDED = ("1-20261108-03",)  # onair-v1: timing gap (notes/metrics_spec.md 0)
EVAL_DATES = ("20261101", "20261115")
TIMELINE = ROOT / "data/processed/checkpoint_timeline.csv"
CLIPS = HERE / "clips"
LINE_KIND = "claim"  # end-to-end models do not separate colour from claims: every spoken line is a normal utterance
MAX_LINE_TURNS = 3  # line assembly, notes/metrics_spec.md section 7 (pre-registered): cap 3 turns,
SILENCE_BREAK = 2  # close after 2 consecutive silent turns; sensitivity max_turns {1, 3, 6} x silence break on / off
EPS = 1e-6
STREAM_EOS = " ..."  # LiveCC / Proact-VL streaming end-of-turn ("silence") marker
SPECIAL = re.compile(r"<\|[^|>]*\|>")


class CausalityError(RuntimeError):
    """A model asked for a frame from after `now` or outside its turn."""


# ------------------------------------------------------------------ races


def eval_races(timeline=TIMELINE):
    """onair-v1 eval split: Seoul races 2026-11-01..15 in the checkpoint timeline, minus EXCLUDED (52 races)."""
    with open(timeline, newline="", encoding="utf-8") as f:
        keys = sorted({r["race_key"] for r in csv.DictReader(f)})
    return [k for k in keys if EVAL_DATES[0] <= k.split("-")[1] <= EVAL_DATES[1] and k not in EXCLUDED]


def load_race(race_key):
    return racecard.load_race(race_key)


def window(race):
    """[t0, t1] on the video clock: official start - PRE_S to official winner time + POST_S."""
    return max(0.0, race["start_offset_s"] - PRE_S), race["finish_video_s"] + POST_S


def checkpoint_time(race_key, name="G1F", timeline=TIMELINE):
    with open(timeline, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["race_key"] == race_key and r["checkpoint"] == name]
    return float(rows[0]["t_video_first"]) if rows else None


def race_card(race, odds=True):
    """The same card text the API pipeline gets (commentary/run.py default: odds on)."""
    return racecard.race_card(race, odds=odds)


def n_slots(t0, t1):
    """Number of 2 fps slots in the clip: whole turns only, slots t0 + i / FPS for i < FPS * floor(t1 - t0)."""
    return FPS * int((t1 - t0) // TURN_S + EPS)


def schedule(n_frames, first_turn_s):
    """Turns [(a, b, frame indices)] on the clip clock: the first turn spans [0, first_turn_s), then 1 s turns while
    the clip has both frames of the turn."""
    out, a = [], 0.0
    b = first_turn_s
    while FPS * b <= n_frames + EPS:
        out.append((a, b, list(range(round(FPS * a), round(FPS * b)))))
        a, b = b, b + TURN_S
    return out


# ------------------------------------------------------------------ clocks


class WallClock:
    kind = "wall"

    def __init__(self):
        self._t0 = None

    def start(self):
        self._t0 = time.monotonic()

    def now(self):
        return time.monotonic() - self._t0

    def wait_until(self, t):
        while True:
            d = t - self.now()
            if d <= 0:
                return
            time.sleep(min(d, 0.5))

    def timed(self, fn):
        a = self.now()
        r = fn()
        return r, a, self.now()


class SimClock:
    """Virtual clock. timed() adds the measured compute time (perf_counter) unless measure=False; spend(dt) adds dt
    (tests: a fake model spends its simulated latency)."""
    kind = "sim"

    def __init__(self, measure=True):
        self.t, self.measure = 0.0, measure

    def start(self):
        self.t = 0.0

    def now(self):
        return self.t

    def wait_until(self, t):
        self.t = max(self.t, t)

    def spend(self, dt):
        self.t += dt

    def timed(self, fn):
        a, p = self.t, time.perf_counter()
        r = fn()
        if self.measure:
            self.t += time.perf_counter() - p
        return r, a, self.t


def make_clock(kind):
    return {"wall": WallClock, "sim": SimClock}[kind]()


# ------------------------------------------------------------------ frames


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_rgb(mp4, width, height, ffmpeg=None):
    """All frames of a clip as rgb24 bytes (bit-exact flags; same bundled ffmpeg build as preencode.py)."""
    cmd = [ffmpeg or ffmpeg_exe(), "-hide_banner", "-nostats", "-nostdin", "-v", "error", "-i", str(mp4),
           "-sws_flags", "bitexact+accurate_rnd+full_chroma_int", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-fps_mode", "passthrough", "-"]
    p = subprocess.run(cmd, check=False, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed: {p.stderr[-800:]!r}")
    size = width * height * 3
    if len(p.stdout) % size:
        raise RuntimeError(f"{mp4}: decoded {len(p.stdout)} bytes, not a multiple of {width}x{height}x3")
    return [p.stdout[i:i + size] for i in range(0, len(p.stdout), size)], cmd


class FrameStore:
    """Decoded frames of one pre-encoded clip: rgb24 bytes, clip times and the preencode record."""

    def __init__(self, frames, times, width, height, meta=None):
        if len(frames) != len(times):
            raise ValueError("frames and times differ in length")
        self.frames, self.times, self.width, self.height = frames, times, width, height
        self.meta = meta or {}
        self.hashes = [sha256_bytes(f) for f in frames]

    @classmethod
    def load(cls, frames_json):
        """Decode the clip next to frames_json and check it against the preencode record (mp4 sha256 hard,
        per-frame rgb sha256 reported: RGB conversion can differ across CPUs, the H.264 decode cannot)."""
        rec = json.loads(Path(frames_json).read_text())
        mp4 = Path(frames_json).with_name(rec["mp4"])
        t = time.perf_counter()
        got = sha256_file(mp4)
        if got != rec["mp4_sha256"]:
            raise RuntimeError(f"{mp4}: sha256 {got} != preencode record {rec['mp4_sha256']}")
        frames, _ = decode_rgb(mp4, rec["width"], rec["height"])
        if len(frames) != rec["n_frames"]:
            raise RuntimeError(f"{mp4}: {len(frames)} frames decoded, record says {rec['n_frames']}")
        st = cls(frames, [f["t_clip"] for f in rec["frames"]], rec["width"], rec["height"], rec)
        match = sum(h == f["rgb_sha256"] for h, f in zip(st.hashes, rec["frames"]))
        st.check = {"frames_json": str(frames_json), "frames_json_sha256": sha256_file(frames_json),
                    "mp4_sha256": got, "rgb_sha256_match": f"{match}/{len(frames)}",
                    "decode_s": round(time.perf_counter() - t, 3)}
        return st

    def array(self, i):
        import numpy as np
        return np.frombuffer(self.frames[i], dtype=np.uint8).reshape(self.height, self.width, 3)


class TurnFrames:
    """The frames one turn may read: its own indices, each only once its clip time has passed."""

    def __init__(self, store, allowed, clock):
        self.store, self.allowed, self.clock, self.log = store, set(allowed), clock, []

    def check(self, idxs):
        now = self.clock.now()
        for i in idxs:
            i = int(i)
            if i not in self.allowed:
                raise CausalityError(f"frame {i} is outside this turn ({sorted(self.allowed)})")
            if not 0 <= i < len(self.store.times) or self.store.times[i] > now + EPS:
                raise CausalityError(f"frame {i} (t={self.store.times[i] if 0 <= i < len(self.store.times) else '?'}) "
                                     f"requested at now={now:.3f}")
            self.log.append({"i": i, "t_clip": self.store.times[i], "now": round(now, 4)})
        return [int(i) for i in idxs]

    def arrays(self, idxs):
        """numpy (n, H, W, 3) uint8 after the causal check."""
        import numpy as np
        return np.stack([self.store.array(i) for i in self.check(idxs)])


# ------------------------------------------------------------------ model interface


class StreamingModel:
    """One streaming model. Subclasses set system (variant id, part of the file stem and the source label), label
    (model name in the source), first_turn_s, and implement the hooks. The replay owns timing and frames."""
    system = "sys-base"
    label = "base"
    first_turn_s = TURN_S

    def describe(self):
        """dict for manifest.json: model id, revision, weights, upstream code, settings, versions."""
        return {}

    def start_race(self, race, card, condition, store):
        """New race (fresh KV cache, prompts, seed). Runs before the clock starts. Returns {name: text} prompts."""
        raise NotImplementedError

    def step(self, k, a, b, frames):
        """One turn over [a, b) clip seconds; read frames only through frames.arrays / frames.check. Returns
        {"raw_text": str, "text": str (spoken words, "" = silent), "tokens": {...}, "meta": {...}}."""
        raise NotImplementedError

    def end_race(self):
        pass


def clean_text(raw, silence_tokens=()):
    """Spoken words of one turn: special tokens and the streaming EOS ' ...' removed, whitespace collapsed."""
    t = SPECIAL.sub(" ", raw or "")
    t = t.replace(STREAM_EOS, " ")
    t = " ".join(t.split())
    return "" if t in ("...", "", *silence_tokens) else t


# ------------------------------------------------------------------ replay


def replay(model, store, race, condition, clock, card, calls_f=None, t0=None):
    """Replay one race (queue policy). Returns (turn rows, prompts, timing). Rows carry the commentary/run.py realtime
    block so realtime.summary and realtime.check_plan work unchanged (chunk = turn, start = t0)."""
    t0 = round(window(race)[0] if t0 is None else t0, 3)
    sched = schedule(len(store.frames), model.first_turn_s)
    if not sched:
        raise ValueError(f"{race['race_key']}: clip too short for one turn")
    prompts = model.start_race(race, card, condition, store)
    rows, said = [], []
    clock.start()
    for k, (a, b, idx) in enumerate(sched):
        clock.wait_until(b)
        view = TurnFrames(store, idx, clock)
        res, dw, rw = clock.timed(lambda: model.step(k, a, b, view))
        rows.append(turn_row(k, a, b, idx, store, view, res, dw, rw, said, t0, len(rows)))
        if rows[-1]["text"]:
            said.append(t0 + b)
        if calls_f is not None:
            calls_f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            calls_f.flush()
    wall = round(clock.now(), 3)
    model.end_race()
    return rows, prompts, {"replay_wall_s": wall, "sched": [(round(t0 + a, 3), round(t0 + b, 3)) for a, b, _ in sched]}


def turn_row(k, a, b, idx, store, view, res, dw, rw, said, t0, n_prior):
    dw, rw = round(dw, 3), round(rw, 3)
    avail = round(b, 3)
    ta, tb = round(t0 + a, 3), round(t0 + b, 3)
    t_emit = round(t0 + rw, 3)
    seen = [x["t_clip"] for x in view.log]
    rt = {"policy": POLICY, "chunks": [k], "skipped": [], "available_wall": avail, "dispatch_wall": dw,
          "queue_wait_s": round(dw - avail, 3), "n_prior": n_prior, "history_n": len(said),
          "history_last_t": round(max(said), 3) if said else None, "in_flight": 0,
          "frames_available": len(idx), "frames_sent": len(view.log), "response_wall": rw,
          "latency_s": round(rw - dw, 3), "t_emit": t_emit, "lag_s": round(t_emit - tb, 3)}
    return {"k": k, "chunk": k, "t_chunk_start": ta, "t_chunk_end": tb, "latency_s": rt["latency_s"], "attempts": 1,
            "raw_text": res.get("raw_text", ""), "text": res.get("text", ""), "tokens": res.get("tokens", {}),
            "meta": res.get("meta", {}),
            "frames": [{"i": x["i"], "t_clip": x["t_clip"], "t_video": round(t0 + x["t_clip"], 3), "now": x["now"],
                        "rgb_sha256": store.hashes[x["i"]]} for x in view.log],
            "causal": {"max_frame_t_clip": max(seen) if seen else None, "dispatch_t_clip": dw,
                       "ok": all(t <= dw + EPS for t in seen)},
            "realtime": rt}


def ends_sentence(text):
    """Sentence end = . ! ? (notes/metrics_spec.md section 7). A trailing "..." is not one: in speech it marks a pause
    or a trailing-off line, and " ..." is the models' own silence marker."""
    t = text.rstrip(" \"'”’)")
    return t.endswith((".", "!", "?")) and not t.endswith("...")


def assemble_lines(rows, race_key, source, inp, max_turns=MAX_LINE_TURNS, silence_break=True):
    """Turn texts -> commentary lines, the rule pre-registered in notes/metrics_spec.md section 7: a line closes on
    sentence punctuation (. ! ?), after SILENCE_BREAK consecutive silent turns (silence_break on; a single silent turn
    neither closes nor counts), or when it holds max_turns speaking turns. The closing turn is the line's last speaking
    turn: t_video = its emission time (its last word was out; a silence break is decided later but adds no words),
    t_chunk_start / t_chunk_end = its window (content time), t_line_start = the first turn's start. Needed because the
    claim extractor ends a sentence at every line end, so 1 s fragments would split claims. Pure function of the calls."""
    lines, buf, used = [], [], set()
    silent = 0

    def flush(reason):
        if not buf:
            return
        last = buf[-1]
        rt = last["realtime"]
        t = rt["t_emit"]
        while t in used:
            t = round(t + 0.001, 3)
        used.add(t)
        lines.append({"race_key": race_key, "source": source, "t_video": t,
                      "text": " ".join(" ".join(r["text"] for r in buf).split()), "input": inp, "chunk": last["k"],
                      "t_chunk_start": last["t_chunk_start"], "t_chunk_end": last["t_chunk_end"],
                      "t_line_start": buf[0]["t_chunk_start"],
                      "latency_s": last["latency_s"], "policy": rt["policy"], "chunks": rt["chunks"],
                      "skipped": rt["skipped"], "dispatch_wall": rt["dispatch_wall"],
                      "response_wall": rt["response_wall"], "queue_wait_s": rt["queue_wait_s"],
                      "history_n": rt["history_n"], "history_last_t": rt["history_last_t"],
                      "lag_s": round(t - last["t_chunk_end"], 3), "kind": LINE_KIND,
                      "turns": [r["k"] for r in buf], "close": reason})
        buf.clear()

    for r in rows:
        if not r["text"]:
            silent += 1
            if silence_break and silent >= SILENCE_BREAK:
                flush("silence")
            continue
        silent = 0
        buf.append(r)
        if ends_sentence(r["text"]):
            flush("punct")
        elif len(buf) >= max_turns:
            flush("cap")
    flush("end")
    return lines


def rule_suffix(max_turns, silence_break):
    """System-id suffix of a non-default assembly rule ("" for the pre-registered one)."""
    if max_turns == MAX_LINE_TURNS and silence_break:
        return ""
    return f"-mt{max_turns}-sb{'on' if silence_break else 'off'}"


def assemble_dir(variant_dir, out_dir, max_turns=MAX_LINE_TURNS, silence_break=True):
    """Rebuild the line files of a variant dir from its calls/ under another rule (sensitivity; no GPU). Writes
    <race>.<system><suffix>.<cond>.jsonl and assembly.json into out_dir; returns the written paths."""
    variant_dir, out_dir = Path(variant_dir), Path(out_dir)
    cfg = json.loads((variant_dir / "config.json").read_text())
    jobs = json.loads((variant_dir / "metrics.json").read_text())["jobs"]
    suffix = rule_suffix(max_turns, silence_break)
    out_dir.mkdir(parents=True, exist_ok=True)
    written, files = [], {}
    for j in jobs:
        race_key, cond = j["job"].split(".")[0], j["job"].split(".")[-1]
        calls_p = variant_dir / "calls" / f"{j['job']}.jsonl"
        rows = [json.loads(x) for x in calls_p.read_text().splitlines() if x.strip()]
        system = cfg["system"] + suffix
        lines = assemble_lines(rows, race_key, source_of(cfg["label"], system, cond), j["input"], max_turns,
                               silence_break)
        p = out_dir / f"{stem_of(race_key, system, cond)}.jsonl"
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
        written.append(p)
        files[p.name] = {"from_calls": str(calls_p), "calls_sha256": sha256_file(calls_p), "sha256": sha256_file(p),
                         "n_lines": len(lines)}
    write_json(out_dir / "assembly.json", {"from": str(variant_dir), "rule": {
        "max_turns": max_turns, "silence_break": silence_break, "silence_turns": SILENCE_BREAK,
        "close": "punctuation . ! ?, silence break, or max_turns speaking turns; emission = closing turn",
        "spec": "notes/metrics_spec.md section 7"}, "code_sha256": sha256_file(HERE / "core.py"), "files": files})
    return written


# ------------------------------------------------------------------ run driver


def stem_of(race_key, system, condition):
    return f"{race_key}.{system}.{condition}"


def source_of(label, system, condition):
    return f"model:{label}:{system}:{condition}"


def input_of(store):
    return f"frames@{FPS}fps:{store.width}x{store.height}"


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def pct(xs, q):
    xs = sorted(xs)
    return round(xs[int(q * (len(xs) - 1))], 3) if xs else None


def job_metrics(stem, source, inp, race, rows, lines, timing, store, t0, t1):
    lat = [r["latency_s"] for r in rows]
    sched = timing["sched"]
    compute = sum(lat)
    media = sched[-1][1] - sched[0][0]
    g1f = checkpoint_time(race["race_key"])
    return {"job": stem, "source": source, "input": inp, "complete": True, "n_chunks": len(sched),
            "n_calls": len(rows), "n_lines": len(lines), "n_silent_turns": sum(not r["text"] for r in rows),
            "latency_s": {"p50": round(statistics.median(lat), 3), "p90": pct(lat, 0.9), "max": max(lat)},
            "window": [t0, t1], "t0": round(t0, 3), "n_frames": len(store.frames), "compute_s": round(compute, 3),
            "media_s": round(media, 3),
            "rtf": round(compute / media, 4), "frames_check": getattr(store, "check", None),
            "causal_ok": all(r["causal"]["ok"] for r in rows),
            "realtime": realtime.summary(rows, POLICY, TURN_S, [tuple(x) for x in sched], race["start_offset_s"],
                                         race["finish_video_s"], g1f, getattr(store, "check", {}).get("decode_s"),
                                         timing["replay_wall_s"])}


def code_hashes(extra=()):
    files = sorted({*HERE.rglob("*.py"), *HERE.rglob("*.sh"), *HERE.rglob("*.txt"), *HERE.rglob("*.json"),
                    *(ROOT / "commentary" / f for f in ("racecard.py", "realtime.py", "video.py")), *map(Path, extra)})
    skip = ("clips", "cloud/state", "__pycache__", ".pytest_cache")
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in files
            if p.is_file() and not any(s in str(p.relative_to(ROOT)) for s in skip)}


DATA_FILES = ("video_index.csv", "video_alignment.csv", "records/races.csv", "records/runners.csv", "cap_colors.csv",
              "checkpoint_timeline.csv")


def env_info():
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "host": platform.node()}
    for mod in ("numpy", "torch", "transformers", "flash_attn", "liger_kernel", "peft", "qwen_vl_utils", "decord",
                "torchcodec", "accelerate", "imageio_ffmpeg"):
        m = sys.modules.get(mod)
        if m is not None:
            out[mod] = getattr(m, "__version__", "?")
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        out.update(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0))
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           check=False, capture_output=True, text=True, timeout=20)
        if p.returncode == 0:
            out["nvidia_smi"] = p.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    return out


def clip_record(profile, race_key, condition, clips=CLIPS):
    return clips / profile / f"{race_key}.{condition}.frames.json"


def run_variant(model, out_dir, races, conditions, profile, clock_kind="wall", clips=CLIPS, rtf_after=3,
                rtf_max=1.0, deadline_epoch=None, race_s_estimate=None, argv=None, settings=None, store_loader=None,
                odds=True):
    """Replay races x conditions (race-major) into out_dir. Stops early (status in manifest, exit code returned) if the
    pooled RTF of the first rtf_after race-runs exceeds rtf_max (3) or the deadline would be passed (4)."""
    out_dir = Path(out_dir)
    (out_dir / "calls").mkdir(parents=True, exist_ok=True)
    loader = store_loader or (lambda race_key, cond: FrameStore.load(clip_record(profile, race_key, cond, clips)))
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    cfg = {"system": model.system, "label": model.label, "profile": profile, "clock": clock_kind, "policy": POLICY,
           "races": list(races), "conditions": list(conditions), "pre_s": PRE_S, "post_s": POST_S, "fps": FPS,
           "turn_s": TURN_S, "first_turn_s": model.first_turn_s, "max_line_turns": MAX_LINE_TURNS,
           "silence_break": True, "silence_turns": SILENCE_BREAK, "line_kind": LINE_KIND, "odds_on_card": odds,
           "clips": str(clips), "rtf_check": {"after_runs": rtf_after, "max": rtf_max},
           "deadline_epoch": deadline_epoch, "settings": settings or {}, "argv": argv or sys.argv, "created": started}
    write_json(out_dir / "config.json", cfg)
    jobs, status, code = [], "running", 0
    manifest = {"status": status, "created": started, "out_dir": str(out_dir), "model": model.describe(),
                "code_sha256": code_hashes(), "data_sha256": {f: sha256_file(ROOT / "data/processed" / f)
                                                               for f in DATA_FILES},
                "config_sha256": sha256_file(out_dir / "config.json")}
    write_json(out_dir / "manifest.json", manifest)
    plan = [(r, c) for r in races for c in conditions]
    for n, (race_key, cond) in enumerate(plan):
        race = load_race(race_key)
        t0, t1 = window(race)
        need = race_s_estimate if race_s_estimate is not None else (t1 - t0) * max(1.0, pooled_rtf(jobs) or 1.0) + 60
        if deadline_epoch is not None and time.time() + need > deadline_epoch:
            status, code = f"stopped_deadline before {race_key} {cond}", 4
            break
        store = loader(race_key, cond)
        if abs(store.meta.get("t0", t0) - t0) > 1e-3:
            raise RuntimeError(f"{race_key}: clip t0 {store.meta.get('t0')} != window start {t0}")
        stem = stem_of(race_key, model.system, cond)
        src = source_of(model.label, model.system, cond)
        card = race_card(race, odds)
        clock = make_clock(clock_kind)
        with open(out_dir / "calls" / f"{stem}.jsonl", "w", encoding="utf-8") as cf:
            rows, prompts, timing = replay(model, store, race, cond, clock, card, cf, t0)
        lines = assemble_lines(rows, race_key, src, input_of(store))
        with open(out_dir / f"{stem}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
        for name, text in prompts.items():
            p = out_dir / "prompts" / f"{stem}.{name}.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        jobs.append(job_metrics(stem, src, input_of(store), race, rows, lines, timing, store, t0, t1))
        write_metrics(out_dir, jobs, "running")
        print(f"{stem}: {len(rows)} turns, {len(lines)} lines, rtf {jobs[-1]['rtf']}, lag p50 "
              f"{jobs[-1]['realtime']['lag_s']['p50']} s", flush=True)
        if rtf_after and n + 1 == rtf_after:
            pooled = pooled_rtf(jobs)
            if pooled > rtf_max:
                status, code = f"stopped_rtf {pooled} > {rtf_max} after {rtf_after} race-runs", 3
                break
    else:
        status = "done"
    write_metrics(out_dir, jobs, status)
    manifest.update(status=status, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), env=env_info(),
                    rtf={"pooled": pooled_rtf(jobs), "per_job": {j["job"]: j["rtf"] for j in jobs}},
                    outputs={str(p.relative_to(out_dir)): sha256_file(p) for p in sorted(out_dir.rglob("*"))
                             if p.is_file() and p.name not in ("manifest.json",)})
    write_json(out_dir / "manifest.json", manifest)
    return code


def pooled_rtf(jobs):
    media = sum(j["media_s"] for j in jobs)
    return round(sum(j["compute_s"] for j in jobs) / media, 4) if media else None


def write_metrics(out_dir, jobs, status):
    write_json(Path(out_dir) / "metrics.json", {"status": status, "pooled_rtf": pooled_rtf(jobs), "jobs": jobs})


# ------------------------------------------------------------------ weights and upstream provenance

EXPECTED = HERE / "env" / "expected_weights.json"


def git_blob_id(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def weights_record(model_dir, repo_id, expected=EXPECTED):
    """sha256 of every LFS file and git blob id of every small file in a local snapshot, compared with the pinned
    Hub metadata (env/expected_weights.json). The hashes are cached next to the snapshot, keyed by size and mtime."""
    model_dir = Path(model_dir)
    exp = json.loads(Path(expected).read_text())[repo_id]
    cache_p = model_dir / ".gpu_baselines_hashes.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    files, bad = {}, []
    for rel, e in sorted(exp["files"].items()):
        p = model_dir / rel
        if not p.is_file():
            bad.append(f"missing {rel}")
            continue
        st = p.stat()
        key = f"{rel}:{st.st_size}:{st.st_mtime_ns}"
        if key not in cache:
            cache[key] = sha256_file(p) if "lfs_sha256" in e else git_blob_id(p)
        got = cache[key]
        want = e.get("lfs_sha256") or e.get("blob_id")
        files[rel] = {"size": st.st_size, ("sha256" if "lfs_sha256" in e else "blob_id"): got, "match": got == want}
        if got != want:
            bad.append(f"hash mismatch {rel}")
    try:
        cache_p.write_text(json.dumps(cache, indent=1))
    except OSError:
        pass
    return {"repo_id": repo_id, "revision": exp["revision"], "license": exp.get("license"), "gated": exp.get("gated"),
            "local_dir": str(model_dir), "files": files, "all_match": not bad, "problems": bad}


def git_state(repo_dir):
    def g(*args):
        p = subprocess.run(["git", "-C", str(repo_dir), *args], check=False, capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return {"path": str(repo_dir), "commit": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain"))}


def add_run_args(ap):
    ap.add_argument("out_dir", help="variant dir (created)")
    ap.add_argument("--races", nargs="*", help="race keys (default: every eval race)")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--clock", choices=("wall", "sim"), default="wall")
    ap.add_argument("--clips", default=str(CLIPS))
    ap.add_argument("--rtf-after", type=int, default=3, help="race-runs before the pooled RTF check (0 = off)")
    ap.add_argument("--rtf-max", type=float, default=1.0)
    ap.add_argument("--deadline-epoch", type=float, default=None, help="stop before a race that would end after this")
    ap.add_argument("--fake", action="store_true", help="CPU fake model (tests / scoring pipeline check)")
    ap.add_argument("--allow-weight-mismatch", action="store_true")
    ap.add_argument("--no-odds", action="store_true", help="race card without win odds (commentary/run.py --no-odds)")


def run_from_args(model, a, profile, settings):
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    conds = [c for c in a.conditions.split(",") if c]
    if any(c not in CONDITIONS for c in conds):
        raise SystemExit(f"conditions must be in {CONDITIONS}")
    races = a.races or eval_races()
    return run_variant(model, out, races, conds, profile, a.clock, Path(a.clips), a.rtf_after, a.rtf_max,
                       a.deadline_epoch, argv=sys.argv, settings=settings, odds=not a.no_odds)


# ------------------------------------------------------------------ verify


def verify_dir(out_dir):
    """Re-check a variant dir. Returns a list of problems (empty = PASS):
    - the turn schedule is rebuilt independently (t0 from the race tables, n_frames from the clip's frames.json, else
      the preencode slot rule, first_turn_s from config.json) and every completed race-run must follow it under the
      queue rules (realtime.check_plan);
    - no turn read a frame after its dispatch; every speaking turn sits in exactly one line, silent turns in none;
    - the line file equals the lines re-assembled from calls/ under the config's rule (lines are a pure function of
      the calls)."""
    out_dir = Path(out_dir)
    problems = []
    cfg = json.loads((out_dir / "config.json").read_text())
    jobs = {j["job"]: j for j in json.loads((out_dir / "metrics.json").read_text())["jobs"]}
    need = ("race_key", "source", "t_video", "text", "input", "chunk", "t_chunk_start", "t_chunk_end", "t_line_start",
            "latency_s", "policy", "lag_s", "kind", "turns")
    for calls_p in sorted((out_dir / "calls").glob("*.jsonl")):
        stem = calls_p.stem
        rows = [json.loads(x) for x in calls_p.read_text().splitlines() if x.strip()]
        job = jobs.get(stem)
        if job is None:
            problems.append(f"{stem}: calls without a completed race-run in metrics.json")
            continue
        race_key, cond = stem.split(".")[0], stem.split(".")[-1]
        t0, t1 = window(load_race(race_key))
        t0 = round(t0, 3)
        rec = Path((job.get("frames_check") or {}).get("frames_json") or clip_record(cfg["profile"], race_key, cond,
                                                                                     Path(cfg.get("clips", CLIPS))))
        n_frames = json.loads(rec.read_text())["n_frames"] if rec.exists() else n_slots(t0, t1)
        if rec.exists() and abs(json.loads(rec.read_text())["t0"] - t0) > 1e-3:
            problems.append(f"{stem}: clip t0 differs from the race window")
        sched = [(round(t0 + a, 3), round(t0 + b, 3)) for a, b, _ in schedule(n_frames, cfg["first_turn_s"])]
        got = [(r["t_chunk_start"], r["t_chunk_end"]) for r in rows]
        if got != sched:
            problems.append(f"{stem}: turns {len(got)} do not follow the rebuilt schedule ({len(sched)} turns)")
        plan, bad_rows, missing, unseen = realtime.check_plan(POLICY, sched, rows, rows)
        problems += [f"{stem}: plan {x}" for x in plan] + [f"{stem}: row {x}" for x in bad_rows]
        problems += [f"{stem}: dispatched without a row {missing}"] if missing else []
        problems += [f"{stem}: turns never shown {unseen}"] if unseen else []
        for r in rows:
            if not r["causal"]["ok"] or any(f["t_clip"] > r["realtime"]["dispatch_wall"] + EPS for f in r["frames"]):
                problems.append(f"{stem}: turn {r['k']} read a frame after its dispatch")
        lp = out_dir / f"{stem}.jsonl"
        if not lp.exists():
            problems.append(f"{stem}: no line file")
            continue
        lines = [json.loads(x) for x in lp.read_text().splitlines() if x.strip()]
        for ln in lines:
            miss = [k for k in need if k not in ln]
            if miss:
                problems.append(f"{stem}: line missing {miss}")
        count = {}
        for ln in lines:
            for k in ln.get("turns", []):
                count[k] = count.get(k, 0) + 1
        for r in rows:
            want = 1 if r["text"] else 0
            if count.get(r["k"], 0) != want:
                problems.append(f"{stem}: turn {r['k']} is in {count.get(r['k'], 0)} lines, expected {want}")
        src = lines[0]["source"] if lines else job["source"]
        redo = assemble_lines(rows, race_key, src, job["input"], cfg.get("max_line_turns", MAX_LINE_TURNS),
                              cfg.get("silence_break", True))
        if redo != lines:
            problems.append(f"{stem}: line file differs from the lines re-assembled from calls/")
    return problems


def main():
    import argparse
    ap = argparse.ArgumentParser(description="gpu_baselines core utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("races", help="print the eval race keys")
    v = sub.add_parser("verify", help="re-check a variant dir")
    v.add_argument("out_dir")
    s = sub.add_parser("assemble", help="rebuild line files from calls/ under another line rule (sensitivity)")
    s.add_argument("variant_dir")
    s.add_argument("out_dir")
    s.add_argument("--max-turns", type=int, default=MAX_LINE_TURNS)
    s.add_argument("--silence-break", choices=("on", "off"), default="on")
    a = ap.parse_args()
    if a.cmd == "races":
        print(" ".join(eval_races()))
    elif a.cmd == "verify":
        probs = verify_dir(a.out_dir)
        print("\n".join(probs) or "PASS")
        sys.exit(1 if probs else 0)
    elif a.cmd == "assemble":
        if a.max_turns < 1:
            ap.error("--max-turns must be >= 1")
        for p in assemble_dir(a.variant_dir, a.out_dir, a.max_turns, a.silence_break == "on"):
            print(p)


if __name__ == "__main__":
    main()
