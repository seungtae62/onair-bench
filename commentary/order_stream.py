"""Shared VLM order stream for B3 / B4 (run.py --stream): a multimodal model reads the running order from the newest
masked stills plus the race card, replayed causally in real time on the video clock.

Model and route: --model (default openai/gpt-6-luna) at --reasoning-effort (default low) through the harness's
OpenRouter backend (llm.OpenRouterBackend: provider only --provider-only, data_collection deny, require_parameters),
JSON schema `running_order`, request max_tokens --max-tokens (default 1024: room for low-effort reasoning; the visible
JSON needs ~50-150 tokens). Prompt caching: the harness backend has no prompt-cache option (plan TODO 15 open), so the
provider default applies (OpenAI caches repeated prompt prefixes automatically); prompt_tokens_details (cached tokens)
are logged per call.

Input per call (causal): at dispatch video time t, the newest still at or before t - MIN_STILL_AGE_S (2/60 s, so a
reading always exists >= 2/60 s after its frame, as run.py requires of t_available) and the stills 0.5 s and 1.0 s
before it (three stills, oldest first, labelled as in vision_api/order_probe.py), cut once per race before the clock
starts by video.cut_frames at STILLS_FPS (4 per second, exact source frames) with the ticker band masked as in the
commentary masked condition, plus the race card (saddle number, horse, cap colour; no odds, weights or results). No
official order, checkpoint label or result is ever read.

Cadence (policy "latest", one call in flight): the first call at the window start t0 (official start - pre_s), each
next call when the previous one has returned and at least --min-interval-s (2.0 s) after the previous dispatch; no
call once its newest still would be after the window end t1 (official winner time + post_s; the still grid is cut
through t1). The B3 / B4 runs that read the stream must use the same pre_s / post_s (config.policy). Wall-clock
replay: video time = window start + wall seconds since the clock started, so a reading's t_available = its dispatch
time + the call's measured latency (wall clock), as the harness's realtime policies measure it.

Rows (one per call with a usable reply, appended to OUT/stream.jsonl; the harness reads them with --stream and gates
them by t_available): {race_key, t_video (newest still), t_available, order (leader first: saddle number, or null for a
visible horse the model could not identify), units [{saddle_no, conf, pos}], n_units, shot "unknown", finish_line (the
model's own flag: finish line in view in the newest still), source, call, t_dispatch, latency_s, stills_t,
unidentified, parse_status}. conf mapping: the model's per-entry confidence (0-1; its probability that the horse is
identified and placed correctly) is the unit conf, so prompt.order_text marks conf <= prompt.UNSURE_CONF (0.5) as "#n?"
and B3 / B4 (writer_ungated.unit_conf / confident_front) treat it as unsure; an identified horse with a missing or
invalid confidence gets 0.5 (unsure, never sure by default), and so does every identified horse when the confidence
list does not match the order list in length, and the kept first place of a number the reply repeats; a null entry
gets saddle_no null and conf 0. Entries off the card, repeated or malformed become null at their place (later horses
keep their places). A reply with no identified horse (invalid JSON, flagged, no reply, all null or off the card) gives
no row; it is logged with its parse status.
The unsure flag is uninformative for openai/gpt-6-luna: on the 44 probe checkpoints its confidences were nearly all
above 0.5 (395 of 411 entries, mean 0.807) and did not rank right above wrong relative orders (auc_like 0.493;
results/20261121-1917-order-probe/openai__gpt-6-luna/metrics.json, calibration). The model's own confidence is kept
as is: no calibration (the probe races are eval races, so fitting would leak) and no constant override.
Cadence fidelity: the 4 fps still grid makes the newest still 0-0.25 s older than a live frame grab would be (on top of
the 2/60 s age), and the stills are encoded before the clock starts, so JPEG encode time (a live producer pays it) is
not in the measured latency.

Repro: OUT/config.json (settings, routing, prices, budget, races with video sha256 / probe / window / still grid,
data-file sha256), OUT/code (repro.snapshot_code: SHA256SUMS), env.txt, command.txt, run.log, requests/<race>/<n>.json
(request as sent, image data replaced by sha256), responses/<race>/<n>.json (raw body), calls/<race>.jsonl,
manifest.json (file sha256). `verify` checks the files, the snapshot, causality (stills <= t - 2/60, newest
available, one call in flight, cadence, t_available) and the budget, re-cuts stills bit-exact from the MP4, and runs
`replay` from the code snapshot: requests rebuilt and replies re-parsed from the logs must give the logged requests
and stream rows byte for byte.
Money: --mock (no key, no network) or --paid with --budget-usd (refused otherwise). Before each call the counted spend
(usage.cost, else list price x usage; flagged attempts included at their own token cost) plus the call's worst case
(prompt estimate x 1.2 x price_in + max_tokens x price_out) must fit the budget, else the run stops; a flagged reply is
re-sent only while one more worst case still fits.

Usage (from commentary/):
  uv run python -I order_stream.py run OUT --race R [--race R ...] (--mock [--mock-latency-s S --mock-jitter-s J] |
         --paid --budget-usd B) [--model M --provider-only P --reasoning-effort E --price-in X --price-out Y]
         [--max-tokens N] [--min-interval-s S] [--pre-s S --post-s S] [--save-media]
  uv run python -I -B order_stream.py verify OUT [--max-recut N]
  uv run python -I order_stream.py estimate OUT [--latency-s S]   (cost per race and for the 52 eval races)
"""

import argparse
import hashlib
import json
import math
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script dir
import llm  # noqa: E402
import prompt  # noqa: E402
import racecard  # noqa: E402
import repro  # noqa: E402
import video  # noqa: E402

DEFAULT_MODEL = "openai/gpt-6-luna"
DEFAULT_PROVIDER = ("openai",)
DEFAULT_EFFORT = "low"
DEFAULT_PRICES = (0.1, 0.5)  # luna list prices per 1M tokens (input, output incl. reasoning), OpenRouter 2026-11-28
MAX_TOKENS = 1024
IMAGE_TOKENS_1080P = 2462  # prompt tokens per 1920x1080 still (lead, 2026-11-28): budget worst case and estimates
WORST_MARGIN = 1.2  # on the prompt-token estimate in the budget worst case
STILLS_FPS = 4
STILL_OFFSETS_S = (1.0, 0.5, 0.0)  # before the newest still, oldest first (as vision_api/order_probe.py)
MIN_STILL_AGE_S = 2 / 60  # = run.MIN_T_AVAILABLE_LAG_S
MIN_INTERVAL_S = 2.0
PRE_S, POST_S = 2.5, 2.0
JPEG_QUALITY = 3
CUT_BLOCK_S = 10.0  # stills are cut in blocks (one ffmpeg pass each); 600 source frames keep the 4 fps grid aligned
UNSURE_DEFAULT_CONF = 0.5  # an identified horse without a usable confidence counts as unsure
SLACK_WARN_S = 0.1  # verify warns about a dispatch this much later than the policy allowed (host scheduling delay)
SCHEMA_NAME = "running_order"
CONF_NOTE = ("model confidence kept as is; uninformative for openai/gpt-6-luna (probe: 395 of 411 entries > 0.5, "
             "mean 0.807, relative-order auc_like 0.493; results/20261121-1917-order-probe/openai__gpt-6-luna/"
             "metrics.json calibration); no calibration (probe races are eval races) and no constant override")
SHEETS_DIR = Path(__file__).resolve().parents[1] / "data" / "interim" / "sheets"  # the 52 eval races (one file each)

INTRO = ("Three frames from a horse-race TV broadcast, in time order: 1.0 s before, 0.5 s before, and the moment to "
         "rank (frame 3). A black band near the bottom hides a graphics overlay. The frames can come from different "
         "camera shots.\n\nRACE CARD (saddle-cloth number | horse | jockey cap colour)\n{card}")
FRAME_LABELS = ("Frame 1 (1.0 s before):", "Frame 2 (0.5 s before):", "Frame 3 (the moment to rank):")
ASK = ('Give the running order at the moment of frame 3, from the leader backwards. Identify horses by saddle-cloth '
       'number, cap colour, or by following a horse across the frames; do not guess. Use frames 1 and 2 for motion and '
       'occlusion.\n'
       'Reply with JSON only: {"order": [...], "confidence": [...], "unidentified": N, "finish_line": true|false}\n'
       '- order: leader first; the saddle-cloth number of each horse you can identify, and null at the place of a '
       'horse you can see but cannot identify.\n'
       '- confidence: one number from 0 to 1 per entry of order, in the same order (0 for null): your probability that '
       'the horse is identified correctly and placed correctly relative to the other listed horses.\n'
       '- unidentified: how many horses you can see but cannot identify.\n'
       '- finish_line: true if the finish line or winning post is visible in frame 3.')
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["order", "confidence", "unidentified", "finish_line"],
          "properties": {
              "order": {"type": "array", "items": {"type": ["integer", "null"]},
                        "description": "leader first; saddle-cloth number, or null for a visible horse you cannot "
                                       "identify"},
              "confidence": {"type": "array", "items": {"type": "number"},
                             "description": "0 to 1, one per entry of order, same order"},
              "unidentified": {"type": "integer", "description": "horses visible but not identified"},
              "finish_line": {"type": "boolean", "description": "finish line or winning post visible in frame 3"}}}
PROMPT_NOTE = ("vision_api/order_probe.py INTRO / FRAME_LABELS / ASK and schema running_order, plus finish_line (so "
               "B4 can check finish calls against a reading with the finish line in view)")


# ---------------------------------------------------------------------------------------------------------------- input
def card_text(race):
    """Race card for the stream model: every declared runner (no odds, weights or results), as in order_probe."""
    d = race["date"]
    head = (f"Seoul Racecourse, Korea. Race {race['race_no']}, {d[:4]}-{d[4:6]}-{d[6:]}. {race['distance_m']} m on "
            f"dirt, left-handed track. {len(race['runners'])} runners.")
    return "\n".join([head, "No. | Horse | Cap colour"] + [f"{r['no']} | {r['name']} | {r['cap']}"
                                                           for r in race["runners"]])


def stills_window(t0, t1):
    """[a, b) cut once per race: from 1.0 s (+ one step) before the window start (the first call's oldest still)
    to one step past the window end t1; stills after t1 are dropped (cut_stills t_max), so the grid holds every still
    up to t1 (a still exactly at t1 included) whether or not t1 is on the grid."""
    return round(t0 - STILL_OFFSETS_S[0] - 1 / STILLS_FPS, 3), round(t1 + 1 / STILLS_FPS, 3)


def past_window(grid, t_dispatch):
    """True when a call at t_dispatch would use a still after the window end: the grid ends at the last still at or
    before t1 and the next grid still (> t1) would be the newest available, with pick_stills' tolerance."""
    return grid[-1]["t"] + 1 / STILLS_FPS <= t_dispatch - MIN_STILL_AGE_S + 1e-9


def wait_until(not_before, vnow, sleep=time.sleep):
    """Sleep until the video clock vnow() reaches not_before; the clock is read once, so a clock that passes
    not_before meanwhile never gives a negative sleep."""
    d = not_before - vnow()
    if d > 0:
        sleep(d)


def pick_stills(grid, t_dispatch):
    """Indices (oldest first) of the stills a call at t_dispatch sends: the newest with t <= t_dispatch -
    MIN_STILL_AGE_S and those STILL_OFFSETS_S before it on the grid; None when the history is too short."""
    lim = t_dispatch - MIN_STILL_AGE_S + 1e-9
    newest = max((i for i, s in enumerate(grid) if s["t"] <= lim), default=None)
    if newest is None:
        return None
    idx = [newest - round(o * STILLS_FPS) for o in STILL_OFFSETS_S]
    return idx if idx[0] >= 0 else None


def messages(card, jpegs):
    """One user message: intro + card, three labelled stills (oldest first), the ask (systems/base.py format)."""
    parts = [{"type": "text", "text": INTRO.format(card=card)}]
    for label, jpg in zip(FRAME_LABELS, jpegs, strict=True):
        parts += [{"type": "text", "text": label}, {"type": "image", "data": jpg}]
    parts.append({"type": "text", "text": ASK})
    return [{"role": "user", "content": parts}]


def request_record(shape, card, image_shas, max_tokens):
    """The request body as sent with image data replaced by sha256 refs, rebuilt from the card and the stills' sha256
    (verify rebuilds it from the logs without the image bytes)."""
    blank = llm.sha256_bytes(b"")
    rec = shape.chat_record(messages(card, [b""] * len(image_shas)), schema=SCHEMA, max_tokens=max_tokens)
    shas = iter(image_shas)
    for p in rec["body"]["messages"][0]["content"]:
        if p["type"] == "image_url":
            assert p["image_url"]["url"] == f"data:image/jpeg;sha256:{blank}"
            p["image_url"]["url"] = f"data:image/jpeg;sha256:{next(shas)}"
    return rec


def prompt_chars(card):
    return sum(len(p["text"]) for p in messages(card, [b""] * 3)[0]["content"] if p["type"] == "text")


def est_prompt_tokens(card):
    """Prompt-token estimate of one call: ~4 characters per text token plus IMAGE_TOKENS_1080P per still."""
    return prompt_chars(card) // 4 + len(STILL_OFFSETS_S) * IMAGE_TOKENS_1080P


# ---------------------------------------------------------------------------------------------------------------- reply
def load_json_object(content):
    """(dict, how): strict JSON, a fenced block or an embedded object with "order"; (None, reason) otherwise."""
    if not isinstance(content, str) or not content.strip():
        return None, "empty content"
    try:
        d = json.loads(content)
        return (d, "strict") if isinstance(d, dict) else (None, f"JSON {type(d).__name__}, not an object")
    except ValueError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
    if m:
        try:
            d = json.loads(m.group(1))
            if isinstance(d, dict):
                return d, "fenced"
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for i in [i for i, ch in enumerate(content) if ch == "{"][:50]:
        try:
            d, _ = dec.raw_decode(content, i)
        except ValueError:
            continue
        if isinstance(d, dict) and "order" in d:
            return d, "embedded"
    return None, "no JSON object"


def _as_int(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float) and math.isfinite(x) and x.is_integer():
        return int(x)
    if isinstance(x, str) and re.fullmatch(r"\s*#?\d{1,3}\s*", x):
        return int(x.strip().lstrip("#"))
    return None


def _conf(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1:
        return None
    return round(float(x), 4)


def parse_reply(text, field):
    """Reply text -> ({order, conf, unidentified, finish_line}, info). One entry per reply entry, in place: a saddle
    number on the card, else None (explicit null, off the card, repeated, not a number). conf per entry (the conf
    mapping in the module docstring). parse_status ok | repaired | invalid (no usable order: no row)."""
    out = {"order": [], "conf": [], "unidentified": None, "finish_line": False}
    info = {"parse_status": "invalid", "parse_error": None, "json": None, "n_raw": 0, "n_null": 0, "n_rejected": 0,
            "n_conf_missing": 0}
    data, how = load_json_object(text)
    if data is None:
        info["parse_error"] = how
        return out, info
    info["json"] = how
    order = data.get("order")
    if not isinstance(order, list):
        info["parse_error"] = "order is not a list"
        return out, info
    confs = data.get("confidence") if isinstance(data.get("confidence"), list) else []
    aligned = len(confs) == len(order)  # else no confidence can be trusted to belong to its entry
    keep, seen = {int(s) for s in field}, set()
    valid = [_as_int(x) for x in order if x is not None]
    repeated = {n for n in valid if n is not None and valid.count(n) > 1}
    info["n_raw"], info["conf_aligned"] = len(order), aligned
    for i, x in enumerate(order):
        c = _conf(confs[i]) if aligned else None
        s = None if x is None else _as_int(x)
        if x is None:
            info["n_null"] += 1
        elif s is None or s not in keep or s in seen:
            info["n_rejected"] += 1
            s = None
        if s is None:
            out["order"].append(None)
            out["conf"].append(0.0)
            continue
        seen.add(s)
        if c is None:
            info["n_conf_missing"] += 1
            c = UNSURE_DEFAULT_CONF
        if s in repeated:  # the reply placed this horse twice: its kept place is unsure
            c = min(c, UNSURE_DEFAULT_CONF)
        out["order"].append(s)
        out["conf"].append(c)
    u = _as_int(data.get("unidentified")) if data.get("unidentified") is not None else None
    out["unidentified"] = u if u is not None and u >= 0 else None
    out["finish_line"] = data.get("finish_line") is True
    clean = how == "strict" and len(confs) == len(order) and not (info["n_rejected"] or info["n_conf_missing"]) \
        and out["unidentified"] is not None and isinstance(data.get("finish_line"), bool)
    info["parse_status"] = "ok" if clean else "repaired"
    if not any(n is not None for n in out["order"]):
        info["parse_status"] = "invalid"
        info["parse_error"] = "no identified horse" if order else "empty order"
    return out, info


def stream_row(race_key, model, call, parsed, info):
    """The order-stream row of a call (format: the module docstring)."""
    return {"race_key": race_key, "t_video": call["t_video"], "t_available": call["t_available"],
            "order": parsed["order"],
            "units": [{"saddle_no": n, "conf": c, "pos": i + 1}
                      for i, (n, c) in enumerate(zip(parsed["order"], parsed["conf"], strict=True))],
            "n_units": len(parsed["order"]), "shot": "unknown", "finish_line": parsed["finish_line"],
            "source": f"vlm:{model}", "call": call["n"], "t_dispatch": call["t_dispatch"],
            "latency_s": call["latency_s"], "stills_t": call["stills_t"], "unidentified": parsed["unidentified"],
            "parse_status": info["parse_status"]}


def row_line(row):
    return json.dumps(row, sort_keys=True) + "\n"


# ---------------------------------------------------------------------------------------------------------------- mock
def mock_reply(field):
    """Deterministic mock replies from the call number and the card field only (no truth): rotating orders, an
    unidentified horse every 4th call, confidences across the 0.5 line, finish line every 9th call, and an unusable
    reply every 13th call (exercises the no-row path)."""
    field = [int(n) for n in field]

    def reply(i, req):
        if i % 13 == 0:
            return "I cannot tell the order from these frames."
        k = len(field)
        order = (field[i % k:] + field[:i % k])[:max(3, k - i % 3)]
        if i % 4 == 0:
            order[1] = None
        conf = [0 if n is None else round(0.95 - 0.1 * ((i + j) % 6), 2) for j, n in enumerate(order)]
        return json.dumps({"order": order, "confidence": conf, "unidentified": order.count(None),
                           "finish_line": i % 9 == 8})
    return reply


# ---------------------------------------------------------------------------------------------------------------- run
def routing(a):
    return {"provider": llm.openrouter_provider(a.provider_only), "reasoning_effort": None
            if a.reasoning_effort == "omit" else a.reasoning_effort, "schema_name": SCHEMA_NAME}


def make_backend(a, field):
    shape = llm.OpenRouterBackend("mock-no-key", a.model, **routing(a))
    if a.mock:
        return shape, llm.MockBackend(a.model, record_as=shape, latency_s=a.mock_latency_s, jitter_s=a.mock_jitter_s,
                                      chat_reply=mock_reply(field))
    key = llm.load_api_key(name=llm.KEY_NAMES["openrouter"])
    if not key:
        raise SystemExit(f"{llm.KEY_NAMES['openrouter']} not set (environment or ~/.env); nothing sent")
    if llm.api_base("openrouter") != llm.DEFAULT_BASES["openrouter"] and not getattr(a, "allow_custom_base", False):
        raise SystemExit("OPENROUTER_API_BASE is not the default endpoint; pass --allow-custom-base to use it; "
                         "nothing sent")
    return shape, llm.OpenRouterBackend(key, a.model, **routing(a))


def usage_cost(u, price):
    """List price x usage (llm usage keys; reasoning tokens count as output)."""
    out = (u.get("candidates_token_count") or 0) + (u.get("thoughts_token_count") or 0)
    return round(((u.get("prompt_token_count") or 0) * price[0] + out * price[1]) / 1e6, 8)


def attempt_cost(att, price):
    """Spend of one flagged attempt (llm logs each with its usage.cost and usage): usage.cost, else list price x
    usage; None when neither is known."""
    if att.get("cost_usd") is not None:
        return float(att["cost_usd"])
    return usage_cost(att["usage"], price) if att.get("usage") else None


def counted_cost(res, price, worst):
    """Spend of a call: every flagged attempt (attempt_cost, else the worst case) plus the reply (usage.cost, else
    list price x usage); a call that ended flagged has no reply cost of its own."""
    flagged = [x for x in res.get("attempts_log") or [] if x.get("outcome") == llm.FLAGGED]
    costs = [attempt_cost(x, price) for x in flagged]
    total = sum(worst if c is None else c for c in costs)
    how = [f"{len(flagged)} flagged attempt(s)"] if flagged else []
    if not res.get("flagged"):
        if res.get("cost_usd") is not None:
            total, how = total + float(res["cost_usd"]), how + ["usage.cost"]
        else:
            total, how = total + usage_cost(res.get("usage") or {}, price), how + ["list price x usage"]
    return round(total, 8), " + ".join(how)


def in_flight_cost(attempts, price, worst):
    """Spend of a call that did not return: its flagged attempts (attempt_cost, else the worst case) plus one worst
    case for the attempt in flight."""
    return round(sum(worst if (c := attempt_cost(x, price)) is None else c
                     for x in attempts if x.get("outcome") == llm.FLAGGED) + worst, 8)


def send_call(backend, msgs, max_tokens, budget, worst, price):
    """One call; a flagged reply is re-sent (llm.FLAG_RETRIES) only while the spend so far, the flagged attempts of
    this call and one more worst case fit the budget. Returns (result, counted spend, cost source)."""
    def may_resend(flagged):
        spent = sum(worst if (c := attempt_cost(x, price)) is None else c for x in flagged)
        return budget["spent"] + spent + worst <= budget["limit"]

    res = backend.chat(msgs, schema=SCHEMA, max_tokens=max_tokens, may_resend=may_resend)
    cost, how = counted_cost(res, price, worst)
    return res, cost, how


def worst_cost(card, max_tokens, price):
    return round((est_prompt_tokens(card) * WORST_MARGIN * price[0] + max_tokens * price[1]) / 1e6, 8)


def check_args(a):
    if len(set(a.race)) != len(a.race):
        raise SystemExit("--race repeats a race key")
    for name in ("budget_usd", "price_in", "price_out"):
        v = getattr(a, name)
        if v is not None and not math.isfinite(v):
            raise SystemExit(f"--{name.replace('_', '-')} must be a finite number")
    if a.budget_usd is not None and a.budget_usd <= 0:
        raise SystemExit("--budget-usd must be > 0")
    if any(v is not None and v < 0 for v in (a.price_in, a.price_out)):
        raise SystemExit("--price-in / --price-out must be >= 0")
    if a.pre_s < 0 or a.post_s < 0:
        raise SystemExit("--pre-s and --post-s must be >= 0")
    if not a.mock and not a.paid:
        raise SystemExit("a real run sends paid requests: pass --paid (with --budget-usd), or use --mock; nothing sent")
    if a.paid and a.mock:
        raise SystemExit("--paid and --mock exclude each other")
    if a.paid and (a.budget_usd is None or a.budget_usd <= 0):
        raise SystemExit("--paid needs --budget-usd > 0; nothing sent")
    if a.paid and (a.price_in is None or a.price_out is None):
        raise SystemExit("--paid needs --price-in and --price-out (USD per 1M tokens) for the budget; nothing sent")
    if a.paid and not (a.price_in > 0 and a.price_out > 0):
        raise SystemExit("--paid needs --price-in and --price-out > 0 (a zero price would make the budget check "
                         "vacuous); nothing sent")
    if a.min_interval_s <= 0 or a.max_tokens < 1:
        raise SystemExit("--min-interval-s > 0 and --max-tokens >= 1 required")
    if (a.mock_latency_s or a.mock_jitter_s) and not a.mock:
        raise SystemExit("--mock-latency-s / --mock-jitter-s need --mock")


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False))


def append_jsonl(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj, sort_keys=True) + "\n")


def cut_stills(src, cut, tmp):
    """Stills of [cut a, cut b) at cut fps, cut in blocks of cut block_s (video.cut_frames, bit-exact), without those
    after cut t_max (the window end): [{t, src_frame, sha256, jpeg}] in time order."""
    out, a = [], cut["a"]
    while a < cut["b"] - 1e-9:
        b = min(round(a + cut["block_s"], 3), cut["b"])
        frames, _ = video.cut_frames(src, Path(tmp) / f"{a:.3f}", a, b, cut["condition"], cut["fps"], cut["quality"],
                                     cut["src_fps"], cut["src_start"])
        for f in frames:
            if f["src_time"] > cut.get("t_max", math.inf) + 1e-9:  # runs before 2026-11-29 have no t_max
                continue
            data = Path(f["path"]).read_bytes()
            out.append({"t": round(f["src_time"], 3), "src_frame": f["src_frame"], "sha256": llm.sha256_bytes(data),
                        "jpeg": data})
        a = b
    return out


def cut_grid(race, a, b, t_max, tmp):
    """Stills of [a, b) at STILLS_FPS up to t_max, masked: [{t, src_frame, sha256, jpeg}] and the cut record."""
    probe = race["source"]["probe"]
    cut = {"a": a, "b": b, "t_max": t_max, "fps": STILLS_FPS, "quality": JPEG_QUALITY, "condition": "masked",
           "block_s": CUT_BLOCK_S, "src_fps": probe["fps"], "src_start": probe["start"]}
    grid = cut_stills(race["video_path"], cut, tmp)
    steps = {round(y["src_frame"] - x["src_frame"]) for x, y in zip(grid, grid[1:])}
    if steps != {round(probe["fps"] / STILLS_FPS)}:
        raise RuntimeError(f"{race['race_key']}: still grid not regular (source frame steps {sorted(steps)})")
    if not t_max - 1 / STILLS_FPS < grid[-1]["t"] <= t_max + 1e-9:
        raise RuntimeError(f"{race['race_key']}: the grid ends at {grid[-1]['t']}, not at the last still <= {t_max}")
    return grid, {**cut, "n": len(grid)}


def run_race(a, out, race, shape, backend, price, budget, log):
    """The realtime replay of one race (module docstring). Returns (status, calls, race record)."""
    rk, field, card = race["race_key"], [int(r["no"]) for r in race["runners"]], card_text(race)
    t0, t1 = video.race_window(race, a.pre_s, a.post_s)
    ca, cb = stills_window(t0, t1)
    with tempfile.TemporaryDirectory(prefix="order-stream-") as tmp:
        grid, cut = cut_grid(race, ca, cb, t1, tmp)
    race_cfg = {"race_key": rk, "window": [t0, t1], "start_offset_s": race["start_offset_s"],
                "cut": cut, "card_sha256": hashlib.sha256(card.encode()).hexdigest(), "field": field,
                "source": {k: race["source"][k] for k in ("video_id", "path", "sha256", "bytes", "probe")}}
    write_json(out / "races" / f"{rk}.json", {**race_cfg, "card": card,
                                               "grid": [{k: s[k] for k in ("t", "src_frame", "sha256")} for s in grid]})
    wall0, n, prev, status, calls = time.perf_counter(), 0, None, "done", []
    vnow = lambda: t0 + (time.perf_counter() - wall0)  # noqa: E731 (video clock of the replay)
    while True:
        not_before = t0 if prev is None else max(prev["t_available"], prev["t_dispatch"] + a.min_interval_s)
        wait_until(not_before, vnow)
        t_dispatch = round(vnow(), 3)
        if past_window(grid, t_dispatch):
            break
        idx = pick_stills(grid, t_dispatch)
        if idx is None:
            raise RuntimeError(f"{rk}: no still history at {t_dispatch}")
        stills = [grid[i] for i in idx]
        worst = worst_cost(card, a.max_tokens, price)
        if budget["spent"] + worst > budget["limit"]:
            status = f"budget stop before call {n} ({budget['spent']:.6f} + worst {worst:.6f} > {budget['limit']})"
            log(status)
            break
        msgs = messages(card, [s["jpeg"] for s in stills])
        rec = request_record(shape, card, [s["sha256"] for s in stills], a.max_tokens)
        if a.mock:
            rec["mock"] = True
        write_json(out / "requests" / rk / f"{n:03d}.json", rec)
        dispatch_wall = round(time.perf_counter() - wall0, 3)
        base = {"n": n, "t_dispatch": t_dispatch, "not_before": round(not_before, 3),
                "slack_s": round(t_dispatch - not_before, 3), "dispatch_wall": dispatch_wall,
                "stills": [{k: s[k] for k in ("t", "src_frame", "sha256")} for s in stills], "worst_usd": worst}
        try:
            res, cost, how = send_call(backend, msgs, a.max_tokens, budget, worst, price)
        except BaseException as e:  # in flight: flagged attempts at their own cost plus one worst case; then stop
            att = list(getattr(e, "attempts", None) or [])
            own = in_flight_cost(att, price, worst) - worst
            budget["spent"] += own + worst
            write_json(out / "responses" / rk / f"{n:03d}.attempts.json", {"attempts_log": att, "error": repr(e)[:500]})
            append_jsonl(out / "calls" / f"{rk}.jsonl", {**base, "error": repr(e)[:500], "counted_usd": round(
                own + worst, 8), "cost_source": "flagged attempts' own cost + worst case (call did not return)"})
            status = f"error at call {n}: {type(e).__name__}"
            log(status)
            if not isinstance(e, Exception):  # KeyboardInterrupt etc.: cmd_run records the stop and re-raises
                raise
            break
        response_wall = round(time.perf_counter() - wall0, 3)
        (out / "responses" / rk).mkdir(parents=True, exist_ok=True)
        (out / "responses" / rk / f"{n:03d}.json").write_text(res.get("raw_response") or "", encoding="utf-8")
        write_json(out / "responses" / rk / f"{n:03d}.attempts.json",
                   {"attempts_log": res.get("attempts_log") or [], "usage": res.get("usage"),
                    "cost_usd": res.get("cost_usd"), "flagged_costs": res.get("flagged_costs")})
        budget["spent"] += cost
        text = "" if res.get("flagged") else (res.get("raw_text") or "")
        parsed, info = parse_reply(text, field)
        call = {**base, "response_wall": response_wall, "latency_s": round(response_wall - dispatch_wall, 3),
                "t_available": round(t0 + response_wall, 3), "t_video": stills[-1]["t"],
                "stills_t": [s["t"] for s in stills],
                "finish_reason": res.get("finish_reason"), "flagged": bool(res.get("flagged")),
                "flag_resends": res.get("flag_resends", 0), "resend_refused": res.get("resend_refused"),
                "usage": res.get("usage"), "cost_usd": res.get("cost_usd"), "counted_usd": cost, "cost_source": how,
                "est_prompt_tokens": est_prompt_tokens(card), "attempts": res.get("attempts"),
                **{k: info[k] for k in info}, "row": info["parse_status"] != "invalid"}
        append_jsonl(out / "calls" / f"{rk}.jsonl", call)
        if call["row"]:
            with open(out / "stream.jsonl", "a") as f:
                f.write(row_line(stream_row(rk, a.model, call, parsed, info)))
        if a.save_media:
            for s in stills:
                p = out / "media" / rk / f"f_{s['src_frame']:06d}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(s["jpeg"])
        calls.append(call)
        prev, n = call, n + 1
    return status, calls, race_cfg


def cmd_run(a):
    check_args(a)
    out = Path(a.out).resolve()
    if (out / "config.json").exists():
        raise SystemExit(f"{out} already holds a run (config.json); use a new dir")
    price = (a.price_in if a.price_in is not None else DEFAULT_PRICES[0],
             a.price_out if a.price_out is not None else DEFAULT_PRICES[1])
    races = []
    for rk in a.race:
        race = racecard.load_race(rk)
        probe = video.probe_source(race["video_path"])
        ca = stills_window(*video.race_window(race, a.pre_s, a.post_s))[0]
        if ca < probe["start"]:
            raise SystemExit(f"{rk}: the still window would start at {ca} s, before the video ({probe['start']} s); "
                             "use a smaller --pre-s; nothing sent")
        race["source"] = {"video_id": race["video_id"], "path": str(race["video_path"]),
                          "sha256": repro.sha256_file(race["video_path"]), "bytes": race["video_path"].stat().st_size,
                          "probe": probe}
        races.append(race)
    out.mkdir(parents=True, exist_ok=True)
    repro.snapshot_code(out / "code")
    cfg = {"tool": "order_stream.py", "model": a.model, "backend": "mock" if a.mock else "openrouter",
           "routing": routing(a), "endpoint": f"{llm.api_base('openrouter')}/chat/completions",
           "max_tokens": a.max_tokens, "prices_per_1M": list(price),
           "image_tokens_1080p": IMAGE_TOKENS_1080P, "budget_usd": a.budget_usd, "paid": bool(a.paid),
           "mock_latency": {"latency_s": a.mock_latency_s, "jitter_s": a.mock_jitter_s} if a.mock else None,
           "policy": {"name": "latest (one call in flight)", "min_interval_s": a.min_interval_s, "pre_s": a.pre_s,
                      "post_s": a.post_s, "stills_fps": STILLS_FPS, "still_offsets_s": list(STILL_OFFSETS_S),
                      "min_still_age_s": round(MIN_STILL_AGE_S, 6), "clock": "wall-clock replay: video time = window "
                      "start + wall seconds; t_available = dispatch + measured latency"},
           "prompt": {"intro": INTRO, "frame_labels": list(FRAME_LABELS), "ask": ASK, "schema": SCHEMA,
                      "schema_name": SCHEMA_NAME, "note": PROMPT_NOTE},
           "conf_mapping": {"identified": "model confidence (0-1)", "missing_or_invalid": UNSURE_DEFAULT_CONF,
                            "length_mismatch": f"every identified entry {UNSURE_DEFAULT_CONF}",
                            "repeated_number": f"kept first place at most {UNSURE_DEFAULT_CONF}",
                            "null": 0.0, "unsure_if_le": prompt.UNSURE_CONF, "note": CONF_NOTE},
           "prompt_caching": "provider default (the harness OpenRouter backend has no prompt-cache option; plan TODO "
                             "15 open); prompt_tokens_details logged per call",
           "data_files": {p: repro.sha256_file(racecard.PROCESSED / p) for p in
                          ("video_index.csv", "video_alignment.csv", "records/races.csv", "records/runners.csv",
                           "cap_colors.csv")},
           "ffmpeg": video.ffmpeg_version(), "races": [r["race_key"] for r in races],
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    write_json(out / "config.json", cfg)
    (out / "command.txt").write_text(f"cd {Path(__file__).resolve().parent} && uv run python -I order_stream.py "
                                     f"{shlex.join(a.argv)}\n")
    (out / "env.txt").write_text(f"python {sys.version}\n## uv pip freeze\n{repro.pip_freeze()}")
    logf = open(out / "run.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    budget = {"limit": a.budget_usd if a.budget_usd is not None else float("inf"), "spent": 0.0}
    status, per_race = "done", {}
    (out / "stream.jsonl").touch()
    prev_term = signal.signal(signal.SIGTERM, sigterm)  # a terminated run is recorded like an interrupted one
    try:
        for race in races:
            field = [int(r["no"]) for r in race["runners"]]
            shape, backend = make_backend(a, field)
            log(f"{race['race_key']}: start")
            st, calls, _ = run_race(a, out, race, shape, backend, price, budget, log)
            rows = sum(c.get("row", False) for c in calls)
            per_race[race["race_key"]] = {"status": st, "calls": len(calls), "rows": rows,
                                          "counted_usd": round(sum(c.get("counted_usd", 0) for c in calls), 6)}
            log(f"{race['race_key']}: {st}, {len(calls)} calls, {rows} rows, spent so far ${budget['spent']:.6f}")
            if st != "done":
                status = st
                break
    except BaseException as e:  # recorded in metrics / manifest (finally), then re-raised
        status = f"error: {type(e).__name__}: {str(e)[:300]}"
        log(status)
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        finish_run(out, a, status, per_race, budget, logf)
    return 0 if status == "done" else 1


def sigterm(signum, frame):
    raise KeyboardInterrupt(f"signal {signum} (SIGTERM)")


def finish_run(out, a, status, per_race, budget, logf):
    write_json(out / "metrics.json", {"status": status, "races": per_race, "spent_usd": round(budget["spent"], 6),
                                      "cost_note": "mock: list price x estimated usage, nothing billed" if a.mock else
                                      "usage.cost where given, else list price x usage"})
    logf.close()
    write_json(out / "manifest.json", {"status": status, "files": repro.file_table(out)})


# -------------------------------------------------------------------------------------------------------------- verify
def read_jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def cmd_replay(a):
    """Run from the code snapshot by verify: rebuild every request from the logged card and stills and re-parse every
    logged reply; prints a JSON report (exit 0 when all equal)."""
    rd = Path(a.out).resolve()
    cfg = json.loads((rd / "config.json").read_text())
    shape = llm.OpenRouterBackend("mock-no-key", cfg["model"], **cfg["routing"])
    rows, problems = [], []
    for rk in cfg["races"]:
        rc = json.loads((rd / "races" / f"{rk}.json").read_text())
        if hashlib.sha256(rc["card"].encode()).hexdigest() != rc["card_sha256"]:
            problems.append([rk, None, "card sha256"])
        for c in read_jsonl(rd / "calls" / f"{rk}.jsonl"):
            if "stills" not in c:
                continue
            rec = request_record(shape, rc["card"], [s["sha256"] for s in c["stills"]], cfg["max_tokens"])
            if cfg["backend"] == "mock":
                rec["mock"] = True
            if json.loads((rd / "requests" / rk / f"{c['n']:03d}.json").read_text()) != json.loads(json.dumps(rec)):
                problems.append([rk, c["n"], "rebuilt request differs"])
            if "error" in c:
                continue
            body = (rd / "responses" / rk / f"{c['n']:03d}.json").read_text(encoding="utf-8")
            try:
                resp = json.loads(body)
                ch = (resp.get("choices") or [{}])[0]
                text = "" if c["flagged"] else ((ch.get("message") or {}).get("content") or "")
            except (ValueError, AttributeError, IndexError):
                text = ""
            parsed, info = parse_reply(text, rc["field"])
            if info["parse_status"] != c["parse_status"] or (info["parse_status"] != "invalid") != c["row"]:
                problems.append([rk, c["n"], "re-parse differs from the call log"])
            if c["row"]:
                rows.append(row_line(stream_row(rk, cfg["model"], c, parsed, info)))
    if "".join(rows) != (rd / "stream.jsonl").read_text():
        problems.append([None, None, "stream rows re-derived from the replies differ from stream.jsonl"])
    print(json.dumps({"rows": len(rows), "problems": problems[:30]}))
    return 0 if not problems else 1


def causality(cfg, rc, calls, min_interval, rd=None):
    """Problems of one race's call log, and the dispatch slack (dispatch minus the earliest moment the policy allowed):
    stills (newest available, never after dispatch - 2/60 s, newest not after the window end), t_video / t_available,
    the walls (dispatch <= response, latency = their difference, t_dispatch <= t0 + dispatch wall), one call in
    flight and the minimum interval, and (with rd) contiguous call numbers with one request file per call."""
    grid, (t0, t1), bad, slack = rc["grid"], rc["window"], [], []
    prev = None
    for i, c in enumerate(calls):
        if c.get("n") != i:
            bad.append([c.get("n"), f"call numbers not contiguous at row {i}"])
        if "stills" not in c:  # a call that failed before its stills were logged (older logs)
            continue
        idx = pick_stills(grid, c["t_dispatch"])
        if idx is None or [grid[j]["sha256"] for j in idx] != [x["sha256"] for x in c["stills"]]:
            bad.append([c["n"], "stills are not the newest available at the dispatch"])
        if any(x["t"] > c["t_dispatch"] - MIN_STILL_AGE_S + 1e-6 for x in c["stills"]):
            bad.append([c["n"], "a still after the dispatch time - 2/60 s"])
        if c["stills"][-1]["t"] > t1 + 1e-6 or c["t_dispatch"] < t0 - 0.002:
            bad.append([c["n"], "dispatch outside the window (newest still after t1 or dispatch before t0)"])
        if c["t_dispatch"] > round(t0 + c["dispatch_wall"], 3) + 0.001:
            bad.append([c["n"], "t_dispatch after t0 + dispatch_wall"])
        want = t0 if prev is None else max(prev["t_available"], prev["t_dispatch"] + min_interval)
        if c.get("not_before") is not None and abs(c["not_before"] - round(want, 3)) > 0.001:
            bad.append([c["n"], "not_before differs from the policy"])
        slack.append(round(c["t_dispatch"] - want, 3))
        if slack[-1] < -0.002:
            bad.append([c["n"], "dispatched before the previous call returned or before the minimum interval"])
        if "error" in c:
            continue
        lat = round(c["response_wall"] - c["dispatch_wall"], 3)
        if c["dispatch_wall"] > c["response_wall"] or c["latency_s"] != lat:
            bad.append([c["n"], "walls / latency inconsistent"])
        if c["t_video"] != c["stills"][-1]["t"] or c["t_available"] != round(t0 + c["response_wall"], 3) or \
                c["t_available"] < c["t_video"] + MIN_STILL_AGE_S - 0.001 - 1e-9:
            bad.append([c["n"], "t_video / t_available"])
        prev = c
    if rd is not None:
        rk = rc["race_key"]
        req = sorted(int(x.stem) for x in (Path(rd) / "requests" / rk).glob("*.json"))
        if req != [c.get("n") for c in calls]:
            bad.append([None, f"request files {req[:5]}... do not match the call log ({len(calls)} calls)"])
    return bad, slack


def spent_problems(rd, rk, calls, price):
    """Calls whose counted_usd differs from the spend re-derived from responses/<race>/<n>.attempts.json
    (counted_cost; a call that did not return: in_flight_cost)."""
    bad = []
    for c in calls:
        p = Path(rd) / "responses" / rk / f"{c['n']:03d}.attempts.json"
        if not p.is_file():
            bad.append([c["n"], "attempts log missing"])
            continue
        att = json.loads(p.read_text())
        if "error" in c:
            want = in_flight_cost(att["attempts_log"], price, c["worst_usd"])
        else:
            want = counted_cost({**att, "flagged": c["flagged"]}, price, c["worst_usd"])[0]
        if abs(want - c["counted_usd"]) > 1e-9:
            bad.append([c["n"], f"counted {c['counted_usd']} != re-derived {want}"])
    return bad


def recut(rc, src):
    """Sent stills re-cut from the MP4 with the recorded parameters: problems."""
    with tempfile.TemporaryDirectory(prefix="order-stream-verify-") as tmp:
        got = [(s["t"], s["src_frame"], s["sha256"]) for s in cut_stills(src, rc["cut"], tmp)]
    want = [(s["t"], s["src_frame"], s["sha256"]) for s in rc["grid"]]
    return [] if got == want else [f"re-cut grid differs ({len(got)} vs {len(want)} stills)"]


def cmd_verify(a):
    rd = Path(a.out).resolve()
    checks = []

    def check(name, ok, detail=None, warn=False):
        checks.append({"check": name, "status": "pass" if ok else "warn" if warn else "fail",
                       **({"detail": detail} if detail else {})})

    man, cfg = json.loads((rd / "manifest.json").read_text()), json.loads((rd / "config.json").read_text())
    missing, changed, extra = repro.check_files(rd, man["files"])
    check("files match manifest sha256", not missing and not changed, {"missing": missing[:10], "changed": changed[:10],
                                                                        "extra": extra[:10]})
    now = {f: repro.sha256_file(racecard.PROCESSED / f) for f in cfg["data_files"]}
    check("data files (racecard inputs) match their sha256 in config", now == cfg["data_files"],
          {"changed": sorted(f for f in now if now[f] != cfg["data_files"][f])})
    sums = repro.read_sums(rd / "code" / "SHA256SUMS")
    bad = [r for r, h in sums.items() if not (rd / "code" / r).exists() or repro.sha256_file(rd / "code" / r) != h]
    check("code snapshot matches its SHA256SUMS", bool(sums) and not bad, {"bad": bad})
    spent, n_recut = 0.0, 0
    for rk in cfg["races"]:
        rc = json.loads((rd / "races" / f"{rk}.json").read_text())
        calls = read_jsonl(rd / "calls" / f"{rk}.jsonl")
        prob, slack = causality(cfg, rc, calls, cfg["policy"]["min_interval_s"], rd)
        sl = sorted(slack)
        check(f"{rk}: causal stills, cadence, walls and t_available", not prob,
              {"calls": len(calls), "problems": prob[:10],
               "dispatch_slack_s_p50_max": [sl[len(sl) // 2], sl[-1]] if sl else None})
        late = [[c["n"], c["slack_s"]] for c in calls if c.get("slack_s", 0) > SLACK_WARN_S]
        check(f"{rk}: no dispatch more than {SLACK_WARN_S} s after the policy allowed it", not late,
              {"late": late[:10]} if late else None, warn=True)
        bad_cost = spent_problems(rd, rk, calls, cfg["prices_per_1M"])
        check(f"{rk}: counted spend re-derived from the attempts logs", not bad_cost, {"problems": bad_cost[:10]}
              if bad_cost else None)
        race = racecard.load_race(rk)
        check(f"{rk}: race card rebuilt from racecard equals the logged card", card_text(race) == rc["card"]
              and [int(r["no"]) for r in race["runners"]] == rc["field"])
        spent += sum(c.get("counted_usd", 0) for c in calls)
        if a.max_recut is None or n_recut < a.max_recut:
            src = Path(rc["source"]["path"])
            if not src.is_file() or repro.sha256_file(src) != rc["source"]["sha256"]:
                check(f"{rk}: stills re-cut from the source MP4 bit-exact", False,
                      {"source": "missing or sha256 differs"})
            else:
                r = recut(rc, src)
                check(f"{rk}: stills re-cut from the source MP4 bit-exact", not r, {"problems": r} if r else None)
            n_recut += 1
    limit = cfg["budget_usd"]
    check("counted spend within the budget", limit is None or spent <= limit + 1e-9,
          {"spent_usd": round(spent, 6), "budget_usd": limit})
    p = subprocess.run([sys.executable, "-I", "-B", str(rd / "code" / "order_stream.py"), "replay", str(rd)],
                       capture_output=True, text=True, cwd=rd / "code", timeout=1800)
    try:
        rep = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        rep = {"error": p.stderr[-600:]}
    check("requests rebuilt and replies re-parsed from the code snapshot give the logged requests and rows",
          p.returncode == 0, rep)
    result = "FAIL" if any(c["status"] == "fail" for c in checks) else "PASS"
    print(json.dumps({"run_dir": str(rd), "result": result, "checks": checks}, indent=1))
    return 0 if result == "PASS" else 1


# ------------------------------------------------------------------------------------------------------------ estimate
def eval_races():
    return sorted(p.stem for p in SHEETS_DIR.glob("*.json"))


def cmd_estimate(a):
    """Cost per race and for the 52 eval races at the run's prices: calls per race = window / max(latency,
    min_interval); prompt tokens from the mock request text (~4 chars per token) plus IMAGE_TOKENS_1080P per still;
    output tokens as a range (visible JSON only .. the max_tokens cap with reasoning)."""
    rd = Path(a.out).resolve()
    cfg = json.loads((rd / "config.json").read_text())
    pin, pout = cfg["prices_per_1M"]
    calls = [c for rk in cfg["races"] for c in read_jsonl(rd / "calls" / f"{rk}.jsonl") if "error" not in c]
    prompt_tok = sorted(c["est_prompt_tokens"] for c in calls)[len(calls) // 2] if calls else \
        est_prompt_tokens(card_text(racecard.load_race(cfg["races"][0])))
    lat = a.latency_s if a.latency_s is not None else \
        (sorted(c["latency_s"] for c in calls)[len(calls) // 2] if calls else 3.0)
    interval = max(lat, cfg["policy"]["min_interval_s"])
    out_lo, out_hi = 150, cfg["max_tokens"]
    windows = {}
    for rk in eval_races():
        race = racecard.load_race(rk)
        t0, t1 = video.race_window(race, cfg["policy"]["pre_s"], cfg["policy"]["post_s"])
        windows[rk] = t1 - t0
    per_call = [(prompt_tok * pin + o * pout) / 1e6 for o in (out_lo, out_hi)]
    n_calls = {rk: math.ceil(w / interval) for rk, w in windows.items()}
    total = sum(n_calls.values())
    rep = {"prices_per_1M": [pin, pout], "image_tokens_per_still": IMAGE_TOKENS_1080P, "stills_per_call": 3,
           "prompt_tokens_per_call": prompt_tok, "output_tokens_per_call": [out_lo, out_hi],
           "latency_s": lat, "interval_s": interval, "races": len(windows),
           "calls_per_race": {"mean": round(total / len(windows), 1), "min": min(n_calls.values()),
                              "max": max(n_calls.values())},
           "usd_per_call": [round(x, 6) for x in per_call],
           "usd_per_race_mean": [round(x * total / len(windows), 4) for x in per_call],
           "usd_52_races": [round(x * total, 3) for x in per_call],
           "mock_run": {"calls": len(calls), "rows": sum(c.get("row", False) for c in calls),
                        "races": cfg["races"]}}
    print(json.dumps(rep, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--race", action="append", required=True)
    r.add_argument("--mock", action="store_true")
    r.add_argument("--paid", action="store_true", help="required for a real (paid) run")
    r.add_argument("--budget-usd", type=float)
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("--provider-only", type=lambda s: [x for x in s.split(",") if x], default=list(DEFAULT_PROVIDER))
    r.add_argument("--reasoning-effort", default=DEFAULT_EFFORT, choices=llm.REASONING_EFFORTS)
    r.add_argument("--price-in", type=float)
    r.add_argument("--price-out", type=float)
    r.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    r.add_argument("--min-interval-s", type=float, default=MIN_INTERVAL_S)
    r.add_argument("--pre-s", type=float, default=PRE_S)
    r.add_argument("--post-s", type=float, default=POST_S)
    r.add_argument("--mock-latency-s", type=float, default=0.0)
    r.add_argument("--mock-jitter-s", type=float, default=0.0)
    r.add_argument("--save-media", action="store_true")
    r.add_argument("--allow-custom-base", action="store_true",
                   help="allow $OPENROUTER_API_BASE to redirect a paid run (e.g. a local gateway shim)")
    r.set_defaults(fn=cmd_run)
    v = sub.add_parser("verify")
    v.add_argument("out")
    v.add_argument("--max-recut", type=int)
    v.set_defaults(fn=cmd_verify)
    p = sub.add_parser("replay")
    p.add_argument("out")
    p.set_defaults(fn=cmd_replay)
    e = sub.add_parser("estimate")
    e.add_argument("out")
    e.add_argument("--latency-s", type=float)
    e.set_defaults(fn=cmd_estimate)
    a = ap.parse_args(argv)
    a.argv = list(sys.argv[1:] if argv is None else argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
