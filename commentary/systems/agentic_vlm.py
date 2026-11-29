"""B5: agentic VLM commentator with bounded tools.

Prior work it stands for: DVD Frame Inspect (2505.18079), VideoAgent (2403.10517), BCEA answer / abstain / acquire
(2606.16667). Each step the VLM gets the newest stills (as cut by the harness; masked condition = ticker blacked out),
the race card and its recent history; it may call tools in ONE round (several calls in that round allowed, at most
MAX_CALLS), then must answer JSON {commentary, confidence}.

Tools: crop_zoom(frame_index, box) = a region of one shown still enlarged ZOOM_SCALE x (ctx.crop); read_ticker(
frame_index) = the ticker band of one still (condition ticker only); get_order_stream() = the newest order-stream
reading available to this step, as text (stream jobs only); get_race_card() = the card text. No tool reads official
records: every result comes from ctx (frames, card, gated feed).

Variants (option `variant`): unbounded (default, primary) = the model line is always emitted, lag measured; deadline
(sensitivity) = a step that ends more than deadline_s after its chunk end says a fallback line (systems/fallback.py,
files read once at init: the user's low-confidence lines with the race phase estimated at the dispatch time first, then
race-level sheet lines (no runner is confirmed at precommit, so no participant line), then card lines without
participant lines when a sheet exists) instead of the model line. That line is precommitted before the step's first
call (ctx.precommit_fallback; text from the inventory, the dispatch time and history only; meta precommit_sheet_key,
and sheet_key once it is spoken) and emitted by chunk end + deadline_s (StepResult.emit_by). The rule is replay-safe:
late = dispatch delay + logged API latency > deadline_s. Crop and harness time are not counted (no ctx clock), so a
claim line may land up to ~0.9 s after the deadline (mock: p50 0.15 s); fallback lines are capped by emit_by.
Requests carry max_tokens = request_max_tokens (default 1024 per round: room for low-effort reasoning, the visible tool
calls and JSON need ~30-60 tokens; null = the backend default 512; added 2026-11-28); step meta counts rounds that
stopped at it (finish_reason "length": length_rounds, running length_rounds_total).
"""

import hashlib
import math
import sys
from pathlib import Path
from string import Template

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # commentary/ (llm, prompt, realtime, video, systems)
import llm
import prompt
import realtime
import video
from systems import base, fallback

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts" / "systems"
PROMPT_FILES = ("agentic_system.txt", "agentic_context.txt", "agentic_turn.txt")
VARIANTS = ("deadline", "unbounded")
DEADLINE_S = 3.0  # step end minus chunk end, replay clock
ZOOM_SCALE = 2
MAX_CALLS = 4  # tool calls honoured in the one round; later ones get a "not run" result
N_STILLS = 3  # newest stills sent per step (2-4)
MAX_HISTORY = 60  # history lines shown (run.py --max-history default)
REQUEST_MAX_TOKENS = 1024  # request max_tokens per round (reasoning included)
MIN_SIDE, MAX_SIDE = 0.02, 0.5  # crop_zoom box side, fraction of the frame (2x of a half frame = one full still)
FRAME_SIZE = (1920, 1080)  # used when a still's JPEG header cannot be read
TICKER_BOX = tuple(round(v / s, 6) for v, s in zip(video.TICKER_BAND, FRAME_SIZE * 2, strict=True))
SCHEMA = {"type": "object", "properties": {"commentary": {"type": "string"}, "confidence": {"type": "number"}},
          "required": ["commentary", "confidence"]}
FRAME_ARG = {"type": "integer", "description": "picture number as shown, 0 = oldest"}
TOOL_SPECS = {
    "crop_zoom": {"description": f"Zoom into a region of one picture: returns that region enlarged {ZOOM_SCALE}x. "
                                 "Use it to read saddle-cloth numbers, caps or silks.",
                  "parameters": {"type": "object", "properties": {
                      "frame_index": FRAME_ARG,
                      "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                              "description": "[x0, y0, x1, y1] as fractions of the picture width and height (0 to 1, "
                                             f"top-left origin); each side {MIN_SIDE} to {MAX_SIDE}"}},
                      "required": ["frame_index", "box"], "additionalProperties": False}},
    "read_ticker": {"description": f"The running-order band at the bottom of one picture, enlarged {ZOOM_SCALE}x.",
                    "parameters": {"type": "object", "properties": {"frame_index": FRAME_ARG},
                                   "required": ["frame_index"], "additionalProperties": False}},
    "get_order_stream": {"description": "The newest reading of an automatic running-order estimate made by software "
                                        "from the course cameras (first listed = leading; may be wrong).",
                         "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
    "get_race_card": {"description": "The race card: runners with saddle number, name and cap colour.",
                      "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
}


class ToolError(ValueError):
    """A tool call the system refuses; the message goes back to the model as the tool result."""


def offered_tools(condition, has_stream):
    """Tool names offered to the model: crop_zoom and get_race_card always, read_ticker only when the ticker is shown,
    get_order_stream only on jobs with a stream."""
    return [n for n in TOOL_SPECS if n in ("crop_zoom", "get_race_card")
            or (n == "read_ticker" and condition == "ticker") or (n == "get_order_stream" and has_stream)]


def card_has_odds(card):
    """The card carries win odds (absent with run.py --no-odds)."""
    return any("win_odds" in r for r in (card or {}).get("runners") or [])


CARD_ODDS_DESCRIPTION = "The race card: runners with saddle number, name, cap colour and win odds."


def tool_defs(names, odds=False):
    """OpenAI-style function definitions, in TOOL_SPECS order; the card tool names odds only when the card has them."""
    out = [{"type": "function", "function": {"name": n, **TOOL_SPECS[n]}} for n in TOOL_SPECS if n in names]
    for d in out:
        if odds and d["function"]["name"] == "get_race_card":
            d["function"]["description"] = CARD_ODDS_DESCRIPTION
    return out


def jpeg_size(data):
    """(width, height) from the first SOF marker of a JPEG, None if the header cannot be read."""
    if not isinstance(data, (bytes, bytearray)) or not data.startswith(b"\xff\xd8"):
        return None
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return None
        m = data[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m == 0x01 or 0xD0 <= m <= 0xD8:
            i += 2
            continue
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):
            if i + 9 > len(data):
                return None
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return None


def norm_box(box):
    """A model-given [x0, y0, x1, y1] (fractions) -> (box clamped into the frame, notes). A side above MAX_SIDE is
    shrunk around its centre; a side below MIN_SIDE or a malformed box raises ToolError."""
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box):
        raise ToolError("box must be [x0, y0, x1, y1]: four numbers from 0 to 1")
    x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in box)
    notes = [] if [x0, y0, x1, y1] == [float(v) for v in box] else ["box clamped to the picture"]
    if x1 - x0 < MIN_SIDE or y1 - y0 < MIN_SIDE:
        raise ToolError(f"box too small or inverted: need x0 < x1, y0 < y1 and each side at least {MIN_SIDE}")
    out = []
    for lo, hi in ((x0, x1), (y0, y1)):
        if hi - lo > MAX_SIDE:
            c = (lo + hi) / 2
            lo, hi = c - MAX_SIDE / 2, c + MAX_SIDE / 2
            notes.append(f"side shrunk to {MAX_SIDE} around its centre")
        out.append((lo, hi))
    (x0, x1), (y0, y1) = out
    return [round(v, 6) for v in (x0, y0, x1, y1)], notes


def to_pixels(box, size):
    """Fractional [x0, y0, x1, y1] -> pixel [x, y, w, h] covering it (floor of the start, ceil of the end)."""
    w, h = size
    x, y = math.floor(box[0] * w + 1e-9), math.floor(box[1] * h + 1e-9)
    return [x, y, min(w, math.ceil(box[2] * w - 1e-9)) - x, min(h, math.ceil(box[3] * h - 1e-9)) - y]


def pick_stills(frames, n):
    """The newest frames of the step, n of them spread over the window (the newest always kept)."""
    return [frames[i] for i in realtime.subsample(len(frames), n)]


def load_prompts(prompt_dir=PROMPT_DIR):
    """(templates, sha256 per file) of the B5 prompt set."""
    texts = {n: (Path(prompt_dir) / n).read_text(encoding="utf-8") for n in PROMPT_FILES}
    return ([Template(texts[n]) for n in PROMPT_FILES],
            {n: hashlib.sha256(t.encode("utf-8")).hexdigest() for n, t in texts.items()})


def word_cap(window):
    """Words asked for per step, as in the vlm prompts (prompt.WORDS_PER_S over the window, at least 4)."""
    return max(4, round(prompt.WORDS_PER_S * (window[1] - window[0])))


def fallback_pick(card, history, cap, phase=None, user_lines=(), sheet=None):
    """(line dict, source) from the inventory (systems/fallback.py: user lines, sheet lines, then the card lines): the
    first line not already said (history texts) that fits the word cap, phase-preferred (fallback.Inventory.next). No
    runner is confirmed at precommit (no state), so sheet lines are race-level only. Chosen from ctx alone, so
    concurrent steps replay the same way."""
    inv = fallback.Inventory(card, user_lines=user_lines, sheet=sheet)
    said = {text for _, text, _ in history}
    inv.used = [x["id"] for x in inv.lines if x["text"] in said]
    item = inv.next(max_words=cap, phase=phase, confirmed=())
    return (item, f"inventory:{item['id']}") if item else (None, "inventory_empty")


def reply_line(res):
    """(commentary, confidence) of the final reply; a truncated JSON reply keeps the complete string value."""
    if isinstance(res.data, dict) and isinstance(res.data.get("commentary"), str):
        text = res.data["commentary"].strip()
    else:
        text, _ = llm.parse_commentary(res.text)
    return text, llm.parse_confidence(res.text)


class System(base.System):
    """B5 agentic VLM. Options (--sys-opt): variant unbounded | deadline; n_stills 2-4; deadline_s; max_calls per tool
    round; stream true = get_order_stream offered and ctx.feed requested (else no feed reaches B5)."""

    uses_llm = True
    needs_frames = True
    needs_feed = False
    prompt_files = PROMPT_FILES
    default_params = {"variant": "unbounded", "n_stills": N_STILLS, "deadline_s": DEADLINE_S, "max_calls": MAX_CALLS,
                      "stream": False, "request_max_tokens": REQUEST_MAX_TOKENS}
    # per call, upper bound: 2 calls (one tool round); the answer round re-sends the stills plus up to MAX_CALLS crops
    est_per_step = {"calls": 2, "images": N_STILLS + MAX_CALLS, "prompt_chars": 7000, "out_tokens": 150}

    def __init__(self, params=None):
        super().__init__(params)
        p = self.params
        if p["variant"] not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {p['variant']!r}")
        if not isinstance(p["n_stills"], int) or isinstance(p["n_stills"], bool) or not 2 <= p["n_stills"] <= 4:
            raise ValueError("n_stills must be an integer from 2 to 4")
        if not isinstance(p["max_calls"], int) or isinstance(p["max_calls"], bool) or p["max_calls"] < 1:
            raise ValueError("max_calls must be an integer >= 1")
        if isinstance(p["deadline_s"], bool) or not isinstance(p["deadline_s"], (int, float)) or p["deadline_s"] <= 0:
            raise ValueError("deadline_s must be a number > 0")
        if not isinstance(p["stream"], bool):
            raise ValueError("stream must be true or false")
        mt = p["request_max_tokens"]
        if mt is not None and (isinstance(mt, bool) or not isinstance(mt, int) or mt < 1):
            raise ValueError("request_max_tokens must be an integer >= 1 or null")
        self.needs_feed = p["stream"]  # instance attribute: the harness reads it after construction
        self.est_per_step = {**self.est_per_step, "images": p["n_stills"] + p["max_calls"]}
        self.templates, self.prompt_sha256 = load_prompts()
        self.user = fallback.load_user_file()  # None: card-only PROVISIONAL inventory
        if self.user is not None:  # hashed into config.json and kept in the run snapshot (replay reads that copy)
            self.prompt_files = tuple(self.prompt_files) + (fallback.USER_LINES_NAME,)
        self.sheets = fallback.load_sheets()  # None: no confirmed-information sheet lines
        if self.sheets is not None:  # hashed and snapshotted like the user file
            self.prompt_files = tuple(self.prompt_files) + (fallback.SHEETS_NAME,)
        self.rows = {}  # (race_key, condition) -> {n_step: feed rows of that step}
        self.n_length = {}  # (race_key, condition) -> rounds stopped at max_tokens so far in the job

    def latest_row(self, ctx):
        """Newest stream reading available to this step: ctx.feed of this and earlier steps (stored per step index, so
        steps finishing out of order still see only rows gated at or before their own dispatch)."""
        seen = self.rows.setdefault((ctx.race.race_key, ctx.condition), {})
        seen[ctx.n_step] = list(ctx.feed)
        rows = [r for n, rs in seen.items() if n <= ctx.n_step for r in rs]
        return max(rows, key=lambda r: r["t_video"]) if rows else None

    def prompts(self, ctx, stills, cap):
        """(system, context, turn) of the step."""
        sys_t, ctx_t, turn_t = self.templates
        start = ctx.race.start_offset_s
        said = [(t - start, x) for t, x, _ in ctx.history]
        a, b = ctx.window
        return (sys_t.substitute(max_words=cap, max_calls=self.params["max_calls"]),
                ctx_t.substitute(race_card=ctx.race.card_text, history=prompt.history_text(said, MAX_HISTORY)),
                turn_t.substitute(n_frames=len(stills), last=len(stills) - 1,
                                  frame_times=", ".join(prompt.race_clock(f.t_video - start) for f in stills),
                                  t_from=prompt.race_clock(a - start), t_to=prompt.race_clock(b - start),
                                  dur=f"{b - a:.1f}"))

    def run_tool(self, ctx, name, args, stills, row):
        """(ToolResult | str, record) of one tool call; ToolError for bad arguments."""
        if name in ("crop_zoom", "read_ticker"):
            i = args.get("frame_index")
            if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(stills):
                raise ToolError(f"frame_index must be an integer from 0 to {len(stills) - 1}")
            size = jpeg_size(stills[i].jpeg) or FRAME_SIZE
            box, notes = norm_box(args.get("box")) if name == "crop_zoom" else (list(TICKER_BOX), [])
            px = to_pixels(box, size)
            img = ctx.crop(stills[i].jpeg, px, ZOOM_SCALE)
            what = f"region {box}" if name == "crop_zoom" else "the running-order band"
            text = f"Picture {i}, {what} enlarged {ZOOM_SCALE}x." + (f" Note: {'; '.join(notes)}." if notes else "")
            return base.ToolResult(text, (img,)), {"frame_index": i, "t_video": stills[i].t_video, "box": box,
                                                   "box_px": px, "size": list(size), "scale": ZOOM_SCALE,
                                                   "notes": notes, "image_sha256": base.sha256_bytes(img)}
        if name == "get_order_stream":
            if row is None:
                return "No reading yet.", {"row_t_video": None}
            return ctx.feed_text([row]), {"row_t_video": row["t_video"]}
        if name == "get_race_card":
            return ctx.race.card_text, {}
        raise ToolError(f"no tool named {name!r}")

    def step(self, ctx):
        p = self.params
        a, b = ctx.window
        cap = word_cap(ctx.window)
        behind = round(ctx.t_dispatch - b, 3)  # dispatch delay after the window end (0 when dispatched on time)
        deadline = p["variant"] == "deadline"
        stream = bool(getattr(ctx, "has_stream", False))  # the job reads an order stream (--sys-opt stream=true)
        row = self.latest_row(ctx) if stream else None
        stills = pick_stills(list(ctx.frames), p["n_stills"])
        offered = offered_tools(ctx.condition, stream)
        meta = {"variant": p["variant"], "word_cap": cap, "stills_t": [f.t_video for f in stills],
                "tools_offered": offered, "dispatch_behind_s": behind, "request_max_tokens": p["request_max_tokens"],
                "deadline_s": p["deadline_s"] if deadline else None}

        def finish(lines, emit_by=None, **extra):
            meta.update(extra)
            meta["emitted"] = [x.kind for x in lines]
            if meta.get("precommit_sheet_key") and "fallback" in meta["emitted"]:  # the precommitted line went out
                meta["sheet_key"] = meta["precommit_sheet_key"]
            job = (ctx.race.race_key, ctx.condition)
            self.n_length[job] = (0 if ctx.n_step == 0 else self.n_length.get(job, 0)) + meta.setdefault(
                "length_rounds", 0)
            meta["length_rounds_total"] = self.n_length[job]
            return base.StepResult(lines=lines, meta=meta, emit_by=emit_by)

        def precommit():
            """Deadline variant: the fallback line fixed before the first ctx.call (card + history only), so the
            harness may speak it at emit_by while the call is still out."""
            user = fallback.user_lines_for(self.user, ctx.race.race_key)
            sheet = fallback.sheet_for(self.sheets, ctx.race.race_key)
            info = {**fallback.phase_info(ctx.race, ctx.t_dispatch),
                    **fallback.inventory_status(self.user, user, sheet)}
            item, src = fallback_pick(ctx.race.card, ctx.history, cap, info["phase"], user, sheet)
            meta.update(fallback_source=src, fallback=info)
            if src.startswith("inventory:sheet:"):  # sheet_key only once the line is spoken (finish)
                meta["precommit_sheet_key"] = src[len("inventory:sheet:"):]
            return ctx.precommit_fallback(base.Line(item["text"], kind="fallback")) if item else None

        def counts(calls=(), rounds=0, hit=False):
            by_tool = {}
            for c in calls:
                by_tool[c["name"]] = by_tool.get(c["name"], 0) + 1
            return {"tool_calls": len(calls), "tools_run": sum(c["status"] == "ok" for c in calls), "by_tool": by_tool,
                    "rounds": rounds, "deadline_hit": int(hit)}

        if not stills:
            return finish([], skipped="no frames", deadline_hit=False, counts=counts())
        pre = precommit() if deadline else None
        late = [pre] if pre is not None else []
        if deadline and behind > p["deadline_s"]:  # already past the deadline at dispatch: no call, speak now
            return finish(late, emit_by=ctx.t_dispatch if late else None, skipped="dispatched after the deadline",
                          deadline_hit=True, counts=counts(hit=True))
        calls = []

        def on_tool(name, args):
            rec = {"i": len(calls), "name": name, "args": args}
            calls.append(rec)
            if rec["i"] >= p["max_calls"]:
                rec["status"] = "not_run"
                return f"Not run: at most {p['max_calls']} tool calls per piece."
            if name not in offered:
                rec["status"] = "refused"
                return f"Error: no tool named {name!r} for this piece."
            try:
                out, info = self.run_tool(ctx, name, args, stills, row)
            except ToolError as e:
                rec.update(status="error", error=str(e))
                return f"Error: {e}."
            rec.update(status="ok", **info)
            return out

        system, context, turn = self.prompts(ctx, stills, cap)
        res = ctx.call(system, turn, images=[f.jpeg for f in stills], schema=SCHEMA,
                       tools=tool_defs(offered, card_has_odds(ctx.race.card)),
                       on_tool=on_tool, max_rounds=1, tag="agentic", context=context,
                       max_tokens=p["request_max_tokens"])
        text, conf = reply_line(res)
        elapsed = round(behind + res.latency_s, 3)  # replay-identical: logged latency, not the wall clock
        hit = deadline and elapsed > p["deadline_s"]
        meta.update(tool_calls=calls, rounds=len(res.rounds), round_latency_s=[r.get("latency_s") for r in res.rounds],
                    latency_s=res.latency_s, elapsed_s=elapsed, deadline_hit=hit, json_ok=res.json_ok,
                    flagged=res.flagged, model_text=text, confidence=conf,
                    tool_calls_ignored=any(r.get("tool_calls_ignored") for r in res.rounds),
                    length_rounds=sum(str(r.get("finish_reason")).lower() in ("length", "max_tokens")
                                      for r in res.rounds),
                    counts=counts(calls, len(res.rounds), hit))
        if hit:  # the precommitted fallback goes out by chunk end + deadline_s
            return finish(late, emit_by=round(b + p["deadline_s"], 3) if late else None)
        return finish([base.Line(text, kind="claim", confidence=conf)] if text else [])
