"""Harness contract v1 for baseline systems (run.py mode `sys:<name>`; notes/baselines_plan.md).

A plugin is commentary/systems/<name>.py defining `System`, a subclass of base.System. The run loop builds a Ctx at
each dispatch (video-clock time t_dispatch) and calls System.step(ctx) -> StepResult. Lines are written with the
existing line schema plus `kind` and optional `state` / `confidence`; `wait` lines go to calls/ only.

Rules for plugins
- Deterministic given the ctx and the plugin's own state: no wall clock, no unseeded randomness, no network, no
  official records (the feed and the card come from ctx). `run.py verify` replays every step from the logged replies
  with the run's code snapshot and requires the same requests and lines.
- Every LLM exchange goes through ctx.call (logging, cost, budget, flag handling). Prompt files live in
  prompts/systems/ (snapshotted with the code).
- Options come from `run.py run --sys-opt key=value` (JSON value, else string) as System(params); unknown keys are
  refused (default_params lists the accepted ones).

Message format used by ctx.call (backend-neutral; images are raw JPEG bytes, the backend encodes them):
  system: {"role": "system", "content": str}
  user:   {"role": "user", "content": [{"type": "text", "text": str} | {"type": "image", "data": bytes}, ...]}
  assistant with tools: {"role": "assistant", "content": str | None, "tool_calls": [{"id", "type": "function",
          "function": {"name", "arguments": JSON string}}]}
  tool:   {"role": "tool", "tool_call_id": str, "content": str}
Tool rounds (run_exchange): the model is asked; if it requests tools and fewer than max_rounds tool rounds have run,
every requested call is passed to on_tool(name, args) in order, the results are appended (images a tool returns go in
one user message right after the tool messages), and the model is asked again. The request after the last allowed
tool round carries tool_choice "none". Each request is one round, logged and charged on its own.
"""

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

KINDS = ("claim", "fallback", "colour", "wait")
EMITTED_KINDS = ("claim", "fallback", "colour")  # wait lines are logged in calls/ only
CAPPABLE_KINDS = ("fallback", "colour")  # emitted at min(step emission, StepResult.emit_by)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


@dataclass(frozen=True)
class Frame:
    """One still the harness cut (masked when the condition is masked). t_video on the video clock."""
    t_video: float
    jpeg: bytes = field(repr=False)
    sha256: str
    chunk: int | None = None  # schedule chunk it was cut for
    src_frame: int | None = None  # source frame index (60 fps source)


@dataclass(frozen=True)
class RaceView:
    """Pre-race facts only. card: racecard.load_race fields without results (date, race_no, distance_m, class,
    weather, going, moisture_pct, post_time, runners [{no, name, sex, age, weight_kg, win_odds (absent with
    --no-odds), cap}]); card_text: the card text every system gets (racecard.race_card)."""
    race_key: str
    card: dict
    card_text: str
    start_offset_s: float  # official start on the video clock
    window: tuple  # (t0, None): job start on the video clock; the end (winner time + post_s) is not shown
    field: tuple  # saddle numbers on the card


@dataclass
class Line:
    text: str
    kind: str = "claim"  # claim | fallback | colour | wait
    confidence: float | None = None
    state: dict | None = None  # {"order": [saddle numbers front to back], "probs": {...}} (optional)

    def to_dict(self):
        if self.kind not in KINDS:
            raise ValueError(f"line kind {self.kind!r} not in {KINDS}")
        if not isinstance(self.text, str):
            raise TypeError("line text must be a str")
        return {"text": self.text, "kind": self.kind,
                **({"confidence": self.confidence} if self.confidence is not None else {}),
                **({"state": self.state} if self.state is not None else {})}


@dataclass
class StepResult:
    """lines: in speaking order. next_dispatch_at: video-clock time before which the next step is not dispatched;
    hold_s: seconds after this step's emission before the next dispatch (e.g. the time to speak the line). Policy
    `dynamic` dispatches the next step at max(next chunk boundary, next_dispatch_at, emission + hold_s); other
    policies ignore both. emit_by: video-clock time (>= t_dispatch) by which this step's PRECOMMITTED fallback /
    colour lines are spoken (ctx.precommit_fallback(line) before the step's first ctx.call, the same Line returned in
    lines): they go out at min(step emission, emit_by), flagged emit_capped; other lines keep the step emission; the
    next dispatch still waits for the step to return. meta: logged with the step (JSON-serialisable)."""
    lines: list = field(default_factory=list)
    next_dispatch_at: float | None = None
    hold_s: float | None = None
    meta: dict = field(default_factory=dict)
    emit_by: float | None = None


@dataclass(frozen=True)
class ToolResult:
    """What on_tool returns when the result has images (a plain str is also accepted)."""
    text: str
    images: tuple = ()  # JPEG bytes, e.g. from ctx.crop


@dataclass
class CallResult:
    text: str  # final reply text ("" when flagged)
    data: Any = None  # parsed JSON of the final reply when a schema was given and it parsed, else None
    json_ok: bool | None = None  # None when no schema was given
    flagged: bool = False  # every try of a round flagged by the provider's classifier (no reply)
    rounds: list = field(default_factory=list)  # per round: text, tool_calls, tool_results, finish_reason, cost...
    cost_usd: float = 0.0
    latency_s: float = 0.0
    record: dict = field(default_factory=dict)  # the exchange as logged in calls/ (real ctx)


class Ctx(Protocol):
    race: RaceView
    condition: str  # "ticker" | "masked"
    step: int  # schedule index of the newest chunk shown (request / response files are named after it)
    n_step: int  # 0-based count of steps before this one in the job
    t_dispatch: float  # video clock
    window: tuple  # (a, b): video shown by this step, a = previous step's b (job start for the first)
    frames: list  # Frame list of this step's window, oldest first (all cut frames; the plugin picks)
    feed: list  # order-stream rows (dicts) gated at t_dispatch, not shown to an earlier step; [] without a stream
    has_stream: bool  # the job reads an order stream (feed may still be [] when no row is new)
    history: list  # [(t_video, text, kind)] lines already emitted (no wait lines), emission order
    params: dict

    def all_frames(self, since_t=None) -> list: ...  # frames shown so far with t_video > since_t (None: all)

    def feed_text(self, rows=None) -> str: ...  # prompt.feed_text of rows (default ctx.feed)

    def call(self, system, turn, images=(), schema=None, tools=None, on_tool=None, max_rounds=1, tag="",
             context="", max_tokens=None) -> CallResult: ...

    def crop(self, jpeg, box, scale=1.0) -> bytes: ...  # box [x, y, w, h] pixels; deterministic ffmpeg crop

    def precommit_fallback(self, line) -> "Line": ...  # before the first call: may go out at StepResult.emit_by


class System:
    """Base class. Subclasses set the class attributes and implement step(ctx). run.py reads uses_llm, needs_frames,
    needs_feed and prompt_files from the instance (after --sys-opt), so __init__ may set them per option."""
    name = ""  # set by systems.load to the module name
    uses_llm = True  # False: no backend calls (floor, oracle template); verify re-runs it from the inputs
    needs_frames = True  # False: no video is cut (no media in the run)
    needs_feed = False  # True: ctx.feed carries the order stream (--stream, else the official-checkpoint stub)
    prompt_files = ()  # file names under prompts/systems/ (hashed into config.json)
    default_params = {}  # accepted --sys-opt keys and their defaults
    # run.py estimate / realtime_matrix budget fit: LLM requests per step, images per request, prompt chars, output
    # tokens. Steps: one per chunk end (upper bound), except --realtime dynamic: window / max(chunk_s, latency_s +
    # hold_s), with latency_s the assumed median step latency and hold_s the assumed mean hold per step
    est_per_step = {"calls": 1, "images": 2, "prompt_chars": 4000, "out_tokens": 120, "latency_s": 3.0, "hold_s": 0.0}

    def __init__(self, params=None):
        params = dict(params or {})
        unknown = sorted(set(params) - set(self.default_params))
        if unknown:
            raise ValueError(f"unknown option(s) for system {self.name or type(self).__name__}: {unknown}; "
                             f"accepted: {sorted(self.default_params)}")
        self.params = {**self.default_params, **params}

    def step(self, ctx) -> StepResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------------------------------
# shared exchange logic (real ctx in run.py and FakeCtx use the same loop)

def user_message(context, images, turn):
    """User content: context text (if any), the images, the turn text (if any)."""
    parts = ([{"type": "text", "text": context}] if context else []) + \
        [{"type": "image", "data": bytes(b)} for b in images] + ([{"type": "text", "text": turn}] if turn else [])
    if not parts:
        raise ValueError("ctx.call needs some text or images")
    return {"role": "user", "content": parts}


def parse_args_json(s):
    """(args dict, ok) of a tool call's JSON argument string."""
    try:
        v = json.loads(s or "{}")
        return (v, True) if isinstance(v, dict) else ({"_raw": s}, False)
    except ValueError:
        return {"_raw": s}, False


def run_exchange(send, system, context, turn, images=(), schema=None, tools=None, on_tool=None, max_rounds=1,
                 max_tokens=None):
    """One ctx.call: rounds of send(messages, tools, tool_choice, schema, max_tokens, round_no) -> reply dict
    {"text", "tool_calls": [{"id", "name", "arguments"}], "flagged", ...extra logged keys}. Returns CallResult
    without record (the caller adds it). on_tool(name, args) -> str | ToolResult."""
    if tools and on_tool is None:
        raise ValueError("tools need on_tool")
    if max_rounds < 0:
        raise ValueError("max_rounds must be >= 0")
    messages = [{"role": "system", "content": system}, user_message(context, images, turn)]
    rounds, n_tool_rounds = [], 0
    while True:
        choice = None if not tools else ("none" if n_tool_rounds >= max_rounds else "auto")
        reply = send(messages, tools or None, choice, schema, max_tokens, len(rounds))
        rec = {"round": len(rounds), "tool_choice": choice, **{k: v for k, v in reply.items() if k != "message"}}
        rounds.append(rec)
        calls = reply.get("tool_calls") or []
        if reply.get("flagged") or not calls or not tools or n_tool_rounds >= max_rounds:
            if calls and tools:
                rec["tool_calls_ignored"] = True  # asked for tools after the last allowed round
            break
        n_tool_rounds += 1
        messages.append({"role": "assistant", "content": reply.get("text") or None,
                         "tool_calls": [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                                        for c in calls]})
        results, extra_images = [], []
        for c in calls:
            args, ok = parse_args_json(c["arguments"])
            out = on_tool(c["name"], args)
            res = out if isinstance(out, ToolResult) else ToolResult(str(out))
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": res.text})
            results.append({"id": c["id"], "name": c["name"], "args": args, "args_ok": ok, "text": res.text,
                            "images_sha256": [sha256_bytes(b) for b in res.images]})
            extra_images += [(c, b) for b in res.images]
        if extra_images:
            names = ", ".join(sorted({f"{c['name']} ({c['id']})" for c, _ in extra_images}))
            messages.append({"role": "user", "content": [{"type": "text", "text": f"Images returned by {names}:"}] +
                             [{"type": "image", "data": b} for _, b in extra_images]})
        rec["tool_results"] = results
    final = rounds[-1]
    text = "" if final.get("flagged") else (final.get("text") or "")
    data, ok = None, None
    if schema is not None and not final.get("flagged"):
        try:
            data, ok = json.loads(text), True
        except ValueError:
            data, ok = None, False
    return CallResult(text=text, data=data, json_ok=ok, flagged=bool(final.get("flagged")), rounds=rounds,
                      cost_usd=round(sum(r.get("cost_usd") or 0.0 for r in rounds), 6),
                      latency_s=round(sum(r.get("latency_s") or 0.0 for r in rounds), 3))


def crop_jpeg(jpeg, box, scale=1.0, quality=3, ffmpeg=None):
    """Crop box [x, y, w, h] (pixels, top-left origin) of a JPEG and scale it by `scale` (bicubic), as a JPEG at ffmpeg
    -q:v quality. Bit-exact for the same ffmpeg build (one thread, bitexact flags), so verify can re-crop."""
    import imageio_ffmpeg
    x, y, w, h = (int(v) for v in box)
    if w <= 0 or h <= 0 or x < 0 or y < 0 or scale <= 0:
        raise ValueError(f"bad crop box {box} / scale {scale}")
    ow, oh = max(2, round(w * scale) // 2 * 2), max(2, round(h * scale) // 2 * 2)
    cmd = [ffmpeg or imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostats", "-nostdin", "-loglevel", "error",
           "-sws_flags", "bicubic+bitexact+accurate_rnd", "-f", "image2pipe", "-c:v", "mjpeg", "-i", "pipe:0",
           "-vf", f"crop={w}:{h}:{x}:{y},scale={ow}:{oh}", "-frames:v", "1", "-fflags", "+bitexact",
           "-flags:v", "+bitexact", "-map_metadata", "-1", "-threads", "1", "-q:v", str(quality),
           "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"]
    p = subprocess.run(cmd, input=jpeg, capture_output=True, check=False)
    if p.returncode != 0 or not p.stdout:
        raise RuntimeError(f"crop failed: {p.stderr.decode('utf-8', 'replace')[-500:]}")
    return p.stdout


# ---------------------------------------------------------------------------------------------------------------------
# unit-test double

def fake_frame(t_video, tag="", chunk=None):
    """A Frame with placeholder bytes (not a decodable JPEG)."""
    data = f"fake-jpeg:{t_video:.3f}:{tag}".encode()
    return Frame(t_video=t_video, jpeg=data, sha256=sha256_bytes(data), chunk=chunk)


def fake_race(field=(1, 2, 3, 4, 5), race_key="T-20261107-04", start_offset_s=10.0, window=(7.5, None)):
    runners = [{"no": n, "name": f"Horse {n}", "sex": "gelding", "age": 4, "weight_kg": "55", "win_odds": "5.0",
                "cap": "white"} for n in field]
    card = {"race_key": race_key, "date": "20261107", "race_no": 4, "distance_m": 1200, "class": "Class 4",
            "weather": "Sunny", "going": "Good", "moisture_pct": 7, "post_time": "12:00", "runners": runners}
    text = "\n".join(f"{r['no']} | {r['name']} | {r['cap']}" for r in runners)
    return RaceView(race_key=race_key, card=card, card_text=text, start_offset_s=start_offset_s, window=window,
                    field=tuple(field))


class FakeCtx:
    """Ctx for unit tests. replies: scripted model replies consumed one per round, each
    - a str: the reply text (no tool calls);
    - a dict {"text": str, "tool_calls": [{"name", "arguments": dict | JSON str, "id"?}], "flagged": bool};
    - a callable(request) -> str | dict, request = {"messages", "tools", "tool_choice", "schema", "max_tokens",
      "round", "tag"}.
    Every round's request is kept in self.requests; every ctx.call in self.calls (CallResult). crop: real ffmpeg crop
    when real_crop, else deterministic placeholder bytes."""

    def __init__(self, race=None, condition="ticker", frames=(), feed=(), history=(), t_dispatch=10.0, step=0,
                 n_step=0, window=None, params=None, replies=(), all_frames=None, real_crop=False,
                 start_offset_s=None, has_stream=None):
        self.race = race or fake_race()
        self.has_stream = bool(feed) if has_stream is None else has_stream
        self.condition, self.step, self.n_step, self.t_dispatch = condition, step, n_step, t_dispatch
        self.frames, self.feed, self.history = list(frames), list(feed), list(history)
        self.window = window or ((self.frames[0].t_video, t_dispatch) if self.frames else (t_dispatch, t_dispatch))
        self.params = dict(params or {})
        self._all = list(all_frames) if all_frames is not None else list(self.frames)
        self.replies, self.requests, self.calls, self.crops = list(replies), [], [], []
        self.real_crop, self.precommitted = real_crop, []

    def all_frames(self, since_t=None):
        return [f for f in self._all if since_t is None or f.t_video > since_t]

    def feed_text(self, rows=None):
        import prompt  # commentary/ on sys.path (run.py and tests put it there)
        return prompt.feed_text(self.feed if rows is None else rows, self.race.start_offset_s)

    def call(self, system, turn, images=(), schema=None, tools=None, on_tool=None, max_rounds=1, tag="", context="",
             max_tokens=None):
        def send(messages, tools_, choice, schema_, max_tokens_, rnd):
            req = {"messages": [dict(m) for m in messages], "tools": tools_, "tool_choice": choice, "schema": schema_,
                   "max_tokens": max_tokens_, "round": rnd, "tag": tag}
            self.requests.append(req)
            if not self.replies:
                raise AssertionError(f"FakeCtx: no scripted reply left (call tag {tag!r}, round {rnd})")
            r = self.replies.pop(0)
            r = r(req) if callable(r) else r
            if isinstance(r, str):
                r = {"text": r}
            calls = [{"id": c.get("id") or f"call_{len(self.requests)}_{i}", "name": c["name"],
                      "arguments": c["arguments"] if isinstance(c.get("arguments"), str)
                      else json.dumps(c.get("arguments") or {})} for i, c in enumerate(r.get("tool_calls") or [])]
            return {"text": r.get("text") or "", "tool_calls": calls, "flagged": bool(r.get("flagged")),
                    "finish_reason": "tool_calls" if calls else "stop", "cost_usd": 0.0, "latency_s": 0.0}

        res = run_exchange(send, system, context, turn, images, schema, tools, on_tool, max_rounds, max_tokens)
        res.record = {"tag": tag, "n_rounds": len(res.rounds)}
        self.calls.append(res)
        return res

    def precommit_fallback(self, line):
        if self.calls or self.requests:
            raise RuntimeError("precommit_fallback after the step's first ctx.call")
        d = line.to_dict()
        if d["kind"] not in CAPPABLE_KINDS:
            raise ValueError(f"only {CAPPABLE_KINDS} lines can be precommitted, not {d['kind']}")
        self.precommitted.append(d)
        return line

    def crop(self, jpeg, box, scale=1.0):
        out = crop_jpeg(jpeg, box, scale) if self.real_crop else \
            f"fake-crop:{sha256_bytes(jpeg)}:{list(box)}:{scale}".encode()
        self.crops.append({"of": sha256_bytes(jpeg), "box": list(box), "scale": scale, "sha256": sha256_bytes(out)})
        return out
