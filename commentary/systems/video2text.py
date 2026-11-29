"""B1: pause-aware VLM prompting, our reimplementation of Video2Text (Afzal et al., LREC 2026, arXiv:2603.02655).

Variants (option `variant`):
- realtime (paper "Realtime", dynamic-interval decoding, Sec. 3.2.2): an init call at the first step (Table 8 prompt,
  "one sentence"), then a decoding call per step (Table 9 prompt) with the previous utterances as history lines
  "utterance generated at {t} seconds from the start: {u}" (t = emission time from the start of the job's window).
  After a spoken line the next call waits words / words_per_s seconds from its emission (StepResult.hold_s; run with
  --realtime dynamic); after <WAIT> the next call goes at the next chunk boundary ("immediately").
- feedback (paper "Feedback", fixed interval, Sec. 3.2.1): the same prompts at every step, history = the previous
  utterances one per line; run offline with --chunk-s 2.0 (the paper's 2 s step).
Each call sends n_frames stills evenly spaced over the frames shown since the previous call (the newest always kept).
A reply containing "<WAIT>" / "WAIT" (case-sensitive) is a wait line; an empty reply counts as a wait (meta.empty,
with the finish_reason, e.g. "length" when max_tokens cut it). When force_after_s (20) or more of video have passed
since the last spoken line (or since the first step), the call uses the force prompt (no WAIT rule). The paper's
max_tokens 50 (init 150) is a VISIBLE cap enforced here (cap_visible: the reply is cut after 50 / 150 tokens,
approximated by word and punctuation pieces, roughly 55-65 real tokens, before the WAIT test); the request's max_tokens
is request_max_tokens (default 1024; null = the backend default), so reasoning tokens cannot starve the visible
reply. Spoken text is then cut after its last '.' (kept whole when it has none). In the realtime variant every non-init
call (feedback and force prompts) ends with REALTIME_CLOSING, our rewording of the paper code's realtime closing
instruction (one sentence, no repeats, new commentary only on a clear change, else <WAIT>; force calls keep <WAIT> as
in the code);
the init call and the feedback variant have none, as in the code. Prompt sources and the wording changes:
prompts/systems/video2text_SOURCE.txt.
The reasoning effort stays a run option (run.py --reasoning-effort; the shared backbone runs at low, the paper's
gpt-4.1 did not reason): reasoning tokens count against the request max_tokens, hence request_max_tokens >> 50.
Every deviation from the paper / recipe is listed in DEVIATIONS (logged in each step's meta on the first step).
"""

import re
from pathlib import Path
from string import Template

from .base import Line, StepResult, System as Base

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts" / "systems"
FILES = {"init": "video2text_init.txt", "feedback": "video2text_feedback.txt", "force": "video2text_force.txt",
         "turn": "video2text_turn.txt"}
VARIANTS = ("realtime", "feedback")
# Realtime closing instruction: the behaviour of the paper code's realtime closing line (anum94/Video2Text main.py:469
# @9503473: one-sentence commentary, avoid repeating earlier commentary, new commentary only on a clear change, else
# <WAIT>), reworded; the repository has no licence, so none of its text is copied. Appended after the feedback and the
# force prompts of the realtime variant (the code appends it after both, so force calls still offer <WAIT>).
REALTIME_CLOSING = ("If there is a clear new development, give one sentence of new commentary that does not repeat "
                    "earlier commentary; otherwise reply <WAIT>.")
DEVIATIONS = [
    "backbone = the run's OpenRouter model, not gpt-4.1",
    "prompt: 'car racing games' -> 'horse racing' (singular: 'an ongoing horse race'), 'players ... cars' -> 'horses "
    "... jockeys', 'game' -> 'race' (the paper adapts its prompts per dataset, Tables 8-9); race card block appended",
    "realtime closing instruction: reworded from the paper code's realtime closing line (no licence, no text copied); "
    "added 2026-11-25, earlier runs have none",
    "turn line after the frames (frame count and times, 'Reply with the commentary text only') is ours; the feedback "
    "variant keeps ', or <WAIT>' in it on feedback prompts",
    "init max_tokens 150 (paper code: 100 in the realtime variant, 150 in feedback); spoken text is cut at the last "
    "'.' either way",
    "after <WAIT> the next call goes at the next chunk boundary (chunk_s, default 2.5 s), not at once",
    "WAIT test on feedback prompts runs on the raw reply, on init / force prompts after the '.' cut (paper code: after "
    "the cut on every call), so 'Nothing new. <WAIT>' is a wait on a feedback call but spoken as 'Nothing new.' on a "
    "force call",
    "frames: stills cut by the harness (1920x1080 JPEG), n_frames picked from the frames since the previous call; "
    "frames become available at chunk ends (chunk_s granularity)",
    "WAIT test is case-sensitive ('WAIT' in reply) in both variants (paper code: realtime drops any line with "
    "lower-case 'wait')",
    "no skip_frames (paper code starts decoding 10 s in): skip_s option, default 0",
    "prompt text goes in the system message; the frames and a closing line in the user message",
    "reply without '.' is kept whole (cut at the last '.' otherwise)",
    "force rule by video time: >= 20 s since the last spoken line (paper code: int(20 / step) consecutive WAITs at a "
    "fixed step, i.e. 20 s at its 2 s step)",
    "max_tokens 50 (init 150) enforced in code on the visible reply, cut after 50 (150) word / punctuation pieces "
    "(an approximation of the tokenizer: 50 pieces are roughly 55-65 real tokens, so the cut is lenient), then the "
    "WAIT test and the '.' rule; the request max_tokens is request_max_tokens (default 1024; null = the backend "
    "default) because reasoning tokens (shared backbone at effort low) count against it; added 2026-11-28, earlier "
    "runs sent max_tokens 50 / 150",
]
TOKEN_RE = re.compile(r"\w+|[^\w\s]")  # visible-cap token approximation: a word or one punctuation mark


def load_prompts(prompt_dir=PROMPT_DIR):
    return {k: Template((prompt_dir / f).read_text(encoding="utf-8")) for k, f in FILES.items()}


def pick(frames, n):
    """n frames evenly spaced over `frames` (oldest first), the newest always included; all when there are <= n."""
    if len(frames) <= n:
        return list(frames)
    return [frames[(2 * (i + 1) * len(frames) + n) // (2 * n) - 1] for i in range(n)]


def is_wait(text):
    return "WAIT" in text


def cap_visible(text, n):
    """The reply up to its n-th token piece (TOKEN_RE): the paper's max_tokens cut, applied to the visible text."""
    pieces = list(TOKEN_RE.finditer(text))
    return text if len(pieces) <= n else text[:pieces[n - 1].end()]


def cut_at_period(text):
    text = text.strip()
    return text[:text.rfind(".") + 1] if "." in text else text


class System(Base):
    uses_llm = True
    needs_frames = True
    needs_feed = False
    prompt_files = tuple(FILES.values())
    default_params = {"variant": "realtime", "n_frames": 2, "words_per_s": 4.0, "max_tokens": 50,
                      "init_max_tokens": 150, "request_max_tokens": 1024, "force_after_s": 20.0, "skip_s": 0.0}
    # dynamic-policy assumptions: latency ~3 s (2 stills, cf. 3-4 stills p50 3.2-3.9 s in notes 14.4); mean hold 2 s
    # (2 of 3 steps speak ~12 words at 4 words/s, as in the mock runs; the rest wait)
    est_per_step = {"calls": 1, "images": 2, "prompt_chars": 3500, "out_tokens": 50, "latency_s": 3.0, "hold_s": 2.0}

    def __init__(self, params=None):
        super().__init__(params)
        p = self.params
        if p["variant"] not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        if int(p["n_frames"]) < 1 or not float(p["words_per_s"]) > 0 or not float(p["force_after_s"]) > 0:
            raise ValueError("n_frames >= 1, words_per_s > 0 and force_after_s > 0 required")
        caps, rq = (int(p["max_tokens"]), int(p["init_max_tokens"])), p["request_max_tokens"]
        if min(caps) < 1 or (rq is not None and (isinstance(rq, bool) or not isinstance(rq, int) or rq < max(caps))):
            raise ValueError("max_tokens, init_max_tokens >= 1 and request_max_tokens >= both (or null = the backend "
                             "default) required")
        self.tpl = load_prompts()
        self.n_wait, self.started, self.spoken, self.t_first = 0, False, [], None

    def history_text(self, ctx):
        t0 = ctx.race.window[0]
        if self.params["variant"] == "feedback":
            return "\n".join(u for _, u in self.spoken)
        return "\n".join(f"utterance generated at {t - t0:.1f} seconds from the start: {u}"
                         for t, u in ((t, u) for t, u, _ in ctx.history))

    def step(self, ctx):
        p = self.params
        t0 = ctx.race.window[0]
        if ctx.t_dispatch < t0 + float(p["skip_s"]) and self.started:
            return StepResult([], meta={"skipped": "before skip_s"})
        frames = pick(ctx.frames, int(p["n_frames"]))
        init = not self.started
        if init:
            self.t_first = ctx.t_dispatch
        last = max([t for t, _, kd in ctx.history if kd == "claim"] or [self.t_first])  # last spoken line (emission)
        quiet = round(ctx.t_dispatch - last, 3)
        kind = "init" if init else ("force" if quiet >= float(p["force_after_s"]) else "feedback")
        system = self.tpl[kind].substitute(race_card=ctx.race.card_text, context=self.history_text(ctx))
        turn = self.tpl["turn"].substitute(
            n_frames=len(frames), t_from=f"{ctx.window[0] - t0:.1f}", t_to=f"{ctx.window[1] - t0:.1f}",
            wait_hint=", or <WAIT>" if p["variant"] == "feedback" and kind == "feedback" else "",
            closing=(" " + REALTIME_CLOSING) if p["variant"] == "realtime" and not init else "").strip()
        res = ctx.call(system, turn, images=[f.jpeg for f in frames], tag=kind, max_tokens=p["request_max_tokens"])
        self.started = True
        cap = int(p["init_max_tokens"] if init else p["max_tokens"])
        raw = cap_visible(res.text, cap)  # what the paper's max_tokens would have let through
        meta = {"prompt": kind, "frames_t": [f.t_video for f in frames], "n_wait_before": self.n_wait,
                "quiet_s": quiet, "finish_reason": (res.rounds[-1] if res.rounds else {}).get("finish_reason"),
                "visible_cap": cap, "visible_capped": raw != res.text, **({"deviations": DEVIATIONS} if init else {})}
        if res.flagged or not raw.strip():  # an empty reply counts as WAIT (recipe), flagged for the analysis
            self.n_wait += 0 if res.flagged else 1
            return StepResult([Line(raw, "wait")] if not res.flagged else [],
                              meta={**meta, "flagged": res.flagged, "empty": not res.flagged})
        if not init and kind == "feedback" and is_wait(raw):
            self.n_wait += 1
            return StepResult([Line(raw, "wait")], meta=meta)
        text = cut_at_period(raw)
        if is_wait(text):  # force / init replies still saying WAIT
            self.n_wait += 1
            return StepResult([Line(raw, "wait")], meta=meta)
        self.n_wait = 0
        self.spoken.append((ctx.t_dispatch, text))
        hold = len(text.split()) / float(p["words_per_s"]) if p["variant"] == "realtime" else None
        return StepResult([Line(text, "claim")], hold_s=None if hold is None else round(hold, 3), meta=meta)
