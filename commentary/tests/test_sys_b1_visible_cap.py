"""B1 Video2Text visible-token cap (systems/video2text.py, pre-run TODO 13): the request max_tokens leaves room for
reasoning (request_max_tokens), and the paper's 50-token cap (init 150) is enforced in code on the visible reply
before the WAIT test and the last-'.' rule. Offline: FakeCtx with scripted replies."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from systems import base  # noqa: E402
from systems import video2text as v2t  # noqa: E402


def words(n, end="."):
    return " ".join(f"w{i}" for i in range(n)) + end


def test_cap_visible_counts_words_and_punctuation():
    assert v2t.cap_visible("a b c.", 4) == "a b c." and v2t.cap_visible("a b c.", 3) == "a b c"
    assert v2t.cap_visible("Number 5, Winner Rising, leads.", 3) == "Number 5,"  # the comma is one piece
    text = words(60)
    assert v2t.cap_visible(text, 50) == " ".join(f"w{i}" for i in range(50))
    assert v2t.cap_visible("", 50) == "" and v2t.cap_visible("  short  ", 50) == "  short  "


def step(system, reply, t=10.0, history=(), started=True):
    ctx = base.FakeCtx(frames=[base.fake_frame(t - 1.0), base.fake_frame(t)], replies=[reply], t_dispatch=t,
                       window=(t - 2.5, t), history=list(history))
    system.started = started
    return ctx, system.step(ctx)


def test_request_max_tokens_and_the_visible_cut():
    s = v2t.System()
    s.t_first = 5.0
    long_reply = "Number 5 leads early. " + words(60, end=" and more.")
    ctx, out = step(s, long_reply, history=[(9.0, "x.", "claim")])
    assert ctx.requests[0]["max_tokens"] == 1024  # room for reasoning tokens
    assert out.meta["visible_cap"] == 50 and out.meta["visible_capped"] is True
    assert [x.text for x in out.lines] == ["Number 5 leads early."]  # 50 pieces, then the last '.'
    ctx, out = step(s, "Number 5 leads early.", history=[(9.0, "x.", "claim")])
    assert out.meta["visible_capped"] is False and out.lines[0].text == "Number 5 leads early."


def test_init_cap_is_150_and_a_late_wait_is_cut_away():
    s = v2t.System({"variant": "feedback"})
    ctx, out = step(s, words(140) + " " + "x " * 30 + "<WAIT>", started=False)  # init: WAIT after 150 pieces
    assert out.meta["prompt"] == "init" and out.meta["visible_cap"] == 150 and out.lines[0].kind == "claim"
    ctx, out = step(s, words(10) + " <WAIT>", history=[(9.0, "x.", "claim")])  # within the cap: a wait
    assert out.lines[0].kind == "wait"
    ctx, out = step(s, words(55) + " <WAIT>", history=[(9.0, "x.", "claim")])  # beyond the cap: never seen
    assert out.lines[0].kind == "claim" and "WAIT" not in out.lines[0].text


def test_options_and_deviation_logged():
    assert v2t.System({"request_max_tokens": 2048}).params["request_max_tokens"] == 2048
    with pytest.raises(ValueError):
        v2t.System({"request_max_tokens": 100})  # below init_max_tokens 150
    with pytest.raises(ValueError):
        v2t.System({"max_tokens": 0})
    with pytest.raises(ValueError):
        v2t.System({"request_max_tokens": "big"})
    assert any("request_max_tokens" in d and "visible" in d and "55-65" in d for d in v2t.DEVIATIONS)


def test_null_request_max_tokens_is_the_backend_default_and_the_cap_stays():
    s = v2t.System({"request_max_tokens": None})
    s.t_first = 5.0
    ctx, out = step(s, "Number 5 leads early. " + words(60, end=" and more."), history=[(9.0, "x.", "claim")])
    assert ctx.requests[0]["max_tokens"] is None and out.lines[0].text == "Number 5 leads early."
