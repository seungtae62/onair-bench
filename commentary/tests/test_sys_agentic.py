"""B5 agentic VLM (systems/agentic_vlm.py): tool offering per condition, one tool round, crop coordinates, deadline
fallback, no official-record access. Offline: FakeCtx with scripted tool calls."""

import ast
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from systems import agentic_vlm as ag


def _jpeg_header(w, h):
    """SOI + APP0 + SOF0 with the given size (enough for jpeg_size)."""
    app0 = b"\xff\xe0" + (16).to_bytes(2, "big") + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0 = b"\xff\xc0" + (11).to_bytes(2, "big") + b"\x08" + h.to_bytes(2, "big") + w.to_bytes(2, "big") + \
        b"\x01\x01\x11\x00"
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def test_offered_tools_per_condition():
    assert ag.offered_tools("ticker", False) == ["crop_zoom", "read_ticker", "get_race_card"]
    assert ag.offered_tools("masked", False) == ["crop_zoom", "get_race_card"]
    assert ag.offered_tools("masked", True) == ["crop_zoom", "get_order_stream", "get_race_card"]
    assert ag.offered_tools("ticker", True) == ["crop_zoom", "read_ticker", "get_order_stream", "get_race_card"]
    defs = ag.tool_defs(ag.offered_tools("masked", False))
    assert [d["function"]["name"] for d in defs] == ["crop_zoom", "get_race_card"]
    assert all(d["type"] == "function" and d["function"]["parameters"]["additionalProperties"] is False for d in defs)


def test_jpeg_size():
    assert ag.jpeg_size(_jpeg_header(1920, 1080)) == (1920, 1080)
    assert ag.jpeg_size(_jpeg_header(640, 360)) == (640, 360)
    assert ag.jpeg_size(b"\xff\xd8not a jpeg") is None
    assert ag.jpeg_size(b"") is None


def test_norm_box_and_pixels():
    box, notes = ag.norm_box([0.1, 0.2, 0.3, 0.4])
    assert box == [0.1, 0.2, 0.3, 0.4] and notes == []
    assert ag.to_pixels(box, (1920, 1080)) == [192, 216, 384, 216]
    box, notes = ag.norm_box([-0.2, 0.9, 0.2, 1.3])  # clamped into the frame
    assert box == [0.0, 0.9, 0.2, 1.0] and notes == ["box clamped to the picture"]
    box, notes = ag.norm_box([0.0, 0.0, 1.0, 0.3])  # too wide: shrunk around the centre to MAX_SIDE
    assert box == [0.25, 0.0, 0.75, 0.3] and len(notes) == 1
    assert ag.to_pixels(box, (1920, 1080)) == [480, 0, 960, 324]
    for bad in ([0.3, 0.2, 0.1, 0.4], [0.1, 0.1, 0.11, 0.5], [0.1, 0.2, 0.3], "0 0 1 1", [0, 0, True, 1],
                [0, 0, float("nan"), 1]):
        with pytest.raises(ag.ToolError):
            ag.norm_box(bad)


def test_ticker_box_is_the_mask_band():
    assert ag.to_pixels(ag.TICKER_BOX, (1920, 1080)) == [540, 962, 1200, 90]


def test_pick_stills_keeps_newest():
    assert ag.pick_stills(list(range(10)), 3) == [2, 6, 9]  # realtime.subsample spacing
    assert ag.pick_stills(list(range(4)), 4) == [0, 1, 2, 3]
    assert ag.pick_stills([0, 1], 3) == [0, 1]


# ---------------------------------------------------------------- step with FakeCtx
import dataclasses  # noqa: E402

from systems.base import FakeCtx, Frame, fake_frame, fake_race, sha256_bytes  # noqa: E402

A, B = 20.0, 22.5  # window of the step (video clock)
ANSWER = '{"commentary": "Number 3 leads from number 1.", "confidence": 0.8}'
DL = {"variant": "deadline"}


def frames(n=10, a=A, b=B):
    return [fake_frame(round(a + (i + 1) * (b - a) / n, 3), tag=str(i)) for i in range(n)]


class SlowCtx(FakeCtx):
    """FakeCtx whose calls report a given total latency (FakeCtx rounds report 0)."""

    def __init__(self, *a, latency_s=0.0, **k):
        super().__init__(*a, **k)
        self.latency_s = latency_s

    def call(self, *a, **k):
        res = super().call(*a, **k)
        res.latency_s = self.latency_s
        return res


def ctx_for(replies, condition="ticker", t_dispatch=B, latency_s=0.0, **k):
    k.setdefault("frames", frames())
    return SlowCtx(condition=condition, replies=replies, t_dispatch=t_dispatch, window=(A, B), latency_s=latency_s,
                   **k)


def tool_names(req):
    return [t["function"]["name"] for t in req["tools"]]


def crop(i, box, cid=None):
    return {"name": "crop_zoom", "arguments": {"frame_index": i, "box": box}, **({"id": cid} if cid else {})}


def test_step_without_tools_sends_newest_stills_card_and_history():
    hist = [(A - 2.0, "And they're off.", "claim")]
    ctx = ctx_for([ANSWER], history=hist)
    out = ag.System().step(ctx)
    assert [(x.text, x.kind, x.confidence) for x in out.lines] == [("Number 3 leads from number 1.", "claim", 0.8)]
    (req,) = ctx.requests
    assert req["tool_choice"] == "auto" and req["schema"] == ag.SCHEMA and req["tag"] == "agentic"
    user = req["messages"][1]["content"]
    imgs = [p["data"] for p in user if p["type"] == "image"]
    assert imgs == [ctx.frames[i].jpeg for i in (2, 6, 9)]  # newest frame always kept
    context, turn = user[0]["text"], user[-1]["text"]
    assert ctx.race.card_text in context and "[0:08.0] And they're off." in context  # race time = t - start 10.0
    assert "3 pictures in time order, numbered 0 to 2 (race times 0:10.8, 0:11.8, 0:12.5)" in turn
    assert "race time 0:10.0 to 0:12.5 (2.5 seconds" in turn
    assert "at most about 10 words" in req["messages"][0]["content"] and "up to 4" in req["messages"][0]["content"]
    m = out.meta
    assert m["rounds"] == 1 and m["counts"] == {"tool_calls": 0, "tools_run": 0, "by_tool": {}, "rounds": 1,
                                                 "deadline_hit": 0}
    assert m["variant"] == "unbounded" and m["deadline_hit"] is False and m["deadline_s"] is None
    assert out.emit_by is None
    assert m["emitted"] == ["claim"]
    on_time = ag.System(DL).step(ctx_for([ANSWER]))
    assert on_time.meta["deadline_s"] == 3.0 and on_time.emit_by is None  # a claim line is never capped


def test_tools_offered_per_condition_and_stream_option():
    for cond, stream, want in (("ticker", False, ["crop_zoom", "read_ticker", "get_race_card"]),
                               ("masked", False, ["crop_zoom", "get_race_card"]),
                               ("masked", True, ["crop_zoom", "get_order_stream", "get_race_card"]),
                               ("ticker", True, ["crop_zoom", "read_ticker", "get_order_stream", "get_race_card"])):
        ctx = ctx_for([ANSWER], condition=cond, has_stream=stream)
        sysm = ag.System({"stream": stream})
        assert sysm.needs_feed is stream and ag.System.needs_feed is False
        out = sysm.step(ctx)
        assert tool_names(ctx.requests[0]) == want and out.meta["tools_offered"] == want
    ctx = ctx_for([ANSWER], condition="masked", has_stream=False)
    ag.System({"stream": True}).step(ctx)
    assert "get_order_stream" not in tool_names(ctx.requests[0])


def test_card_tool_mentions_odds_only_when_the_card_has_them():
    def card_desc(race):
        ctx = ctx_for([ANSWER], race=race)
        ag.System().step(ctx)
        return next(t["function"]["description"] for t in ctx.requests[0]["tools"]
                    if t["function"]["name"] == "get_race_card")

    race = fake_race()
    assert card_desc(race) == "The race card: runners with saddle number, name, cap colour and win odds."
    no_odds = {**race.card, "runners": [{k: v for k, v in r.items() if k != "win_odds"} for r in race.card["runners"]]}
    assert card_desc(dataclasses.replace(race, card=no_odds)) == \
        "The race card: runners with saddle number, name and cap colour."


def test_one_tool_round_call_cap_and_ignored_second_round():
    six = [crop(i % 3, [0.1, 0.1, 0.3, 0.3]) for i in range(6)]
    late_ask = {"text": ANSWER, "tool_calls": [crop(0, [0.5, 0.5, 0.7, 0.7])]}  # asks again after the last round
    ctx = ctx_for([{"tool_calls": six}, late_ask])
    out = ag.System().step(ctx)
    assert len(ctx.requests) == 2 and [r["tool_choice"] for r in ctx.requests] == ["auto", "none"]
    assert len(ctx.crops) == ag.MAX_CALLS  # only the first MAX_CALLS calls run
    tool_msgs = [m for m in ctx.requests[1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 6 and all(m["content"].startswith("Not run") for m in tool_msgs[4:])
    imgs_msg = ctx.requests[1]["messages"][-1]
    assert imgs_msg["role"] == "user" and sum(p["type"] == "image" for p in imgs_msg["content"]) == 4
    assert [x.text for x in out.lines] == ["Number 3 leads from number 1."]
    m = out.meta
    assert m["tool_calls_ignored"] is True and m["rounds"] == 2
    assert m["counts"]["tool_calls"] == 6 and m["counts"]["tools_run"] == 4 and m["counts"]["by_tool"] == {
        "crop_zoom": 6}
    assert [c["status"] for c in m["tool_calls"]] == ["ok"] * 4 + ["not_run"] * 2
    assert len(ctx.calls) == 1  # one ctx.call per step


def test_crop_coordinates_ticker_band_and_bad_arguments():
    calls = [crop(1, [0.1, 0.2, 0.3, 0.4]), {"name": "read_ticker", "arguments": {"frame_index": 2}},
             crop(0, [0.0, 0.0, 1.0, 0.3]), crop(7, [0.1, 0.1, 0.2, 0.2]), crop(0, [0.3, 0.3, 0.1, 0.1]),
             {"name": "crop_zoom", "arguments": "{not json"}]
    ctx = ctx_for([{"tool_calls": calls}, ANSWER])
    out = ag.System({"max_calls": 6}).step(ctx)
    stills = [ctx.frames[i] for i in (2, 6, 9)]
    assert [(c["of"], c["box"], c["scale"]) for c in ctx.crops] == [
        (stills[1].sha256, [192, 216, 384, 216], 2), (stills[2].sha256, [540, 962, 1200, 90], 2),
        (stills[0].sha256, [480, 0, 960, 324], 2)]
    tool_msgs = [m["content"] for m in ctx.requests[1]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0] == "Picture 1, region [0.1, 0.2, 0.3, 0.4] enlarged 2x."
    assert tool_msgs[1] == "Picture 2, the running-order band enlarged 2x."
    assert "shrunk" in tool_msgs[2]
    assert tool_msgs[3].startswith("Error: frame_index must be an integer from 0 to 2")
    assert tool_msgs[4].startswith("Error: box too small or inverted")
    assert tool_msgs[5].startswith("Error: frame_index")  # unparseable arguments -> {"_raw": ...}
    st = [c["status"] for c in out.meta["tool_calls"]]
    assert st == ["ok", "ok", "ok", "error", "error", "error"]
    assert out.meta["tool_calls"][0]["image_sha256"] == ctx.crops[0]["sha256"]


def test_crop_uses_the_still_size():
    small = [Frame(t_video=A + 1.0 + i, jpeg=_jpeg_header(1280, 720) + bytes([i]), sha256=str(i)) for i in range(2)]
    ctx = ctx_for([{"tool_calls": [crop(0, [0.1, 0.2, 0.3, 0.4]), {"name": "read_ticker",
                                                                  "arguments": {"frame_index": 1}}]}, ANSWER],
                  frames=small)
    ag.System().step(ctx)
    assert [c["box"] for c in ctx.crops] == [[128, 144, 256, 144], [360, 641, 800, 61]]


def test_masked_refuses_read_ticker_and_unknown_tools():
    ctx = ctx_for([{"tool_calls": [{"name": "read_ticker", "arguments": {"frame_index": 0}},
                                   {"name": "get_results", "arguments": {}}]}, ANSWER], condition="masked")
    out = ag.System().step(ctx)
    assert not ctx.crops and [c["status"] for c in out.meta["tool_calls"]] == ["refused", "refused"]
    assert [x.kind for x in out.lines] == ["claim"]


def test_deadline_fallback_and_unbounded_lag():
    # dispatched 0.5 s after the window end; 2.4 s of model time = 2.9 s <= 3.0: the model line
    ctx = ctx_for([ANSWER], t_dispatch=B + 0.5, latency_s=2.4)
    out = ag.System(DL).step(ctx)
    assert [x.kind for x in out.lines] == ["claim"] and out.meta["elapsed_s"] == 2.9
    assert ctx.precommitted == [{"text": "5 runners go to post over 1200 metres at Seoul.", "kind": "fallback"}]
    assert out.emit_by is None  # precommitted but not used: nothing capped
    # 2.8 s -> 3.3 s > 3.0: deadline variant says a card line instead; the model text is kept in meta
    ctx = ctx_for([ANSWER], t_dispatch=B + 0.5, latency_s=2.8)
    out = ag.System(DL).step(ctx)
    assert [(x.text, x.kind) for x in out.lines] == [("5 runners go to post over 1200 metres at Seoul.", "fallback")]
    assert out.emit_by == B + 3.0  # spoken by chunk end + deadline_s, not at the late return
    assert out.meta["deadline_hit"] is True and out.meta["counts"]["deadline_hit"] == 1
    assert out.meta["model_text"] == "Number 3 leads from number 1."
    assert out.meta["fallback_source"] == "inventory:race:field"
    assert ctx.precommitted == [out.lines[0].to_dict()]  # the returned line is the one fixed before the call
    # a fallback line already said is not repeated
    ctx = ctx_for([ANSWER], t_dispatch=B + 0.5, latency_s=2.8,
                  history=[(B, "5 runners go to post over 1200 metres at Seoul.", "fallback")])
    out = ag.System(DL).step(ctx)
    assert out.lines[0].text == "The going is described as good today."
    # unbounded: the model line whatever the lag
    ctx = ctx_for([ANSWER], t_dispatch=B + 0.5, latency_s=2.8)
    out = ag.System({"variant": "unbounded"}).step(ctx)
    assert [x.kind for x in out.lines] == ["claim"] and out.meta["deadline_hit"] is False
    assert out.meta["elapsed_s"] == 3.3 and out.emit_by is None and ctx.precommitted == []


def test_deadline_precommits_before_the_first_call():
    seen = []

    def reply(req):  # round 0: the fallback line must already be precommitted
        seen.append(list(ctx.precommitted))
        return ANSWER

    ctx = ctx_for([reply], t_dispatch=B, latency_s=3.4)
    out = ag.System(DL).step(ctx)
    assert seen == [[out.lines[0].to_dict()]] and out.lines[0].kind == "fallback" and out.emit_by == B + 3.0


def test_deadline_passed_at_dispatch_skips_the_call():
    ctx = ctx_for([], t_dispatch=B + 3.2)
    out = ag.System(DL).step(ctx)
    assert not ctx.requests and [x.kind for x in out.lines] == ["fallback"] and out.emit_by == B + 3.2  # = dispatch
    assert ctx.precommitted == [out.lines[0].to_dict()]
    assert out.meta["skipped"] == "dispatched after the deadline" and out.meta["deadline_hit"] is True
    assert out.meta["counts"] == {"tool_calls": 0, "tools_run": 0, "by_tool": {}, "rounds": 0, "deadline_hit": 1}
    out = ag.System().step(ctx_for([ANSWER], t_dispatch=B + 3.2))  # unbounded (default): still asks the model
    assert [x.kind for x in out.lines] == ["claim"] and out.meta["dispatch_behind_s"] == 3.2


def test_deadline_with_empty_inventory_emits_nothing():
    race = fake_race()
    race = dataclasses.replace(race, card={"runners": []})
    ctx = ctx_for([ANSWER], t_dispatch=B, latency_s=3.5, race=race)
    out = ag.System(DL).step(ctx)
    assert out.lines == [] and out.meta["fallback_source"] == "inventory_empty" and out.meta["deadline_hit"] is True
    assert ctx.precommitted == [] and out.emit_by is None


def test_silent_and_flagged_replies_emit_nothing():
    for reply in ('{"commentary": "", "confidence": 1}', {"flagged": True}):
        out = ag.System().step(ctx_for([reply]))
        assert out.lines == [] and out.meta["emitted"] == []
    out = ag.System().step(ctx_for(['{"commentary": "Number 2 kicks on", "confid']))  # truncated JSON
    assert [(x.text, x.confidence) for x in out.lines] == [("Number 2 kicks on", None)]


def test_order_stream_tool_sees_only_rows_gated_at_or_before_the_step():
    def row(t, order):
        return {"race_key": "T-20261107-04", "t_video": t, "order": order, "shot": "side_pan"}

    sysm = ag.System({"stream": True})
    ask = {"tool_calls": [{"name": "get_order_stream", "arguments": {}}]}
    sysm.step(ctx_for([ANSWER], n_step=0, feed=[row(12.0, [3, 1, 2])]))
    sysm.step(ctx_for([ANSWER], n_step=2, feed=[row(20.0, [1, 3, 2])]))  # finishes before step 1
    ctx = ctx_for([ask, ANSWER], n_step=1, feed=[], has_stream=True)
    out = sysm.step(ctx)
    msg = next(m for m in ctx.requests[1]["messages"] if m["role"] == "tool")
    assert msg["content"] == "[0:02.0] view side, panning: 3, 1, 2" and out.meta["tool_calls"][0]["row_t_video"] == 12.0
    first = ag.System({"stream": True})
    ctx = ctx_for([ask, ANSWER], n_step=0, feed=[], has_stream=True)
    first.step(ctx)
    assert next(m for m in ctx.requests[1]["messages"] if m["role"] == "tool")["content"] == "No reading yet."


def test_no_official_records_no_files_and_card_only_from_ctx():
    """The step opens no file (audit hook), card text comes from ctx, and the module never names the records."""
    opened, watch = [], [False]

    def hook(event, args):
        if watch[0] and event == "open":
            opened.append(args[0])

    sys.addaudithook(hook)
    sysm = ag.System({**DL, "stream": True})
    ctx = ctx_for([{"tool_calls": [{"name": "get_race_card", "arguments": {}},
                                   {"name": "get_order_stream", "arguments": {}}, crop(0, [0.1, 0.1, 0.3, 0.3]),
                                   {"name": "read_ticker", "arguments": {"frame_index": 2}}]}, ANSWER],
                  t_dispatch=B, latency_s=3.5,  # deadline path too (fallback inventory)
                  feed=[{"race_key": "T-20261107-04", "t_video": 21.0, "order": [2, 1]}])
    watch[0] = True
    try:
        out = sysm.step(ctx)
    finally:
        watch[0] = False
    assert opened == [] and out.lines[0].kind == "fallback"
    card_msg = next(m for m in ctx.requests[1]["messages"] if m["role"] == "tool")
    assert card_msg["content"] == ctx.race.card_text
    tree = ast.parse(Path(ag.__file__).read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
        {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"racecard", "csv", "run", "score", "truth"}
    consts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not any(x in c for c in consts for x in ("data/processed", "checkpoint_timeline", "records/", ".csv"))


def test_params_validation():
    for bad in ({"variant": "async"}, {"n_stills": 5}, {"n_stills": 1}, {"max_calls": 0}, {"deadline_s": 0},
                {"stream": "yes"}, {"nope": 1}):
        with pytest.raises(ValueError):
            ag.System(bad)
    assert ag.System.prompt_files == ag.PROMPT_FILES and all((ag.PROMPT_DIR / n).is_file() for n in ag.PROMPT_FILES)


def test_replay_is_deterministic():
    script = [{"tool_calls": [crop(1, [0.2, 0.2, 0.4, 0.4]), {"name": "read_ticker", "arguments": {"frame_index": 0}}]},
              ANSWER]
    runs = []
    for _ in range(2):
        ctx = ctx_for(list(script), t_dispatch=B + 0.2, latency_s=3.1)
        out = ag.System(DL).step(ctx)
        runs.append(([{**r, "messages": [{**m, "content": [
            {**p, "data": sha256_bytes(p["data"])} if p.get("type") == "image" else p for p in m["content"]]
            if isinstance(m["content"], list) else m["content"]} for m in r["messages"]]} for r in ctx.requests],
            [x.to_dict() for x in out.lines], out.meta))
    assert runs[0] == runs[1]


def test_real_crop_output_size(tmp_path):
    """ffmpeg crop through FakeCtx(real_crop=True) on a decodable 1920x1080 still: region size x ZOOM_SCALE."""
    import subprocess

    import imageio_ffmpeg
    out = tmp_path / "still.jpg"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=1920x1080:rate=1", "-frames:v", "1", "-q:v", "3", str(out)], check=True)
    data = out.read_bytes()
    assert ag.jpeg_size(data) == (1920, 1080)
    still = [Frame(t_video=B, jpeg=data, sha256=sha256_bytes(data))]
    ctx = ctx_for([{"tool_calls": [crop(0, [0.1, 0.2, 0.3, 0.4]), {"name": "read_ticker",
                                                                  "arguments": {"frame_index": 0}}]}, ANSWER],
                  frames=still, real_crop=True)
    ag.System().step(ctx)
    imgs = [p["data"] for p in ctx.requests[1]["messages"][-1]["content"] if p["type"] == "image"]
    assert [ag.jpeg_size(b) for b in imgs] == [(768, 432), (2400, 180)]
