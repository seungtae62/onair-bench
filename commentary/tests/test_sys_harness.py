"""sys:<name> jobs (systems/base.py contract): exchange loop, OpenRouter tool calling, guards, the dynamic policy, offline
and realtime runs with verify (records + snapshot replay), tool rounds logged and charged per round, budget stops,
realtime_matrix / realtime_analyze labels. Offline: mock backend or a fake transport, fake or synthetic frames."""

import importlib.util
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import imageio_ffmpeg
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import loadguard
import test_openrouter as t

import llm
import realtime
import realtime_matrix as rm
import run
import systems
from systems import base
from systems import video2text as v2t

RACE = "1-20261107-04"
FAST = ["--chunk-s", "0.25", "--fps", "8", "--pre-s", "0.25", "--post-s", "0.25"]  # 8 chunks, 2 frames each
OR = ["--backend", "openrouter", "--model", "openai/gpt-6.1-terra", "--provider-only", "openai",
      "--price-in", "2.5", "--price-out", "10"]


def _rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def _shorten(mp, frames=t._fake_frames):
    real = run.racecard.load_race

    def load(key, *a, **k):
        r = real(key, *a, **k)
        r["win_time_s"] = 1.5
        r["finish_video_s"] = round(r["start_offset_s"] + 1.5, 3)
        return r

    mp.setattr(run.racecard, "load_race", load)
    mp.setattr(run, "checkpoint_times", lambda key: {"G1F": 7.7})
    mp.setattr(run.video, "cut_frames", frames)


def _verify(rd, *extra):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = run.main(["verify", str(rd), *extra])
    rep = json.loads(buf.getvalue())
    return rc, rep, {c["check"]: c["status"] for c in rep["checks"]}


@pytest.fixture
def inproc_replay(monkeypatch):
    """verify's snapshot replay run in this process with the current code (test-only plugins are not in a snapshot)."""
    real = subprocess.run

    def fake(cmd, *a, **k):
        if "sys-replay" not in cmd:
            return real(cmd, *a, **k)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run.main([str(x) for x in cmd[cmd.index("sys-replay"):]])
        return subprocess.CompletedProcess(cmd, rc, buf.getvalue(), "")

    monkeypatch.setattr(run.subprocess, "run", fake)


# ----------------------------------------------------------------------------------------------- exchange loop (base)

def test_run_exchange_tool_rounds_and_last_round_without_tools():
    tools = [{"type": "function", "function": {"name": "zoom", "parameters": {"type": "object"}}}]
    ctx = base.FakeCtx(frames=[base.fake_frame(10.0)], replies=[
        {"tool_calls": [{"name": "zoom", "arguments": {"i": 0}}, {"name": "zoom", "arguments": "not json"}]},
        {"tool_calls": [{"name": "zoom", "arguments": {}}], "text": "still asking"}])
    seen = []

    def on_tool(name, args):
        seen.append(args)
        return base.ToolResult("ok", (b"img-a",)) if args.get("i") == 0 else "plain"

    r = ctx.call("sys", "turn", images=[ctx.frames[0].jpeg], tools=tools, on_tool=on_tool, max_rounds=1)
    assert seen == [{"i": 0}, {"_raw": "not json"}]
    assert [q["tool_choice"] for q in ctx.requests] == ["auto", "none"]
    roles = [m["role"] for m in ctx.requests[1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool", "user"]  # tool images in one user message
    assert ctx.requests[1]["messages"][-1]["content"][1] == {"type": "image", "data": b"img-a"}
    assert r.text == "still asking" and r.rounds[-1]["tool_calls_ignored"] and r.json_ok is None
    assert r.rounds[0]["tool_results"][1]["args_ok"] is False


def test_run_exchange_schema_json_and_flagged():
    ctx = base.FakeCtx(replies=['{"commentary": "x"}', {"flagged": True}, "not json"])
    assert ctx.call("s", "t", schema={"type": "object"}).data == {"commentary": "x"}
    f = ctx.call("s", "t", schema={"type": "object"})
    assert f.flagged and f.text == "" and f.json_ok is None
    assert ctx.call("s", "t", schema={"type": "object"}).json_ok is False
    with pytest.raises(ValueError):
        ctx.call("s", "", tools=[{"type": "function", "function": {"name": "z"}}])  # tools need on_tool


def test_system_refuses_unknown_options_and_line_kinds():
    with pytest.raises(ValueError, match="unknown option"):
        v2t.System({"nope": 1})
    with pytest.raises(ValueError, match="kind"):
        base.Line("x", "speech").to_dict()


def test_crop_jpeg_is_deterministic(tmp_path):
    jpg = _real_jpeg(tmp_path)
    a, b = base.crop_jpeg(jpg, [0, 0, 32, 18], 2.0), base.crop_jpeg(jpg, [0, 0, 32, 18], 2.0)
    assert a == b and a[:2] == b"\xff\xd8" and a != base.crop_jpeg(jpg, [8, 0, 32, 18], 2.0)


def _real_jpeg(tmp_path, colour="red"):
    out = tmp_path / f"{colour}.jpg"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"testsrc=s=64x36:r=1,hue=h={len(colour) * 40}", "-frames:v", "1", "-y", str(out)], check=True)
    return out.read_bytes()


# ----------------------------------------------------------------------------------------------- backend

def test_openrouter_chat_sends_tools_and_parses_tool_calls():
    reply = {**t.OK_RESPONSE, "choices": [{"finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "zoom", "arguments": "{\"i\": 1}"}}]}}]}
    b = t._backend([(200, reply)], model="openai/gpt-6.1-terra", provider={"only": ["openai"]}, schema_name="race_call")
    msgs = [{"role": "system", "content": "s"}, base.user_message("ctx", [b"jpg"], "turn")]
    tools = [{"type": "function", "function": {"name": "zoom", "parameters": {"type": "object"}}}]
    r = b.chat(msgs, tools, "auto", None, 50)
    body = b.transport.calls[0]["body"]
    assert body["tools"] == tools and body["tool_choice"] == "auto" and body["max_tokens"] == 50
    assert "response_format" not in body and body["messages"][1]["content"][1]["image_url"]["url"].startswith(
        "data:image/jpeg;base64,")
    assert r["tool_calls"] == [{"id": "call_1", "name": "zoom", "arguments": "{\"i\": 1}"}] and r["raw_text"] == ""
    assert r["cost_usd"] == 0.003675
    rec = b.chat_record(msgs, None, None, {"type": "object", "properties": {}}, None)
    assert rec["body"]["response_format"]["json_schema"]["name"] == "race_call" and "tools" not in rec["body"]
    assert rec["body"]["messages"][1]["content"][1]["image_url"]["url"] == f"data:image/jpeg;sha256:{llm.sha256_bytes(b'jpg')}"
    assert llm.response_tool_calls(json.dumps(reply)) == r["tool_calls"]


def test_generate_unchanged_by_the_send_refactor():
    b = t._backend([(200, t.OK_RESPONSE)])
    r = b.generate("s", "c", "t")
    assert r["raw_text"] == '{"commentary": "Number 9 jumps well."}' and r["tool_calls"] == []
    assert b.transport.calls[0]["body"] == b.payload("s", "c", "t")


# ----------------------------------------------------------------------------------------------- jobs, guards, policy

def test_parse_sys_jobs_and_stems():
    assert run.parse_jobs("sys:video2text:ticker,vlm:masked") == [("sys:video2text", "ticker"), ("vlm", "masked")]
    assert run.job_stem(RACE, "sys:video2text", "masked") == f"{RACE}.sys-video2text.masked"
    assert run.job_stems({"race_key": RACE, "jobs": ["sys:floor_colour:ticker", "pipeline:stub-oracle"]}) == [
        ("sys:floor_colour", "ticker", f"{RACE}.sys-floor_colour.ticker"),
        ("pipeline", "stub-oracle", f"{RACE}.pipeline.stub-oracle")]
    for bad in ("sys:video2text", "sys:Video2text:ticker", "sys:video2text:hidden", "sys:a:b:c"):
        with pytest.raises(SystemExit):
            run.parse_jobs(bad)


@pytest.mark.parametrize("extra, msg", [
    (["--jobs", "sys:video2text:ticker", "--backend", "gemini"], "openrouter"),
    (["--jobs", "sys:video2text:ticker", "--backend", "openrouter", "--realtime", "overlap"], "overlap"),
    (["--jobs", "vlm:ticker", "--backend", "openrouter", "--realtime", "dynamic"], "dynamic"),
    (["--jobs", "sys:video2text:ticker", "--backend", "openrouter", "--sys-opt", "nope=1"], "unknown option"),
    (["--jobs", "sys:video2text:ticker", "--backend", "openrouter", "--sys-opt", "floor_colour.interval_s=2"],
     "no job"),
    (["--jobs", "vlm:ticker", "--backend", "openrouter", "--sys-opt", "a=1"], "needs a sys"),
    (["--jobs", "sys:video2text:ticker", "--backend", "openrouter", "--confidence"], "confidence"),
    (["--jobs", "sys:video2text:ticker", "--backend", "openrouter", "--tiles", "2x2"], "tiles"),
    (["--jobs", "sys:nosuch:ticker", "--backend", "openrouter"], "no system plugin"),
    (["--jobs", "sys:floor_colour:ticker", "--backend", "openrouter", "--stream", "x.jsonl"], "--stream"),
    (["--jobs", "sys:oracle_template:ticker", "--backend", "openrouter"], "--oracle-stream for the"),
    (["--jobs", "sys:oracle_template:ticker", "--backend", "openrouter", "--oracle-stream", "--stream", "x.jsonl"],
     "no --stream"),
    (["--jobs", "sys:floor_colour:ticker", "--backend", "openrouter", "--oracle-stream"], "needs such a job"),
    (["--jobs", "vlm:ticker", "--backend", "openrouter", "--oracle-stream"], "--oracle-stream selects"),
])
def test_sys_guards_refuse(extra, msg):
    with pytest.raises(SystemExit, match=msg):
        run.check_run_argv(["run", "/nonexistent/x", "--race", RACE, "--mock", *extra])


def test_sys_jobs_default_to_race_call_schema_and_per_system_options():
    a = run.check_run_argv(["run", "/nonexistent/x", "--race", RACE, "--mock", "--backend", "openrouter", "--jobs",
                            "sys:video2text:ticker,sys:floor_colour:ticker", "--sys-opt", "floor_colour.interval_s=2",
                            "--sys-opt", "video2text.variant=feedback"])
    assert a.schema_name == "race_call"
    assert run.sys_params(a, "floor_colour") == {"interval_s": 2} and run.sys_params(a, "video2text") == {
        "variant": "feedback"}
    assert run.parse_args(["run", "/nonexistent/x", "--race", RACE, "--backend", "openrouter"]).schema_name == "commentary"


def test_dynamic_next_window_waits_for_not_before():
    avail = [1.0, 2.0, 3.0, 4.0]
    assert realtime.next_window("dynamic", 1, avail, 3.5, 0, not_before=3.8) is None
    assert realtime.next_window("dynamic", 1, avail, 3.9, 0, not_before=3.8) == [1, 2]
    assert realtime.next_window("dynamic", 1, avail, 3.9, 1) is None  # one step in flight
    assert realtime.next_window("latest", 1, avail, 3.5, 0, not_before=9.0) == [1, 2]  # only dynamic holds


# ----------------------------------------------------------------------------------------------- offline runs

def test_offline_floor_and_oracle_verify_and_replay_catches_changed_plugin(tmp_path):
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, "--jobs",
                     "sys:floor_colour:ticker,sys:oracle_template:masked", "--oracle-stream"]) == 0
    floor = _rows(rd / f"{RACE}.sys-floor_colour.ticker.jsonl")
    oracle = _rows(rd / f"{RACE}.sys-oracle_template.masked.jsonl")
    assert floor and {x["kind"] for x in floor} == {"colour"} and floor[0]["source"] == "sys:floor_colour:none:ticker"
    gaps = [b["t_video"] - a["t_video"] for a, b in zip(floor, floor[1:])]
    assert min(gaps) >= 5.0 - 0.01  # interval_s (emission adds the step latency)
    claims = [x for x in oracle if x["kind"] == "claim"]
    tl = run.checkpoint_times(RACE)
    assert claims and all(x["state"]["order"] for x in claims) and " wins, " in claims[-1]["text"]
    assert all(x["t_video"] >= min(tl.values()) for x in claims)  # never before the first checkpoint reading
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["systems"]["sys:oracle_template"]["needs_feed"] and cfg["input_labels"]["sys:oracle_template"] == \
        "text+stream:oracle" and cfg["schema_name"] == "race_call"
    rc, rep, st = _verify(rd)
    assert rc == 0, rep
    assert st[f"{RACE}.sys-oracle_template.masked: {run.FEED_CHECK}"] == "pass"
    snap = rd / "code" / "systems" / "floor_colour.py"
    snap.write_text(snap.read_text().replace("at Seoul,", "in Seoul,"))  # recorded params override defaults
    rc, rep, st = _verify(rd)
    name = f"{RACE}.sys-floor_colour.ticker: steps replayed from the code snapshot give the logged requests, crops " \
           "and lines"
    assert rc == 1 and st[name] == "fail" and st["code snapshot matches its SHA256SUMS"] == "fail"


def test_offline_video2text_feedback_variant_every_chunk_no_holds(tmp_path, monkeypatch):
    _shorten(monkeypatch)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, *FAST, "--jobs", "sys:video2text:ticker",
                     "--sys-opt", "variant=feedback"]) == 0
    calls = _rows(rd / "calls" / f"{RACE}.sys-video2text.ticker.jsonl")
    assert [c["chunks"] for c in calls] == [[k] for k in range(8)] and all(c["hold_s"] is None for c in calls)
    req = json.loads((rd / calls[1]["exchanges"][0]["rounds"][0]["request_file"]).read_text())["request"]["body"]
    assert "Previous generated Commentary: Mock line 1, they are racing." in req["messages"][0]["content"]
    assert req["max_tokens"] == 1024 and "response_format" not in req  # visible cap 50 enforced in code
    turn = _turn_text(req)  # feedback variant: no closing instruction (as the paper code), the old WAIT hint stays
    assert turn.endswith("Reply with the commentary text only, or <WAIT>.") and v2t.REALTIME_CLOSING not in turn
    rc, rep, _ = _verify(rd, "--no-recut")
    assert rc == 0, rep


def _turn_text(body):
    return [p["text"] for p in body["messages"][1]["content"] if p.get("type") == "text"][-1]


# ----------------------------------------------------------------------------------------------- realtime dynamic

def test_realtime_dynamic_video2text_holds_waits_force_and_verify(tmp_path, monkeypatch):
    _shorten(monkeypatch)
    replies = iter(["Number 5 jumps well and leads early.", "<WAIT>", "WAIT", "Still on the far side here.", "<WAIT>"])

    def make(args):
        shape = llm.OpenRouterBackend("mock-no-key", args.model, **run.openrouter_routing(args))
        return llm.MockBackend(args.model, record_as=shape, latency_s=0.05,
                               chat_reply=lambda i, req: next(replies, "<WAIT>"))

    monkeypatch.setattr(run, "make_backend", make)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, *FAST, "--jobs", "sys:video2text:ticker",
                     "--realtime", "dynamic", "--sys-opt", "force_after_s=1.0", "--sys-opt", "words_per_s=8"]) == 0
    calls = _rows(rd / "calls" / f"{RACE}.sys-video2text.ticker.jsonl")
    lines = _rows(rd / f"{RACE}.sys-video2text.ticker.jsonl")
    tags = [c["exchanges"][0]["tag"] for c in calls]
    kinds = [c["lines"][0]["kind"] if c["lines"] else None for c in calls]
    assert tags[0] == "init" and kinds[:3] == ["claim", "wait", "wait"]
    quiet = [c["meta"]["quiet_s"] for c in calls]  # video time since the last spoken line, at dispatch
    assert "force" in tags and all((tg == "force") == (q >= 1.0) for tg, q in zip(tags[1:], quiet[1:]))
    assert calls[0]["hold_s"] == round(7 / 8, 3)  # words / words_per_s
    assert calls[1]["realtime"]["dispatch_wall"] >= calls[0]["realtime"]["response_wall"] + calls[0]["hold_s"] - 0.002
    assert [x["text"] for x in lines] == ["Number 5 jumps well and leads early.", "Still on the far side here."]
    assert all(x["kind"] == "claim" and x["policy"] == "dynamic" for x in lines)
    first = json.loads((rd / calls[0]["exchanges"][0]["rounds"][0]["request_file"]).read_text())["request"]["body"]
    assert first["max_tokens"] == 1024 and len(first["messages"][1]["content"]) == 3  # 2 stills + closing line
    assert calls[0]["meta"]["visible_cap"] == 150 and calls[1]["meta"]["visible_cap"] == 50
    second = json.loads((rd / calls[1]["exchanges"][0]["rounds"][0]["request_file"]).read_text())["request"]["body"]
    assert "utterance generated at " in second["messages"][0]["content"] and "seconds from the start: Number 5" in \
        second["messages"][0]["content"]
    # realtime closing instruction: none on the init call, appended on feedback and force calls (force keeps <WAIT>)
    assert v2t.REALTIME_CLOSING not in _turn_text(first)
    assert _turn_text(first).endswith("Reply with the commentary text only.")
    for c in calls[1:]:
        body = json.loads((rd / c["exchanges"][0]["rounds"][0]["request_file"]).read_text())["request"]["body"]
        assert _turn_text(body).endswith("Reply with the commentary text only. " + v2t.REALTIME_CLOSING)
    m = json.loads((rd / "metrics.json").read_text())["jobs"][0]
    assert m["lines_by_kind"]["wait"] >= 2 and m["realtime"]["policy"] == "dynamic" and m["complete"]
    rc, rep, st = _verify(rd, "--no-recut")
    assert rc == 0, rep


# ----------------------------------------------------------------------------------------------- tool rounds e2e

class ToolSystem(base.System):
    """Test plugin: one tool round per step (crop of the newest still), JSON answer."""
    default_params = {}
    tools = [{"type": "function", "function": {"name": "crop_zoom", "parameters": {
        "type": "object", "properties": {"i": {"type": "integer"}}, "required": ["i"]}}}]

    def step(self, ctx):
        newest = ctx.frames[-1]

        def on_tool(name, args):
            return base.ToolResult("zoomed", (ctx.crop(newest.jpeg, [0, 0, 32, 18], 2.0),))

        r = ctx.call("You call races.", "Say one line.", images=[newest.jpeg], schema={
            "type": "object", "properties": {"commentary": {"type": "string"}}, "required": ["commentary"]},
            tools=self.tools, on_tool=on_tool, max_rounds=1, tag="answer")
        text = (r.data or {}).get("commentary", "") if r.json_ok else ""
        return base.StepResult([base.Line(text, "claim")] if text else [], meta={"rounds": len(r.rounds)})


def _tool_reply(i, cost):
    return (200, {**t.OK_RESPONSE, "id": f"gen-{i}", "usage": {**t.OK_RESPONSE["usage"], "cost": cost},
                  "choices": [{"finish_reason": "tool_calls", "message": {
                      "role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function",
                                                                            "function": {"name": "crop_zoom",
                                                                                         "arguments": "{\"i\": 0}"}}]}}]})


def _final_reply(i, cost):
    return (200, {**t.OK_RESPONSE, "id": f"gen-f{i}", "usage": {**t.OK_RESPONSE["usage"], "cost": cost},
                  "choices": [{"finish_reason": "stop", "message": {
                      "role": "assistant", "content": json.dumps({"commentary": f"line {i}."})}}]})


def _tool_setup(monkeypatch, tmp_path, replies):
    jpg = _real_jpeg(tmp_path)

    def frames(src, out_dir, a, b, condition, fps, quality=3, src_fps=60.0, src_start=0.0):
        out, cmd = t._fake_frames(src, out_dir, a, b, condition, fps, quality, src_fps, src_start)
        for f in out:
            f["path"].write_bytes(jpg)  # decodable stills, so ctx.crop runs ffmpeg for real
        return out, cmd

    _shorten(monkeypatch, frames)
    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: ToolSystem if n == "tooltest" else real_load(n))
    tr = t.FakeTransport([(200, {"data": {"is_free_tier": False}}), *replies])
    b = llm.OpenRouterBackend(t.KEY, "openai/gpt-6.1-terra", provider={"only": ["openai"], "require_parameters": True,
                                                                       "data_collection": "deny"},
                              schema_name="race_call", transport=tr)
    monkeypatch.setattr(run, "make_backend", lambda args: b)
    return tr


def test_tool_rounds_logged_per_round_cost_summed_and_replayed(tmp_path, monkeypatch, inproc_replay):
    replies = [x for i in range(8) for x in (_tool_reply(i, 0.001), _final_reply(i, 0.002))]
    tr = _tool_setup(monkeypatch, tmp_path, replies)
    rd = tmp_path / "run"
    rc = run.main(["run", str(rd), "--race", RACE, *OR, *FAST, "--jobs", "sys:tooltest:ticker"])
    assert rc == 0, json.loads((rd / "metrics.json").read_text())["status"]
    calls = _rows(rd / "calls" / f"{RACE}.sys-tooltest.ticker.jsonl")
    assert len(calls) == 8 and all(c["n_rounds"] == 2 and c["cost_usd"] == 0.003 for c in calls)
    rounds = calls[0]["exchanges"][0]["rounds"]
    assert [r["tool_choice"] for r in rounds] == ["auto", "none"] and rounds[0]["tool_results"][0]["images_sha256"]
    assert sorted(p.name for p in (rd / "requests" / f"{RACE}.sys-tooltest.ticker").glob("000.*")) == [
        "000.x0.r0.json", "000.x0.r1.json"]
    sent = tr.calls[2]["body"]  # round 1 of step 0: assistant tool call, tool message, the crop as an image
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "tool", "user"]
    assert sent["tool_choice"] == "none" and sent["response_format"]["json_schema"]["name"] == "race_call"
    crop = calls[0]["crops"][0]
    assert (rd / crop["file"]).is_file() and crop["of"] == calls[0]["media_sha256"][0]
    assert calls[0]["media_sha256"] == [calls[0]["media_sha256"][0], crop["sha256"]]
    m = json.loads((rd / "metrics.json").read_text())
    assert m["total_cost_usd"] == pytest.approx(0.024) and m["jobs"][0]["n_tool_rounds"] == 8
    rc, rep, st = _verify(rd, "--no-recut")
    assert rc == 0, rep


def test_budget_stop_inside_a_step_keeps_the_paid_round(tmp_path, monkeypatch, inproc_replay):
    _tool_setup(monkeypatch, tmp_path, [_tool_reply(0, 0.001), _final_reply(0, 0.002)])
    rd = tmp_path / "run"
    # round 0 fits; round 1 (est with the crop image) does not
    rc = run.main(["run", str(rd), "--race", RACE, *OR, *FAST, "--jobs", "sys:tooltest:ticker", "--image-tokens",
                   "100", "--budget-usd", "0.006"])
    m = json.loads((rd / "metrics.json").read_text())
    mb = _rows(rd / "maybe_billed.jsonl")
    assert rc == 1 and "budget stop" in m["status"]
    assert [x["outcome"] for x in mb] == [llm.COMPLETED_UNRECORDED] and mb[0]["est_cost_usd"] == 0.001
    assert m["total_cost_usd"] == pytest.approx(0.001) and not _rows(rd / "calls" / f"{RACE}.sys-tooltest.ticker.jsonl")
    rc, rep, st = _verify(rd, "--no-recut")
    assert rc == 3  # records hold, run unfinished


def test_step_may_not_send_frames_it_was_not_shown(tmp_path, monkeypatch):
    class Peek(base.System):
        def step(self, ctx):
            ctx.call("s", "t", images=[b"\xff\xd8 not a shown still"])
            return base.StepResult()

    _shorten(monkeypatch)
    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: Peek if n == "peek" else real_load(n))
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, *FAST, "--jobs", "sys:peek:ticker"]) == 1
    assert "neither a still shown" in json.loads((rd / "metrics.json").read_text())["status"]


# ----------------------------------------------------------------------------------------------- matrix / analysis

def test_matrix_and_analysis_labels_for_sys_variants(tmp_path):
    v = {"job": "sys:video2text:masked", "policy": "dynamic", "chunk_s": 1.0, "model": "openai/gpt-6.1-terra",
         "fps": 2, "sys_opt": {"variant": "realtime"}}
    p = tmp_path / "variants.json"
    p.write_text(json.dumps([v]))
    (item,) = rm.plan([RACE], rm.load_variants(p))
    assert item["variant"] == "gpt-6.1-terra.sys-video2text-masked.fps2.opt-variant-realtime.dynamic-1.0"
    assert item["condition"] == "masked"
    args = rm.argparse.Namespace(backend="openrouter", mock=True, mock_latency_s=1.0, mock_jitter_s=0.0,
                                 allow_custom_base=False)
    cmd = rm.command({**item, "provider_only": "openai", "price_in": 2.5, "price_out": 10}, tmp_path / "r", 0.5, args)
    a = run.check_run_argv(cmd[3:])
    assert a.sys_opt == ["variant=realtime"] and a.realtime == "dynamic" and a.schema_name == "race_call"
    spec = importlib.util.spec_from_file_location("ra", Path(run.__file__).parent / "analysis" / "realtime_analyze.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    cfg = {"jobs": ["sys:video2text:masked"], "model": "openai/gpt-6.1-terra", "realtime": "dynamic", "chunk_s": 1.0,
           "fps": 2.0, "sys_opt": ["variant=realtime"], "systems": {"sys:video2text": {
               "uses_llm": True, "needs_frames": True, "needs_feed": False}}}
    out = ra.variant_of(cfg)
    assert out["source"] == "gpt-6.1-terra/sys-video2text/masked+fps2+opt-variant-realtime/dynamic-1.0"
    o = {"job": "sys:oracle_template:ticker", "policy": "dynamic", "chunk_s": 1.0}
    assert ".oracle." in rm.variant_name(o) and "--oracle-stream" in rm.variant_flags({**o, "race": RACE})
    assert "--oracle-stream" not in rm.variant_flags({**o, "race": RACE}, estimate=True)
    cfg2 = {**cfg, "jobs": ["sys:oracle_template:ticker"], "sys_opt": [], "stream": {"stub": "x", "gate": {}},
            "systems": {"sys:oracle_template": {"uses_llm": False, "needs_frames": False, "needs_feed": True}}}
    assert ra.variant_of(cfg2)["source"] == "none/sys-oracle_template/ticker+oracle/dynamic-1.0"
    assert ra.job_parts("sys:oracle_template:ticker") == ("sys-oracle_template", "ticker", "sys-oracle_template")


def test_estimate_covers_sys_jobs(capsys):
    assert run.main(["estimate", "--race", RACE, *OR[:4], "--price-in", "2.5", "--price-out", "10", "--jobs",
                     "sys:video2text:ticker,sys:floor_colour:ticker"]) == 0
    rows = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert rows[0]["cost_usd"] > 0 and rows[1]["cost_usd"] == 0 and rows[0]["per_step"]["images"] == 2
    assert rows[0]["n_steps"] == rows[0]["n_chunks"]  # upper bound: a step per chunk end
    assert run.main(["estimate", "--race", RACE, *OR[:4], "--price-in", "2.5", "--price-out", "10", "--jobs",
                     "sys:video2text:ticker", "--chunk-s", "1.0", "--realtime", "dynamic"]) == 0
    dyn = json.loads(capsys.readouterr().out.splitlines()[0])
    assert dyn["n_steps"] < dyn["n_chunks"] and dyn["steps_from"].startswith("dynamic") and \
        dyn["cost_usd"] < rows[0]["cost_usd"]


# ----------------------------------------------------------------------------------------------- instance flags

class StreamOpt(base.System):
    """Test plugin: reads the feed only with --sys-opt stream=true (needs_feed set per instance)."""
    uses_llm, needs_frames = False, False
    default_params = {"stream": False}

    def __init__(self, params=None):
        super().__init__(params)
        self.needs_feed = bool(self.params["stream"])

    def step(self, ctx):
        return base.StepResult([base.Line(f"rows {len(ctx.feed)}", "colour")] if ctx.feed else [],
                               meta={"has_stream": ctx.has_stream})


@pytest.mark.parametrize("opt, label", [("stream=true", "text+stream:oracle"), ("stream=false", "text")])
def test_system_flags_come_from_the_instance(tmp_path, monkeypatch, inproc_replay, opt, label):
    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: StreamOpt if n == "streamopt" else real_load(n))
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, "--jobs", "sys:streamopt:ticker",
                     "--sys-opt", opt, *(["--oracle-stream"] if opt == "stream=true" else [])]) == 0
    cfg = json.loads((rd / "config.json").read_text())
    calls = _rows(rd / "calls" / f"{RACE}.sys-streamopt.ticker.jsonl")
    on = opt == "stream=true"
    assert cfg["input_labels"]["sys:streamopt"] == label and cfg["systems"]["sys:streamopt"]["needs_feed"] is on
    assert all(c["meta"]["has_stream"] is on for c in calls) and bool(cfg["stream"]) is on
    assert any(c["lines"] for c in calls) is on
    rc, rep, _ = _verify(rd)
    assert rc == 0, rep


def test_claims_extractor_is_in_the_code_snapshot(tmp_path):
    h = run.repro.code_hashes()
    assert {"claims/extract.py", "claims/names.py"} <= set(h)
    run.repro.snapshot_code(tmp_path)
    assert (tmp_path / "claims" / "extract.py").read_bytes() == (Path(run.__file__).resolve().parents[1] / "src" /
                                                                 "claims" / "extract.py").read_bytes()
    assert run.repro.read_sums(tmp_path / "SHA256SUMS") == h


def test_fakectx_has_stream_default():
    assert base.FakeCtx().has_stream is False and base.FakeCtx(feed=[{"t_video": 1.0}]).has_stream is True
    assert base.FakeCtx(has_stream=True).has_stream is True



# ----------------------------------------------------------------------------------------------- emission cap, window end

class Capped(base.System):
    """Test plugin: a claim from the model, a fallback line precommitted before the call and one written after it,
    emit_by = t_dispatch + 0.05 s; records what it sees."""
    seen = []

    def step(self, ctx):
        Capped.seen.append((ctx.race.window, vars(ctx.race).copy()))
        pre = ctx.precommit_fallback(base.Line("Number 1 is on the card.", "fallback"))
        r = ctx.call("s", "t", images=[ctx.frames[-1].jpeg])
        late = base.Line(f"After the reply: {r.text}", "fallback")  # depends on the reply: never capped
        return base.StepResult([base.Line(r.text, "claim"), pre, late], emit_by=ctx.t_dispatch + 0.05)


def test_emit_by_caps_fallback_lines_only_and_replays(tmp_path, monkeypatch, inproc_replay):
    _shorten(monkeypatch)
    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: Capped if n == "capped" else real_load(n))
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, *FAST, "--jobs", "sys:capped:ticker",
                     "--realtime", "latest", "--mock-latency-s", "0.3"]) == 0
    calls = _rows(rd / "calls" / f"{RACE}.sys-capped.ticker.jsonl")
    lines = _rows(rd / f"{RACE}.sys-capped.ticker.jsonl")
    for c in calls:
        mine = [x for x in lines if x["chunk"] == c["k"]]
        claim, fb = [x for x in mine if x["kind"] == "claim"], [x for x in mine if x["kind"] == "fallback"]
        assert claim and claim[0]["t_video"] >= c["realtime"]["t_emit"] and "emit_capped" not in claim[0]
        assert fb[0]["emit_capped"] and abs(fb[0]["t_video"] - (c["t_dispatch"] + 0.05)) < 0.0025
        assert fb[0]["t_video"] < c["realtime"]["t_emit"]
        assert "emit_capped" not in fb[1] and fb[1]["t_video"] >= c["realtime"]["t_emit"]  # not precommitted
        assert [ln.get("precommitted") for ln in c["lines"]] == [None, True, False]
    rc, rep, _ = _verify(rd, "--no-recut")
    assert rc == 0, rep


def test_emit_by_before_dispatch_is_refused(tmp_path, monkeypatch):
    class Early(base.System):
        uses_llm, needs_frames = False, False

        def step(self, ctx):
            return base.StepResult([base.Line("x", "colour")], emit_by=ctx.t_dispatch - 1.0)

    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: Early if n == "early" else real_load(n))
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, "--jobs", "sys:early:ticker"]) == 1
    assert "before the dispatch time" in json.loads((rd / "metrics.json").read_text())["status"]


def test_plugins_do_not_see_when_the_window_ends(tmp_path, monkeypatch):
    _shorten(monkeypatch)
    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: Capped if n == "capped" else real_load(n))
    Capped.seen.clear()
    assert run.main(["run", str(tmp_path / "run"), "--race", RACE, "--mock", *OR, *FAST, "--jobs",
                     "sys:capped:ticker"]) == 0
    race = run.racecard.load_race(RACE)
    t0, t1 = run.video.race_window(race, 0.25, 0.25)
    finish = [t1, race["finish_video_s"], race["win_time_s"]]  # window end, official finish, winner time
    for window, fields in Capped.seen:
        assert window == (t0, None)
        flat = json.dumps(fields, default=str)
        assert not [x for x in finish if x in [v for v in fields.values() if isinstance(v, float)] or str(x) in flat]
    assert not hasattr(base.FakeCtx().race, "end") and base.fake_race().window[1] is None



# ----------------------------------------------------------------------------------------------- review-harness batch

def test_mixed_sys_and_other_jobs_need_an_explicit_schema_name():
    base_argv = ["run", "/nonexistent/x", "--race", RACE, "--mock", "--backend", "openrouter", "--jobs",
                 "sys:video2text:ticker,vlm:ticker"]
    with pytest.raises(SystemExit, match="pass --schema-name"):
        run.check_run_argv(base_argv)
    assert run.check_run_argv(base_argv + ["--schema-name", "race_call"]).schema_name == "race_call"


def test_hybrid_jobs_need_a_stream_or_the_oracle_opt_in():
    argv = ["run", "/nonexistent/x", "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", "hybrid:ticker"]
    with pytest.raises(SystemExit, match="--oracle-stream for the"):
        run.check_run_argv(argv)
    assert run.check_run_argv(argv + ["--oracle-stream"]).oracle_stream
    assert not run.check_run_argv(["run", "/nonexistent/x", "--race", RACE, "--mock", "--jobs", "pipeline:stub-oracle"]
                                  ).oracle_stream  # the stub-oracle label is the opt-in
    h = {"job": "hybrid:ticker", "policy": "latest", "chunk_s": 2.5, "race": RACE}
    assert "--oracle-stream" in rm.variant_flags(h) and ".oracle." in rm.variant_name(h)


class Swallow(base.System):
    """Test plugin that catches every Exception around ctx.call (and calls again)."""

    def step(self, ctx):
        for _ in range(2):
            try:
                ctx.call("s", "t", images=[ctx.frames[-1].jpeg])
            except Exception:
                pass
        return base.StepResult([base.Line("fine", "colour")])


def test_harness_errors_are_not_swallowed_by_plugins(tmp_path, monkeypatch):
    _shorten(monkeypatch)
    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: Swallow if n == "swallow" else real_load(n))
    made = []

    def make(args):
        shape = llm.OpenRouterBackend("mock-no-key", args.model, **run.openrouter_routing(args))
        b = llm.MockBackend(args.model, record_as=shape)
        made.append(b)
        return b

    monkeypatch.setattr(run, "make_backend", make)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, *FAST, "--jobs", "sys:swallow:ticker",
                     "--budget-usd", "0.000001"]) == 1
    assert "budget stop" in json.loads((rd / "metrics.json").read_text())["status"]
    assert not made[0].requests  # nothing sent: the second ctx.call re-raised the stop instead of trying again
    assert not _rows(rd / "calls" / f"{RACE}.sys-swallow.ticker.jsonl")


@pytest.mark.parametrize("res", [{"next_dispatch_at": 1e6}, {"hold_s": 1e6}])
def test_far_timing_requests_are_capped_at_the_last_chunk(tmp_path, monkeypatch, inproc_replay, res):
    class Far(base.System):
        uses_llm, needs_frames = False, False

        def step(self, ctx):
            return base.StepResult([base.Line("x", "colour")], **res)

    _shorten(monkeypatch)
    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: Far if n == "far" else real_load(n))
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, *FAST, "--jobs", "sys:far:ticker", "--realtime",
                     "dynamic"]) == 0
    calls = _rows(rd / "calls" / f"{RACE}.sys-far.ticker.jsonl")
    m = json.loads((rd / "metrics.json").read_text())["jobs"][0]["realtime"]
    tm = loadguard.Timing(loadguard.lateness(calls, "dynamic", 0.0, 0.25))  # wall-clock bound under host load
    assert [c["chunks"] for c in calls] == [[0], list(range(1, 8))]  # the second step waits for the last chunk only
    assert calls[1]["realtime"]["not_before_wall"] == 2.0
    tm.lt(m["replay_wall_s"], 3.0, "replay wall")
    rc, rep, _ = _verify(rd)
    assert rc == 0, rep
    tm.done()


def test_next_dispatch_is_capped_at_the_last_chunk():
    res = {"next_dispatch_at": None, "hold_s": 50.0}
    assert run.sys_next("dynamic", res, 0.0, 1.0, emit_wall=1.0, last=7.75) == 7.75
    assert run.sys_next(None, res, 0.0, 1.0, latency_s=0.0, last=9.0) == 9.0


def test_silent_and_flagged_steps_have_no_emission_lag():
    def row(k, lag, **kw):
        a, b = k * 1.0, k * 1.0 + 1.0
        return {"k": k, "t_chunk_start": a, "t_chunk_end": b, "attempts": 1, **kw,
                "realtime": {"chunks": [k], "skipped": [], "lag_s": lag, "t_emit": b + lag, "latency_s": lag,
                             "queue_wait_s": 0.0, "history_last_t": None, "frames_sent": 0, "frames_available": 0,
                             "in_flight": 0}}

    sched = [(k * 1.0, k * 1.0 + 1.0) for k in range(4)]
    rows = [row(0, 0.5), row(1, 9.0, silent=True), row(2, 8.0, flagged=True), row(3, 0.7)]
    s = realtime.summary(rows, "dynamic", 1.0, sched, 0.0, 4.0, g1f_video_s=1.5)
    assert s["lag_s"]["max"] == 0.7 and s["lag_at_g1f"] is None and s["final_lag_s"] == 0.7
    assert s["n_calls"] == 4 and s["n_flagged"] == 1 and s["n_silent"] == 1 and s["latency_s"]["max"] == 9.0
    assert s["coverage"] == 0.75  # the silent step's window was processed; the flagged one's was not
    spec = importlib.util.spec_from_file_location("ra2", Path(run.__file__).parent / "analysis" / "realtime_analyze.py")
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    assert "not c.get(\"silent\")" in Path(spec.origin).read_text()


def _oracle_claims_are_causal(rd, realtime_run):
    tl = {}
    import csv
    with open(run.racecard.PROCESSED / "checkpoint_timeline.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["race_key"] == RACE and not r["duplicate_of"]:
                tl[float(r["t_video_first"])] = [int(x) for x in r["order"].split()]
    calls = {c["k"]: c for c in _rows(rd / "calls" / f"{RACE}.sys-oracle_template.ticker.jsonl")}
    claims = [x for x in _rows(rd / f"{RACE}.sys-oracle_template.ticker.jsonl") if x["kind"] == "claim"]
    assert claims
    for x in claims:
        c = calls[x["chunk"]]
        newest = max(c["feed"]["t_video"])
        assert x["state"]["order"] == tl[newest]  # the official order of a checkpoint shown to this step
        assert newest <= (c["t_dispatch"] if realtime_run else c["t_chunk_end"]) <= x["t_video"]


def test_oracle_claims_are_causal_offline(tmp_path):
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, "--jobs", "sys:oracle_template:ticker",
                     "--oracle-stream"]) == 0
    _oracle_claims_are_causal(rd, False)


def test_oracle_claims_are_causal_realtime(tmp_path, monkeypatch):
    _shorten(monkeypatch)
    race = run.racecard.load_race(RACE)
    s0 = race["start_offset_s"]
    stub = [{"race_key": RACE, "t_video": round(s0 + 0.4, 3), "shot": "unknown", "order": [3, 1, 2],
             "finish_line": False, "stub": "x"},
            {"race_key": RACE, "t_video": round(s0 + 1.1, 3), "shot": "unknown", "order": [1, 3, 2],
             "finish_line": True, "stub": "x"}]
    monkeypatch.setattr(run, "stub_stream", lambda key: stub)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, *FAST, "--jobs", "sys:oracle_template:ticker",
                     "--oracle-stream", "--realtime", "dynamic"]) == 0
    calls = _rows(rd / "calls" / f"{RACE}.sys-oracle_template.ticker.jsonl")
    claims = [x for x in _rows(rd / f"{RACE}.sys-oracle_template.ticker.jsonl") if x["kind"] == "claim"]
    assert [x["state"]["order"] for x in claims] == [[3, 1, 2], [1, 3, 2]]
    by_k = {c["k"]: c for c in calls}
    for x, row in zip(claims, stub):
        assert row["t_video"] <= by_k[x["chunk"]]["t_dispatch"] <= x["t_video"]


def test_verify_reports_a_bad_config_job_as_fail(tmp_path):
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, "--jobs", "sys:floor_colour:ticker"]) == 0
    cfg = json.loads((rd / "config.json").read_text())
    (rd / "config.json").write_text(json.dumps({**cfg, "jobs": ["sys:floor_colour"]}))
    rc, rep, st = _verify(rd)
    assert rc == 1 and st["jobs listed in config.json"] == "fail"


def test_plan_check_catches_a_wrong_n_step(tmp_path):
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, "--jobs", "sys:floor_colour:ticker"]) == 0
    cfg = json.loads((rd / "config.json").read_text())
    calls = _rows(rd / "calls" / f"{RACE}.sys-floor_colour.ticker.jsonl")
    sched = [tuple(ab) for _, ab in run.schedule_of(cfg)]
    assert run.check_sys_plan(cfg, sched, calls)[0] == []
    calls[1]["n_step"] = 5
    assert any("n_step" in p[1] for p in run.check_sys_plan(cfg, sched, calls)[0])


def test_matrix_gate_uses_the_upper_bound(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(rm, "estimate", lambda item, backend, dynamic=False: seen.append(dynamic) or (
        0.9 if not dynamic else 0.2))
    p = tmp_path / "v.json"
    p.write_text(json.dumps([{"job": "sys:video2text:ticker", "policy": "dynamic", "chunk_s": 1.0}]))
    assert rm.main([str(tmp_path / "m"), "--races", RACE, "--variants", str(p), "--mock", "--dry-run",
                    "--per-run-cap", "0.5"]) == 0
    row = [r for r in _rows(tmp_path / "m" / "matrix.jsonl") if r["event"] == "dry-run"][0]
    assert row["est_usd"] == 0.9 and row["est_dynamic_usd"] == 0.2 and row["fits"] is False and seen == [False, True]


def test_precommit_only_before_the_first_call(tmp_path, monkeypatch):
    class Late(base.System):
        def step(self, ctx):
            ctx.call("s", "t", images=[ctx.frames[-1].jpeg])
            try:
                ctx.precommit_fallback(base.Line("too late", "fallback"))
            except Exception:
                pass  # swallowed: the harness still stops the run
            return base.StepResult([])

    ctx = base.FakeCtx(frames=[base.fake_frame(1.0)], replies=["x"])
    ctx.call("s", "t")
    with pytest.raises(RuntimeError, match="after the step's first"):
        ctx.precommit_fallback(base.Line("late", "fallback"))
    with pytest.raises(ValueError, match="precommitted"):
        base.FakeCtx().precommit_fallback(base.Line("claim", "claim"))
    _shorten(monkeypatch)
    real_load = systems.load
    monkeypatch.setattr(systems, "load", lambda n: Late if n == "late" else real_load(n))
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, *FAST, "--jobs", "sys:late:ticker"]) == 1
    assert "precommit_fallback after" in json.loads((rd / "metrics.json").read_text())["status"]


def test_verify_takes_the_dispatch_and_line_rules_from_the_snapshot(tmp_path):
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", *OR, "--jobs", "sys:floor_colour:ticker"]) == 0
    rc, rep, st = _verify(rd)
    plan = next(c for c in rep["checks"] if "plan and cover the schedule" in c["check"])
    assert rc == 0 and plan["detail"]["rules"] == "code snapshot"
    snap = rd / "code" / "run.py"  # a different rule in the snapshot changes the verdict
    old = "    plan, nxt, nt = early, 0, None"
    assert snap.read_text().count(old) == 1
    snap.write_text(snap.read_text().replace(old, '    plan, nxt, nt = early + [[0, "snapshot rule"]], 0, None'))
    rc, rep, st = _verify(rd)
    plan = next(c for c in rep["checks"] if "plan and cover the schedule" in c["check"])
    assert rc == 1 and plan["status"] == "fail" and [0, "snapshot rule"] in plan["detail"]["problems"]
