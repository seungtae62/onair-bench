"""Shared VLM order stream (commentary/order_stream.py): causal still choice, conf mapping, rows in the harness /
B3 / B4 format, rebuilt requests, the paid-run flag and budget refusals, and a short mock run (fake stills) that
verifies, with tampering caught. Offline: mock backend, no key, no network."""

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_openrouter as t  # noqa: E402

import llm  # noqa: E402
import order_stream as O  # noqa: E402
import prompt  # noqa: E402
import run  # noqa: E402
from systems import verifier_gated as V  # noqa: E402
from systems import writer_ungated as W  # noqa: E402

RACE = "1-20261107-04"
FIELD = list(range(1, 10))


def grid(t0=0.0, n=40):
    return [{"t": round(t0 + i / O.STILLS_FPS, 3), "src_frame": i * 15, "sha256": f"s{i}"} for i in range(n)]


# ---------------------------------------------------------------- causality
def test_stills_are_the_newest_three_before_the_dispatch():
    g = grid()
    assert O.MIN_STILL_AGE_S == run.MIN_T_AVAILABLE_LAG_S
    for k in range(80, 400):
        t = k / 40  # every 25 ms
        idx = O.pick_stills(g, t)
        if idx is None:
            assert t < 1.0 + O.MIN_STILL_AGE_S  # not enough history yet
            continue
        ts = [g[i]["t"] for i in idx]
        assert all(x <= t - O.MIN_STILL_AGE_S + 1e-9 for x in ts)  # never a still after the dispatch time
        assert [round(ts[2] - x, 3) for x in ts] == [1.0, 0.5, 0.0]  # oldest first, 0.5 s apart
        later = [s["t"] for s in g if ts[2] < s["t"] <= t - O.MIN_STILL_AGE_S + 1e-9]
        assert later == []  # the newest available one
    assert O.pick_stills(g, 1.0) is None and O.pick_stills(g, 1.05) == [0, 2, 4]


def test_window_cut_covers_the_first_call_and_runs_through_t1():
    t0, t1 = 4.35, 98.0
    a, b = O.stills_window(t0, t1)
    g = grid(a, round((b - a) * O.STILLS_FPS))
    assert O.pick_stills(g, t0) is not None and g[-1]["t"] < t1 + 1 / O.STILLS_FPS
    assert any(t1 - 1 / O.STILLS_FPS < x["t"] <= t1 for x in g)  # the grid holds the last still at or before t1


@pytest.mark.parametrize("t1", [5.0, 5.1])  # on the grid (a still exactly at t1) and off the grid
def test_no_call_once_its_newest_still_would_be_after_t1(t1):
    g, age = [x for x in grid(0.0, 30) if x["t"] <= t1], O.MIN_STILL_AGE_S  # the grid ends at the last still <= t1
    assert g[-1]["t"] == 5.0
    assert not O.past_window(g, 5.0 + age) and O.pick_stills(g, 5.0 + age)[-1] == 20  # the still at 5.0 counts
    assert not O.past_window(g, 5.25 + age - 0.001)
    assert O.past_window(g, 5.25 + age)  # the next still (5.25 > t1) would be picked: same tolerance as pick_stills
    assert O.past_window(g, 9.0)


@pytest.mark.parametrize("t1", [5.0, 5.05, 5.1249, 5.125, 5.2, 5.2499, 5.25, 13.7, 20.0])
def test_the_cut_keeps_the_last_still_at_or_before_t1(tmp_path, monkeypatch, t1):
    monkeypatch.setattr(O.video, "cut_frames", t._fake_frames)
    a, b = O.stills_window(1.25, t1)
    cut = {"a": a, "b": b, "t_max": t1, "fps": 4, "quality": 3, "condition": "masked", "block_s": 10.0,
           "src_fps": 60.0, "src_start": 0.0}
    g = O.cut_stills("x.mp4", cut, tmp_path)
    ts = [x["t"] for x in g]
    assert ts[-1] <= t1 + 1e-9 and ts[-1] + 0.25 > t1  # the last still at or before t1, none after it
    assert ts == [round(a + i * 0.25, 3) for i in range(len(ts))]  # regular grid across the 10 s blocks


def test_wait_never_sleeps_a_negative_time():
    slept = []
    clock = iter([0.999, 1.004])  # the clock passes not_before between two reads (the old race)
    O.wait_until(1.0, lambda: next(clock), slept.append)
    assert slept == [pytest.approx(0.001)]
    clock = iter([1.002])
    O.wait_until(1.0, lambda: next(clock), slept.append)
    assert slept == [pytest.approx(0.001)]  # already past: no sleep at all


# ---------------------------------------------------------------- reply parsing and conf mapping
def parse(d, field=FIELD):
    return O.parse_reply(json.dumps(d) if not isinstance(d, str) else d, field)


def test_conf_mapping_and_rejected_entries():
    out, info = parse({"order": [3, None, 5, 3, 42, "7"], "confidence": [0.9, 0, 0.6, 0.8, 0.7, 0.95],
                       "unidentified": 1, "finish_line": True})
    assert out["order"] == [3, None, 5, None, None, 7]  # repeat, off-card -> null in place; "7" coerced
    assert out["conf"] == [0.5, 0.0, 0.6, 0.0, 0.0, 0.95]  # 3 was placed twice: its kept place is unsure
    assert out["finish_line"] is True and out["unidentified"] == 1
    assert info["parse_status"] == "repaired" and info["n_rejected"] == 2 and info["conf_aligned"]
    out, info = parse({"order": [3, 5, 7], "confidence": [0.9, 0.8], "unidentified": 0, "finish_line": False})
    assert out["conf"] == [0.5, 0.5, 0.5] and not info["conf_aligned"]  # lengths differ: none can be trusted
    out, info = parse({"order": [3, 5], "confidence": [0.9, None], "unidentified": 0, "finish_line": False})
    assert out["conf"] == [0.9, 0.5] and info["n_conf_missing"] == 1  # one unusable value -> 0.5
    out, info = parse({"order": [2, 1], "confidence": [1.0, 0.3], "unidentified": 0, "finish_line": False})
    assert info["parse_status"] == "ok" and out["conf"] == [1.0, 0.3]
    out, info = parse({"order": [2], "confidence": [1.7], "unidentified": 0, "finish_line": False})
    assert out["conf"] == [0.5] and info["parse_status"] == "repaired"  # out of range -> unsure
    for bad in ("not json", json.dumps({"order": "3, 1"}), json.dumps({"order": [], "confidence": []}), "",
                json.dumps({"order": [None, None], "confidence": [0, 0]}),  # nobody identified: no row
                json.dumps({"order": [42, 77], "confidence": [0.9, 0.9]})):  # all off the card: no row
        assert parse(bad)[1]["parse_status"] == "invalid"
    assert parse(json.dumps({"order": [None, None]}))[1]["parse_error"] == "no identified horse"
    out, info = parse('Here: ```json\n{"order": [4, 1], "confidence": [0.9, 0.9], "unidentified": 0, '
                      '"finish_line": false}\n```')
    assert out["order"] == [4, 1] and info["json"] == "fenced" and info["parse_status"] == "repaired"


def call_rec(n=0, t_video=10.0, t_dispatch=10.1, latency=2.4):
    return {"n": n, "t_video": t_video, "t_dispatch": t_dispatch, "t_available": round(t_dispatch + latency, 3),
            "latency_s": latency, "stills_t": [t_video - 1.0, t_video - 0.5, t_video]}


def test_rows_are_read_by_the_harness_and_b3_b4():
    out, info = parse({"order": [5, 2, None, 7], "confidence": [0.92, 0.4, 0, 0.8], "unidentified": 1,
                       "finish_line": False})
    row = O.stream_row(RACE, O.DEFAULT_MODEL, call_rec(), out, info)
    assert set(row) >= {"race_key", "t_video", "t_available", "order", "units", "shot", "finish_line"}
    assert row["units"] == [{"saddle_no": 5, "conf": 0.92, "pos": 1}, {"saddle_no": 2, "conf": 0.4, "pos": 2},
                            {"saddle_no": None, "conf": 0.0, "pos": 3}, {"saddle_no": 7, "conf": 0.8, "pos": 4}]
    assert run.gate_kind([row]) == "t_available" and run.early_t_available([row]) == []
    assert prompt.order_text(row) == "5, 2?, ?, 7"  # conf 0.4 <= UNSURE_CONF -> "#2?"
    assert prompt.feed_text([row], 6.85).endswith("view unknown: 5, 2?, ?, 7")
    assert W.order_tokens(row) == ["#5", "#2?", "?", "#7"] and W.confident_front(row) == [5]
    v = V.vstate(row)
    assert v["order"] == [5, None, None, 7] and v["unsure"] == {2}
    line = O.row_line(row)
    assert json.loads(line) == row and line.endswith("\n")


def test_request_record_rebuilt_without_the_image_bytes_equals_the_sent_body():
    shape = llm.OpenRouterBackend("mock-no-key", O.DEFAULT_MODEL, provider=llm.openrouter_provider(["openai"]),
                                  reasoning_effort="low", schema_name=O.SCHEMA_NAME)
    card, jpegs = "card text", [b"\xff\xd8a", b"\xff\xd8b", b"\xff\xd8c"]
    sent = shape.chat_record(O.messages(card, jpegs), schema=O.SCHEMA, max_tokens=1024)
    rebuilt = O.request_record(shape, card, [llm.sha256_bytes(j) for j in jpegs], 1024)
    assert rebuilt == sent
    body = sent["body"]
    assert body["max_tokens"] == 1024 and body["reasoning"] == {"effort": "low"}
    assert body["provider"]["only"] == ["openai"] and body["provider"]["data_collection"] == "deny"
    assert body["response_format"]["json_schema"]["name"] == "running_order"
    parts = body["messages"][0]["content"]
    assert [p["text"] for p in parts if p["type"] == "text"][1:4] == list(O.FRAME_LABELS)


def test_mock_replies_use_only_the_call_number_and_the_field():
    r = O.mock_reply(FIELD)
    assert r(5, {"anything": 1}) == r(5, None) and r(13, None).startswith("I cannot")
    d = json.loads(r(4, None))
    assert set(d["order"]) - {None} <= set(FIELD) and len(d["confidence"]) == len(d["order"])


# ---------------------------------------------------------------- money
def no_key(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the API key must not be read")
    monkeypatch.setattr(llm, "load_api_key", boom)


@pytest.mark.parametrize("extra,msg", [
    ([], "pass --paid"),
    (["--paid"], "--budget-usd"),
    (["--paid", "--budget-usd", "1"], "--price-in"),
    (["--paid", "--mock", "--budget-usd", "1"], "exclude"),
    (["--mock-latency-s", "1"], "pass --paid"),
    (["--paid", "--budget-usd", "nan", "--price-in", "0.1", "--price-out", "0.5"], "finite"),
    (["--paid", "--budget-usd", "inf", "--price-in", "0.1", "--price-out", "0.5"], "finite"),
    (["--paid", "--budget-usd", "0", "--price-in", "0.1", "--price-out", "0.5"], "> 0"),
    (["--paid", "--budget-usd", "-1", "--price-in", "0.1", "--price-out", "0.5"], "> 0"),
    (["--paid", "--budget-usd", "1", "--price-in", "nan", "--price-out", "0.5"], "finite"),
    (["--paid", "--budget-usd", "1", "--price-in", "0.1", "--price-out", "inf"], "finite"),
    (["--paid", "--budget-usd", "1", "--price-in", "-0.1", "--price-out", "0.5"], ">= 0"),
    (["--paid", "--budget-usd", "1", "--price-in", "0", "--price-out", "0.5"], "> 0"),
    (["--paid", "--budget-usd", "1", "--price-in", "0.1", "--price-out", "0"], "> 0"),
    (["--mock", "--budget-usd", "inf"], "finite"),
    (["--mock", "--race", RACE], "repeats"),
    (["--mock", "--pre-s", "-1"], ">= 0"),
])
def test_paid_run_needs_explicit_flags(tmp_path, monkeypatch, extra, msg):
    no_key(monkeypatch)
    with pytest.raises(SystemExit, match=msg):
        O.main(["run", str(tmp_path / "r"), "--race", RACE, *extra])
    assert not (tmp_path / "r").exists()  # nothing written, nothing sent


def short_race(monkeypatch, win_time_s=2.0):
    real = O.racecard.load_race

    def load(key, *a, **k):
        r = real(key, *a, **k)
        r["win_time_s"] = win_time_s
        r["finish_video_s"] = round(r["start_offset_s"] + win_time_s, 3)
        return r

    monkeypatch.setattr(O.racecard, "load_race", load)
    monkeypatch.setattr(O.video, "cut_frames", t._fake_frames)
    monkeypatch.setattr(O.video, "probe_source", lambda p: {"fps": 60.0, "size": [1920, 1080], "duration": 120.0,
                                                            "codec": "h264", "start": 0.0})


def test_budget_stop_before_a_call(tmp_path, monkeypatch):
    short_race(monkeypatch)
    rd = tmp_path / "r"
    rc = O.main(["run", str(rd), "--race", RACE, "--mock", "--budget-usd", "0.0001"])
    assert rc == 1 and "budget stop before call 0" in json.loads((rd / "metrics.json").read_text())["status"]
    assert not list((rd / "requests").rglob("*.json")) if (rd / "requests").exists() else True


def verify(rd):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = O.main(["verify", str(rd), "--max-recut", "0"])
    rep = json.loads(buf.getvalue())
    return rc, {c["check"]: c["status"] for c in rep["checks"]}, rep


def test_short_mock_run_is_causal_and_verifies(tmp_path, monkeypatch):
    short_race(monkeypatch)
    rd = tmp_path / "r"
    assert O.main(["run", str(rd), "--race", RACE, "--mock", "--mock-latency-s", "0.3", "--min-interval-s", "0.5",
                   "--post-s", "1.0"]) == 0
    calls = [json.loads(x) for x in (rd / "calls" / f"{RACE}.jsonl").read_text().splitlines()]
    rows = [json.loads(x) for x in (rd / "stream.jsonl").read_text().splitlines()]
    assert len(calls) >= 6 and rows and len(rows) == sum(c["row"] for c in calls)
    for prev, c in zip([None] + calls, calls):
        assert all(s <= c["t_dispatch"] - O.MIN_STILL_AGE_S + 1e-6 for s in c["stills_t"])
        assert c["t_available"] >= c["t_dispatch"] and c["latency_s"] >= 0.25  # mock latency 0.3 s (wall clock)
        if prev:
            assert c["dispatch_wall"] >= prev["response_wall"] - 1e-3  # one call in flight
            assert c["t_dispatch"] >= prev["t_dispatch"] + 0.5 - 2e-3  # minimum interval
    assert run.early_t_available(rows) == [] and run.gate_kind(rows) == "t_available"
    assert all(r["t_available"] == next(c["t_available"] for c in calls if c["n"] == r["call"]) for r in rows)
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["max_tokens"] == 1024 and cfg["routing"]["reasoning_effort"] == "low"
    assert "plan TODO 15" in cfg["prompt_caching"] and (rd / "code" / "order_stream.py").is_file()
    rc, st, rep = verify(rd)
    assert rc == 0, rep
    resp = rd / "responses" / RACE / f"{rows[0]['call']:03d}.json"  # a reply edited after the run
    d = json.loads(resp.read_text())
    d["choices"][0]["message"]["content"] = d["choices"][0]["message"]["content"].replace("0.95", "0.15")
    resp.write_text(json.dumps(d))
    rc, st, _ = verify(rd)
    assert rc == 1 and st["files match manifest sha256"] == "fail"
    assert st["requests rebuilt and replies re-parsed from the code snapshot give the logged requests and rows"] == \
        "fail"


def test_causality_check_catches_a_still_after_the_dispatch(tmp_path, monkeypatch):
    short_race(monkeypatch)
    rd = tmp_path / "r"
    assert O.main(["run", str(rd), "--race", RACE, "--mock", "--min-interval-s", "0.5", "--post-s", "0.5"]) == 0
    cfg = json.loads((rd / "config.json").read_text())
    rc_ = json.loads((rd / "races" / f"{RACE}.json").read_text())
    calls = [json.loads(x) for x in (rd / "calls" / f"{RACE}.jsonl").read_text().splitlines()]
    bad, slack = O.causality(cfg, rc_, calls, 0.5, rd)
    assert bad == [] and len(slack) == len(calls) and min(slack) >= 0
    late = [{**c, "t_dispatch": round(c["t_dispatch"] - 0.3, 3)} if c["n"] == 2 else c for c in calls]
    probs = [p[1] for p in O.causality(cfg, rc_, late, 0.5)[0]]
    assert "a still after the dispatch time - 2/60 s" in probs or "stills are not the newest available at the " \
        "dispatch" in probs
    walls = [{**c, "latency_s": c["latency_s"] + 0.1} if c["n"] == 1 else c for c in calls]
    assert "walls / latency inconsistent" in [p[1] for p in O.causality(cfg, rc_, walls, 0.5)[0]]
    early = [{**c, "t_dispatch": round(c["t_dispatch"] + 5.0, 3)} if c["n"] == 1 else c for c in calls]
    assert "t_dispatch after t0 + dispatch_wall" in [p[1] for p in O.causality(cfg, rc_, early, 0.5)[0]]
    gap = [c for c in calls if c["n"] != 1]
    assert any("not contiguous" in p[1] for p in O.causality(cfg, rc_, gap, 0.5)[0])
    (rd / "requests" / RACE / "001.json").unlink()
    assert any(p[0] is None and "request files" in p[1] for p in O.causality(cfg, rc_, calls, 0.5, rd)[0])


# ---------------------------------------------------------------- flagged replies: charged, re-sends within the budget
def fake_or(replies):
    """OpenRouterBackend transport returning the given (status, body) replies in turn; records each request."""
    seen = []

    def transport(method, url, headers, body, timeout):
        seen.append(body)
        status, resp = replies[min(len(seen) - 1, len(replies) - 1)]
        return status, resp, json.dumps(resp), {}

    return transport, seen


FLAGGED = {"choices": [{"error": {"message": "output flagged as potentially harmful"}}],
           "usage": {"prompt_tokens": 8000, "completion_tokens": 300, "cost": 0.001}}
OK = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(
    {"order": [1, 2], "confidence": [0.9, 0.9], "unidentified": 0, "finish_line": False})}}],
      "usage": {"prompt_tokens": 8000, "completion_tokens": 400, "cost": 0.0012}}


def backend(transport):
    return llm.OpenRouterBackend("test-key", O.DEFAULT_MODEL, provider=llm.openrouter_provider(["openai"]),
                                 reasoning_effort="low", schema_name=O.SCHEMA_NAME, transport=transport)


def test_flagged_attempts_are_charged_at_their_token_cost():
    tr_, seen = fake_or([(200, FLAGGED), (200, FLAGGED), (200, OK)])
    budget = {"spent": 0.0, "limit": 1.0}
    res, cost, how = O.send_call(backend(tr_), O.messages("card", [b"a", b"b", b"c"]), 1024, budget, 0.002,
                                 O.DEFAULT_PRICES)
    assert len(seen) == 3 and res["flag_resends"] == 2 and not res.get("flagged")
    assert cost == round(0.001 + 0.001 + 0.0012, 8) and how == "2 flagged attempt(s) + usage.cost"
    assert all(b["max_tokens"] == 1024 for b in seen)


def test_a_resend_needs_room_for_one_more_worst_case():
    tr_, seen = fake_or([(200, FLAGGED), (200, OK)])
    budget = {"spent": 0.0, "limit": 0.0025}  # 0.001 flagged + 0.002 worst > 0.0025: no re-send
    res, cost, how = O.send_call(backend(tr_), O.messages("card", [b"a", b"b", b"c"]), 1024, budget, 0.002,
                                 O.DEFAULT_PRICES)
    assert len(seen) == 1 and res["flagged"] and res.get("resend_refused") == "budget"
    assert cost == 0.001 and how == "1 flagged attempt(s)"
    assert O.parse_reply(res["raw_text"], FIELD)[1]["parse_status"] == "invalid"  # no row for a flagged call


def test_flagged_attempt_without_a_cost_uses_its_usage_else_the_worst_case():
    no_cost = {**FLAGGED, "usage": {"prompt_tokens": 8000, "completion_tokens": 300}}
    res = {"flagged": True, "attempts_log": [{"outcome": llm.FLAGGED, "cost_usd": None,
                                              "usage": llm._or_usage(no_cost)},
                                             {"outcome": llm.FLAGGED, "cost_usd": None, "usage": None}]}
    cost, how = O.counted_cost(res, (0.1, 0.5), 0.003)
    assert cost == round((8000 * 0.1 + 300 * 0.5) / 1e6 + 0.003, 8) and how == "2 flagged attempt(s)"


# ---------------------------------------------------------------- review fixes: stop paths, logs, verify checks
def test_pre_s_guard_refuses_a_still_window_before_the_video(tmp_path, monkeypatch):
    short_race(monkeypatch)
    no_key(monkeypatch)
    with pytest.raises(SystemExit, match="before the video"):
        O.main(["run", str(tmp_path / "r"), "--race", RACE, "--mock", "--pre-s", "60"])
    assert not (tmp_path / "r").exists()


class Boom:
    """Backend whose 3rd call raises (exc, with a flagged attempt that cost 0.0007 in its attempt log)."""

    def __init__(self, exc):
        self.exc, self.n, self.mock = exc, 0, llm.MockBackend("m", chat_reply=O.mock_reply(FIELD))

    def chat(self, *a, **k):
        self.n += 1
        if self.n == 3:
            e = self.exc
            e.attempts = [{"outcome": llm.FLAGGED, "cost_usd": 0.0007, "usage": {}}, {"status": None, "body": None}]
            raise e
        return self.mock.chat(*a, **k)


@pytest.mark.parametrize("exc", [RuntimeError("HTTP 500"), KeyboardInterrupt()])
def test_a_call_that_does_not_return_is_charged_logged_and_recorded(tmp_path, monkeypatch, exc):
    short_race(monkeypatch)
    boom = Boom(exc)
    monkeypatch.setattr(O, "make_backend", lambda a, field: (llm.OpenRouterBackend(
        "mock-no-key", a.model, **O.routing(a)), boom))
    rd = tmp_path / "r"
    argv = ["run", str(rd), "--race", RACE, "--mock", "--min-interval-s", "0.5"]
    if isinstance(exc, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            O.main(argv)
    else:
        assert O.main(argv) == 1
    calls = [json.loads(x) for x in (rd / "calls" / f"{RACE}.jsonl").read_text().splitlines()]
    last = calls[-1]
    assert last["n"] == 2 and "error" in last and last["counted_usd"] == round(0.0007 + last["worst_usd"], 8)
    att = json.loads((rd / "responses" / RACE / "002.attempts.json").read_text())
    assert att["attempts_log"][0]["cost_usd"] == 0.0007
    m = json.loads((rd / "metrics.json").read_text())
    assert "error" in m["status"] and (rd / "manifest.json").is_file()
    assert m["spent_usd"] == round(sum(c["counted_usd"] for c in calls), 6)
    assert all((rd / "responses" / RACE / f"{c['n']:03d}.attempts.json").is_file() for c in calls)


def test_command_file_records_the_real_cli_arguments_and_estimate_without_calls(tmp_path, monkeypatch, capsys):
    short_race(monkeypatch)
    rd = tmp_path / "r"
    O.main(["run", str(rd), "--race", RACE, "--mock", "--budget-usd", "0.0001"])  # budget stop: no call at all
    cmd = (rd / "command.txt").read_text()
    assert cmd.strip().endswith(f"order_stream.py run {rd} --race {RACE} --mock --budget-usd 0.0001")
    capsys.readouterr()
    assert O.main(["estimate", str(rd)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["prompt_tokens_per_call"] > 3 * O.IMAGE_TOKENS_1080P and rep["mock_run"]["calls"] == 0


def test_verify_rebuilds_the_card_from_racecard(tmp_path, monkeypatch):
    short_race(monkeypatch)
    rd = tmp_path / "r"
    assert O.main(["run", str(rd), "--race", RACE, "--mock", "--min-interval-s", "0.5", "--post-s", "0.5"]) == 0
    rc, st, rep = verify(rd)
    assert rc == 0 and st[f"{RACE}: race card rebuilt from racecard equals the logged card"] == "pass"
    assert st["data files (racecard inputs) match their sha256 in config"] == "pass"
    races = rd / "races" / f"{RACE}.json"
    d = json.loads(races.read_text())
    d["card"] = d["card"].replace("Seoul", "Busan")
    races.write_text(json.dumps(d))
    rc, st, _ = verify(rd)
    assert rc == 1 and st[f"{RACE}: race card rebuilt from racecard equals the logged card"] == "fail"


# ---------------------------------------------------------------- follow-ups: spend re-derivation, SIGTERM, slack
class Boom2(Boom):
    """As Boom, but the flagged attempt has neither a cost nor a usage (charged at the worst case)."""

    def chat(self, *a, **k):
        self.n += 1
        if self.n == 3:
            self.exc.attempts = [{"outcome": llm.FLAGGED, "cost_usd": None, "usage": None}]
            raise self.exc
        return self.mock.chat(*a, **k)


def test_unknown_cost_flagged_attempt_in_flight_is_charged_at_the_worst_case(tmp_path, monkeypatch):
    short_race(monkeypatch)
    boom = Boom2(RuntimeError("HTTP 500"))
    monkeypatch.setattr(O, "make_backend", lambda a, field: (llm.OpenRouterBackend(
        "mock-no-key", a.model, **O.routing(a)), boom))
    rd = tmp_path / "r"
    assert O.main(["run", str(rd), "--race", RACE, "--mock", "--min-interval-s", "0.5"]) == 1
    last = [json.loads(x) for x in (rd / "calls" / f"{RACE}.jsonl").read_text().splitlines()][-1]
    assert last["counted_usd"] == round(2 * last["worst_usd"], 8)
    rc, st, rep = verify(rd)
    assert st[f"{RACE}: counted spend re-derived from the attempts logs"] == "pass", rep


def test_verify_re_derives_the_counted_spend(tmp_path, monkeypatch):
    short_race(monkeypatch)
    rd = tmp_path / "r"
    assert O.main(["run", str(rd), "--race", RACE, "--mock", "--min-interval-s", "0.5", "--post-s", "0.5"]) == 0
    rc, st, rep = verify(rd)
    assert rc == 0 and st[f"{RACE}: counted spend re-derived from the attempts logs"] == "pass"
    p = rd / "calls" / f"{RACE}.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows[1]["counted_usd"] = rows[1]["counted_usd"] / 2  # an under-counted call
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    rc, st, _ = verify(rd)
    assert rc == 1 and st[f"{RACE}: counted spend re-derived from the attempts logs"] == "fail"


def test_sigterm_is_recorded_like_an_interrupt(tmp_path, monkeypatch):
    import os
    import signal

    class Term(Boom):
        def chat(self, *a, **k):
            self.n += 1
            if self.n == 3:
                os.kill(os.getpid(), signal.SIGTERM)  # the handler raises KeyboardInterrupt inside the call
            return self.mock.chat(*a, **k)

    short_race(monkeypatch)
    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(O, "make_backend", lambda a, field: (llm.OpenRouterBackend(
        "mock-no-key", a.model, **O.routing(a)), Term(None)))
    rd = tmp_path / "r"
    with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
        O.main(["run", str(rd), "--race", RACE, "--mock", "--min-interval-s", "0.5"])
    assert signal.getsignal(signal.SIGTERM) is before  # restored
    last = [json.loads(x) for x in (rd / "calls" / f"{RACE}.jsonl").read_text().splitlines()][-1]
    assert last["n"] == 2 and "KeyboardInterrupt" in last["error"]
    assert last["counted_usd"] == last["worst_usd"]
    m = json.loads((rd / "metrics.json").read_text())
    assert "KeyboardInterrupt" in m["status"] and (rd / "manifest.json").is_file()


def test_late_dispatches_are_a_warning_not_a_failure(tmp_path, monkeypatch):
    short_race(monkeypatch)
    rd = tmp_path / "r"
    assert O.main(["run", str(rd), "--race", RACE, "--mock", "--min-interval-s", "0.5", "--post-s", "0.5"]) == 0
    monkeypatch.setattr(O, "SLACK_WARN_S", -1.0)  # every dispatch counts as late
    rc, st, rep = verify(rd)
    name = f"{RACE}: no dispatch more than -1.0 s after the policy allowed it"
    assert rc == 0 and rep["result"] == "PASS" and st[name] == "warn"


def test_custom_base_needs_flag(monkeypatch):
    """A redirected endpoint (e.g. a local gateway shim) is refused unless --allow-custom-base is given."""
    from types import SimpleNamespace
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:1/v1")
    a = SimpleNamespace(mock=False, model="openai/gpt-6.1-terra", provider_only=["openai"], reasoning_effort="low")
    with pytest.raises(SystemExit, match="allow-custom-base"):
        O.make_backend(a, [1, 2, 3])
    a.allow_custom_base = True
    _, backend = O.make_backend(a, [1, 2, 3])
    assert backend.base_url == "http://127.0.0.1:1/v1"
