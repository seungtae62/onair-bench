"""Real-time replay (run.py --realtime): policies on a wall clock, records, verify, stops. Offline: mock backend with
latency, fake frames, and a race shortened to a 2 s window (0.25 s chunks) so each replay takes a few seconds."""

import json
import os
import shutil
import signal
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import loadguard
import test_openrouter as t

import llm
import realtime
import run

RACE = "1-20261107-04"
STEM = f"{RACE}.vlm.ticker"
FAST = ["--chunk-s", "0.25", "--fps", "16", "--pre-s", "0.25", "--post-s", "0.25"]  # 8 chunks, 4 frames each


def _shorten(mp):
    real = run.racecard.load_race

    def load(key, *a, **k):
        r = real(key, *a, **k)
        r["win_time_s"] = 1.5
        r["finish_video_s"] = round(r["start_offset_s"] + 1.5, 3)
        return r

    mp.setattr(run.racecard, "load_race", load)
    mp.setattr(run, "checkpoint_times", lambda key: {"G1F": 7.7})  # chunk 4 = [7.6, 7.85)
    mp.setattr(run.video, "cut_frames", t._fake_frames)


@pytest.fixture(autouse=True)
def short(monkeypatch):
    _shorten(monkeypatch)


def _argv(rd, policy, latency, *extra, jobs="vlm:ticker"):
    return ["run", str(rd), "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", jobs,
            "--realtime", policy, "--mock-latency-s", str(latency), *FAST, *extra]


def _rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def _calls(rd):
    return _rows(rd / "calls" / f"{STEM}.jsonl")


def _req(rd, k):
    return json.loads((rd / "requests" / STEM / f"{k:03d}.json").read_text())


def _ctx(req):
    return run.request_context(req["request"])


def _rt(rd):
    return json.loads((rd / "metrics.json").read_text())["jobs"][0]["realtime"]


def _verify(rd, capsys):
    capsys.readouterr()
    rc = run.main(["verify", str(rd)])
    return rc, json.loads(capsys.readouterr().out)


def test_queue_lag_grows_when_latency_exceeds_chunk(tmp_path, capsys):
    assert run.main(_argv(tmp_path, "queue", 0.4)) == 0
    calls, rt = _calls(tmp_path), _rt(tmp_path)
    lag = [c["realtime"]["lag_s"] for c in calls]
    assert [c["k"] for c in calls] == list(range(8)) and rt["n_skipped"] == 0
    assert all(b > a for a, b in zip(lag, lag[1:])) and lag[-1] - lag[0] > 0.8  # +0.15 s per chunk
    assert rt["final_lag_below_chunk"] is False and rt["backlog_bounded"] is False
    assert rt["lag_slope_s_per_s"] > 0.4 and rt["max_in_flight"] == 1 and rt["retried_calls"] == []
    lines = _rows(tmp_path / f"{STEM}.jsonl")
    assert all(ln["t_video"] == c["realtime"]["t_emit"] and ln["lag_s"] == c["realtime"]["lag_s"] and
               ln["policy"] == "queue" and ln["skipped"] == [] for ln, c in zip(lines, calls))
    assert rt["lag_at_g1f"]["chunk"] == 4 and rt["lag_at_finish"]["chunk"] == 7 and rt["coverage"] == 1.0
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 0 and rep["result"] == "PASS" and rep["skipped"] == [], rep
    assert "cannot be re-derived" in rep["info"]["realtime"]
    assert json.loads((tmp_path / "manifest.json").read_text())["realtime_note"] == realtime.NOTE


def test_queue_lag_stays_bounded_when_latency_below_chunk(tmp_path):
    assert run.main(_argv(tmp_path, "queue", 0.1)) == 0
    rt, calls = _rt(tmp_path), _calls(tmp_path)
    tm = loadguard.Timing(loadguard.lateness(calls, "queue", 0.1, 0.25))  # wall-clock bounds under host load
    assert rt["n_calls"] == 8
    tm.lt(rt["lag_s"]["max"], 0.25, "lag max")
    tm.lt(rt["final_lag_s"], 0.25, "final lag (final_lag_below_chunk)")
    if not rt["backlog_bounded"]:
        tm.lt(rt["backlog_wait_s"], 0.25, "backlog wait (backlog_bounded)")
    tm.lt(rt["queue_wait_s"]["max"], 0.1, "queue wait max")
    slope, span = abs(rt["lag_slope_s_per_s"]), calls[-1]["t_chunk_end"] - calls[0]["t_chunk_end"]
    if slope >= 0.1:  # a delay d late in the run moves the slope by about 2 d / span
        tm.exceed((slope - 0.1) * span / 2, f"|lag slope| {slope} >= 0.1 s/s")
    tm.done()


def test_latest_skips_chunks_and_its_windows_cover_the_race(tmp_path, capsys):
    assert run.main(_argv(tmp_path, "latest", 0.4)) == 0
    calls, rt = _calls(tmp_path), _rt(tmp_path)
    tm = loadguard.Timing(loadguard.lateness(calls, "latest", 0.4, 0.25))  # wall-clock bounds under host load
    windows = [c["realtime"]["chunks"] for c in calls]
    assert [k for w in windows for k in w] == list(range(8))  # contiguous, every chunk shown once
    assert 0 < rt["n_skipped"] == 8 - len(calls) and rt["coverage"] == 1.0
    assert rt["frames_sent"] < rt["frames_available"] and all(c["media"]["n"] <= 4 for c in calls)
    multi = next(c for c in calls if len(c["realtime"]["chunks"]) > 1)
    assert multi["realtime"]["skipped"] == multi["realtime"]["chunks"][:-1]
    req, n = _req(tmp_path, multi["k"]), multi["media"]["n"]
    fps = n / (multi["t_chunk_end"] - multi["t_chunk_start"])
    turn = req["request"]["body"]["messages"][1]["content"][-1]["text"]
    assert f"{n} pictures in time order, one every {1 / fps:.2f} seconds" in turn
    assert req["media"]["parts"][-1]["chunk"] == multi["k"]  # the newest frame is always sent
    tm.lt(rt["lag_s"]["max"], 0.4 + 0.25 + 0.15, "lag max")  # latency + at most one chunk of waiting (+ slack)
    if not rt["backlog_bounded"]:
        tm.lt(rt["backlog_wait_s"], 0.25, "backlog wait (backlog_bounded)")
    assert rt["final_lag_below_chunk"] is False  # bounded, but lag > chunk
    assert rt["lag_from_window_start_s"]["max"] > rt["lag_s"]["max"]  # multi-chunk windows start further back
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 0 and rep["result"] == "PASS", rep
    tm.done()


def test_overlap_history_excludes_in_flight_lines(tmp_path, capsys):
    assert run.main(_argv(tmp_path, "overlap", 0.6)) == 0
    calls, rt = _calls(tmp_path), _rt(tmp_path)
    tm = loadguard.Timing(loadguard.lateness(calls, "overlap", 0.6, 0.25))  # wall-clock bounds under host load
    if rt["max_in_flight"] < 3:  # each missing call in flight needs about one chunk of delay
        tm.exceed(0.25 * (3 - rt["max_in_flight"]), f"max_in_flight {rt['max_in_flight']} < 3")
    tm.ge(rt["history_staleness_s"]["mean"], 0.5 - 0.01, "history staleness mean")  # a late dispatch is less stale
    if not rt["backlog_bounded"]:
        tm.lt(rt["backlog_wait_s"], 0.25, "backlog wait (backlog_bounded)")
    assert rt["final_lag_below_chunk"] is False
    assert _ctx(_req(tmp_path, 1)).endswith("(nothing yet)\n")  # call 0 still in flight
    by_k = {c["k"]: c for c in calls}
    for c in calls:
        ctx = _ctx(_req(tmp_path, c["k"]))
        dw = c["realtime"]["dispatch_wall"]
        for o in calls:
            said = llm.parse_commentary(o["raw_text"])[0] + "\n" in ctx.split("SO FAR", 1)[1] + "\n"
            assert said == (o["realtime"]["response_wall"] <= dw), (c["k"], o["k"])
        assert c["realtime"]["in_flight"] == sum(o["realtime"]["dispatch_wall"] < dw < o["realtime"]["response_wall"]
                                                 for o in by_k.values() if o["k"] < c["k"])
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 0 and rep["result"] == "PASS", rep
    tm.done()


@pytest.fixture(scope="module")
def latest_run(tmp_path_factory):
    rd = tmp_path_factory.mktemp("latest") / "run"
    with pytest.MonkeyPatch.context() as mp:
        _shorten(mp)
        assert run.main(_argv(rd, "latest", 0.4)) == 0
    assert any(len(c["realtime"]["chunks"]) > 1 for c in _calls(rd))
    return rd


def _edit(path, fn):
    rows = _rows(path) if path.suffix == ".jsonl" else [json.loads(path.read_text())]
    fn(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) if path.suffix == ".jsonl" else json.dumps(rows[0]))


@pytest.mark.parametrize("target", ["lag", "dispatch_wall", "n_prior", "history", "frames", "cuts", "order"])
def test_verify_fails_on_tampered_realtime_records(latest_run, tmp_path, capsys, target):
    rd = tmp_path / "run"
    shutil.copytree(latest_run, rd)
    calls = _calls(rd)
    multi = next(c["k"] for c in calls if len(c["realtime"]["chunks"]) > 1)
    req = rd / "requests" / STEM / f"{multi:03d}.json"
    cp = rd / "calls" / f"{STEM}.jsonl"
    if target == "lag":
        _edit(cp, lambda rows: rows[2]["realtime"].update(lag_s=rows[2]["realtime"]["lag_s"] - 0.5))
    elif target == "dispatch_wall":  # dispatched before the chunk existed, in both records
        for p in (req, cp):
            _edit(p, lambda rows: [r["realtime"].update(dispatch_wall=0.0) for r in rows if r.get("chunk", r.get("k"))
                                   == multi])
    elif target == "n_prior":
        _edit(req, lambda rows: rows[0]["realtime"].update(n_prior=0))
    elif target == "history":
        def swap(rows):
            part = rows[0]["request"]["body"]["messages"][1]["content"][0]
            assert "mock line 1\n" in part["text"]
            part["text"] = part["text"].replace("mock line 1\n", "mock line 9\n")
        _edit(req, swap)
    elif target == "frames":
        _edit(req, lambda rows: rows[0]["media"]["parts"][0].update(sha256="0" * 64))
    elif target == "cuts":
        _edit(rd / "realtime" / f"{STEM}.cuts.json", lambda rows: rows[0]["chunks"][multi]["parts"].reverse())
    else:  # rows swapped out of emission order
        rows = cp.read_text().splitlines(keepends=True)
        cp.write_text("".join([rows[1], rows[0], *rows[2:]]))
    rc, rep = _verify(rd, capsys)
    failed = {c["check"].split(": ", 1)[-1] for c in rep["checks"] if c["status"] == "fail"}
    assert rc == 1 and rep["result"] == "FAIL" and "files match manifest sha256" in failed
    want = {"lag": "call rows match their dispatch; wall times consistent",
            "dispatch_wall": "dispatch plan follows the latest policy and covers the schedule",
            "n_prior": "request history = lines emitted before dispatch",
            "history": "request history = lines emitted before dispatch",
            "frames": "sent frames = planned subsample of the pre-cut chunks",
            "cuts": "sent frames = planned subsample of the pre-cut chunks",
            "order": "call rows match their dispatch; wall times consistent"}[target]
    assert want in failed, failed


class _SigintMock(llm.MockBackend):
    """Sends SIGINT to the process from a worker thread on call `at` (as Ctrl-C would), then keeps going."""

    def __init__(self, at, latency_s):
        super().__init__(latency_s=latency_s)
        self.at = at

    def generate(self, *a, **k):
        if len(self.requests) + 1 == self.at:
            os.kill(os.getpid(), signal.SIGINT)
        return super().generate(*a, **k)


def test_sigint_from_worker_charges_calls_in_flight_and_resume_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "make_backend", lambda args: _SigintMock(at=4, latency_s=0.6))
    argv = _argv(tmp_path, "overlap", 0.6)
    with pytest.raises(KeyboardInterrupt):
        run.main(argv)
    mb = _rows(tmp_path / "maybe_billed.jsonl")
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert mb and all(r["outcome"] == llm.INTERRUPTED and r["est_cost_usd"] > 0 for r in mb)
    assert sorted(r["chunk"] for r in mb) == [x["chunk"] for x in m["in_flight"]]
    recorded = {c["k"] for c in _calls(tmp_path)}
    assert not recorded & {r["chunk"] for r in mb}  # each request counted once
    assert m["maybe_billed_cost_usd"] == pytest.approx(sum(r["est_cost_usd"] for r in mb))
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "interrupted: KeyboardInterrupt"
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 3 and rep["result"] == "PARTIAL", rep
    with pytest.raises(SystemExit, match="realtime runs cannot be resumed"):
        run.main([*argv, "--resume"])
    with pytest.raises(SystemExit, match="realtime runs cannot be resumed"):  # without --realtime as well
        run.main(["run", str(tmp_path), "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", "vlm:ticker",
                  *FAST, "--resume"])


def test_budget_stop_under_overlap_waits_for_calls_in_flight(tmp_path, capsys):
    assert run.main(_argv(tmp_path, "overlap", 0.6, "--budget-usd", "0.006")) == 1
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["status"].startswith("failed: RuntimeError: budget stop") and "in flight" in m["status"]
    reqs = sorted(p.name for p in (tmp_path / "requests" / STEM).glob("*.json"))
    calls = _calls(tmp_path)
    assert 1 < len(calls) == len(reqs) < 8  # every dispatched call was awaited and recorded
    assert not (tmp_path / "maybe_billed.jsonl").exists() and m["total_cost_usd"] <= 0.006 and m["in_flight"] is None
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 3 and rep["result"] == "PARTIAL", rep


class _FailingMock(llm.MockBackend):
    def __init__(self, at, kind, latency_s):
        super().__init__(latency_s=latency_s)
        self.at, self.kind = at, kind

    def generate(self, *a, **k):
        if len(self.requests) + 1 == self.at:
            self.requests.append(None)
            if self.kind == "402":
                raise llm.OpenRouterError(402, {"error": {"message": "would exceed your available credits"}})
            e = OSError("connection reset after the body was sent")
            e.attempts = [{"attempt": 1, "status": None, "outcome": llm.SENT, "error": "reset", "body": None}]
            raise e
        return super().generate(*a, **k)


@pytest.mark.parametrize("kind", ["402", "sent"])
def test_failed_call_under_overlap_stops_dispatch_and_records_the_rest(tmp_path, monkeypatch, capsys, kind):
    monkeypatch.setattr(run, "make_backend", lambda args: _FailingMock(at=3, kind=kind, latency_s=0.6))
    assert run.main(_argv(tmp_path, "overlap", 0.6)) == 1
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert ("HTTP 402" in m["status"]) if kind == "402" else ("OSError" in m["status"])
    reqs = sorted(int(p.stem) for p in (tmp_path / "requests" / STEM).glob("*.json"))
    calls = _calls(tmp_path)
    assert 2 not in {c["k"] for c in calls} and sorted([c["k"] for c in calls] + [2]) == reqs  # others recorded
    assert reqs[-1] <= 3  # no dispatch after the failure was seen (call 3 may already have been in flight)
    mb = _rows(tmp_path / "maybe_billed.jsonl") if (tmp_path / "maybe_billed.jsonl").exists() else []
    assert [r["outcome"] for r in mb] == ([] if kind == "402" else [llm.SENT])
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 3 and rep["info"][f"{STEM}: requests without a completed call"] == ["002.json"], rep


@pytest.mark.parametrize("extra, msg", [
    (["--jobs", "hybrid:ticker", "--input", "video"], "vlm jobs with --input frames only"),  # pipeline jobs: allowed
    (["--input", "video"], "vlm jobs with --input frames only"),
    (["--chunk-index", "3"], "drop --chunk-index"),
])
def test_realtime_refusals_write_nothing(tmp_path, extra, msg):
    with pytest.raises(SystemExit, match=msg):
        run.main([*_argv(tmp_path / "r", "queue", 0.1), *extra])
    assert not (tmp_path / "r").exists()


def test_mock_latency_needs_mock_and_is_non_negative(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-not-real")
    base = ["run", str(tmp_path / "r"), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker", *FAST]
    with pytest.raises(SystemExit, match="need --mock"):
        run.main([*base, "--mock-latency-s", "1"])
    with pytest.raises(SystemExit, match="must be >= 0"):
        run.main([*base, "--mock", "--mock-jitter-s", "-1"])
    assert not (tmp_path / "r").exists()


def test_mock_latency_is_seeded_and_bounded():
    b = llm.MockBackend(latency_s=4.3, jitter_s=1.0)
    d = [b.delay(i) for i in range(1, 200)]
    assert d == [llm.MockBackend(latency_s=4.3, jitter_s=1.0).delay(i) for i in range(1, 200)]
    assert all(3.3 <= x <= 5.3 for x in d) and len(set(d)) > 150
    assert llm.MockBackend().delay(1) == 0.0 and llm.MockBackend().generate("S", "C", "T")["latency_s"] == 0.0


def test_subsample_keeps_the_newest_frame_with_even_spacing():
    assert realtime.subsample(10, 10) == list(range(10)) and realtime.subsample(3, 10) == [0, 1, 2]
    assert realtime.subsample(20, 10) == list(range(1, 20, 2)) and realtime.subsample(30, 10) == list(range(2, 30, 3))
    for n in range(11, 60):
        pick = realtime.subsample(n, 10)
        assert len(pick) == 10 and pick[-1] == n - 1 and all(b > a for a, b in zip(pick, pick[1:]))


def test_next_window_per_policy():
    avail = [0.25, 0.5, 0.75, 1.0]
    assert realtime.next_window("queue", 0, avail, 0.2, 0) is None  # nothing seen yet
    assert realtime.next_window("queue", 1, avail, 0.9, 1) is None  # one at a time
    assert realtime.next_window("queue", 1, avail, 0.9, 0) == [1]  # oldest unprocessed chunk
    assert realtime.next_window("latest", 1, avail, 0.9, 0) == [1, 2]  # up to the newest available
    assert realtime.next_window("latest", 1, avail, 0.9, 1) is None
    assert realtime.next_window("overlap", 1, avail, 0.9, 3) == [1]  # regardless of calls in flight
    assert realtime.next_window("overlap", 4, avail, 9.0, 0) is None


def test_summary_coverage_and_lag_at_moments():
    sched = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]

    def call(k, a, b, lag, chunks, prior_t=None):
        return {"k": k, "t_chunk_start": a, "t_chunk_end": b,
                "realtime": {"lag_s": lag, "t_emit": b + lag, "skipped": chunks[:-1], "history_last_t": prior_t,
                             "chunks": chunks,
                             "frames_sent": 4, "frames_available": 4 * len(chunks), "latency_s": lag,
                             "queue_wait_s": 0.0, "in_flight": 0}}

    calls = [call(0, 0.0, 1.0, 0.5, [0]), call(2, 1.0, 3.0, 0.7, [1, 2], 1.0)]  # chunk 3 never shown
    s = realtime.summary(calls, "latest", 1.0, sched, 0.5, 3.5, g1f_video_s=2.5)
    assert s["coverage"] == pytest.approx(2.5 / 3.0, abs=1e-4) and s["n_skipped"] == 1
    assert s["lag_at_g1f"] == {"chunk": 2, "lag_s": 0.7, "t_video": 3.7, "delay_from_moment_s": 1.2,
                               "lag_from_window_start_s": 2.7}
    assert s["lag_from_window_start_s"] == {"p50": 1.5, "p90": 1.5, "max": 2.7}
    assert s["lag_at_finish"] is None and s["final_lag_s"] == 0.7 and s["final_lag_below_chunk"] is True
    assert s["backlog_bounded"] is True and s["lag_at_g1f"]["chunk"] == 2
    assert s["history_staleness_s"] == {"mean": 0.0, "max": 0.0, "n": 1}
    assert s["frames_sent"] == 8 and s["frames_available"] == 12


def test_latest_without_saved_media_verifies_by_recut(tmp_path, capsys):
    assert run.main(_argv(tmp_path, "latest", 0.4, "--no-save-media")) == 0
    assert not (tmp_path / "media").exists() or not list((tmp_path / "media").rglob("*.jpg"))
    cuts = json.loads((tmp_path / "realtime" / f"{STEM}.cuts.json").read_text())["chunks"]
    assert len(cuts) == 8 and all(c["saved"] is False and "dir" not in c for c in cuts)
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 0 and rep["result"] == "PASS" and rep["skipped"] == [f"{STEM}: saved media match the sent sha256"]
    recut = next(c for c in rep["checks"] if c["check"].endswith("re-cut from source MP4 bit-exact"))
    assert recut["status"] == "pass" and recut["detail"]["recut_chunks"] == 8


def test_backlog_bounded_tracks_the_last_wait_or_the_trend():
    sched = [(float(i), float(i + 1)) for i in range(10)]

    def calls(waits, lags):
        return [{"k": i, "t_chunk_start": float(i), "t_chunk_end": i + 1.0,
                 "realtime": {"lag_s": lag, "t_emit": i + 1.0 + lag, "skipped": [], "history_last_t": None, "chunks": [i],
                              "frames_sent": 4, "frames_available": 4, "latency_s": 0.5, "queue_wait_s": w,
                              "in_flight": 0}} for i, (w, lag) in enumerate(zip(waits, lags))]

    grow = realtime.summary(calls([0.5 * i for i in range(10)], [0.5 + 0.5 * i for i in range(10)]), "queue", 1.0,
                            sched, 0.0, 10.0)
    flat = realtime.summary(calls([2.0] * 10, [3.0] * 10), "latest", 1.0, sched, 0.0, 10.0)  # waits > chunk, no trend
    assert grow["backlog_bounded"] is False and flat["backlog_bounded"] is True
    assert flat["final_lag_below_chunk"] is False and realtime.summary([], "queue", 1.0, sched, 0.0, 10.0)[
        "backlog_bounded"] is False
    assert grow["backlog_wait_s"] == 4.0  # chunk 8's call: the final chunk (9) has no successor


def test_missing_precut_record_is_partial_after_a_stop_in_the_first_job(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "make_backend", lambda args: _FailingMock(at=1, kind="402", latency_s=0.0))
    assert run.main(_argv(tmp_path, "queue", 0.1, "--jobs", "vlm:ticker,vlm:masked")) == 1
    assert not (tmp_path / "realtime" / f"{RACE}.vlm.masked.cuts.json").exists()  # second job never started
    rc, rep = _verify(tmp_path, capsys)
    by = {c["check"]: c["status"] for c in rep["checks"]}
    assert rc == 3 and rep["result"] == "PARTIAL", rep
    assert by[f"{RACE}.vlm.masked: pre-cut record present"] == "partial"
    assert by[f"{RACE}.vlm.ticker: pre-cut record present"] == "pass"


def test_missing_precut_record_after_ctrl_c_during_the_cut_or_in_a_done_run(tmp_path, monkeypatch, capsys):
    n = {"cuts": 0}

    def interrupted_cut(*a, **k):
        n["cuts"] += 1
        if n["cuts"] == 3:
            raise KeyboardInterrupt
        return t._fake_frames(*a, **k)

    monkeypatch.setattr(run.video, "cut_frames", interrupted_cut)
    with pytest.raises(KeyboardInterrupt):
        run.main(_argv(tmp_path / "a", "queue", 0.1))
    assert not (tmp_path / "a" / "maybe_billed.jsonl").exists()  # nothing was sent
    rc, rep = _verify(tmp_path / "a", capsys)
    assert rc == 3 and {c["check"]: c["status"] for c in rep["checks"]}[f"{STEM}: pre-cut record present"] == \
        "partial", rep
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    assert run.main(_argv(tmp_path / "b", "queue", 0.1)) == 0
    (tmp_path / "b" / "realtime" / f"{STEM}.cuts.json").unlink()
    rc, rep = _verify(tmp_path / "b", capsys)
    by = {c["check"]: c["status"] for c in rep["checks"]}
    assert rc == 1 and by[f"{STEM}: pre-cut record present"] == "fail"
    assert by[f"{STEM}: sent frames = planned subsample of the pre-cut chunks"] == "fail"


class _ExitMock(llm.MockBackend):
    """A worker whose call ends in a non-Exception error (SystemExit) on call `at`."""

    def __init__(self, at, latency_s):
        super().__init__(latency_s=latency_s)
        self.at = at

    def generate(self, *a, **k):
        if len(self.requests) + 1 == self.at:
            self.requests.append(None)
            raise SystemExit("worker gone")
        return super().generate(*a, **k)


def test_non_exception_worker_error_is_charged_once_with_the_calls_in_flight(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "make_backend", lambda args: _ExitMock(at=3, latency_s=0.6))
    with pytest.raises(SystemExit, match="worker gone"):
        run.main(_argv(tmp_path, "overlap", 0.6))
    mb = _rows(tmp_path / "maybe_billed.jsonl")
    chunks = [r["chunk"] for r in mb]
    assert 2 in chunks and len(chunks) == len(set(chunks)) and all(r["outcome"] == llm.INTERRUPTED for r in mb)
    assert not set(chunks) & {c["k"] for c in _calls(tmp_path)}
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "interrupted: SystemExit"


def test_worker_thread_that_cannot_start_stops_the_run_without_hanging(tmp_path, monkeypatch, capsys):
    real, n = run.threading.Thread, {"starts": 0}

    class NoThird(real):
        def start(self):
            if self.name.startswith("realtime-"):
                n["starts"] += 1
                if n["starts"] == 3:
                    raise RuntimeError("can't start new thread")
            return super().start()

    monkeypatch.setattr(run.threading, "Thread", NoThird)
    assert run.main(_argv(tmp_path, "overlap", 0.3)) == 1
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert "can't start new thread" in m["status"] and m["in_flight"] is None
    assert sorted(c["k"] for c in _calls(tmp_path)) == [0, 1] and not (tmp_path / "maybe_billed.jsonl").exists()
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 3 and rep["info"][f"{STEM}: requests without a completed call"] == ["002.json"], rep


def test_malformed_config_is_refused_before_anything_is_written(tmp_path):
    (tmp_path / "config.json").write_text("{not json")
    with pytest.raises(SystemExit, match="config.json is unreadable"):
        run.main(_argv(tmp_path, "queue", 0.1))
    (tmp_path / "config.json").write_text("[1, 2]")
    with pytest.raises(SystemExit, match="not a JSON object"):
        run.main(_argv(tmp_path, "queue", 0.1))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]
