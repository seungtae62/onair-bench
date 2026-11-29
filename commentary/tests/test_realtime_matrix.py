"""realtime_matrix.py driver logic, offline: run order, budget per run from recorded spend, stops, skips, log."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import realtime_matrix as rm


def _fake_run(costs, rcs=None):
    """launch() stand-in: writes the run dir a run.py run would leave (config, one call row, metrics)."""
    seen = []

    def launch(cmd, log_path, child):
        rd = Path(cmd[cmd.index("run") + 1])
        i = len(seen)
        seen.append({"name": rd.name, "budget": float(cmd[cmd.index("--budget-usd") + 1]), "cmd": cmd})
        rc = (rcs or {}).get(i, 0)
        (rd / "calls").mkdir(parents=True)
        (rd / "config.json").write_text(json.dumps({"preflight": {"cost_usd": 0.0}}))
        (rd / "calls" / "x.jsonl").write_text(json.dumps({"cost_usd": costs[i]}) + "\n")
        (rd / "metrics.json").write_text(json.dumps({"status": "done" if rc == 0 else "failed: RuntimeError: x",
                                                     "total_cost_usd": costs[i], "jobs": [{"realtime": {}}]}))
        cli = {k: v for k, v in vars(rm.run.check_run_argv(cmd[3:])).items() if k != "fn"}
        (rd / "manifest.json").write_text(json.dumps({"cli_args": cli}))
        return rc

    return launch, seen


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(rm, "estimate", lambda item, backend: 0.2)
    monkeypatch.setattr(rm, "verify", lambda rd, n: (0, "PASS"))


def _log(mdir):
    return [json.loads(x) for x in (mdir / "matrix.jsonl").read_text().splitlines()]


def test_plan_rotates_variants_per_race():
    p = rm.plan(["A", "B", "C"])
    first = [x["name"] for x in p[:5]]
    assert first == ["A.latest-2.5.ticker", "A.latest-2.5.masked", "A.queue-2.5.ticker", "A.overlap-2.5.ticker",
                     "A.queue-5.0.ticker"]
    assert [x["name"].split(".", 1)[1] for x in p[5:10]] == [n.split(".", 1)[1] for n in first[1:] + first[:1]]
    assert len({x["name"] for x in p}) == 15 and rm.plan(list(rm.HELDOUT))[0]["race"] == "1-20261101-01"


def test_budget_is_capped_by_what_is_left_and_the_matrix_stops(tmp_path, monkeypatch, offline):
    launch, seen = _fake_run([0.3] * 10)
    monkeypatch.setattr(rm, "launch", launch)
    rc = rm.main([str(tmp_path), "--races", "A,B", "--budget-total", "1.0", "--per-run-cap", "0.5"])
    assert rc == 1
    assert [s["budget"] for s in seen] == [0.5, 0.5, 0.4]  # 1.0 - spent 0, 0.3, 0.6; then 0.1 < estimate 0.2
    log = _log(tmp_path)
    assert log[-1]["event"] == "stop" and "budget" in log[-1]["reason"] and log[-1]["spent_usd"] == pytest.approx(0.9)
    assert [r["event"] for r in log].count("done") == 3 and all("--realtime" in s["cmd"] for s in seen)


def test_rerun_skips_done_dirs_and_a_failed_run_stops_the_matrix(tmp_path, monkeypatch, offline):
    launch, seen = _fake_run([0.1] * 10, rcs={1: 1})
    monkeypatch.setattr(rm, "launch", launch)
    assert rm.main([str(tmp_path), "--races", "A"]) == 1
    assert len(seen) == 2 and _log(tmp_path)[-1] == {**_log(tmp_path)[-1], "event": "stop", "reason": "run rc=1"}
    launch2, seen2 = _fake_run([0.1] * 10)
    monkeypatch.setattr(rm, "launch", launch2)
    assert rm.main([str(tmp_path), "--races", "A"]) == 1  # the failed dir is not silently reused
    assert seen2 == [] and "cannot be resumed" in _log(tmp_path)[-1]["reason"]
    assert rm.main([str(tmp_path), "--races", "A", "--skip-failed"]) == 0
    assert [s["name"] for s in seen2] == ["A.queue-2.5.ticker", "A.overlap-2.5.ticker", "A.queue-5.0.ticker"]
    assert seen2[0]["budget"] == 0.5 and _log(tmp_path)[-1]["spent_usd"] == pytest.approx(0.5)


def test_spend_counts_maybe_billed_and_never_goes_below_metrics(tmp_path):
    rd = tmp_path / "r"
    (rd / "calls").mkdir(parents=True)
    (rd / "config.json").write_text(json.dumps({"preflight": {"cost_usd": 0.01}}))
    (rd / "calls" / "x.jsonl").write_text(json.dumps({"cost_usd": 0.1}) + "\n")
    (rd / "maybe_billed.jsonl").write_text(json.dumps({"est_cost_usd": 0.05}) + "\n")
    assert rm.dir_cost(rd) == pytest.approx(0.16)
    (rd / "metrics.json").write_text(json.dumps({"total_cost_usd": 0.4}))
    assert rm.dir_cost(rd) == pytest.approx(0.4) and rm.spent(tmp_path) == pytest.approx(0.4)
    (rd / "calls" / "x.jsonl").write_text('{"cost_usd": 0.1')  # truncated row: spend unknown
    with pytest.raises(SystemExit, match="cannot read the spend"):
        rm.spent(tmp_path)


def test_dry_run_logs_commands_and_runs_nothing(tmp_path, monkeypatch, offline):
    monkeypatch.setattr(rm, "launch", lambda *a: pytest.fail("dry run launched a run"))
    assert rm.main([str(tmp_path), "--races", "A", "--mock", "--dry-run"]) == 0
    rows = [r for r in _log(tmp_path) if r["event"] == "dry-run"]
    assert len(rows) == 5 and all("--mock" in r["cmd"] and "--mock-latency-s" in r["cmd"] for r in rows)
    assert not [p for p in tmp_path.iterdir() if p.is_dir()]


def test_allow_custom_base_passed_to_runs():
    from types import SimpleNamespace
    item = {"race": "1-20261107-04", "job": "sys:video2text:masked", "policy": "dynamic", "chunk_s": 1.0}
    args = SimpleNamespace(backend="openrouter", mock=False, allow_custom_base=True)
    assert rm.command(item, Path("/nonexistent/rd"), 1.0, args)[-1] == "--allow-custom-base"
    args.allow_custom_base = False
    assert "--allow-custom-base" not in rm.command(item, Path("/nonexistent/rd"), 1.0, args)
