"""B3 / B4 order state with out-of-order readings (systems/writer_ungated.py RaceState.advance): a measured
t_available stream delivers a slow reading after newer ones; a reading strictly older (t_video) than the newest one
received is stale and is dropped from the state, events, quiet-policy events and freshness (a reading at the same
t_video is applied). Unit level, and a mock realtime run on a t_available stream that verifies (step replay in
process)."""

import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_modeb as tm  # noqa: E402
import test_realtime as tr  # noqa: E402

import run  # noqa: E402
from systems import base  # noqa: E402
from systems import writer_ungated as W  # noqa: E402

RACE = tr.RACE
CARD = {"race_key": RACE, "distance_m": 1400, "runners": [{"no": n, "name": f"H{n}"} for n in range(1, 10)]}


def row(t, order):
    return {"race_key": RACE, "t_video": t, "order": order, "finish_line": False}


def test_an_older_reading_arriving_late_is_ignored():
    rs = W.RaceState(CARD, None)
    assert rs.advance([row(8.0, [5, 6, 4])]) is True and rs.fresh and rs.confirmed() == [5, 6, 4]
    assert rs.advance([row(7.5, [6, 5, 4])]) is False  # older than 8.0: not an event, not the state
    assert rs.last["t_video"] == 8.0 and not rs.fresh and rs.n_stale == 1 and rs.confirmed() == []
    assert len(rs.pending) == 1  # the events text will not show the stale reading
    assert rs.advance([row(7.6, [1, 2, 3]), row(9.0, [5, 6, 4])]) is False  # 7.6 stale; 9.0 same top 3
    assert (rs.prev["t_video"], rs.last["t_video"], rs.n_stale, rs.fresh) == (8.0, 9.0, 1, True)
    assert rs.advance([row(8.5, [9, 8, 7])]) is False and rs.n_stale == 1 and rs.last["order"] == [5, 6, 4]
    text = rs.take_events(6.85)
    assert "#7" not in text and "#1 leads" not in text  # only the 8.0 and 9.0 readings
    assert rs.advance([row(9.0, [6, 5, 4])]) is True and rs.last["order"] == [6, 5, 4]  # same time: not older


def test_quiet_policy_events_ignore_stale_readings():
    s = W.System({"policy": "quiet5"})
    view = base.RaceView(race_key=RACE, card=CARD, card_text="", start_offset_s=6.85, window=(6.6, None),
                         field=tuple(range(1, 10)))
    feeds = [[row(8.0, [5, 6, 4])], [row(7.9, [1, 2, 3])]]  # the second is older, with another top 3
    metas = []
    for k, feed in enumerate(feeds):
        ctx = base.FakeCtx(race=view, feed=feed, t_dispatch=8.1 + 0.25 * k, step=k, n_step=k,
                           window=(7.85 + 0.25 * k, 8.1 + 0.25 * k), replies=['{"commentary": "x"}'])
        metas.append(s.step(ctx).meta)
    assert metas[0]["event"] is True and metas[1]["event"] is False and metas[1]["stale_rows"] == 1
    assert metas[0]["stale_rows"] == 0
    assert metas[1]["reading_t"] == 8.0


def inproc_replay(monkeypatch):
    """verify's step replay in this process, so it sees the same (conftest-isolated) sheet and user files as the run
    (the snapshot copies the live prompts/systems, which may hold confirmed_sheets.txt)."""
    real = subprocess.run

    def fake(cmd, *a, **k):
        if "sys-replay" not in cmd:
            return real(cmd, *a, **k)
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run.main([str(x) for x in cmd[cmd.index("sys-replay"):]])
        return subprocess.CompletedProcess(cmd, rc, buf.getvalue(), "")

    monkeypatch.setattr(run.subprocess, "run", fake)


def test_mock_realtime_run_on_an_out_of_order_stream_verifies(tmp_path, monkeypatch, capsys):
    tr._shorten(monkeypatch)
    inproc_replay(monkeypatch)
    stream, rows = tm._avail_stream(tmp_path / "a.jsonl")
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", "--backend", "openrouter", "--model",
                     "openai/gpt-6.1-terra", "--provider-only", "openai", "--price-in", "2.5", "--price-out", "10",
                     "--jobs", "sys:writer_ungated:ticker", "--stream", str(stream), "--realtime", "queue",
                     "--mock-latency-s", "0.1", *tr.FAST]) == 0
    calls = tr._rows(rd / "calls" / f"{RACE}.sys-writer_ungated.ticker.jsonl")
    assert json.loads((rd / "config.json").read_text())["stream"]["gate"]["kind"] == "t_available"
    newest, late = None, 0
    for c in calls:
        got = c["feed"]["t_video"]
        late += sum(newest is not None and t < newest for t in got)  # older than a reading already received
        newest = max([newest or 0.0] + got)
        assert c["meta"]["stale_rows"] == sum(t < m for t, m in zip(sorted(got), _prefix_max(c, calls)))
        if c["meta"]["reading_t"] is not None:
            assert c["meta"]["reading_t"] == newest  # the state is the newest reading by t_video
    assert late > 0 and sum(c["meta"]["stale_rows"] for c in calls) == late
    capsys.readouterr()
    assert run.main(["verify", str(rd), "--max-recut", "0"]) == 0, capsys.readouterr().out


def _prefix_max(c, calls):
    """For each of the step's rows (sorted), the newest t_video received before it (earlier steps, earlier rows)."""
    before = [t for d in calls[:calls.index(c)] for t in d["feed"]["t_video"]]
    out, m = [], max(before, default=float("-inf"))
    for t in sorted(c["feed"]["t_video"]):
        out.append(m)
        m = max(m, t)
    return out
