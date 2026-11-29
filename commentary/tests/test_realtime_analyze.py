"""commentary/analysis/realtime_analyze.py without score_run: run discovery, virtual run (names, sources, provenance),
realtime table over races, claims table from a scoring dir, output files."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import realtime_analyze as ra


def _line_re():
    spec = importlib.util.spec_from_file_location("score_run", ra.SCORE_RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LINE_RE


def _run(mdir, race, policy, chunk_s, cond="ticker", status="done", verify="PASS", lags=(4.0, 5.0), bounded=True):
    rd = mdir / f"{race}.{policy}-{chunk_s:.1f}.{cond}"
    (rd / "calls").mkdir(parents=True)
    stem = f"{race}.vlm.{cond}"
    (rd / "config.json").write_text(json.dumps({"race_key": race, "jobs": [f"vlm:{cond}"], "realtime": policy,
                                                "chunk_s": chunk_s, "model": "google/gemini-3.5-flash-lite",
                                                "fps": 4.0}))
    calls, lines = [], []
    for i, lag in enumerate(lags):
        a, b = 10.0 + i * chunk_s, 10.0 + (i + 1) * chunk_s
        rt = {"lag_s": lag, "t_emit": b + lag, "latency_s": lag, "history_last_t": a - 2.5 if i else None}
        calls.append({"k": i, "t_chunk_start": a, "t_chunk_end": b, "realtime": rt})
        lines.append({"race_key": race, "source": f"model:x:vlm:{cond}", "t_video": b + lag, "t_chunk_end": b,
                      "text": f"line {i}"})
    (rd / "calls" / f"{stem}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls))
    (rd / f"{stem}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    rtb = {"n_chunks": len(lags), "n_skipped": 0, "lag_at_g1f": {"lag_s": lags[0], "delay_from_moment_s": 6.0},
           "lag_at_finish": {"lag_s": lags[-1], "delay_from_moment_s": 7.0}, "backlog_bounded": bounded,
           "final_lag_below_chunk": False, "coverage": 1.0, "frames_sent": 10, "frames_available": 20,
           "max_in_flight": 1, "retried_calls": [1]}
    (rd / "metrics.json").write_text(json.dumps({"status": status, "total_cost_usd": 0.1, "jobs": [{"realtime": rtb}]}))
    if verify is not None:
        (mdir / f"{rd.name}.verify.json").write_text(json.dumps({"result": verify}))
    return rd


@pytest.fixture
def matrix(tmp_path):
    m = tmp_path / "20261121-1347-realtime-heldout"
    m.mkdir()
    _run(m, "1-20261101-01", "latest", 2.5, lags=(5.0, 6.0))
    _run(m, "1-20261101-02", "latest", 2.5, lags=(5.5, 7.0), bounded=False)
    _run(m, "1-20261101-01", "queue", 5.0, lags=(4.0, 4.5))
    _run(m, "1-20261101-01", "overlap", 2.5, status="failed: RuntimeError: x")
    _run(m, "1-20261101-02", "overlap", 2.5, verify="FAIL")
    _run(m, "1-20261101-02", "queue", 5.0, verify=None)
    return m


def test_discover_includes_only_done_and_verified_runs(matrix):
    inc, exc = ra.discover(matrix)
    assert sorted(r["name"] for r in inc) == ["1-20261101-01.latest-2.5.ticker", "1-20261101-01.queue-5.0.ticker",
                                              "1-20261101-02.latest-2.5.ticker"]
    reasons = {e["name"]: e["reason"] for e in exc}
    assert reasons == {"1-20261101-01.overlap-2.5.ticker": "status 'failed: RuntimeError: x'",
                       "1-20261101-02.overlap-2.5.ticker": "verify FAIL", "1-20261101-02.queue-5.0.ticker": "verify None"}
    assert len(ra.discover(matrix, allow_unverified=True)[0]) == 5


def test_virtual_run_names_match_score_run_and_keep_provenance(matrix, tmp_path):
    inc, _ = ra.discover(matrix)
    prov = ra.build_virtual_run(inc, tmp_path / "v")
    line_re = _line_re()
    names = sorted(p.name for p in (tmp_path / "v").iterdir())
    assert names == ["1-20261101-01.gemini-3.5-flash-lite.vlm.ticker-latest-2.5.jsonl",
                     "1-20261101-01.gemini-3.5-flash-lite.vlm.ticker-queue-5.0.jsonl",
                     "1-20261101-02.gemini-3.5-flash-lite.vlm.ticker-latest-2.5.jsonl"] and all(line_re.match(n) for n in names)
    for p in prov:
        rows = [json.loads(x) for x in (tmp_path / "v" / p["file"]).read_text().splitlines()]
        assert {r["source"] for r in rows} == {p["source"]} and p["original_source"] == ["model:x:vlm:ticker"]
        assert p["sha256"] == ra.sha256(tmp_path / "v" / p["file"])
        assert p["from_sha256"] == ra.sha256(ra.ROOT / p["from"]) if p["from"].startswith("results") else True
    assert {p["source"] for p in prov} == {"gemini-3.5-flash-lite/vlm/ticker/latest-2.5",
                                           "gemini-3.5-flash-lite/vlm/ticker/queue-5.0"}


def test_realtime_table_pools_calls_over_races(matrix):
    inc, _ = ra.discover(matrix)
    t = ra.realtime_table(inc)
    lat = t["gemini-3.5-flash-lite/vlm/ticker/latest-2.5"]
    assert {k: lat[k] for k in ra.VARIANT_FIELDS} == {"policy": "latest", "chunk_s": 2.5, "condition": "ticker",
                                                     "mode": "vlm", "model": "google/gemini-3.5-flash-lite",
                                                     "stream": None, "fps": 4.0, "tiles": None, "confidence": False}
    assert lat["n_races"] == 2 and lat["n_calls"] == 4 and lat["lag_s"] == {"p50": 5.5, "p90": 6.0, "max": 7.0, "n": 4}
    assert lat["lag_at_g1f_s"] == {"median": 5.25, "max": 5.5, "n": 2} and lat["backlog_bounded_share"] == 0.5
    assert lat["lag_from_window_start_s"]["max"] == 9.5 and lat["retried_calls"] == 2 and lat["cost_usd"] == 0.2
    assert lat["history_staleness_s"] == {"mean": 2.5, "max": 2.5, "n": 2} and lat["frames_sent_share"] == 0.5


def test_claims_table_counts_claims_outside_the_window(tmp_path):
    sdir = tmp_path / "s"
    (sdir / "scores/v3.3/live").mkdir(parents=True)
    row = lambda src, t, inside, pfo="False": {"source": src, "t_race": t, "in_race_window": inside,
                                               "post_finish_order": pfo}
    with open(sdir / "scores/v3.3/live/verdicts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "t_race", "in_race_window", "post_finish_order"])
        w.writeheader()
        for r in (row("A", "10.0", "True"), row("A", "70.0", "True", "True"), row("A", "95.0", "False"),
                  row("A", "-1.0", "False"), row("B", "5.0", "True")):
            w.writerow(r)
    order = {"supported": 3, "verifiable": 4, "precision": 0.75, "wilson95": [0.3, 0.95]}
    (sdir / "summary.json").write_text(json.dumps({"rows": [
        {"version": "v3.3", "timing": "live", "source": "A", "order": order, "finish": None,
         "premature_finish_calls": None},
        {"version": "v3.3", "timing": "human caption time", "source": "human_asr (same races)", "order": order}]}))
    claims, human = ra.claims_table(sdir, "v3.3", ["A", "B", "C"])
    assert claims["A"]["live"] | {} == {"n_claims": 4, "in_race_window": 2, "pre_start": 1, "after_window": 1,
                                        "post_finish_order_gated": 1, "order": order, "finish": None,
                                        "premature_finish_calls": None}
    assert claims["B"]["live"]["n_claims"] == 1 and claims["C"]["content"]["n_claims"] == 0
    assert claims["B"]["live"]["order"] is None  # claims but no score_run row: not made up
    assert claims["C"]["live"]["order"] == claims["C"]["content"]["finish"] == {"supported": 0, "verifiable": 0,
                                                                              "precision": None}
    assert ra._frac(claims["C"]["live"]["order"]) == "0/0"
    assert human["order"] == order and ra._frac(order) == "3/4 (0.75)"


def test_main_without_scoring_writes_the_analysis_dir(matrix, tmp_path, capsys):
    out = tmp_path / "analysis"
    assert ra.main([str(matrix), "--no-score", "--out", str(out)]) == 0
    for name in ("summary.md", "summary.json", "command.txt", "provenance.json"):
        assert (out / name).is_file(), name
    s = json.loads((out / "summary.json").read_text())
    assert s["info"]["n_included"] == 3 and s["info"]["n_excluded"] == 3 and s["claims"] is None
    md = (out / "summary.md").read_text()
    assert "| gemini-3.5-flash-lite/vlm/ticker/latest-2.5 | 2 | 4 / 4 | 5.5 / 6.0 / 7.0 |" in md and "Excluded runs:" in md
    with pytest.raises(SystemExit, match="never reused"):
        ra.main([str(matrix), "--no-score", "--out", str(out)])


def test_variant_labels_are_unique_across_models_modes_streams_and_frame_settings():
    base = {"realtime": "overlap", "chunk_s": 2.5, "fps": 4.0}
    real = {"path": "s.jsonl", "copy": "r.order-stream.jsonl", "gate": {"kind": "vision_latency", "latency_s": 1.0}}
    cfgs = [
        {"jobs": ["vlm:masked"], "model": "google/gemini-3.5-flash-lite"},
        {"jobs": ["vlm:masked"], "model": "anthropic/claude-haiku-5.5"},
        {"jobs": ["vlm:masked"], "model": "google/gemini-3.5-flash-lite", "fps": 1.2, "tiles": "2x2"},
        {"jobs": ["vlm:masked"], "model": "google/gemini-3.5-flash-lite", "confidence": True},
        {"jobs": ["hybrid:masked"], "model": "google/gemini-3.5-flash-lite", "stream": {"stub": "oracle", "gate": {}}},
        {"jobs": ["hybrid:masked"], "model": "google/gemini-3.5-flash-lite", "stream": real},
        {"jobs": ["hybrid:masked"], "model": "google/gemini-3.5-flash-lite",
         "stream": {**real, "gate": {"kind": "vision_latency", "latency_s": 1.5}}},
        {"jobs": ["hybrid:masked"], "model": "google/gemini-3.5-flash-lite",
         "stream": {**real, "gate": {"kind": "t_available", "basis": "measured", "latency_s": None}}},
        {"jobs": ["pipeline:orderstream"], "model": "openai/gpt-6-luna", "fps": 1.2, "stream": real},
        {"jobs": ["pipeline:stub-oracle"], "model": "openai/gpt-6-luna", "stream": {"stub": "oracle", "gate": {}}},
    ]
    got = [ra.variant_of({**base, **c}) for c in cfgs]
    assert [g["source"] for g in got] == [
        "gemini-3.5-flash-lite/vlm/masked/overlap-2.5", "claude-haiku-5.5/vlm/masked/overlap-2.5",
        "gemini-3.5-flash-lite/vlm/masked+fps1.2+tiles2x2/overlap-2.5", "gemini-3.5-flash-lite/vlm/masked+conf/overlap-2.5",
        "gemini-3.5-flash-lite/hybrid/masked+oracle/overlap-2.5", "gemini-3.5-flash-lite/hybrid/masked+real-assumed-1.0s/overlap-2.5",
        "gemini-3.5-flash-lite/hybrid/masked+real-assumed-1.5s/overlap-2.5",
        "gemini-3.5-flash-lite/hybrid/masked+real-measured/overlap-2.5",
        "gpt-6-luna/pipeline/orderstream+real-assumed-1.0s/overlap-2.5",  # fps is not part of a text job
        "gpt-6-luna/pipeline/stub-oracle+oracle/overlap-2.5"]
    tags = [g["file_tag"] for g in got]
    assert len(set(tags)) == len(tags) and all(_line_re().match(f"1-20261101-01.{t}.jsonl") for t in tags)
    assert tags[5] == "gemini-3.5-flash-lite.hybrid.masked.real-assumed-1.0s-overlap-2.5"
