"""Mode B: realtime pipeline jobs on a time-gated order stream, hybrid jobs (frames + stream), OpenRouter routing for
non-Gemini models, matrix variants. Offline: mock backend, fake frames, the 2 s race window of test_realtime."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import loadguard
import test_openrouter as t
import test_realtime as tr

import llm
import prompt
import realtime_matrix as rm
import run

RACE = tr.RACE  # window [6.6, 8.6): 8 chunks of 0.25 s, start offset 6.85
START = 6.6
SENTINEL = 99  # saddle number only in readings no call may see yet
REAL_CUT_FRAMES, REAL_CUT_TILES = run.video.cut_frames, run.video.cut_tiles  # before the fixtures swap in fakes


@pytest.fixture(autouse=True)
def short(monkeypatch):
    tr._shorten(monkeypatch)


def _stream(path, race=RACE, step=0.05):
    """A reading every 50 ms from 6.0 s to 9.0 s (orders cycle), plus other races' rows that must be ignored."""
    rows = []
    for i in range(round((9.0 - 6.0) / step) + 1):
        tv = round(6.0 + i * step, 3)
        order = [1 + i % 9, 2, 3] if tv <= 8.6 else [SENTINEL, 2, 3]
        rows.append({"race_key": race, "t_video": tv, "shot": "side_pan", "order": order,
                     "units": [{"saddle_no": order[0], "conf": 0.9}, {"saddle_no": 2, "conf": 0.4},
                               {"saddle_no": 3, "conf": 0.8}]})
    rows.append({"race_key": "1-20261101-01", "t_video": 7.0, "shot": "side_pan", "order": [SENTINEL]})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _argv(rd, policy, latency, jobs, *extra):
    return ["run", str(rd), "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", jobs,
            "--realtime", policy, "--mock-latency-s", str(latency), *tr.FAST, *extra]


def _rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def _reqs(rd, stem):
    return [json.loads(p.read_text()) for p in sorted((rd / "requests" / stem).glob("*.json"))]


@pytest.mark.parametrize("policy", ["overlap", "latest", "queue"])
def test_realtime_pipeline_never_sees_a_reading_before_it_exists(tmp_path, capsys, policy):
    stream = _stream(tmp_path / "s.jsonl")
    rd, lat, stem = tmp_path / "run", 0.3, f"{RACE}.pipeline.orderstream"
    assert run.main(_argv(rd, policy, 0.3, "pipeline:orderstream", "--stream", str(stream),
                          "--vision-latency-s", str(lat))) == 0
    rows = run.read_stream(stream, RACE)
    seen = []
    for d in _reqs(rd, stem):
        rt, fr = d["realtime"], d["realtime"]["feed"]
        t_disp = fr["t_dispatch"]
        assert t_disp == round(START + rt["dispatch_wall"], 3) and fr["gate"] == "vision_latency"
        assert fr["latency_s"] == lat and fr["cut"] == run.gate_cut(d["t_chunk_end"], t_disp, lat)
        assert all(tv <= t_disp - lat + 1e-9 and tv <= d["t_chunk_end"] for tv in fr["t_video"])  # no future reading
        turn = run.request_turn(d["request"])
        assert f"{SENTINEL}" not in turn and turn.startswith("TRACKING FEED, race time")
        assert prompt.feed_text([r for r in rows if r["t_video"] in fr["t_video"]], 6.85) in turn
        assert any(fr["cut"] < r["t_video"] <= t_disp for r in rows)  # readings that existed in frames, withheld
        assert d["media"] is None and rt["frames_sent"] == 0
        seen += fr["t_video"]
    last_cut = _reqs(rd, stem)[-1]["realtime"]["feed"]["cut"]
    assert seen == [r["t_video"] for r in rows if r["t_video"] <= last_cut]  # each reading once, in order
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["stream"]["gate"]["latency_s"] == lat and cfg["stream"]["copy"] == f"{RACE}.order-stream.jsonl"
    assert (rd / cfg["stream"]["copy"]).read_text().count(RACE) == len(rows)  # the other race is not copied
    lines = _rows(rd / f"{stem}.jsonl")
    calls = _rows(rd / "calls" / f"{stem}.jsonl")
    assert lines and all(ln["t_video"] == c["realtime"]["t_emit"] and ln["input"] == "text+stream:real"
                         for ln, c in zip(lines, calls))
    assert set(lines[0]) == {"race_key", "source", "t_video", "text", "input", "chunk", "t_chunk_start",
                             "t_chunk_end", "latency_s", *run.REALTIME_LINE_KEYS, "lag_s"}
    rt = json.loads((rd / "metrics.json").read_text())["jobs"][0]["realtime"]
    assert rt["frames_sent"] == 0 and rt["coverage"] == 1.0 and rt["precut_s"] is None
    rc, rep = tr._verify(rd, capsys)
    assert rc == 0 and rep["result"] == "PASS", rep
    names = {c["check"] for c in rep["checks"]}
    assert f"{stem}: {run.FEED_CHECK}" in names and "order-stream rows readable and match config.json" in names
    assert rep["skipped"] == [f"{stem}: media checks"]


@pytest.mark.parametrize("target", ["feed_rows", "cut", "turn", "stream"])
def test_verify_fails_when_a_feed_leaks_or_differs(tmp_path, capsys, target):
    stream = _stream(tmp_path / "s.jsonl")
    rd, stem = tmp_path / "run", f"{RACE}.pipeline.orderstream"
    assert run.main(_argv(rd, "overlap", 0.3, "pipeline:orderstream", "--stream", str(stream),
                          "--vision-latency-s", "0.3")) == 0
    req = rd / "requests" / stem / "003.json"
    d = json.loads(req.read_text())
    fr = d["realtime"]["feed"]
    nxt = next(r for r in run.read_stream(stream, RACE) if r["t_video"] > fr["cut"])  # not yet revealed
    if target == "feed_rows":  # one future reading added to both records
        fr["t_video"].append(nxt["t_video"])
        cp = rd / "calls" / f"{stem}.jsonl"
        calls = _rows(cp)
        next(c for c in calls if c["k"] == 3)["realtime"]["feed"]["t_video"].append(nxt["t_video"])
        cp.write_text("".join(json.dumps(c) + "\n" for c in calls))
    elif target == "cut":
        fr["cut"] = nxt["t_video"]
    elif target == "turn":
        part = d["request"]["body"]["messages"][1]["content"][-1]
        part["text"] = part["text"].replace("\n\nReturn", "\n" + prompt.feed_text([nxt], 6.85) + "\n\nReturn")
    if target != "stream":
        req.write_text(json.dumps(d))
    else:
        cp = rd / f"{RACE}.order-stream.jsonl"
        cp.write_text(cp.read_text().replace('"t_video": 7.0,', '"t_video": 7.001,'))
    rc, rep = tr._verify(rd, capsys)
    failed = {c["check"] for c in rep["checks"] if c["status"] == "fail"}
    want = ("order-stream rows readable and match config.json" if target == "stream" else f"{stem}: {run.FEED_CHECK}")
    assert rc == 1 and want in failed, failed
    if target in ("feed_rows", "cut"):
        detail = next(c for c in rep["checks"] if c["check"] == want)["detail"]
        assert detail["leaks"] == [3] or any(p[0] == 3 for p in detail["problems"])


def test_realtime_oracle_reveals_each_checkpoint_at_its_time(tmp_path, monkeypatch, capsys):
    cps = [(6.7, [9, 8]), (7.3, [8, 9]), (8.05, [5, 9]), (8.5, [5, 8])]
    monkeypatch.setattr(run, "stub_stream", lambda race: [
        {"race_key": race, "t_video": tv, "shot": "unknown", "order": o, "finish_line": False, "stub": "oracle"}
        for tv, o in cps])
    rd, stem = tmp_path / "run", f"{RACE}.pipeline.stub-oracle"
    assert run.main(_argv(rd, "overlap", 0.3, "pipeline:stub-oracle")) == 0
    cfg = json.loads((rd / "config.json").read_text())
    gate = cfg["stream"]["gate"]
    assert gate["latency_s"] == 0.0 and gate["basis"] == "oracle" and "(t_video_first)" in gate["latency_from"]
    assert "at FIN the full finishing order appears as the winner crosses" in gate["latency_from"]
    prev = None
    for d in _reqs(rd, stem):
        fr, b = d["realtime"]["feed"], d["t_chunk_end"]
        assert fr["cut"] == b and fr["latency_s"] == 0.0  # revealed at its own time: by the end of its window
        assert fr["t_video"] == [tv for tv, _ in cps if (prev is None or tv > prev) and tv <= b]
        prev = b
    rc, rep = tr._verify(rd, capsys)
    assert rc == 0 and rep["result"] == "PASS", rep


@pytest.mark.parametrize("policy", ["latest", "overlap"])
def test_realtime_hybrid_sends_frames_and_the_gated_feed(tmp_path, capsys, policy):
    stream = _stream(tmp_path / "s.jsonl")
    rd, stem = tmp_path / "run", f"{RACE}.hybrid.masked"
    assert run.main(_argv(rd, policy, 0.4, "hybrid:masked", "--stream", str(stream), "--vision-latency-s", "1.0")) == 0
    calls = _rows(rd / "calls" / f"{stem}.jsonl")
    for d in _reqs(rd, stem):
        content = d["request"]["body"]["messages"][1]["content"]
        assert [x["type"] for x in content[1:-1]] == ["image_url"] * len(d["media"]["parts"])
        turn, system = content[-1]["text"], d["request"]["body"]["messages"][0]["content"]
        assert turn.startswith("TRACKING FEED, new readings (automatic estimate; may be wrong)\n")
        assert "pictures in time order" in turn and "automatic estimate" in system and "confidence" in system
        assert system.startswith((prompt.PROMPT_DIR / "system_vlm.txt").read_text().split("$max_words")[0])
        fr = d["realtime"]["feed"]
        assert fr["latency_s"] == 1.0 and all(tv <= START + d["realtime"]["dispatch_wall"] - 1.0 + 1e-9
                                              for tv in fr["t_video"])
    assert all(c["media"]["kind"] == "frames" for c in calls)
    lines = _rows(rd / f"{stem}.jsonl")
    assert lines[0]["input"] == "frames@16fps+stream:real" and lines[0]["source"].endswith(":hybrid:masked")
    assert (rd / "realtime" / f"{stem}.cuts.json").is_file()
    rc, rep = tr._verify(rd, capsys)
    assert rc == 0 and rep["result"] == "PASS" and rep["skipped"] == [], rep


@pytest.mark.parametrize("backend, inp", [("openrouter", "frames"), ("gemini", "video")])
def test_nonrealtime_hybrid_with_oracle_and_stream(tmp_path, monkeypatch, capsys, backend, inp):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    monkeypatch.setattr(run.video, "cut_chunk",
                        lambda src, out, a, b, c, fps=24, crf=23: [Path(out).write_bytes(f"{c}:{a}".encode()), "ff"][1:])
    stream = _stream(tmp_path / "s.jsonl")
    for name, extra in (("oracle", ["--oracle-stream"]), ("real", ["--stream", str(stream)])):
        rd = tmp_path / name
        assert run.main(["run", str(rd), "--race", RACE, "--mock", "--backend", backend, "--input", inp,
                         "--jobs", "hybrid:ticker", *tr.FAST, *extra]) == 0
        calls = _rows(rd / "calls" / f"{RACE}.hybrid.ticker.jsonl")
        assert len(calls) == 8 and all(c["media"]["kind"] == ("frames" if inp == "frames" else "video") for c in calls)
        req = json.loads((rd / calls[2]["request_file"]).read_text())
        assert calls[2]["feed"] in run.request_turn(req["request"])
        if name == "real":  # chunk [7.1, 7.35): its own readings, no latency outside --realtime
            assert calls[2]["feed"] == prompt.feed_text(run.stream_window(run.read_stream(stream, RACE), 7.1, 7.35,
                                                                          False), 6.85)
        cfg = json.loads((rd / "config.json").read_text())
        assert set(cfg["prompt_sha256"]) == {f"hybrid{'-frames' if inp == 'frames' else ''}"}
        assert cfg["stream"]["gate"]["latency_s"] == 0.0
        rc, rep = _verify_norecut(rd, capsys)
        assert rc == 0 and rep["result"] == "PASS", rep
        assert f"{RACE}.hybrid.ticker: feed = order-stream readings of each chunk" in {c["check"] for c in rep["checks"]}


def _verify_norecut(rd, capsys):
    capsys.readouterr()
    rc = run.main(["verify", str(rd), "--no-recut"])
    return rc, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("extra, msg", [
    (["--jobs", "pipeline:stub-oracle", "--vision-latency-s", "1"], "stub oracle is revealed"),
    (["--jobs", "pipeline:orderstream", "--stream", "S", "--vision-latency-s", "-1"], "must be >= 0"),
    (["--jobs", "vlm:ticker", "--stream", "S", "--vision-latency-s", "1"], "read only by pipeline / hybrid jobs"),
    (["--jobs", "vlm:ticker", "--vision-latency-s", "1"], "needs a pipeline or hybrid job"),
    (["--jobs", "pipeline:orderstream", "--stream", "S"], "needs --vision-latency-s"),
    (["--jobs", "hybrid:masked", "--stream", "S"], "nothing is assumed by default"),
    (["--jobs", "pipeline:stub-oracle", "--stream", "S"], "official-checkpoint stub"),
    (["--jobs", "pipeline:orderstream"], "without --stream"),
])
def test_stream_guards_write_nothing(tmp_path, extra, msg):
    argv = ["run", str(tmp_path / "r"), "--race", RACE, "--mock", "--backend", "openrouter", "--realtime", "queue",
            *tr.FAST]
    with pytest.raises(SystemExit, match=msg):
        run.main([*argv, *[str(_stream(tmp_path / "s.jsonl")) if x == "S" else x for x in extra]])
    with pytest.raises(SystemExit, match="needs --realtime"):
        run.main(["run", str(tmp_path / "r"), "--race", RACE, "--mock", "--jobs", "pipeline:orderstream",
                  "--stream", str(tmp_path / "s.jsonl"), "--vision-latency-s", "1"])
    assert not (tmp_path / "r").exists()


# ---------- OpenRouter routing ----------

MEDIA = {"kind": "frames", "data": [b"\xff\xd8a", b"\xff\xd8b"], "seconds": 2.5}
PIN_PAYLOAD = "60fb166515fafd39c9ab7e164da0ccebc4669799b209137b3377fbfd750ddbd0"  # before the routing flags existed
PIN_RECORD = "679833794bf968583a98b584b3443222d0972a242ca0e2d8fce412648241407f"
PIN_GEMINI = "9988661f4843e8297638426a26313c558063009fbfa07ac38a8a05b7f76ccce7"


def _sha(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def test_default_gemini_requests_are_byte_identical(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_BASE")
    a = run.parse_args(["run", "x", "--race", RACE, "--mock", "--backend", "openrouter"])
    shape = run.make_backend(a).record_as
    assert _sha(shape.payload("SYS", "CTX", "TURN", MEDIA)) == PIN_PAYLOAD
    assert _sha(shape.request_record("SYS", "CTX", "TURN", MEDIA)) == PIN_RECORD
    direct = llm.OpenRouterBackend("k", "google/gemini-3.5-flash-lite", reasoning_effort="minimal")
    assert json.dumps(direct.payload("S", "C", "T", MEDIA)) == json.dumps(shape.payload("S", "C", "T", MEDIA))
    g = run.make_backend(run.parse_args(["run", "x", "--race", RACE, "--mock"])).record_as
    assert _sha(g.request_record("SYS", "CTX", "TURN", MEDIA)) == PIN_GEMINI
    bc = run.backend_config(a)
    assert bc["provider_routing"] == llm.OPENROUTER_PROVIDER and bc["reasoning_effort"] == "minimal"
    assert bc["privacy"] == run.VERTEX_PRIVACY and a.thinking_level == "minimal"


def test_non_gemini_routing_flags_and_prices(tmp_path, monkeypatch):
    base = ["run", str(tmp_path / "r"), "--race", RACE, "--mock", "--backend", "openrouter",
            "--model", "anthropic/claude-test"]
    with pytest.raises(SystemExit, match="--provider-only is required"):
        run.parse_args([*base, "--price-in", "3", "--price-out", "15"])
    with pytest.raises(SystemExit, match="no list price"):
        run.parse_args([*base, "--provider-only", "anthropic"])
    with pytest.raises(SystemExit, match="go together"):
        run.parse_args([*base, "--provider-only", "anthropic", "--price-in", "3"])
    with pytest.raises(SystemExit, match="drop --price-in"):
        run.parse_args(["run", "x", "--race", RACE, "--backend", "openrouter", "--price-in", "1", "--price-out", "2"])
    with pytest.raises(SystemExit, match="OpenRouter routing flags"):
        run.parse_args(["run", "x", "--race", RACE, "--zdr"])
    with pytest.raises(SystemExit, match="drop --thinking-level"):
        run.parse_args([*base, "--provider-only", "anthropic", "--price-in", "3", "--price-out", "15",
                        "--reasoning-effort", "high", "--thinking-level", "low"])
    ok = [*base, "--provider-only", "anthropic, amazon-bedrock", "--zdr", "--price-in", "3", "--price-out", "15"]
    for effort, want in (("omit", None), ("high", {"effort": "high"}), ("none", {"effort": "none"})):
        a = run.parse_args([*ok, "--reasoning-effort", effort])
        p = run.make_backend(a).record_as.payload("S", "C", "T")
        assert p["provider"] == {"only": ["anthropic", "amazon-bedrock"], "require_parameters": True,
                                 "data_collection": "deny", "zdr": True}
        assert p.get("reasoning") == want and list(p) == [k for k in ("model", "messages", "max_tokens", "reasoning",
                                                                       "response_format", "provider") if k in p]
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    assert run.main([*ok, "--reasoning-effort", "omit", "--jobs", "vlm:ticker", *tr.FAST]) == 0
    rd = tmp_path / "r"
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["list_prices_per_1M"] == [3.0, 15.0] and cfg["price_source"] == "--price-in / --price-out"
    bc = cfg["backend_config"]
    assert bc["provider_routing"]["zdr"] is True and bc["reasoning_param"].startswith("omitted")
    assert "anthropic, amazon-bedrock only" in bc["privacy"] and "zdr true" in bc["privacy"]
    assert json.loads((rd / "manifest.json").read_text())["routing"] == bc
    c = _rows(rd / "calls" / f"{RACE}.vlm.ticker.jsonl")[0]
    assert c["cost_usd"] == pytest.approx(llm.cost_usd("x", c["usage"], (3.0, 15.0)), abs=1e-6)
    assert c["cost_source"] == "list-price x usage"
    req = json.loads((rd / c["request_file"]).read_text())["request"]["body"]
    assert "reasoning" not in req and req["model"] == "anthropic/claude-test"


# ---------- matrix variants ----------

def _variants(path, vs):
    path.write_text(json.dumps(vs))
    return str(path)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(rm, "estimate", lambda item, backend: 0.3 if item["job"].startswith(("vlm", "hybrid")) else 0.05)
    monkeypatch.setattr(rm, "verify", lambda rd, n: (0, "PASS"))


def test_matrix_variants_dry_run_lists_every_command_and_budget(tmp_path, monkeypatch, offline):
    stream = _stream(tmp_path / f"{RACE}.jsonl")
    vfile = _variants(tmp_path / "v.json", [
        {"model": "google/gemini-3.5-flash-lite", "job": "vlm:masked", "policy": "overlap"},
        {"model": "google/gemini-3.5-flash-lite", "job": "pipeline:stub-oracle", "policy": "overlap"},
        {"model": "google/gemini-3.5-flash-lite", "job": "pipeline:orderstream", "policy": "overlap",
         "stream": str(tmp_path / "{race}.jsonl"), "vision_latency_s": 2.0},
        {"model": "anthropic/claude-test", "job": "hybrid:masked", "policy": "latest", "chunk_s": 5.0,
         "stream": str(tmp_path / "{race}.jsonl"), "vision_latency_s": 1.5, "provider_only": ["anthropic"],
         "zdr": True, "reasoning_effort": "omit", "price_in": 3, "price_out": 15}])
    monkeypatch.setattr(rm, "launch", lambda *a: pytest.fail("dry run launched a run"))
    mdir = tmp_path / "m"
    assert rm.main([str(mdir), "--races", RACE, "--variants", vfile, "--dry-run", "--budget-total", "0.5",
                    "--per-run-cap", "0.4"]) == 0
    log = tr._rows(mdir / "matrix.jsonl")
    assert log[0]["event"] == "start" and log[0]["n_runs"] == 4 and len(log[0]["variants"]) == 4
    dry = [r for r in log if r["event"] == "dry-run"]
    assert [r["variant"] for r in dry] == ["gemini-3.5-flash-lite.vlm-masked.overlap-2.5",
                                           "gemini-3.5-flash-lite.pipeline-stub-oracle.overlap-2.5",
                                           "gemini-3.5-flash-lite.pipeline-orderstream.real-lat2s.overlap-2.5",
                                           ("claude-test.hybrid-masked.real-lat1.5s.re-omit.via-anthropic.zdr.p3-15"
                                            ".latest-5.0")]
    assert [(r["est_image_tokens"], r["est_out_tokens"]) for r in dry] == [(1120, 120)] * 3 + [(2700, 512)]
    assert [r["budget_usd"] for r in dry] == pytest.approx([0.4, 0.2, 0.15, 0.1], abs=2e-4)
    assert [r["fits"] for r in dry] == [True] * 3 + [False]
    c = dry[3]["cmd"]
    assert c[c.index("--jobs") + 1] == "hybrid:masked" and c[c.index("--stream") + 1] == str(stream)
    assert c[c.index("--provider-only") + 1] == "anthropic" and "--zdr" in c and c[c.index("--price-in") + 1] == "3"
    assert "--vision-latency-s" in dry[2]["cmd"] and "--stream" not in dry[1]["cmd"]
    assert dry[0]["shell"].startswith(sys.executable) and "--budget-usd 0.4000" in dry[0]["shell"]
    total = log[-1]
    assert total["event"] == "dry-run-total" and total["n_runs"] == 4 and total["n_fit"] == 3
    assert total["est_total_usd"] == pytest.approx(0.7) and total["first_not_fitting"] == dry[3]["name"]
    assert not [p for p in mdir.iterdir() if p.is_dir()]
    for d in dry:  # every listed command passes run.py's own guards
        assert run.check_run_argv(d["cmd"][3:]).realtime == d["policy"]


@pytest.mark.parametrize("bad, msg", [
    ({"model": "anthropic/claude-test", "job": "vlm:ticker", "policy": "overlap", "price_in": 1, "price_out": 2},
     "--provider-only is required"),
    ({"job": "pipeline:orderstream", "policy": "overlap", "stream": "/nonexistent/{race}.jsonl"}, "stream"),
    ({"job": "pipeline:orderstream", "policy": "overlap"}, "without --stream"),
    ({"job": "vlm:ticker", "policy": "overlap", "colour": "red"}, "unknown keys"),
])
def test_matrix_refuses_bad_variants_before_writing(tmp_path, offline, bad, msg):
    vfile = _variants(tmp_path / "v.json", [{"job": "vlm:ticker", "policy": "queue"}, bad])
    with pytest.raises(SystemExit, match=msg):
        rm.main([str(tmp_path / "m"), "--races", RACE, "--variants", vfile, "--dry-run"])
    assert not (tmp_path / "m").exists()


def test_matrix_runs_variants_with_their_flags(tmp_path, monkeypatch, offline):
    launch, seen = _fake_launch()
    monkeypatch.setattr(rm, "launch", launch)
    vfile = _variants(tmp_path / "v.json", [{"job": "pipeline:stub-oracle", "policy": "queue", "name": "oracle"},
                                            {"job": "hybrid:ticker", "policy": "overlap", "name": "hyb"}])
    assert rm.main([str(tmp_path / "m"), "--races", f"{RACE},1-20261101-01", "--variants", vfile,
                    "--budget-total", "1.0"]) == 0
    assert [s["name"] for s in seen] == [f"{RACE}.oracle", f"{RACE}.hyb", "1-20261101-01.hyb", "1-20261101-01.oracle"]
    assert [s["cmd"][s["cmd"].index("--jobs") + 1] for s in seen[:2]] == ["pipeline:stub-oracle", "hybrid:ticker"]
    assert tr._rows(tmp_path / "m" / "matrix.jsonl")[-1]["event"] == "end"


def _fake_launch():
    seen = []

    def launch(cmd, log_path, child):
        rd = Path(cmd[cmd.index("run") + 1])
        seen.append({"name": rd.name, "cmd": cmd})
        (rd / "calls").mkdir(parents=True)
        (rd / "config.json").write_text(json.dumps({"preflight": {"cost_usd": 0.0}}))
        (rd / "metrics.json").write_text(json.dumps({"status": "done", "total_cost_usd": 0.01, "jobs": [{}]}))
        return 0

    return launch, seen



# ---------- measured availability (t_available) ----------

AVAIL_ALL_IN_S = 0.9 - 3 * 0.05  # dispatch lag from which every reading up to the chunk end may have arrived


def _avail_stream(path, delays=(0.2, 0.9, 0.5)):
    """Readings every 50 ms whose vision result exists after a varying delay (so not in t_video order)."""
    rows = [{**r, "t_available": round(r["t_video"] + delays[i % len(delays)], 3)}
            for i, r in enumerate(_rows(_stream(path))) if r["race_key"] == RACE]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path, rows


@pytest.mark.parametrize("policy", ["overlap", "queue"])
def test_t_available_gate_shows_only_readings_that_exist(tmp_path, capsys, policy):
    stream, rows = _avail_stream(tmp_path / "a.jsonl")
    rd, stem = tmp_path / "run", f"{RACE}.pipeline.orderstream"
    assert run.main(_argv(rd, policy, 0.3, "pipeline:orderstream", "--stream", str(stream))) == 0
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["stream"]["gate"]["kind"] == "t_available" and cfg["stream"]["gate"]["latency_s"] is None
    assert json.loads((rd / "manifest.json").read_text())["stream_gate"] == cfg["stream"]["gate"]
    tm = loadguard.Timing(loadguard.lateness(tr._rows(rd / "calls" / f"{stem}.jsonl"), policy, 0.3, 0.25))
    by_t, seen, out_of_order = {r["t_video"]: r for r in rows}, [], False
    for d in _reqs(rd, stem):
        fr, b = d["realtime"]["feed"], d["t_chunk_end"]
        assert fr["gate"] == "t_available" and fr["cut"] == b
        assert all(by_t[t]["t_available"] <= fr["t_dispatch"] and t <= b for t in fr["t_video"])  # existed by then
        waiting = [r for r in rows if r["t_video"] <= b and r["t_available"] > fr["t_dispatch"]]
        assert not set(fr["t_video"]) & {r["t_video"] for r in waiting}
        if not waiting:  # a 0.9 s reading (every 150 ms) up to the chunk end waits while the lag is < 0.75 s
            lag = round(fr["t_dispatch"] - b, 3)
            assert lag >= AVAIL_ALL_IN_S, f"dispatch {d['chunk']}: no reading waiting at lag {lag} s"
            tm.exceed(lag - AVAIL_ALL_IN_S, f"dispatch {d['chunk']} at lag {lag} s: every reading already in")
        out_of_order |= bool(seen) and bool(fr["t_video"]) and min(fr["t_video"]) < max(seen)
        seen += fr["t_video"]
    assert len(seen) == len(set(seen)) and out_of_order  # each once; a slow reading arrives after newer ones
    last = _reqs(rd, stem)[-1]["realtime"]["feed"]
    assert set(seen) == {r["t_video"] for r in rows if r["t_video"] <= last["cut"] and r["t_available"] <= last["t_dispatch"]}
    rc, rep = tr._verify(rd, capsys)
    assert rc == 0 and rep["result"] == "PASS", rep
    tm.done()
    req = rd / "requests" / stem / "004.json"  # a reading not yet available added to one dispatch
    d = json.loads(req.read_text())
    fr = d["realtime"]["feed"]
    fr["t_video"].append(next(r["t_video"] for r in rows if r["t_video"] <= d["t_chunk_end"]
                              and r["t_available"] > fr["t_dispatch"]))
    req.write_text(json.dumps(d))
    rc, rep = tr._verify(rd, capsys)
    chk = next(c for c in rep["checks"] if c["check"] == f"{stem}: {run.FEED_CHECK}")
    assert rc == 1 and chk["status"] == "fail" and chk["detail"]["leaks"] == [4]


def test_t_available_stream_refusals(tmp_path):
    stream, rows = _avail_stream(tmp_path / "a.jsonl")
    base = _argv(tmp_path / "r", "overlap", 0.1, "pipeline:orderstream", "--stream")
    with pytest.raises(SystemExit, match="does not apply"):
        run.main([*base, str(stream), "--vision-latency-s", "1"])
    mixed = tmp_path / "m.jsonl"
    mixed.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "t_available" or i % 2}) + "\n"
                             for i, r in enumerate(rows)))
    with pytest.raises(SystemExit, match="some order-stream rows carry t_available"):
        run.main([*base, str(mixed)])
    for lag in (-0.5, 0.0, 0.03, 0.032):  # the pipeline reads frame k+2: at least 2/60 s after t_video (1 ms rounding)
        early = tmp_path / f"e{lag}.jsonl"
        early.write_text("".join(json.dumps({**r, "t_available": round(r["t_video"] + (lag if i == 3 else 0.034), 3)})
                                 + "\n" for i, r in enumerate(rows)))
        with pytest.raises(SystemExit, match=r"earlier than t_video \+ 2/60"):
            run.main([*base, str(early)])
    ok = tmp_path / "ok.jsonl"
    ok.write_text("".join(json.dumps({**r, "t_available": round(r["t_video"] + 2 / 60, 3)}) + "\n" for r in rows))
    assert run.check_stream(run.parse_args([*base, str(ok)]), run.read_stream(ok, RACE)) == "t_available"
    assert not (tmp_path / "r").exists()


# ---------- zoomed tiles ----------

def _fake_tiles(src, out_dir, a, b, condition, fps, grid="2x2", quality=3, src_fps=60.0, src_start=0.0,
                size=(1920, 1080)):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last = run.video.frame_offsets(a, b, fps, src_fps)[-1]
    t = round(a + last / src_fps, 6)
    out = []
    for i, (name, box) in enumerate(zip(run.video.TILE_NAMES[grid], run.video.tile_boxes(size, grid), strict=True)):
        p = out_dir / f"t_{i + 1:03d}.jpg"
        p.write_bytes(b"\xff\xd8tile" + f"{condition}:{a}:{name}".encode())
        out.append({"path": p, "tile": name, "box": box, "src_frame": round(t * src_fps), "src_time": t, "pts": None,
                    "time_base": None, "n": 0})
    return out, ["ffmpeg", "-i", str(src), str(out_dir / "t_%03d.jpg")]


TILE_LINE = ("The 4 pictures after them are zoomed quadrants of the latest frame: top-left, top-right, bottom-left, "
             "bottom-right.\n")


def test_cut_tiles_are_native_quadrants_of_the_last_frame(tmp_path):
    clip = tmp_path / "src.mp4"
    import subprocess

    import imageio_ffmpeg
    import numpy as np
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=1920x1080:rate=30:duration=2", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)

    def img(p):
        g = imageio_ffmpeg.read_frames(str(p))
        m = next(g)
        a = np.frombuffer(next(g), np.uint8).reshape(m["size"][1], m["size"][0], 3).astype(int)
        g.close()
        return a

    for cond in ("ticker", "masked"):
        frames, _ = REAL_CUT_FRAMES(clip, tmp_path / cond, 0.5, 1.5, cond, fps=4, src_fps=30.0)
        tiles, cmd = REAL_CUT_TILES(clip, tmp_path / cond, 0.5, 1.5, cond, fps=4, src_fps=30.0)
        again, _ = REAL_CUT_TILES(clip, tmp_path / f"{cond}2", 0.5, 1.5, cond, fps=4, src_fps=30.0)
        assert [x["tile"] for x in tiles] == ["top-left", "top-right", "bottom-left", "bottom-right"]
        assert all(x["src_frame"] == frames[-1]["src_frame"] for x in tiles) and "+bitexact" in cmd
        assert [run.sha256_file(x["path"]) for x in tiles] == [run.sha256_file(x["path"]) for x in again]
        full = img(frames[-1]["path"])
        for tile in tiles:
            x, y, w, h = tile["box"]
            a = img(tile["path"])
            assert a.shape == (540, 960, 3) and np.abs(a - full[y:y + h, x:x + w]).mean() < 3  # same pixels, no scaling
        x0, y0, _, y1 = run.video.TICKER_BAND
        bl = img(tiles[2]["path"])[y0 - 540 + 8:y1 - 540 - 8, x0 + 8:960]
        assert bl.max() <= 20 if cond == "masked" else bl.mean() > 40  # mask applied before cropping
    assert len(list((tmp_path / "ticker").glob("f_*.jpg"))) == 4 and len(list((tmp_path / "ticker").glob("t_*.jpg"))) == 4


@pytest.mark.parametrize("policy", ["latest", "overlap"])
def test_realtime_hybrid_with_tiles_sends_the_newest_frames_quadrants(tmp_path, monkeypatch, capsys, policy):
    monkeypatch.setattr(run.video, "cut_tiles", _fake_tiles)
    stream = _stream(tmp_path / "s.jsonl")
    rd, stem = tmp_path / "run", f"{RACE}.hybrid.masked"
    assert run.main(_argv(rd, policy, 0.4, "hybrid:masked", "--stream", str(stream), "--tiles", "2x2",
                          "--fps", "8", "--vision-latency-s", "1.0")) == 0
    for d in _reqs(rd, stem):
        parts, ks = d["media"]["parts"], d["realtime"]["chunks"]
        frames, tiles = run.frame_parts(parts), [p for p in parts if "tile" in p]
        assert [p["tile"] for p in tiles] == ["top-left", "top-right", "bottom-left", "bottom-right"]
        assert parts[-4:] == tiles and all(p["chunk"] == ks[-1] for p in tiles)  # after the frames, newest chunk
        assert tiles[0]["src_frame"] == frames[-1]["src_frame"] and d["realtime"]["tiles_sent"] == 4
        content = d["request"]["body"]["messages"][1]["content"]
        assert len(content) == 2 + len(frames) + 4
        turn = content[-1]["text"]
        assert f"as {len(frames)} pictures in time order" in turn and TILE_LINE + "Return JSON" in turn
    rt = json.loads((rd / "metrics.json").read_text())["jobs"][0]["realtime"]
    assert rt["frames_sent"] < rt["frames_available"] or policy == "overlap"
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["tiles"] == "2x2" and "turn_tiles.txt" in cfg["prompt_sha256"]["hybrid-frames"]
    rc, rep = tr._verify(rd, capsys)
    assert rc == 0 and rep["result"] == "PASS" and rep["skipped"] == [], rep


def test_nonrealtime_vlm_tiles_and_refusals(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    monkeypatch.setattr(run.video, "cut_tiles", _fake_tiles)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", "vlm:ticker",
                     "--tiles", "2x2", *tr.FAST]) == 0
    c = _rows(rd / "calls" / f"{RACE}.vlm.ticker.jsonl")[0]
    req = json.loads((rd / c["request_file"]).read_text())
    assert c["media"]["n"] == 4 + 4 and req["media"]["cut"]["tiles"]["boxes"][3] == [960, 540, 960, 540]
    assert TILE_LINE in run.request_turn(req["request"])
    rc, rep = tr._verify(rd, capsys)
    assert rc == 0 and rep["result"] == "PASS" and rep["skipped"] == [], rep
    for extra, msg in ((["--jobs", "pipeline:stub-oracle"], "needs a vlm or hybrid job"),
                       (["--jobs", "vlm:ticker", "--input", "video"], "needs --input frames")):
        with pytest.raises(SystemExit, match=msg):
            run.main(["run", str(tmp_path / "r2"), "--race", RACE, "--mock", "--backend", "openrouter", "--tiles",
                      "2x2", *extra])
    assert not (tmp_path / "r2").exists()


# ---------- confidence ----------

def test_parse_confidence_is_robust():
    pc = llm.parse_confidence
    assert pc('{"commentary": "x", "confidence": 0.8}') == 0.8 and pc('{"commentary": "", "confidence": 1}') == 1.0
    for bad in ('{"commentary": "x"}', '{"commentary": "x", "confidence": 1.5}', '{"commentary": "x", "confidence": -0.1}',
                '{"commentary": "x", "confidence": "0.8"}', '{"commentary": "x", "confidence": true}',
                '{"commentary": "x", "confidence": null}', "[0.5]", "plain words", "", None,
                '{"commentary": "x", "confidence": NaN}'):
        assert pc(bad) is None, bad
    assert pc('{"confidence": 0.4, "commentary": "Senna K le') == 0.4  # truncated after a complete number
    assert pc('{"commentary": "x", "confidence": 0.4') is None  # the number may be cut short
    assert llm.parse_commentary('{"commentary": "x"}') == ("x", True)  # json_ok unchanged by a missing confidence


@pytest.mark.parametrize("jobs", ["vlm:ticker", "pipeline:stub-oracle", "hybrid:masked"])
def test_confidence_flag_reaches_lines_calls_and_requests(tmp_path, monkeypatch, capsys, jobs):
    replies = ['{"commentary": "line a", "confidence": 0.7}', '{"commentary": "line b"}',
               '{"commentary": "line c", "confidence": 3}', '{"commentary": "", "confidence": 1}']
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    real = run.make_backend

    def backend(args):
        b = real(args)
        b.reply = lambda i, req: replies[(i - 1) % len(replies)]
        return b

    monkeypatch.setattr(run, "make_backend", backend)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", jobs,
                     "--confidence", *tr.FAST, *(["--oracle-stream"] if jobs.startswith("hybrid") else [])]) == 0
    stem = f"{RACE}.{jobs.replace(':', '.')}"
    calls, lines = _rows(rd / "calls" / f"{stem}.jsonl"), _rows(rd / f"{stem}.jsonl")
    assert [c["confidence"] for c in calls[:4]] == [0.7, None, None, 1.0] and [c["json_ok"] for c in calls[:4]] == [True] * 4
    assert [ln["confidence"] for ln in lines[:3]] == [0.7, None, None] and len(lines) == 6  # silent lines not written
    body = json.loads((rd / calls[0]["request_file"]).read_text())["request"]["body"]
    schema = body["response_format"]["json_schema"]["schema"]
    assert schema["required"] == ["commentary", "confidence"] and schema["properties"]["confidence"] == {"type": "number"}
    assert '"confidence": c} with what you say' in body["messages"][1]["content"][-1]["text"]
    assert json.loads((rd / "config.json").read_text())["confidence"] is True
    rc, rep = tr._verify(rd, capsys)
    assert rc == 0 and rep["result"] == "PASS", rep
    cp = rd / "calls" / f"{stem}.jsonl"
    cp.write_text(cp.read_text().replace('"confidence": 0.7', '"confidence": 0.9', 1))
    rc, rep = tr._verify(rd, capsys)
    failed = {c["check"] for c in rep["checks"] if c["status"] == "fail"}
    assert rc == 1 and f"{stem}: raw responses hold the logged replies" in failed


def test_matrix_variant_tiles_and_confidence_flags(tmp_path, offline):
    vfile = _variants(tmp_path / "v.json", [{"job": "vlm:masked", "policy": "overlap", "fps": 1.2, "tiles": "2x2",
                                             "confidence": True}])
    assert rm.main([str(tmp_path / "m"), "--races", RACE, "--variants", vfile, "--dry-run"]) == 0
    row = next(r for r in tr._rows(tmp_path / "m" / "matrix.jsonl") if r["event"] == "dry-run")
    assert row["variant"] == "default.vlm-masked.fps1.2.tiles2x2.conf.overlap-2.5"
    c = row["cmd"]
    assert c[c.index("--tiles") + 1] == "2x2" and "--confidence" in c and c[c.index("--fps") + 1] == "1.2"
    a = run.check_run_argv(c[3:])
    assert a.tiles == "2x2" and a.confidence and a.fps == 1.2



# ---------- review fixes: gate basis, estimates, input labels, matrix reuse ----------

def test_gate_basis_is_recorded_and_assumed_latency_is_explicit(tmp_path):
    stream = _stream(tmp_path / "s.jsonl")
    avail, _ = _avail_stream(tmp_path / "a.jsonl")
    for name, extra, basis, label in (
            ("assumed", ["--stream", str(stream), "--vision-latency-s", "1.5"], "assumed", "text+stream:real"),
            ("measured", ["--stream", str(avail)], "measured", "text+stream:t_available")):
        rd = tmp_path / name
        assert run.main(_argv(rd, "overlap", 0.05, "pipeline:orderstream", *extra)) == 0
        cfg = json.loads((rd / "config.json").read_text())
        assert cfg["stream"]["gate"]["basis"] == basis == json.loads((rd / "manifest.json").read_text())[
            "stream_gate"]["basis"]
        assert cfg["input_labels"] == {"pipeline": label}
        assert cfg["stream"]["gate"]["latency_s"] == (1.5 if basis == "assumed" else None)
    rd = tmp_path / "oracle"
    assert run.main(_argv(rd, "overlap", 0.05, "pipeline:stub-oracle")) == 0
    assert _rows(rd / f"{RACE}.pipeline.stub-oracle.jsonl")[0]["input"] == "text+stream:oracle"
    a = run.parse_args(["run", "x", "--race", RACE, "--mock", "--jobs", "pipeline:orderstream", "--stream",
                        str(stream)])  # non-realtime: no latency involved
    assert run.check_stream(a, run.read_stream(stream, RACE)) == "vision_latency"
    assert run.stream_gate(a)["kind"] == "chunk_end" and run.stream_gate(a)["basis"] == "none"


def test_input_labels_and_the_labels_of_older_runs():
    lab = run.input_label_of
    assert lab("vlm", "frames", 4.0, labelled=True) == "frames@4fps"
    assert lab("vlm", "frames", 1.2, None, "2x2", labelled=True) == "frames@1.2fps+tiles2x2"
    assert lab("hybrid", "frames", 4.0, "real", labelled=True) == "frames@4fps+stream:real"
    assert lab("hybrid", "frames", 1.2, "t_available", "2x2", labelled=True) == "frames@1.2fps+tiles2x2+stream:t_available"
    assert lab("pipeline", "frames", 4.0, "oracle", labelled=True) == "text+stream:oracle"
    old = {"input": "frames", "fps": 4.0}  # config.json of a run made before input_labels existed
    assert [run.recorded_input_label(old, m) for m in ("vlm", "pipeline", "hybrid")] == \
        ["frames@4fps", "text", "frames@4fps+stream"]
    assert run.recorded_input_label({**old, "input_labels": {"vlm": "frames@4fps+tiles2x2"}}, "vlm") == \
        "frames@4fps+tiles2x2"


def test_budget_estimates_are_conservative_where_the_list_price_is_unknown(capsys):
    def args(*extra, backend="openrouter"):
        return run.parse_args(["estimate", "--race", RACE, "--backend", backend, "--jobs", "vlm:masked", *extra])

    other = ["--model", "anthropic/claude-test", "--price-in", "3", "--price-out", "15"]
    cases = [(args(), (1120, 120)), (args("--reasoning-effort", "high"), (1120, 512)),
             (args("--reasoning-effort", "omit"), (1120, 120)), (args("--reasoning-effort", "none"), (1120, 120)),
             (args("--thinking-level", "low"), (1120, 512)), (args(*other), (2700, 512)),
             (args(*other, "--image-tokens", "1600"), (1600, 512)),
             (args("--media-resolution", "low", backend="gemini"), (280, 120))]
    for a, want in cases:
        assert (run.image_tokens_of(a), run.out_tokens_of(a)) == want
    base, conservative = args(), args("--image-tokens", "2700", "--reasoning-effort", "high")
    media = {"kind": "frames", "data": [b""] * 10, "seconds": 2.5}
    assert run.estimate_call(conservative, "vlm", "S", "C", "T", media) > 2 * run.estimate_call(base, "vlm", "S", "C",
                                                                                                 "T", media)
    run.main(["estimate", "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked", *other])
    tail = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert tail["image_tokens"] == 2700 and tail["out_tokens"] == 512
    with pytest.raises(SystemExit, match="must be > 0"):
        args("--image-tokens", "0")


def test_matrix_reuses_a_done_dir_only_with_the_same_settings(tmp_path, monkeypatch, offline):
    launched = []

    def launch(cmd, log_path, child):
        rd = Path(cmd[cmd.index("run") + 1])
        launched.append(rd.name)
        (rd / "calls").mkdir(parents=True)
        (rd / "config.json").write_text(json.dumps({"preflight": {"cost_usd": 0.0}}))
        (rd / "metrics.json").write_text(json.dumps({"status": "done", "total_cost_usd": 0.01, "jobs": [{}]}))
        cli = {k: v for k, v in vars(run.check_run_argv(cmd[3:])).items() if k != "fn"}
        (rd / "manifest.json").write_text(json.dumps({"cli_args": cli}))
        return 0

    monkeypatch.setattr(rm, "launch", launch)
    _stream(tmp_path / f"{RACE}.jsonl")
    v = {"job": "pipeline:orderstream", "policy": "overlap", "stream": str(tmp_path / "{race}.jsonl"),
         "vision_latency_s": 1.0, "name": "fixed"}
    mdir = str(tmp_path / "m")
    assert rm.main([mdir, "--races", RACE, "--variants", _variants(tmp_path / "v1.json", [v])]) == 0
    assert rm.main([mdir, "--races", RACE, "--variants", _variants(tmp_path / "v1.json", [v])]) == 0  # same: skip
    assert launched == [f"{RACE}.fixed"] and tr._rows(tmp_path / "m" / "matrix.jsonl")[-2]["event"] == "skip"
    for change in ({"vision_latency_s": 1.5}, {"confidence": True}, {"reasoning_effort": "low"}):
        assert rm.main([mdir, "--races", RACE, "--variants", _variants(tmp_path / "v2.json", [{**v, **change}])]) == 1
        stop = tr._rows(tmp_path / "m" / "matrix.jsonl")[-1]
        assert stop["event"] == "stop" and "other settings" in stop["reason"] and next(iter(change)) in stop["reason"]
    assert rm.main([mdir, "--races", RACE, "--variants", _variants(tmp_path / "v1.json", [v]), "--mock"]) == 1
    (tmp_path / "m" / f"{RACE}.fixed" / "manifest.json").unlink()
    assert rm.main([mdir, "--races", RACE, "--variants", _variants(tmp_path / "v1.json", [v])]) == 1
    assert "no readable manifest" in tr._rows(tmp_path / "m" / "matrix.jsonl")[-1]["reason"]
    assert launched == [f"{RACE}.fixed"]
    names = [rm.variant_name({**v, "chunk_s": 2.5, "name": None, **c}) for c in
             ({}, {"vision_latency_s": 1.5}, {"stream": None}, {"provider_only": "a,b"}, {"zdr": True},
              {"price_in": 1, "price_out": 4}, {"thinking_level": "low"}, {"image_tokens": 3000})]
    assert len(set(names)) == len(names), names


# ---------- schema name, flagged replies, reply-quality metrics ----------

FLAG_MSG = "Invalid prompt: your prompt was flagged as potentially violating our usage policy"


def _reply(content, finish="stop", completion=30, cost=0.001):
    return {"id": "gen-ok", "model": "openai/gpt-x", "provider": "OpenAI",
            "choices": [{"finish_reason": finish, "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": completion, "total_tokens": 1000 + completion,
                      "cost": cost}}


def _flag(cost=None):
    body = {"id": "gen-fl", "choices": [{"error": {"code": 400, "message": FLAG_MSG}}]}
    if cost is not None:
        body["usage"] = {"prompt_tokens": 1000, "completion_tokens": 0, "cost": cost}
    return body


def _transport(flag_when=lambda turn: False, flag_cost=None, reply=lambda turn: _reply('{"commentary": "Number 9 leads."}')):
    seen = []

    def fn(method, url, headers, body, timeout):
        if method == "GET":
            return 200, {"data": {"is_free_tier": False, "limit_remaining": 10, "usage": 0}}
        turn = body["messages"][1]["content"][-1]["text"]
        seen.append(turn)
        resp = _flag(flag_cost) if flag_when(turn) else reply(turn)
        return 200, resp, json.dumps(resp), {}

    fn.seen = seen
    return fn


def _or_backend(monkeypatch, fn):
    monkeypatch.setattr(run, "make_backend", lambda args: llm.OpenRouterBackend("k", args.model, transport=fn,
                                                                                **run.openrouter_routing(args)))


def test_schema_name_flag_changes_only_the_schema_name(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_BASE")
    base = ["run", "x", "--race", RACE, "--mock", "--backend", "openrouter"]
    d = run.make_backend(run.parse_args(base)).record_as.payload("SYS", "CTX", "TURN", MEDIA)
    n = run.make_backend(run.parse_args([*base, "--schema-name", "running_order"])).record_as.payload("SYS", "CTX", "TURN",
                                                                                                     MEDIA)
    assert _sha(d) == PIN_PAYLOAD and n["response_format"]["json_schema"]["name"] == "running_order"
    assert json.dumps(n) == json.dumps(d).replace('"name": "commentary"', '"name": "running_order"')
    with pytest.raises(SystemExit, match="OpenRouter flag"):
        run.parse_args(["run", "x", "--race", RACE, "--schema-name", "running_order"])
    with pytest.raises(SystemExit, match="1-64 letters"):
        run.parse_args([*base, "--schema-name", "bad name"])
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    rd = tmp_path / "r"
    assert run.main(["run", str(rd), "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", "vlm:ticker",
                     "--schema-name", "running_order", *tr.FAST]) == 0
    cfg = json.loads((rd / "config.json").read_text())
    assert cfg["schema_name"] == cfg["backend_config"]["schema_name"] == "running_order" and "schema_name" in run.RESUME_KEYS
    assert json.loads((rd / "manifest.json").read_text())["routing"]["schema_name"] == "running_order"
    req = json.loads(next((rd / "requests").rglob("000.json")).read_text())
    assert req["request"]["body"]["response_format"]["json_schema"]["name"] == "running_order"
    assert rm.variant_name({"job": "vlm:ticker", "policy": "overlap", "chunk_s": 2.5, "schema_name": "running_order"}) \
        == "default.vlm-ticker.sch-running_order.overlap-2.5"
    assert rm.variant_name({"job": "vlm:ticker", "policy": "overlap", "chunk_s": 2.5, "schema_name": "commentary"}) \
        == "default.vlm-ticker.overlap-2.5"
    item = {"race": RACE, "job": "vlm:ticker", "policy": "overlap", "chunk_s": 2.5, "schema_name": "running_order"}
    import argparse
    args = argparse.Namespace(backend="openrouter", mock=False, allow_custom_base=False)
    c = rm.command(item, tmp_path / "m" / "x", 1.0, args)
    assert c[c.index("--schema-name") + 1] == "running_order"


def test_flagged_reply_is_resent_and_its_cost_kept():
    replies = [(200, _flag(0.0)), (200, _reply('{"commentary": "x"}'))]
    b = llm.OpenRouterBackend("k", transport=lambda *a: replies.pop(0))
    r = b.generate("S", "C", "T")
    assert r["raw_text"] == '{"commentary": "x"}' and r["attempts"] == 2 and r["flagged_costs"] == [0.0]
    assert r["attempts_log"][0]["outcome"] == llm.FLAGGED and "flagged as potentially" in r["attempts_log"][0]["body"]
    assert run.call_cost(r, "x", 0.5, (1, 1)) == pytest.approx(0.001)  # provider cost + flagged usage.cost 0
    replies = [(200, _flag()) for _ in range(3)] + [(200, _reply("never sent"))]
    b = llm.OpenRouterBackend("k", transport=lambda *a: replies.pop(0))
    r = b.generate("S", "C", "T")
    assert r["flagged"] and r["raw_text"] == "" and r["attempts"] == 3 and len(replies) == 1  # 2 more tries, no more
    assert r["flagged_costs"] == [None] * 3 and run.call_cost(r, "x", 0.5, (1, 1)) == pytest.approx(1.5)  # worst case


@pytest.mark.parametrize("flag_cost, charge", [(None, "est x 3"), (0.0, 0.0)])
def test_flagged_chunk_becomes_a_failed_call_and_the_run_continues(tmp_path, monkeypatch, capsys, flag_cost, charge):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    fn = _transport(flag_when=lambda turn: "race time 0:00.2 to 0:00.5" in turn, flag_cost=flag_cost)
    _or_backend(monkeypatch, fn)
    rd, stem = tmp_path / "run", f"{RACE}.vlm.ticker"
    assert run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker", *tr.FAST]) == 0
    calls = _rows(rd / "calls" / f"{stem}.jsonl")
    fl = [c for c in calls if c.get("flagged")]
    assert len(calls) == 8 and [c["k"] for c in fl] == [2] and fl[0]["raw_text"] == "" and fl[0]["attempts"] == 3
    want = fl[0]["est_cost_usd"] * 3 if charge == "est x 3" else 0.0
    assert fl[0]["cost_usd"] == pytest.approx(want, abs=1e-6) and fl[0]["flagged_attempts"] == 3
    assert 2 not in [ln["chunk"] for ln in _rows(rd / f"{stem}.jsonl")] and len(_rows(rd / f"{stem}.jsonl")) == 7
    assert sorted(p.name for p in (rd / "responses" / stem).glob("002.run1.attempt*.json")) == \
        ["002.run1.attempt1.json", "002.run1.attempt2.json", "002.run1.attempt3.json"]
    m = json.loads((rd / "metrics.json").read_text())
    assert m["status"] == "done" and m["jobs"][0]["flagged_calls"] == 1 and m["jobs"][0]["n_replies"] == 7
    rc, rep = _verify_norecut(rd, capsys)
    chk = next(c for c in rep["checks"] if c["check"] == f"{stem}: flagged calls are failed calls without a line")
    assert rc == 0 and rep["result"] == "PASS" and rep["flagged_calls"] == 1 and chk["detail"]["chunks"] == [2], rep


def test_flagged_chunk_under_realtime_overlap(tmp_path, monkeypatch, capsys):
    fn = _transport(flag_when=lambda turn: "race time 0:00.2 to 0:00.5" in turn)
    _or_backend(monkeypatch, fn)
    rd, stem = tmp_path / "run", f"{RACE}.vlm.ticker"
    assert run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker",
                     "--realtime", "overlap", *tr.FAST]) == 0
    calls = _rows(rd / "calls" / f"{stem}.jsonl")
    assert sorted(c["k"] for c in calls) == list(range(8)) and [c["k"] for c in calls if c.get("flagged")] == [2]
    rt = json.loads((rd / "metrics.json").read_text())["jobs"][0]["realtime"]
    assert rt["n_calls"] == 8 and rt["n_flagged"] == 1  # dispatch stats over all calls
    assert rt["coverage"] < 1.0 and len(rt["lag_series"]) == 7  # emission stats without the flagged window
    assert rt["flag_resent_calls"] == [2] and rt["retried_calls"] == []
    rc, rep = tr._verify(rd, capsys)
    assert rc == 0 and rep["result"] == "PASS" and rep["flagged_calls"] == 1, rep


def test_flagged_attempts_before_an_error_are_charged(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    state = {"n": 0}

    def fn(method, url, headers, body, timeout):
        if method == "GET":
            return 200, {"data": {"is_free_tier": False}}
        state["n"] += 1
        if state["n"] == 1:
            return 200, _flag(), json.dumps(_flag()), {}
        return 400, {"error": {"code": 400, "message": "bad request"}}, "{}", {}

    _or_backend(monkeypatch, fn)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker", *tr.FAST]) == 1
    mb = _rows(rd / "maybe_billed.jsonl")
    assert [r["outcome"] for r in mb] == [llm.FLAGGED] and mb[0]["est_cost_usd"] > 0
    assert json.loads((rd / "metrics.json").read_text())["maybe_billed_cost_usd"] == pytest.approx(mb[0]["est_cost_usd"])


def test_reply_quality_metrics(tmp_path, monkeypatch):
    assert llm.trailing_text('{"commentary": "a"}') == "" and llm.trailing_text('  {"commentary": "a"} \n') == ""
    assert llm.trailing_text('{"commentary": "a"}assistant analysis') == "assistant analysis"
    assert llm.trailing_text("plain") == "" and llm.trailing_text('{"commentary": "a') == ""
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    outs = [_reply('{"commentary": "a"}', completion=20), _reply('{"commentary": "b"}assistantfinal ...', "length", 512),
            _reply('{"commentary": "c"}', completion=40), _reply('{"commentary": "d"} extra', completion=60)]
    n = {"i": 0}

    def reply(turn):
        n["i"] += 1
        return outs[(n["i"] - 1) % 4]

    _or_backend(monkeypatch, _transport(flag_when=lambda turn: "race time 0:01.2 to 0:01.5" in turn, reply=reply))
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker", *tr.FAST]) == 0
    j = json.loads((rd / "metrics.json").read_text())["jobs"][0]
    assert j["flagged_calls"] == 1 and j["n_replies"] == 7
    assert j["json_ok_rate"] == pytest.approx(4 / 7, abs=1e-4) and j["trailing_text_share"] == pytest.approx(3 / 7, abs=1e-4)
    assert j["max_tokens_hits"] == 2 and j["completion_tokens"] == {"p50": 40, "p90": 512, "max": 512}


def test_verify_reapplies_the_t_available_rule_to_the_recorded_stream(tmp_path, capsys):
    stream, _ = _avail_stream(tmp_path / "a.jsonl")
    rd, copy = tmp_path / "run", tmp_path / "run" / f"{RACE}.order-stream.jsonl"
    assert run.main(_argv(rd, "overlap", 0.05, "pipeline:orderstream", "--stream", str(stream))) == 0
    cfg = json.loads((rd / "config.json").read_text())
    assert run.stream_rows_of(rd, cfg)[1] is None
    lines = copy.read_text().splitlines()
    r = json.loads(lines[5])
    lines[5] = json.dumps({**r, "t_available": round(r["t_video"] + 0.02, 3)})  # before frame k+2
    copy.write_text("\n".join(lines) + "\n")
    cfg["stream"]["copy_sha256"] = run.sha256_file(copy)  # as if recorded that way: only the rule can catch it
    (rd / "config.json").write_text(json.dumps(cfg, indent=2))
    rows2, problem = run.stream_rows_of(rd, cfg)
    assert rows2 is None and problem["reason"] == "t_available earlier than t_video + 2/60 s" and problem["t_video"] == \
        [r["t_video"]]
    rc, rep = tr._verify(rd, capsys)
    chk = next(c for c in rep["checks"] if c["check"] == "order-stream rows readable and match config.json")
    assert rc == 1 and chk["status"] == "fail" and "2/60" in chk["detail"]["reason"]
    lines[5] = json.dumps({k: v for k, v in r.items() if k != "t_available"})  # one row without it: mixed kinds
    copy.write_text("\n".join(lines) + "\n")
    cfg["stream"]["copy_sha256"] = run.sha256_file(copy)
    assert "some order-stream rows carry t_available" in run.stream_rows_of(rd, cfg)[1]["reason"]



# ---------- flag path review fixes ----------

def test_flag_resends_stop_at_the_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    _or_backend(monkeypatch, _transport())
    probe = tmp_path / "probe"
    assert run.main(["run", str(probe), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker", *tr.FAST]) == 0
    est0 = _rows(probe / "calls" / f"{RACE}.vlm.ticker.jsonl")[0]["est_cost_usd"]
    fn = _transport(flag_when=lambda turn: True)  # every reply flagged, no usage: each try charged at the estimate
    _or_backend(monkeypatch, fn)
    rd = tmp_path / "run"
    budget = round(est0 * 1.5, 6)
    assert run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker", *tr.FAST,
                     "--budget-usd", str(budget)]) == 1
    c = _rows(rd / "calls" / f"{RACE}.vlm.ticker.jsonl")
    assert len(c) == 1 and c[0]["flagged"] and c[0]["attempts"] == 1 and c[0]["resend_refused"] == "budget"
    assert len(fn.seen) == 1  # the re-send that would pass the budget was never sent
    m = json.loads((rd / "metrics.json").read_text())
    assert m["total_cost_usd"] <= budget and "budget stop" in m["status"]


def test_realtime_flag_resends_respect_the_budget_with_calls_in_flight(tmp_path, monkeypatch):
    fn = _transport(flag_when=lambda turn: True)
    _or_backend(monkeypatch, fn)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker",
                     "--realtime", "overlap", *tr.FAST, "--budget-usd", "0.012"]) == 1
    m = json.loads((rd / "metrics.json").read_text())
    calls = _rows(rd / "calls" / f"{RACE}.vlm.ticker.jsonl")
    assert m["total_cost_usd"] <= 0.012 and calls and all(c["flagged"] for c in calls)
    assert len(fn.seen) == sum(c["attempts"] for c in calls)  # every try sent is recorded and charged


class _SlowFlagTransport:
    """Flags chunk 2 at once, then on its re-send sends SIGINT to the run and answers late (still flagged)."""

    def __init__(self):
        self.lock = __import__("threading").Lock()
        self.n2 = 0

    def __call__(self, method, url, headers, body, timeout):
        import os
        import signal
        import time
        if method == "GET":
            return 200, {"data": {"is_free_tier": False}}
        turn = body["messages"][1]["content"][-1]["text"]
        if "race time 0:00.2 to 0:00.5" in turn:
            with self.lock:
                self.n2 += 1
                n = self.n2
            if n == 2:
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(1.0)
            return 200, _flag(), json.dumps(_flag()), {}
        time.sleep(0.2)
        return 200, _reply('{"commentary": "x"}'), json.dumps(_reply('{"commentary": "x"}')), {}


def test_interrupt_keeps_the_flagged_attempts_of_calls_in_flight(tmp_path, monkeypatch):
    _or_backend(monkeypatch, _SlowFlagTransport())
    rd = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker",
                  "--realtime", "overlap", *tr.FAST])
    mb = [r for r in _rows(rd / "maybe_billed.jsonl") if r["chunk"] == 2]
    assert [r["outcome"] for r in mb] == [llm.INTERRUPTED, llm.FLAGGED]  # the re-send in flight + the flagged try
    assert mb[1]["est_cost_usd"] == pytest.approx(mb[0]["est_cost_usd"])  # no usage: charged at the estimate
    assert (rd / "responses" / f"{RACE}.vlm.ticker" / "002.run1.attempt1.json").is_file()
    m = json.loads((rd / "metrics.json").read_text())
    assert m["maybe_billed_cost_usd"] == pytest.approx(sum(r["est_cost_usd"] for r in _rows(rd / "maybe_billed.jsonl")))


def test_http_retries_are_counted_apart_from_flag_resends(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    seq = [(200, _flag(0.0)), (429, {"error": {"code": 429, "message": "rate limited"}}), (200, _reply('{"commentary": "x"}'))]
    r = llm.OpenRouterBackend("k", transport=lambda *a: seq.pop(0)).generate("S", "C", "T")
    assert r["attempts"] == 3 and r["flag_resends"] == 1 and r["raw_text"] == '{"commentary": "x"}'
    seq = [(200, _flag(0.0)), (200, _flag(0.0))] + [(429, {"error": {"code": 429, "message": "r"}})] * 2 + \
        [(200, _reply('{"commentary": "y"}'))]
    r = llm.OpenRouterBackend("k", transport=lambda *a: seq.pop(0)).generate("S", "C", "T")
    assert r["attempts"] == 5 and r["flag_resends"] == 2  # 2 flag re-sends + 2 HTTP retries, neither eats the other
    calls = [{"k": 0, "t_chunk_start": 0.0, "t_chunk_end": 1.0, "attempts": 3, "flag_resends": 1, "realtime": {}},
             {"k": 1, "t_chunk_start": 1.0, "t_chunk_end": 2.0, "attempts": 2, "realtime": {}},
             {"k": 2, "t_chunk_start": 2.0, "t_chunk_end": 3.0, "attempts": 3, "flag_resends": 2, "realtime": {}}]
    for c in calls:
        c["realtime"] = {"lag_s": 0.5, "t_emit": c["t_chunk_end"] + 0.5, "skipped": [], "history_last_t": None,
                         "chunks": [c["k"]], "frames_sent": 1, "frames_available": 1, "latency_s": 0.5,
                         "queue_wait_s": 0.0, "in_flight": 0}
    sm = run.realtime.summary(calls, "overlap", 1.0, [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0)], 0.0, 3.0)
    assert sm["retried_calls"] == [0, 1] and sm["flag_resent_calls"] == [0, 2] and sm["n_flagged"] == 0


def test_flagged_usage_without_cost_is_charged_at_list_price_and_tokens_are_summed(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    flag = {**_flag(), "usage": {"prompt_tokens": 1000, "completion_tokens": 50}}  # tokens, no cost
    state = {"n": 0}

    def fn(method, url, headers, body, timeout):
        if method == "GET":
            return 200, {"data": {"is_free_tier": False}}
        state["n"] += 1
        resp = flag if state["n"] == 1 else _reply('{"commentary": "x"}', completion=30, cost=0.001)
        return 200, resp, json.dumps(resp), {}

    _or_backend(monkeypatch, fn)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker", *tr.FAST]) == 0
    c = _rows(rd / "calls" / f"{RACE}.vlm.ticker.jsonl")[0]
    list_price = llm.cost_usd("google/gemini-3.5-flash-lite", {"prompt_token_count": 1000, "candidates_token_count": 50})
    assert c["flagged_attempt_cost_usd"] == pytest.approx(list_price, abs=1e-6) and c["flag_resends"] == 1
    assert c["cost_usd"] == pytest.approx(0.001 + list_price, abs=1e-6)
    j = json.loads((rd / "metrics.json").read_text())["jobs"][0]
    assert j["tokens"]["prompt_token_count"] == 1000 * 8 + 1000 and j["json_fail"] == 0 and j["n_empty"] == 0


# ---------- flag path re-review: halt, atomic reservation, thread start ----------

def test_no_flag_resend_after_the_job_stopped(tmp_path, monkeypatch):
    """Ctrl-C while chunk 0 is in flight; its flagged reply lands during the (slow) records phase: no re-send."""
    import os
    import signal
    import time
    monkeypatch.setattr(run, "estimate_call", lambda *a, **k: 0.1)
    real_wm = run.write_manifest
    monkeypatch.setattr(run, "write_manifest", lambda *a, **k: (time.sleep(1.5), real_wm(*a, **k))[1])
    sends = {"c0": 0, "other": 0}

    def fn(method, url, headers, body, timeout):
        if method == "GET":
            return 200, {"data": {"is_free_tier": False}}
        turn = body["messages"][1]["content"][-1]["text"]
        if "race time -0:00.2" in turn:  # chunk 0: answers late, flagged
            sends["c0"] += 1
            time.sleep(0.8)
            return 200, _flag(), json.dumps(_flag()), {}
        sends["other"] += 1
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(3)
        return 200, _reply('{"commentary": "x"}'), json.dumps(_reply('{"commentary": "x"}')), {}

    _or_backend(monkeypatch, fn)
    rd = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker",
                  "--realtime", "overlap", "--budget-usd", "5", *tr.FAST])
    time.sleep(1.5)  # chunk 0's flagged reply has landed by now
    assert sends["c0"] == 1  # the worker did not re-send after the job stopped
    mb = _rows(rd / "maybe_billed.jsonl")
    assert {r["chunk"] for r in mb if r["outcome"] == llm.INTERRUPTED} >= {0}  # its one send: charged worst case


def test_dispatch_reserves_before_writing_so_resends_see_it(tmp_path, monkeypatch):
    """Chunk 0's flagged reply lands while chunk 1's request file is being written: the re-send check sees chunk 1."""
    import time
    monkeypatch.setattr(run, "estimate_call", lambda *a, **k: 0.1)
    real = run.repro.write_json

    def slow(path, obj):
        if "requests" in str(path) and Path(path).name == "001.json":
            time.sleep(0.5)
        return real(path, obj)

    monkeypatch.setattr(run.repro, "write_json", slow)
    seen = []

    def fn(method, url, headers, body, timeout):
        if method == "GET":
            return 200, {"data": {"is_free_tier": False}}
        seen.append(1)
        if len(seen) == 1:
            time.sleep(0.4)
        return 200, _flag(), json.dumps(_flag()), {}

    _or_backend(monkeypatch, fn)
    rd = tmp_path / "run"
    assert run.main(["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker",
                     "--realtime", "overlap", "--budget-usd", "0.25", *tr.FAST]) == 1
    m = json.loads((rd / "metrics.json").read_text())
    assert m["total_cost_usd"] <= 0.25 + 1e-9, m
    calls = _rows(rd / "calls" / f"{RACE}.vlm.ticker.jsonl")
    assert calls and calls[0]["attempts"] == 1 and calls[0]["resend_refused"] == "budget"


def test_ctrl_c_inside_thread_start_keeps_the_call_in_flight(tmp_path, monkeypatch):
    real, n = run.threading.Thread, {"starts": 0}

    class InterruptedStart(real):
        def start(self):
            if self.name.startswith("realtime-"):
                n["starts"] += 1
                if n["starts"] == 2:
                    super().start()
                    raise KeyboardInterrupt  # after the thread started: it may already be sending
            return super().start()

    monkeypatch.setattr(run.threading, "Thread", InterruptedStart)
    rd = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        run.main(tr._argv(rd, "overlap", 0.3))
    mb = _rows(rd / "maybe_billed.jsonl")
    assert [(r["chunk"], r["outcome"]) for r in mb if r["chunk"] == 1] == [(1, llm.INTERRUPTED)]
