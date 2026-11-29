"""Replay loop, causality guard, line assembly, output schema and manifest of gpu_baselines/core.py with fake models
(no torch). Run: commentary/.venv/bin/python -m pytest gpu_baselines/tests -q"""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import core  # noqa: E402
import realtime  # noqa: E402  (commentary/realtime.py via core)

RACE = "1-20261101-01"


def store(n, w=4, h=2, t0=None):
    frames = [bytes([i % 256]) * (w * h * 3) for i in range(n)]
    st = core.FrameStore(frames, [round(i / core.FPS, 3) for i in range(n)], w, h, {"t0": t0} if t0 is not None else {})
    return st


class Scripted(core.StreamingModel):
    """Reads its turn's frames, returns scripted text, spends a scripted latency on the clock."""
    system, label = "sys-test", "test-model"

    def __init__(self, texts, latency, first_turn_s=1.0, read=None):
        self.texts, self.latency, self.first_turn_s, self.read = texts, latency, first_turn_s, read
        self.seen = []

    def start_race(self, race, card, condition, st):
        self.clock_ok = True
        return {"card": card}

    def step(self, k, a, b, frames):
        idx = self.read(k, a, b, frames) if self.read else sorted(frames.allowed)
        frames.arrays(idx)
        self.seen.append((k, frames.clock.now(), idx))
        frames.clock.spend(self.latency(k))
        t = self.texts[k % len(self.texts)]
        return {"raw_text": t + " ...", "text": core.clean_text(t + " ..."), "tokens": {"out": len(t.split())}}


def race():
    return core.load_race(RACE)


def test_eval_races_are_the_52():
    rs = core.eval_races()
    assert len(rs) == 52 and "1-20261108-03" not in rs and rs[0] == "1-20261101-01" and rs[-1] == "1-20261115-11"


def test_schedule_livecc_and_proactvl():
    s = core.schedule(13, 3.0)  # 6.5 s of frames: [0,3) then [3,4) [4,5) [5,6); the half second at the end is dropped
    assert [(a, b) for a, b, _ in s] == [(0.0, 3.0), (3.0, 4.0), (4.0, 5.0), (5.0, 6.0)]
    assert s[0][2] == [0, 1, 2, 3, 4, 5] and s[1][2] == [6, 7] and s[-1][2] == [10, 11]
    s = core.schedule(8, 1.0)
    assert [x[2] for x in s] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    t0, t1 = core.window(race())
    assert core.n_slots(t0, t1) == 2 * int(t1 - t0)


def test_queue_replay_fast_model_lag_equals_latency():
    st, clock = store(12), core.SimClock(measure=False)
    m = Scripted(["a", "b."], lambda k: 0.4)
    rows, prompts, timing = core.replay(m, st, race(), "ticker", clock, "CARD", t0=20.45)
    assert len(rows) == 6 and prompts == {"card": "CARD"}
    for r in rows:
        rt = r["realtime"]
        assert rt["dispatch_wall"] == rt["available_wall"] == r["t_chunk_end"] - 20.45
        assert rt["lag_s"] == 0.4 and rt["queue_wait_s"] == 0.0 and r["causal"]["ok"]
        assert all(f["t_clip"] < rt["dispatch_wall"] for f in r["frames"])  # frames are strictly before dispatch
    assert [s[1] for s in m.seen] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def test_queue_replay_slow_model_builds_backlog():
    st, clock = store(10), core.SimClock(measure=False)
    rows, _, _ = core.replay(Scripted(["x"], lambda k: 1.5), st, race(), "ticker", clock, "C", t0=20.45)
    disp = [r["realtime"]["dispatch_wall"] for r in rows]
    assert disp == [1.0, 2.5, 4.0, 5.5, 7.0]  # dispatch_k = max(b_k, response_{k-1})
    assert [r["realtime"]["lag_s"] for r in rows] == [1.5, 2.0, 2.5, 3.0, 3.5]
    sched = [(r["t_chunk_start"], r["t_chunk_end"]) for r in rows]
    plan, bad, missing, unseen = realtime.check_plan("queue", sched, rows, rows)
    assert (plan, bad, missing, unseen) == ([], [], [], [])
    summ = realtime.summary(rows, "queue", 1.0, sched, 22.95, 84.55)
    assert summ["backlog_bounded"] is False and summ["lag_slope_s_per_s"] == 0.5


def test_future_frame_is_refused():
    def peek_next(k, a, b, frames):
        return sorted(frames.allowed) + [max(frames.allowed) + 1]
    with pytest.raises(core.CausalityError, match="outside this turn"):
        core.replay(Scripted(["x"], lambda k: 0.1, read=peek_next), store(8), race(), "ticker",
                    core.SimClock(measure=False), "C", t0=20.45)


def test_frame_after_now_is_refused_even_if_allowed():
    st, clock = store(4), core.SimClock(measure=False)
    clock.start()
    view = core.TurnFrames(st, [0, 1, 2, 3], clock)
    clock.wait_until(1.0)
    assert view.check([0, 1, 2]) == [0, 1, 2]  # t = 0, 0.5, 1.0 <= now
    with pytest.raises(core.CausalityError, match="requested at now=1.000"):
        view.check([3])  # t = 1.5 > now
    assert [x["i"] for x in view.log] == [0, 1, 2]


def test_wall_clock_replay_dispatches_after_turn_end():
    st, clock = store(6), core.WallClock()

    class Sleepy(Scripted):
        def step(self, k, a, b, frames):
            frames.arrays(sorted(frames.allowed))
            self.seen.append(frames.clock.now())
            return {"raw_text": "go.", "text": "go."}
    m = Sleepy([""], None)
    rows, _, timing = core.replay(m, st, race(), "ticker", clock, "C", t0=20.45)
    assert [round(s) for s in m.seen] == [1, 2, 3] and all(s >= b for s, b in zip(m.seen, [1.0, 2.0, 3.0]))
    assert all(r["causal"]["ok"] for r in rows) and timing["replay_wall_s"] >= 3.0


def row(k, text, emit, b):
    return {"k": k, "text": text, "t_chunk_start": b - 1, "t_chunk_end": b, "latency_s": 0.3,
            "realtime": {"t_emit": emit, "policy": "queue", "chunks": [k], "skipped": [], "dispatch_wall": 0,
                         "response_wall": 0, "queue_wait_s": 0, "history_n": 0, "history_last_t": None}}


def test_line_assembly_rules():
    """notes/metrics_spec.md section 7: close on . ! ?, after 2 consecutive silent turns, or at 3 speaking turns."""
    texts = ["Number 5", "Winner Rising", "leads.",          # 0-2 punctuation
             "Gold Star", "", "goes on",                   # 3-5 one silent turn neither closes nor counts
             "", "", "w0",                                 # 6-7 two silent turns close "Gold Star goes on"
             "w1", "w2", "w3", "w4"]                       # 8-10 cap at 3 speaking turns, 11-12 end of race
    rows = [row(k, t, 21.3 + k, 21.0 + k) for k, t in enumerate(texts)]
    lines = core.assemble_lines(rows, RACE, "model:x:sys-x:ticker", "frames@2fps:4x2")
    assert [ln["text"] for ln in lines] == ["Number 5 Winner Rising leads.", "Gold Star goes on", "w0 w1 w2", "w3 w4"]
    assert [ln["close"] for ln in lines] == ["punct", "silence", "cap", "end"]
    first, second = lines[0], lines[1]
    assert first["t_video"] == 23.3 and first["chunk"] == 2 and first["turns"] == [0, 1, 2]
    assert first["t_chunk_start"] == 22.0 and first["t_chunk_end"] == 23.0  # the closing turn's window
    assert first["t_line_start"] == 20.0 and first["lag_s"] == 0.3  # t_line_start keeps the first turn
    assert second["turns"] == [3, 5] and second["t_video"] == 26.3  # emission = last speaking turn, not the break
    assert first["kind"] == "claim" and first["policy"] == "queue"
    assert all(ln["t_chunk_end"] - ln["t_chunk_start"] == 1.0 for ln in lines)
    off = core.assemble_lines(rows, RACE, "s", "i", silence_break=False)
    assert [ln["text"] for ln in off] == ["Number 5 Winner Rising leads.", "Gold Star goes on w0", "w1 w2 w3", "w4"]
    one = core.assemble_lines(rows, RACE, "s", "i", max_turns=1)
    assert len(one) == sum(bool(t) for t in texts) and all(len(ln["turns"]) == 1 for ln in one)
    assert core.ends_sentence('He wins!"') and not core.ends_sentence("and they go...")
    assert core.rule_suffix(3, True) == "" and core.rule_suffix(6, False) == "-mt6-sboff"


def test_clean_text():
    assert core.clean_text(" ...") == "" and core.clean_text(" Gold Star leads ...") == "Gold Star leads"
    assert core.clean_text("<|im_end|> ...") == "" and core.clean_text(" a  b <|FLAG|> c") == "a b c"


def fake_loader(n_extra=0):
    def load(race_key, cond):
        r = core.load_race(race_key)
        t0, t1 = core.window(r)
        return store(core.n_slots(t0, t1) + n_extra, t0=round(t0, 3))
    return load


def test_run_variant_outputs_schema_manifest_and_verify(tmp_path):
    m = Scripted(["Number 5", "Winner Rising", "leads.", ""], lambda k: 0.35)
    code = core.run_variant(m, tmp_path / "v", [RACE], ["ticker", "masked"], "livecc", "sim",
                            store_loader=fake_loader(), rtf_after=0)
    assert code == 0
    out = tmp_path / "v"
    stems = [f"{RACE}.sys-test.{c}" for c in ("ticker", "masked")]
    for stem in stems:
        lines = [json.loads(x) for x in (out / f"{stem}.jsonl").read_text().splitlines()]
        assert lines and all(ln["source"] == f"model:test-model:sys-test:{stem.split('.')[-1]}" for ln in lines)
        for k in ("race_key", "source", "t_video", "text", "input", "chunk", "t_chunk_start", "t_chunk_end",
                  "t_line_start", "latency_s", "policy", "lag_s", "kind", "dispatch_wall", "response_wall",
                  "queue_wait_s", "history_n", "history_last_t", "chunks", "skipped", "turns", "close"):
            assert k in lines[0], k
        calls = [json.loads(x) for x in (out / "calls" / f"{stem}.jsonl").read_text().splitlines()]
        assert calls[0]["raw_text"].endswith(" ...") and "tokens" in calls[0] and calls[0]["frames"]
        assert (out / "prompts" / f"{stem}.card.txt").read_text() == core.race_card(core.load_race(RACE))
    met = json.loads((out / "metrics.json").read_text())
    assert met["status"] == "done" and len(met["jobs"]) == 2
    j = met["jobs"][0]
    assert j["realtime"]["policy"] == "queue" and j["realtime"]["lag_s"]["p50"] == 0.35 and j["causal_ok"]
    assert j["rtf"] == pytest.approx(0.35, abs=1e-3) and j["realtime"]["lag_at_g1f"] is not None
    man = json.loads((out / "manifest.json").read_text())
    assert man["status"] == "done" and "gpu_baselines/core.py" in man["code_sha256"]
    assert "commentary/realtime.py" in man["code_sha256"] and man["rtf"]["pooled"] == pytest.approx(0.35, abs=1e-3)
    assert set(man["data_sha256"]) >= {"checkpoint_timeline.csv", "records/runners.csv"}
    assert all(p in man["outputs"] for p in ("metrics.json", "config.json", f"{stems[0]}.jsonl"))
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["clock"] == "sim" and cfg["policy"] == "queue" and cfg["pre_s"] == 2.5 and cfg["post_s"] == 2.0
    assert cfg["odds_on_card"] is True and cfg["max_line_turns"] == 3 and cfg["silence_break"] is True
    assert core.verify_dir(out) == []


def test_assemble_subcommand_rebuilds_lines_and_sensitivity(tmp_path):
    m = Scripted(["Number 5", "Winner Rising", "", "", "leads.", "x", "y", "z", "w"], lambda k: 0.3)
    core.run_variant(m, tmp_path / "v", [RACE], ["ticker"], "livecc", "sim", store_loader=fake_loader(), rtf_after=0)
    stem = f"{RACE}.sys-test.ticker"
    same = core.assemble_dir(tmp_path / "v", tmp_path / "a")
    assert [p.name for p in same] == [f"{stem}.jsonl"]
    assert same[0].read_text() == (tmp_path / "v" / f"{stem}.jsonl").read_text()  # default rule = the run's lines
    sens = core.assemble_dir(tmp_path / "v", tmp_path / "b", max_turns=6, silence_break=False)
    assert [p.name for p in sens] == [f"{RACE}.sys-test-mt6-sboff.ticker.jsonl"]
    ln = [json.loads(x) for x in sens[0].read_text().splitlines()]
    assert ln[0]["source"] == "model:test-model:sys-test-mt6-sboff:ticker" and ln[0]["turns"] == [0, 1, 4]
    rec = json.loads((tmp_path / "b" / "assembly.json").read_text())
    assert rec["rule"]["max_turns"] == 6 and rec["rule"]["silence_break"] is False
    import subprocess
    r = subprocess.run([sys.executable, "-I", str(HERE.parent / "core.py"), "assemble", str(tmp_path / "v"),
                        str(tmp_path / "c"), "--max-turns", "1", "--silence-break", "off"], capture_output=True, text=True)
    assert r.returncode == 0 and (tmp_path / "c" / f"{RACE}.sys-test-mt1-sboff.ticker.jsonl").exists(), r.stderr


def test_no_odds_reaches_the_card_and_config(tmp_path):
    m = Scripted(["x."], lambda k: 0.1)
    core.run_variant(m, tmp_path / "v", [RACE], ["ticker"], "livecc", "sim", store_loader=fake_loader(), rtf_after=0,
                     odds=False)
    cfg = json.loads((tmp_path / "v" / "config.json").read_text())
    card = (tmp_path / "v" / "prompts" / f"{RACE}.sys-test.ticker.card.txt").read_text()
    assert cfg["odds_on_card"] is False and "Win odds" not in card and "Win odds" in core.race_card(core.load_race(RACE))


def test_verify_catches_tampering(tmp_path):
    m = Scripted(["Gold.", ""], lambda k: 0.2)
    core.run_variant(m, tmp_path / "v", [RACE], ["ticker"], "livecc", "sim", store_loader=fake_loader(), rtf_after=0)
    p = tmp_path / "v" / "calls" / f"{RACE}.sys-test.ticker.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows[3]["realtime"]["dispatch_wall"] -= 0.5  # dispatched before its turn ended
    rows[5]["frames"][0]["t_clip"] = 99.0  # a frame from the future
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    lp = tmp_path / "v" / f"{RACE}.sys-test.ticker.jsonl"
    lines = [json.loads(x) for x in lp.read_text().splitlines()]
    lines[0]["text"] = "Edited."
    lines[1]["turns"] = lines[1]["turns"] + [lines[0]["turns"][0]]
    lp.write_text("".join(json.dumps(x) + "\n" for x in lines))
    probs = core.verify_dir(tmp_path / "v")
    assert any("dispatched before the chunk was available" in x for x in probs)
    assert any("read a frame after its dispatch" in x for x in probs)
    assert any("differs from the lines re-assembled" in x for x in probs)
    assert any("is in 2 lines, expected 1" in x for x in probs)
    rows = rows[:-1]  # a turn missing at the end: the rebuilt schedule catches it
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert any("do not follow the rebuilt schedule" in x for x in core.verify_dir(tmp_path / "v"))


def test_rtf_check_stops_after_three_race_runs(tmp_path):
    m = Scripted(["x"], lambda k: 1.3)
    races = core.eval_races()[:3]
    code = core.run_variant(m, tmp_path / "v", races, ["ticker", "masked"], "livecc", "sim",
                            store_loader=fake_loader(), rtf_after=3, rtf_max=1.0)
    met = json.loads((tmp_path / "v" / "metrics.json").read_text())
    assert code == 3 and len(met["jobs"]) == 3 and met["status"].startswith("stopped_rtf 1.3")
    assert json.loads((tmp_path / "v" / "manifest.json").read_text())["status"] == met["status"]


def test_deadline_stops_before_a_race(tmp_path):
    import time
    m = Scripted(["x"], lambda k: 0.1)
    code = core.run_variant(m, tmp_path / "v", [RACE], ["ticker"], "livecc", "sim", store_loader=fake_loader(),
                            deadline_epoch=time.time() + 10, race_s_estimate=130)
    assert code == 4 and json.loads((tmp_path / "v" / "metrics.json").read_text())["jobs"] == []


def test_clip_t0_must_match_the_window(tmp_path):
    def bad(race_key, cond):
        return store(40, t0=1.0)
    with pytest.raises(RuntimeError, match="clip t0"):
        core.run_variant(Scripted(["x"], lambda k: 0.1), tmp_path / "v", [RACE], ["ticker"], "livecc", "sim",
                         store_loader=bad)


def test_weights_record_and_git_blob(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "w.safetensors").write_bytes(b"abc")
    exp = tmp_path / "exp.json"
    exp.write_text(json.dumps({"r/x": {"revision": "rev1", "files": {
        "config.json": {"size": 2, "blob_id": core.git_blob_id(d / "config.json")},
        "w.safetensors": {"size": 3, "lfs_sha256": core.sha256_bytes(b"abc")},
        "missing.bin": {"size": 1, "lfs_sha256": "00"}}}}))
    rec = core.weights_record(d, "r/x", exp)
    assert rec["files"]["w.safetensors"]["match"] and rec["files"]["config.json"]["match"]
    assert rec["problems"] == ["missing missing.bin"] and not rec["all_match"]
    assert core.git_blob_id(d / "config.json") == "9e26dfeeb6e641a33dae4961196235bdb965b21b"  # git hash-object of "{}"


def test_expected_weights_pins_the_checkpoints():
    exp = json.loads(core.EXPECTED.read_text())
    assert exp["chenjoya/LiveCC-7B-Instruct"]["revision"] == "dbe7415c5d2024c3e2d7f898ecbc58fd9fc8da2f"
    assert exp["oaaoaa/proactvl_base_qwen3vl"]["gated"] == "auto"
    assert exp["oaaoaa/proactvl_base_qwen3vl"]["license"] == "cc-by-nc-4.0"
    for repo in ("chenjoya/LiveCC-7B-Instruct", "oaaoaa/proactvl_base_qwen3vl", "Qwen/Qwen3-VL-8B-Instruct"):
        st = [f for f in exp[repo]["files"] if f.endswith(".safetensors")]
        assert st and all(exp[repo]["files"][f]["lfs_sha256"] for f in st)
