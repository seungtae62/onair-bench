"""LiveCC and Proact-VL adapters against CPU fakes of the upstream inference objects (gpu_baselines/fakes.py: the LiveCC
fake ports the upstream frame-selection code, so the adapter's timestamps are checked through upstream logic)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "livecc"))
sys.path.insert(0, str(HERE.parent / "proactvl"))
import core  # noqa: E402
import fakes  # noqa: E402
import run_livecc as L  # noqa: E402
import run_proactvl as P  # noqa: E402

RACE = "1-20261101-01"


def store(n, w=8, h=4):
    frames = [bytes([i % 256]) * (w * h * 3) for i in range(n)]
    return core.FrameStore(frames, [i / core.FPS for i in range(n)], w, h, {})


def run(model, n=20, clock=None):
    r = core.load_race(RACE)
    return core.replay(model, store(n), r, "ticker", clock or core.SimClock(measure=False), core.race_card(r))


def test_livecc_turns_read_exactly_their_frames_through_upstream_logic():
    infer = fakes.FakeLiveCCInfer()
    rows, prompts, _ = run(L.LiveCCModel(infer), n=21)  # 10.5 s of frames: the half second at the end is dropped
    assert [r["meta"]["window_label"] for r in rows][:3] == ["Time=0.0-3.0s", "Time=3.0-4.0s", "Time=4.0-5.0s"]
    assert [x["window"] for x in infer.requests][-1] == (9.0, 10.0) and len(rows) == 8
    assert [f["i"] for f in rows[0]["frames"]] == [0, 1, 2, 3, 4, 5]
    for r in rows[1:]:
        k = r["k"]
        assert [f["i"] for f in r["frames"]] == [2 * (k + 2), 2 * (k + 2) + 1]
        assert r["causal"]["ok"] and r["realtime"]["dispatch_wall"] == round(r["t_chunk_end"] - rows[0]["t_chunk_start"], 3)
    assert infer.requests[0]["message_sent"] and infer.requests[0]["n_frames"] == 6
    assert all(x["n_frames"] == 2 for x in infer.requests[1:])
    con = prompts["con"]
    assert con.startswith("You are an expert video commentator") and "Race 1, 2026-11-01" in con
    assert core.race_card(core.load_race(RACE)) in con and con.endswith("Please continue to comment the video.")


def test_livecc_last_turn_uses_the_clamped_pts_path():
    infer = fakes.FakeLiveCCInfer()
    rows, _, _ = run(L.LiveCCModel(infer), n=20)  # exactly 10 s: the last turn's end equals the clip end
    assert [f["i"] for f in rows[-1]["frames"]] == [18, 19] and rows[-1]["meta"]["window_label"] == "Time=9.0-10.0s"


def test_livecc_upstream_would_read_ahead_without_the_turn_quantisation():
    """Driving live_cc with video_timestamp = now (not the turn end) pads to an even frame count with a frame from the
    future; the guard stops it."""
    infer = fakes.FakeLiveCCInfer()
    m = L.LiveCCModel(infer)
    r = core.load_race(RACE)
    st = store(20)
    m.start_race(r, "card", "ticker", st)
    clock = core.SimClock(measure=False)
    clock.start()
    clock.wait_until(3.0)
    view = core.TurnFrames(st, list(range(6)), clock)
    m.reader.view = view
    m.state["video_timestamp"] = 3.0
    list(infer.live_cc(message="m", state=m.state))  # first turn: fine
    clock.wait_until(3.6)
    m.reader.view = core.TurnFrames(st, [6, 7], clock)
    m.state["video_timestamp"] = 3.6  # frames t = 3.0, 3.5 (both <= now): no padding
    list(infer.live_cc(message="m", state=m.state))
    clock.wait_until(4.1)
    m.reader.view = core.TurnFrames(st, [8, 9], clock)
    m.state["video_timestamp"] = 4.1  # frame t = 4.0 only -> padded with t = 4.5 > now = 4.1
    with pytest.raises(core.CausalityError, match="requested at now=4.100"):
        list(infer.live_cc(message="m", state=m.state))


def test_livecc_greedy_settings_and_describe():
    d = L.LiveCCModel(fakes.FakeLiveCCInfer()).describe()
    assert d["settings"]["do_sample"] is False and d["settings"]["repetition_penalty"] == 1.15
    assert d["settings"]["max_new_tokens"] == 16 and d["settings"]["max_pixels"] == 384 * 28 * 28
    assert d["upstream"]["commit"].startswith("fdaa91e") and d["model_id"] == "chenjoya/LiveCC-7B-Instruct"
    assert L.LiveCCModel.first_turn_s == 3.0


def test_guarded_reader_pts_map_slot_times_to_frames():
    st = store(6)
    g = L.GuardedReader(st)
    assert g._frame_pts[:, 1].tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5] and len(g) == 6
    with pytest.raises(core.CausalityError, match="outside a turn"):
        g.get_batch([0])


def test_proactvl_one_second_turns_history_at_zero_and_gate():
    infer = fakes.FakeProactInfer(scores=lambda sec: [0.9, 0.31, 0.29, 0.5][sec % 4])
    m = P.ProactVLModel(infer, P.PRIMARY, 0.3, 1)
    rows, prompts, _ = run(m, n=16)
    assert len(rows) == 8 and [x["sec"] for x in infer.inputs] == list(range(8))
    assert [f["i"] for f in rows[3]["frames"]] == [6, 7] and all(r["causal"]["ok"] for r in rows)
    assert infer.histories[0].startswith("Race card:\n") and set(infer.histories[1:]) == {""}
    assert [r["meta"]["active"] for r in rows[:4]] == [True, True, False, True]
    assert rows[2]["text"] == "" and rows[2]["raw_text"] == " ..."
    meta = infer.inputs[3]["meta"]
    assert meta["fps"] == 2.0 and meta["frames_indices"] == [6, 7] and meta["total_num_frames"] == 16
    assert infer.assistants[0].system_prompt == P.system_prompt() == prompts["system"]
    assert infer.assistants[0].state_threshold == 0.3
    assert P.system_prompt().startswith(P.PREFIX + " Here is the persona of the commentator:\n" + P.PERSONA + "\n ")
    assert P.system_prompt().endswith(P.SOLO_PROMPT_0)


def test_proactvl_threshold_changes_speaking_and_ids():
    m5 = P.ProactVLModel(fakes.FakeProactInfer(scores=lambda s: 0.4), P.PRIMARY, 0.5, 2)
    rows, _, _ = run(m5, n=8)
    assert not any(r["text"] for r in rows) and m5.system == "sys-proactvl-tau0.5-seed2"
    assert P.ProactVLModel(fakes.FakeProactInfer(), P.FALLBACK, 0.3, 0).system == "sys-proactvl-liveccbase-tau0.3-seed0"
    assert m5.label == "proactvl-qwen3vl"


def test_proactvl_processor_inputs_by_class():
    st = store(4, w=6, h=2)
    clock = core.SimClock(measure=False)
    clock.start()
    clock.wait_until(1.0)
    for cls, keys in (("Qwen3VLProcessor", {"video_metadata", "do_resize", "do_sample_frames"}),
                      ("Qwen2VLProcessor", {"size", "padding"})):
        rd = P.GuardedSecondReader(st, cls)
        rd.view = core.TurnFrames(st, [0, 1], clock)
        x = rd.get_inputs(0)
        assert keys <= set(x) and x["videos"][0].shape == (2, 3, 2, 6) and x["return_tensors"] == "pt"
    rd = P.GuardedSecondReader(st, "Qwen3VLProcessor")
    rd.view = core.TurnFrames(st, [0, 1], clock)
    with pytest.raises(core.CausalityError):
        rd.get_inputs(1)  # second 1 is not this turn (and t = 1.5 > now)


def test_fake_cli_runs_write_harness_dirs(tmp_path):
    clips = core.CLIPS / "livecc" / f"{RACE}.ticker.frames.json"
    if not clips.exists():
        pytest.skip("pre-encoded test clip missing (run preencode.py --races 1-20261101-01)")
    out = tmp_path / "livecc"
    assert L.main([str(out), "--fake", "--clock", "sim", "--races", RACE, "--conditions", "ticker"]) == 0
    assert core.verify_dir(out) == []
    job = json.loads((out / "metrics.json").read_text())["jobs"][0]
    assert job["frames_check"]["rgb_sha256_match"] == f"{job['n_chunks'] * 2 + 4}/{job['n_chunks'] * 2 + 4}"
    assert np.isclose(job["media_s"], job["window"][1] - job["window"][0], atol=1.0)


def test_fakes_restart_their_script_per_race():
    for model in (L.LiveCCModel(fakes.FakeLiveCCInfer()), P.ProactVLModel(fakes.FakeProactInfer(), P.PRIMARY, 0.3, 0)):
        a = [r["text"] for r in run(model, n=20)[0]]
        b = [r["text"] for r in run(model, n=20)[0]]
        assert a == b and any(a), type(model).__name__
