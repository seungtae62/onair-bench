"""Offline tests: chunking, masking, prompt assembly, cost estimate, output format (mock backend, no network)."""

import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm
import prompt
import racecard
import run
import video

RACE = "1-20261107-04"
FORBIDDEN = ("benchmark", "evaluat", "dataset", "ground truth", "official result", "scor")


# ---------- chunking ----------

def test_schedule_covers_window_and_merges_short_tail():
    ch = video.schedule(4.35, 100.35, 2.5)
    assert len(ch) == 38
    assert ch[0] == (4.35, 6.85) and ch[-1] == (96.85, 100.35)  # 1.0 s tail joined the previous chunk
    assert all(a2 == b1 for (_, b1), (a2, _) in zip(ch, ch[1:]))
    assert video.schedule(0, 10, 2.5) == [(0, 2.5), (2.5, 5.0), (5.0, 7.5), (7.5, 10)]
    assert video.schedule(0, 11.5, 2.5)[-1] == (10.0, 11.5)  # 1.5 s >= half a chunk stays separate
    with pytest.raises(ValueError):
        video.schedule(5, 5, 2.5)


def test_race_window_stops_two_seconds_after_official_finish():
    race = racecard.load_race(RACE)
    assert race["start_offset_s"] == 6.85 and race["win_time_s"] == 91.5
    assert video.race_window(race, 2.5, 2.0) == (4.35, 100.35)
    assert video.schedule(4.35, 100.35, 2.5)[1][0] == race["start_offset_s"]  # a chunk boundary at the off


# ---------- race card ----------

def test_race_card_has_runners_but_no_result_fields():
    race = racecard.load_race(RACE)
    card = racecard.race_card(race)
    for no, name in [(9, "SENNA K"), (5, "UNICORN PRINCE"), (8, "TAEGWANG PRINCE")]:
        assert any(line.startswith(f"{no} | {name} |") for line in card.splitlines())
    assert "1400 m" in card and "9 runners" in card and "purple" in card
    for leak in ("91.5", "1:31.5", "neck", "487(", "Ord", "finish"):
        assert leak not in card
    assert "1.9" in card and "1.9" not in racecard.race_card(race, odds=False)


# ---------- masking + audio ----------

@pytest.fixture(scope="module")
def synthetic_clip(tmp_path_factory):
    """2 s 1920x1080 colour test pattern with a sine audio track."""
    p = tmp_path_factory.mktemp("v") / "src.mp4"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=2",
           "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest",
           "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(p)]
    subprocess.run(cmd, check=True)
    assert "Audio" in video.stream_kinds(p)
    return p


def _first_frame(path):
    gen = imageio_ffmpeg.read_frames(str(path))
    meta = next(gen)
    frame = np.frombuffer(next(gen), np.uint8).reshape(meta["size"][1], meta["size"][0], 3)
    gen.close()
    return frame


@pytest.mark.parametrize("condition", ["ticker", "masked"])
def test_cut_removes_audio_and_masks_only_the_band(synthetic_clip, tmp_path, condition):
    out = tmp_path / f"{condition}.mp4"
    cmd = video.cut_chunk(synthetic_clip, out, 0.5, 1.5, condition)
    assert "-an" in cmd
    assert video.stream_kinds(out) == ["Video"]
    f = _first_frame(out).astype(int)
    x0, y0, x1, y1 = video.TICKER_BAND
    band = f[y0 + 2:y1 - 2, x0 + 2:x1 - 2]
    outside = f[y0 - 60:y0 - 10, x0:x1]
    assert outside.mean() > 40
    if condition == "masked":
        assert band.max() <= 20  # black after yuv420 round trip
    else:
        assert band.mean() > 40
    n, secs = imageio_ffmpeg.count_frames_and_secs(str(out))
    assert abs(secs - 1.0) < 0.1 and n == 24


def test_cut_cmd_rejects_unknown_condition(tmp_path):
    with pytest.raises(ValueError):
        video.cut_cmd("a.mp4", tmp_path / "b.mp4", 0, 1, "blurred")
    assert "drawbox=x=540:y=962:w=1200:h=90" in " ".join(video.cut_cmd("a.mp4", "b.mp4", 0, 1, "masked"))
    assert "drawbox" not in " ".join(video.cut_cmd("a.mp4", "b.mp4", 0, 1, "ticker"))


# ---------- prompts ----------

def test_prompt_files_never_mention_the_evaluation():
    for f in prompt.PROMPT_DIR.glob("*.txt"):
        low = f.read_text().lower()
        assert not any(w in low for w in FORBIDDEN), f.name


def test_prompt_hashes_are_stable_and_track_edits(tmp_path):
    _, h1 = prompt.load("vlm")
    _, h2 = prompt.load("vlm")
    assert h1 == h2 and set(h1) == set(prompt.FILES["vlm"])
    for n in prompt.FILES["vlm"]:
        (tmp_path / n).write_text((prompt.PROMPT_DIR / n).read_text())
    (tmp_path / "turn_vlm.txt").write_text((tmp_path / "turn_vlm.txt").read_text() + " ")
    _, h3 = prompt.load("vlm", tmp_path)
    assert h3["turn_vlm.txt"] != h1["turn_vlm.txt"] and h3["system_vlm.txt"] == h1["system_vlm.txt"]


def test_build_vlm_request_text():
    tpl, _ = prompt.load("vlm")
    hist = prompt.history_text([(0.0, "And they're off!"), (2.5, "Number 9 breaks well.")])
    s, c, t = prompt.build("vlm", tpl, "CARD-TEXT", hist, 4.35, 6.85, 6.85)
    assert "about 10 words" in s and "$" not in s + c + t
    assert "CARD-TEXT" in c and "[0:00.0] And they're off!\n[0:02.5] Number 9 breaks well." in c
    assert "race time -0:02.5 to 0:00.0 (2.5 seconds" in t
    assert prompt.history_text([]) == "(nothing yet)"
    assert prompt.history_text([(i, str(i)) for i in range(5)], max_lines=2) == "[0:03.0] 3\n[0:04.0] 4"


def test_race_clock_format():
    assert [prompt.race_clock(x) for x in (-2.5, 0.0, -0.04, 14.04, 59.97, 91.5)] == \
        ["-0:02.5", "0:00.0", "0:00.0", "0:14.0", "1:00.0", "1:31.5"]


def test_feed_text_and_stream_window():
    rows = [{"t_video": 10.05, "shot": "head_on", "order": [9, None, 5]},
            {"t_video": 12.05, "shot": "side", "order": [], "finish_line": True},
            {"t_video": 14.0, "shot": None, "order": [2]}]
    assert prompt.feed_text(rows[:2], 6.85) == \
        "[0:03.2] view head-on: 9, ?, 5\n[0:05.2] view side; finish line in view: (nobody identified)"
    real = {"t_video": 8.85, "shot": "tracked_rel", "order": [None, None, 2, None, None, 7, 4, None],
            "units": [{"saddle_no": None, "conf": None}, {"saddle_no": 2, "conf": 0.43},
                      {"saddle_no": 7, "conf": 0.97}, {"saddle_no": 4, "conf": 0.5}]}
    assert prompt.feed_text([real], 6.85) == "[0:02.0] view side, tracking: ?, 2?, ?, 7, 4?, ?"
    assert prompt.feed_text([], 6.85) == "(no new readings)"
    assert run.stream_window(rows, 11.0, 12.05, first=True) == rows[:2]
    assert run.stream_window(rows, 10.05, 14.0, first=False) == rows[1:]
    assert run.stream_window(rows, 12.05, 13.9, first=False) == []
    tpl, _ = prompt.load("pipeline")
    _, _, t = prompt.build("pipeline", tpl, "CARD", "(nothing yet)", 9.35, 11.85, 6.85, prompt.feed_text(rows[:1], 6.85))
    assert "TRACKING FEED, race time 0:02.5 to 0:05.0" in t and "9, ?, 5" in t


def test_stub_stream_is_official_checkpoints():
    rows = run.stub_stream(RACE)
    assert [r["order"][0] for r in rows] == [9, 8, 9, 9, 5, 5]
    assert rows[-1]["finish_line"] and all("oracle" in r["stub"] for r in rows)


# ---------- cost ----------

def test_cost_counts_thinking_as_output():
    u = {"prompt_token_count": 1_000_000, "candidates_token_count": 500_000, "thoughts_token_count": 500_000}
    assert llm.cost_usd("gemini-3.5-flash-lite", u) == pytest.approx(0.30 + 2.50)
    assert llm.cost_usd("gemini-3.1-flash-lite", {"prompt_token_count": 2_000_000}) == pytest.approx(0.50)
    e = llm.estimate_tokens(400, video_s=2.5, fps=4, media_resolution="high", out_tokens=100)
    assert e["prompt_token_count"] == 100 + 10 * 280 and e["candidates_token_count"] == 100


def test_parse_commentary():
    assert llm.parse_commentary('{"commentary": " Off they go! "}') == ("Off they go!", True)
    assert llm.parse_commentary('{"commentary": ""}') == ("", True)
    assert llm.parse_commentary("plain words") == ("plain words", False)


def test_load_api_key_reads_env_file_without_env_var(tmp_path, monkeypatch):
    monkeypatch.delenv(llm.KEY_NAME, raising=False)
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nexport GEMINI_API_KEY='abc123'\n")
    assert llm.load_api_key(env) == "abc123"
    assert llm.load_api_key(tmp_path / "missing") is None


# ---------- end to end with the mock backend ----------

def _fake_cut(src, out, a, b, condition, out_fps=24, crf=23):
    Path(out).write_bytes(f"{condition}:{a}:{b}".encode())
    return []


def test_run_mock_writes_contract_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_chunk", _fake_cut)
    replies = {}

    def reply(i, req):
        replies[i] = req
        return json.dumps({"commentary": "" if i % 5 == 0 else f"line {i}"})

    backend = llm.MockBackend(reply=reply)
    monkeypatch.setattr(run, "make_backend", lambda args: backend)
    rc = run.main(["run", str(tmp_path), "--race", RACE, "--mock",
                   "--jobs", "vlm:ticker,vlm:masked,pipeline:stub-oracle"])
    assert rc == 0
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["audio"].startswith("removed") and set(cfg["prompt_sha256"]) == {"vlm", "pipeline"}
    assert cfg["stream"]["stub"].startswith("official") and (tmp_path / f"{RACE}.stub-oracle-stream.jsonl").exists()
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["status"] == "done" and [j["n_calls"] for j in m["jobs"]] == [38, 38, 38]
    for mode, cond in [("vlm", "ticker"), ("vlm", "masked"), ("pipeline", "stub-oracle")]:
        lines = [json.loads(x) for x in (tmp_path / f"{RACE}.{mode}.{cond}.jsonl").read_text().splitlines()]
        calls = [json.loads(x) for x in (tmp_path / "calls" / f"{RACE}.{mode}.{cond}.jsonl").read_text().splitlines()]
        assert len(calls) == 38 and all(c["request_id"].startswith("mock-") for c in calls)
        assert 0 < len(lines) < 38  # empty replies are not written
        for ln in lines:
            assert set(ln) >= {"race_key", "source", "t_video", "text"} and ln["race_key"] == RACE
            assert ln["source"] == f"model:gemini-3.5-flash-lite:{mode}:{cond}"
            assert ln["t_video"] == pytest.approx(ln["t_chunk_end"] + ln["latency_s"]) and ln["text"]
        assert [ln["t_video"] for ln in lines] == sorted(ln["t_video"] for ln in lines)
    reqs = [replies[i] for i in sorted(replies)]
    vlm_t, vlm_m, pipe = reqs[:38], reqs[38:76], reqs[76:]
    assert all(r["media"]["kind"] == "video" and r["media"]["bytes"] for r in vlm_t + vlm_m)
    assert all(r["media"] is None for r in pipe)
    assert "(nothing yet)" in vlm_t[0]["context"] and "] line 1" in vlm_t[1]["context"]
    assert "line 38" not in vlm_m[0]["context"]  # history does not leak across jobs
    assert "official order" not in pipe[5]["turn"] and "TRACKING FEED" in pipe[5]["turn"]
    fed = [r["turn"] for r in pipe if "(no new readings)" not in r["turn"]]
    assert len(fed) == 6  # one chunk per stub checkpoint (the six checkpoints fall in different chunks)
    for r in reqs:
        assert not any(w in (r["system"] + r["context"] + r["turn"]).lower() for w in FORBIDDEN)


def test_budget_stop_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_chunk", _fake_cut)
    rc = run.main(["run", str(tmp_path), "--race", RACE, "--mock", "--jobs", "vlm:masked", "--budget-usd", "0.01"])
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert rc == 1 and m["status"].startswith("failed: RuntimeError: budget stop")
    assert m["total_cost_usd"] <= 0.01


def test_bad_jobs_rejected():
    with pytest.raises(SystemExit):
        run.parse_jobs("vlm:blurred")
    with pytest.raises(SystemExit):
        run.parse_jobs("audio:ticker")
    assert run.parse_jobs("vlm:ticker, pipeline:orderstream") == [("vlm", "ticker"), ("pipeline", "orderstream")]


def test_parse_commentary_salvages_truncated_json():
    assert llm.parse_commentary('{"commentary": "Senna K leads by \\"two\\" len') == ('Senna K leads by "two" len', False)
    assert llm.parse_commentary('{"commentary": "ends with \\') == ("ends with", False)


class _FreeTierBackend:
    def preflight(self):
        return False, {"check": "paid-tier probe", "code": 429, "status": "RESOURCE_EXHAUSTED", "message": "free"}

    def generate(self, *a, **k):
        raise AssertionError("no request may be sent after a failed paid-tier probe")


def test_real_run_stops_without_key_or_paid_tier(tmp_path, monkeypatch):
    monkeypatch.setattr(run.llm, "load_api_key", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="not set"):
        run.main(["run", str(tmp_path / "a"), "--race", RACE, "--jobs", "pipeline:stub-oracle"])
    monkeypatch.setattr(run, "make_backend", lambda args: _FreeTierBackend())
    with pytest.raises(SystemExit, match="preflight failed"):
        run.main(["run", str(tmp_path / "b"), "--race", RACE, "--jobs", "pipeline:stub-oracle"])
    assert not (tmp_path / "b" / "config.json").exists()
