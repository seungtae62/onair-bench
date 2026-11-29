"""OpenRouter backend and frame input, offline: fake transports, a loopback HTTP server, a synthetic clip."""

import base64
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm
import run
import video

RACE = "1-20261107-04"
KEY = "sk-or-test-not-a-real-key"
OK_RESPONSE = {
    "id": "gen-abc123", "model": "google/gemini-3.5-flash-lite-20260721", "provider": "Google",
    "choices": [{"finish_reason": "stop", "native_finish_reason": "STOP",
                 "message": {"role": "assistant", "content": '{"commentary": "Number 9 jumps well."}'}}],
    "usage": {"prompt_tokens": 12000, "completion_tokens": 30, "total_tokens": 12030,
              "completion_tokens_details": {"reasoning_tokens": 8}, "cost": 0.003675,
              "cost_details": {"upstream_inference_cost": 0.003675}},
}


class FakeTransport:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append({"method": method, "url": url, "headers": headers, "body": body})
        return self.replies.pop(0)


def _backend(replies, **kw):
    return llm.OpenRouterBackend(KEY, transport=FakeTransport(replies), **kw)


def test_payload_frames_and_video_shapes():
    b = _backend([])
    p = b.payload("SYS", "CTX", "TURN", {"kind": "frames", "data": [b"\xff\xd8a", b"\xff\xd8b"], "seconds": 0.5})
    assert p["model"] == "google/gemini-3.5-flash-lite"
    assert p["messages"][0] == {"role": "system", "content": "SYS"}
    c = p["messages"][1]["content"]
    assert [x["type"] for x in c] == ["text", "image_url", "image_url", "text"]
    assert c[0]["text"] == "CTX" and c[-1]["text"] == "TURN"
    assert c[1]["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8a").decode()
    assert p["provider"] == {"only": ["google-vertex"], "require_parameters": True, "data_collection": "deny"}
    rf = p["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["strict"] is True
    assert rf["json_schema"]["schema"]["additionalProperties"] is False
    assert p["reasoning"] == {"effort": "minimal"} and p["max_tokens"] == 512
    assert not {"temperature", "top_p", "top_k"} & set(p)
    v = b.payload("S", "C", "T", {"kind": "video", "data": b"mp4", "seconds": 2.5})["messages"][1]["content"]
    assert v[1] == {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(b"mp4").decode()}}
    assert [x["type"] for x in b.payload("S", "C", "T")["messages"][1]["content"]] == ["text", "text"]
    with pytest.raises(ValueError):
        llm.OpenRouterBackend(KEY, model="gemini-3.5-flash-lite")


def test_generate_parses_usage_cost_and_ids(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_BASE")  # the production default; the fake transport never opens a socket
    b = _backend([(200, OK_RESPONSE)])
    r = b.generate("S", "C", "T", {"kind": "frames", "data": [b"x"], "seconds": 0.25})
    call = b.transport.calls[0]
    assert call["method"] == "POST" and call["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == f"Bearer {KEY}"
    assert r["raw_text"] == '{"commentary": "Number 9 jumps well."}' and r["response_id"] == "gen-abc123"
    assert r["provider"] == "Google" and r["cost_usd"] == pytest.approx(0.003675)
    assert r["usage"]["prompt_token_count"] == 12000
    assert r["usage"]["thoughts_token_count"] == 8 and r["usage"]["candidates_token_count"] == 22
    assert llm.parse_commentary(r["raw_text"]) == ("Number 9 jumps well.", True)


def test_generate_retries_429_then_fails_cleanly(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    b = _backend([(429, {"error": {"code": 429, "message": "rate limited"}}), (200, OK_RESPONSE)])
    assert b.generate("S", "C", "T")["attempts"] == 2
    b = _backend([(400, {"error": {"code": 400, "message": "No endpoints found that can handle the request"}})])
    with pytest.raises(llm.OpenRouterError, match="HTTP 400: No endpoints found") as e:
        b.generate("S", "C", "T")
    assert KEY not in str(e.value)
    b = _backend([(200, {"id": "gen-x", "choices": [{"error": {"code": 502, "message": "upstream"}}]})])
    with pytest.raises(llm.OpenRouterError, match="upstream"):
        b.generate("S", "C", "T")


def test_preflight_uses_key_endpoint_and_drops_label():
    paid = {"data": {"label": "sk-or-v1-abc...xyz", "is_free_tier": False, "limit_remaining": 9.5, "usage": 0.5}}
    b = _backend([(200, paid)])
    ok, info = b.preflight()
    assert ok and info["is_free_tier"] is False and info["cost_usd"] == 0.0
    assert b.transport.calls[0]["method"] == "GET" and b.transport.calls[0]["url"].endswith("/key")
    assert "label" not in json.dumps(info) and "sk-or" not in json.dumps(info)
    ok, info = _backend([(200, {"data": {"is_free_tier": True}})]).preflight()
    assert ok and "warning" in info
    assert _backend([(401, {"error": {"code": 401, "message": "No auth"}})]).preflight()[0] is False


def test_http_json_against_loopback_server(loopback):
    seen = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            seen["auth"] = self.headers["Authorization"]
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out = json.dumps(OK_RESPONSE if seen["body"].get("model") else {"error": {"message": "bad"}}).encode()
            self.send_response(200 if seen["body"].get("model") else 400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

    srv = loopback(H)
    b = llm.OpenRouterBackend(KEY, base_url=f"http://127.0.0.1:{srv.server_port}")
    r = b.generate("S", "C", "T", {"kind": "frames", "data": [b"jpg"], "seconds": 0.25})
    assert r["response_id"] == "gen-abc123" and seen["auth"] == f"Bearer {KEY}"
    assert seen["body"]["provider"]["data_collection"] == "deny"
    status, body, raw, _ = llm._http_json("POST", f"http://127.0.0.1:{srv.server_port}/x", {}, {"model": None})
    assert status == 400 and body["error"]["message"] == "bad" and json.loads(raw) == body
    assert json.loads(r["raw_response"]) == OK_RESPONSE  # the body text exactly as received


@pytest.fixture(scope="module")
def synthetic_clip(tmp_path_factory):
    p = tmp_path_factory.mktemp("v") / "src.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "testsrc2=size=1920x1080:rate=30:duration=2", "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", str(p)], check=True)
    return p


@pytest.mark.parametrize("condition", ["ticker", "masked"])
def test_cut_frames_count_and_mask(synthetic_clip, tmp_path, condition):
    frames, cmd = video.cut_frames(synthetic_clip, tmp_path / "f", 0.5, 1.5, condition, fps=4, src_fps=30.0)
    assert len(frames) == 4 and all(f["path"].suffix == ".jpg" for f in frames)
    assert [f["src_frame"] for f in frames] == [15 + o for o in video.frame_offsets(0.5, 1.5, 4, 30.0)]
    assert [f["src_frame"] for f in frames] == [15, 23, 30, 37]  # round-half-even offsets 0, 8, 15, 22
    assert "-copyts" in cmd and "+bitexact" in cmd
    x0, y0, x1, y1 = video.TICKER_BAND
    for f in (x["path"] for x in frames):
        gen = imageio_ffmpeg.read_frames(str(f))
        meta = next(gen)
        img = np.frombuffer(next(gen), np.uint8).reshape(meta["size"][1], meta["size"][0], 3).astype(int)
        gen.close()
        assert meta["size"] == (1920, 1080)
        band = img[y0 + 8:y1 - 8, x0 + 8:x1 - 8]  # one JPEG block in from the edge (ringing at the boundary)
        assert band.max() <= 20 if condition == "masked" else band.mean() > 40
        assert img[y0 - 60:y0 - 10, x0:x1].mean() > 40
    again, _ = video.cut_frames(synthetic_clip, tmp_path / "g", 0.5, 1.5, condition, fps=4, src_fps=30.0)
    assert [run.sha256_file(x["path"]) for x in again] == [run.sha256_file(x["path"]) for x in frames]  # bit-exact
    short, _ = video.cut_frames(synthetic_clip, tmp_path / "f", 0.5, 1.0, condition, fps=4, src_fps=30.0)
    assert len(short) == 2 and len(list((tmp_path / "f").glob("f_*.jpg"))) == 2  # earlier frames cleared first


def _fake_frames(src, out_dir, a, b, condition, fps, quality=3, src_fps=60.0, src_start=0.0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, off in enumerate(video.frame_offsets(a, b, fps, src_fps)):
        p = out_dir / f"f_{i + 1:03d}.jpg"
        p.write_bytes(b"\xff\xd8" + f"{condition}:{a}:{i}".encode())
        t = round(a + off / src_fps, 6)
        frames.append({"path": p, "src_frame": round(t * src_fps), "src_time": t, "pts": None, "time_base": None,
                       "n": i})
    return frames, ["ffmpeg", "-i", str(src), str(out_dir / "f_%03d.jpg")]


def test_run_openrouter_mock_defaults_to_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", _fake_frames)
    rc = run.main(["run", str(tmp_path), "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", "vlm:masked"])
    assert rc == 0
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["backend"] == "mock" and cfg["input"] == "frames" and cfg["model"] == "google/gemini-3.5-flash-lite"
    bc = cfg["backend_config"]
    assert bc["provider_routing"]["only"] == ["google-vertex"] and "90 days" in bc["privacy"]
    assert set(cfg["prompt_sha256"]) == {"vlm-frames"} and "turn_vlm_frames.txt" in cfg["prompt_sha256"]["vlm-frames"]
    calls = [json.loads(x) for x in (tmp_path / "calls" / f"{RACE}.vlm.masked.jsonl").read_text().splitlines()]
    assert calls[0]["media"]["kind"] == "frames" and calls[0]["media"]["n"] == 10  # 2.5 s at 4 fps
    assert calls[-1]["media"]["n"] == 14  # 3.5 s tail chunk
    lines = [json.loads(x) for x in (tmp_path / f"{RACE}.vlm.masked.jsonl").read_text().splitlines()]
    assert lines[0]["source"] == "model:google/gemini-3.5-flash-lite:vlm:masked" and lines[0]["input"] == "frames@4fps"
    assert not list(tmp_path.glob("chunks-*"))  # temporary frames removed


def test_frames_turn_text_and_backend_checks():
    tpl, _ = run.prompt.load("vlm", media="frames")
    _, _, t = run.prompt.build("vlm", tpl, "CARD", "(nothing yet)", 4.35, 6.85, 6.85, None, 10, 4.0)
    assert "10 pictures in time order, one every 0.25 seconds: race time -0:02.5 to 0:00.0" in t
    with pytest.raises(SystemExit, match="does not fit backend"):
        run.main(["estimate", "--race", RACE, "--backend", "openrouter", "--model", "gemini-3.5-flash-lite"])
    with pytest.raises(SystemExit, match="does not fit backend"):
        run.main(["estimate", "--race", RACE, "--model", "google/gemini-3.5-flash-lite"])


def test_estimate_frames_costs_more_than_video(capsys):
    run.main(["estimate", "--race", RACE, "--jobs", "vlm:masked"])
    video_cost = json.loads(capsys.readouterr().out.splitlines()[-1])["total_cost_usd"]
    run.main(["estimate", "--race", RACE, "--jobs", "vlm:masked", "--backend", "openrouter"])
    out = capsys.readouterr().out.splitlines()
    assert json.loads(out[0])["input"] == "frames@4fps"
    frames_cost = json.loads(out[-1])["total_cost_usd"]
    assert frames_cost > 2 * video_cost  # 1120 tokens per still vs 280 per video frame; text is shared


def test_chunk_index_runs_one_chunk(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_chunk",
                        lambda src, out, a, b, c, fps=24, crf=23: [Path(out).write_bytes(b"mp4"), "ffmpeg"][1:])
    rc = run.main(["run", str(tmp_path), "--race", RACE, "--mock", "--backend", "openrouter", "--input", "video",
                   "--jobs", "vlm:masked", "--chunk-index", "12"])
    assert rc == 0
    calls = [json.loads(x) for x in (tmp_path / "calls" / f"{RACE}.vlm.masked.jsonl").read_text().splitlines()]
    assert len(calls) == 1 and calls[0]["t_chunk_start"] == 34.35 and calls[0]["media"]["kind"] == "video"
    assert calls[0]["k"] == 12 and calls[0]["request_file"].endswith("/012.json")  # files keep the schedule index
    assert json.loads((tmp_path / "config.json").read_text())["chunk_index"] == 12


def test_payment_error_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", _fake_frames)
    b = _backend([(200, {"data": {"is_free_tier": True}}),
                  (402, {"error": {"code": 402, "message": "Insufficient credits"}})])
    monkeypatch.setattr(run, "make_backend", lambda args: b)
    rc = run.main(["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker,vlm:masked"])
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert rc == 1 and "HTTP 402: Insufficient credits" in m["status"] and len(b.transport.calls) == 2
    assert json.loads((tmp_path / "config.json").read_text())["preflight"]["warning"].startswith("is_free_tier")


class _FlakyMock(llm.MockBackend):
    """Mock that refuses with a 402 on one call number."""

    def __init__(self, fail_at=None):
        super().__init__(reply=lambda i, req: json.dumps({"commentary": "" if i % 7 == 0 else f"line {i}"}))
        self.fail_at = fail_at

    def generate(self, system, context, turn, media=None):
        if len(self.requests) + 1 == self.fail_at:
            raise llm.OpenRouterError(402, {"error": {"message": "would exceed your available credits"}})
        r = super().generate(system, context, turn, media)
        r["cost_usd"] = 0.001
        return r


def test_resume_skips_completed_chunks_and_keeps_history(tmp_path, monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", _fake_frames)
    argv = ["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:ticker,vlm:masked"]
    first = _FlakyMock(fail_at=6)
    monkeypatch.setattr(run, "make_backend", lambda args: first)
    assert run.main(argv) == 1
    m1 = json.loads((tmp_path / "metrics.json").read_text())
    assert "HTTP 402" in m1["status"] and m1["total_cost_usd"] == pytest.approx(0.005)
    calls_path = tmp_path / "calls" / f"{RACE}.vlm.ticker.jsonl"
    assert len(calls_path.read_text().splitlines()) == 5
    with pytest.raises(SystemExit, match="already used by a run"):
        run.main(argv)  # a plain rerun must not overwrite paid results
    with pytest.raises(SystemExit, match=r"settings differ.*fps"):
        run.main([*argv, "--resume", "--fps", "2"])
    second = _FlakyMock()
    monkeypatch.setattr(run, "make_backend", lambda args: second)
    assert run.main([*argv, "--resume"]) == 0
    assert len(second.requests) == 2 * 38 - 5  # only the missing chunks were sent
    assert "] line 1" in second.requests[0]["context"] and "] line 5" in second.requests[0]["context"]
    m2 = json.loads((tmp_path / "metrics.json").read_text())
    assert m2["status"] == "done" and m2["jobs"][0]["n_resumed"] == 5 and m2["jobs"][1]["n_resumed"] == 0
    assert m2["total_cost_usd"] == pytest.approx(0.076) and m2["this_attempt_cost_usd"] == pytest.approx(0.071)
    calls = [json.loads(x) for x in calls_path.read_text().splitlines()]
    assert [c["k"] for c in calls] == list(range(38)) and sum(bool(c.get("resumed")) for c in calls) == 5
    lines = [json.loads(x) for x in (tmp_path / f"{RACE}.vlm.ticker.jsonl").read_text().splitlines()]
    assert len(lines) == sum(1 for c in calls if llm.parse_commentary(c["raw_text"])[0])
    assert len((tmp_path / "resumes.jsonl").read_text().splitlines()) == 1
    assert len((tmp_path / "command.txt").read_text().splitlines()) == 2
    man = json.loads((tmp_path / "manifest.json").read_text())
    n_lines = sum(len((tmp_path / f"{RACE}.vlm.{c}.jsonl").read_text().splitlines()) for c in ("ticker", "masked"))
    assert man["totals"]["lines"] == n_lines  # resumes.jsonl and calls are not counted as lines
    assert man["totals"]["cost_usd"] == m2["total_cost_usd"] == pytest.approx(m2["calls_cost_usd"] + m2["preflight_cost_usd"])


def test_line_t_video_unique_and_carries_chunk_fields(tmp_path):
    import io
    race = {"race_key": RACE, "start_offset_s": 6.85}
    said, calls, used, out = [], [], set(), io.StringIO()
    for k, (b, lat) in enumerate([(9.35, 2.0), (11.35, 0.0), (11.85, 0.5)]):  # three lines landing at 11.35 s
        rec = {"k": k, "t_chunk_start": b - 2.5, "t_chunk_end": b, "latency_s": lat,
               "raw_text": json.dumps({"commentary": f"line {k}"})}
        run.write_call(rec, "vlm", race, "model:x:vlm:masked", "frames@4fps", said, calls, io.StringIO(), out, used)
    lines = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [ln["t_video"] for ln in lines] == [11.35, 11.351, 12.35]
    assert [ln["chunk"] for ln in lines] == [0, 1, 2] and all("k" not in ln for ln in lines)
    assert lines[1]["t_chunk_end"] == 11.35 and lines[0]["latency_s"] == 2.0
