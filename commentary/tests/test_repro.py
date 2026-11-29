"""Reproducibility records: code snapshot, exact requests, raw responses, media, manifest, verify (mock backend)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llm
import repro
import run

RACE = "1-20261107-04"
KEY = "sk-or-test-not-a-real-key"


def _run(tmp_path, *extra, jobs="vlm:ticker,vlm:masked", chunk="12"):
    argv = ["run", str(tmp_path), "--race", RACE, "--mock", "--backend", "openrouter", "--jobs", jobs, *extra]
    if chunk is not None:
        argv += ["--chunk-index", chunk]
    return run.main(argv)


def _verify(run_dir, *extra, capsys=None):
    rc = run.main(["verify", str(run_dir), *extra])
    out = json.loads(capsys.readouterr().out) if capsys else None
    return rc, out


def test_snapshot_code_copies_sources_with_sums(tmp_path):
    hashes = repro.snapshot_code(tmp_path / "code")
    for rel in ("run.py", "llm.py", "prompt.py", "racecard.py", "video.py", "repro.py", "prompts/system_vlm.txt",
                "prompts/turn_vlm_frames.txt", "pyproject.toml", "uv.lock"):
        assert rel in hashes and (tmp_path / "code" / rel).read_bytes() == (repro.CODE_DIR / rel).read_bytes()
    assert repro.read_sums(tmp_path / "code" / "SHA256SUMS") == hashes == repro.code_hashes()
    assert not any(k.startswith(("tests/", "_v1a_snapshot/", ".venv/")) for k in hashes)


def test_request_records_hold_no_key_and_hash_media():
    b = llm.OpenRouterBackend(KEY, transport=lambda *a: (200, {}))
    media = {"kind": "frames", "data": [b"\xff\xd8one", b"\xff\xd8two"], "seconds": 0.5}
    rec = b.request_record("SYS", "CTX", "TURN", media)
    text = json.dumps(rec)
    assert KEY not in text and "Authorization" not in text and "base64" not in text
    content = rec["body"]["messages"][1]["content"]
    assert [c["type"] for c in content] == ["text", "image_url", "image_url", "text"]
    assert content[1]["image_url"]["url"] == f"data:image/jpeg;sha256:{llm.sha256_bytes(b'\xff\xd8one')}"
    sent = b.payload("SYS", "CTX", "TURN", media)
    assert {k: v for k, v in rec["body"].items() if k != "messages"} == \
        {k: v for k, v in sent.items() if k != "messages"}
    g = llm.GeminiBackend("not-a-real-key", fps=4.0)
    grec = g.request_record("SYS", "CTX", "TURN", {"kind": "video", "data": b"mp4", "seconds": 2.5})
    gtext = json.dumps(grec)
    assert "not-a-real-key" not in gtext and grec["config"]["system_instruction"] == "SYS"
    parts = grec["contents"][0]["parts"]
    assert parts[1]["inline_data"]["data"] == f"sha256:{llm.sha256_bytes(b'mp4')}"
    assert parts[1]["video_metadata"]["fps"] == 4.0
    assert grec["config"]["thinking_config"]["thinking_level"].lower() == "minimal"


def test_response_content_reads_both_body_shapes():
    chat = json.dumps({"choices": [{"message": {"content": '{"commentary": "x"}'}}]})
    gem = json.dumps({"candidates": [{"content": {"parts": [{"text": "think", "thought": True},
                                                            {"text": '{"commentary": "y"}'}]}}]})
    assert llm.response_content(chat) == '{"commentary": "x"}' and llm.response_content(gem) == '{"commentary": "y"}'


def test_mock_run_writes_full_record_and_verify_passes(tmp_path, capsys):
    assert _run(tmp_path) == 0
    capsys.readouterr()
    stem = f"{RACE}.vlm.masked"
    for rel in ("code/SHA256SUMS", "code/run.py", "code/prompts/turn_vlm_frames.txt", "code/uv.lock", "config.json",
                "env.txt", "command.txt", "metrics.json", "manifest.json", f"requests/{stem}/012.json",
                f"responses/{stem}/012.json", f"media/{stem}/012/f_001.jpg", f"media/{stem}/012/f_010.jpg"):
        assert (tmp_path / rel).is_file(), rel
    env = (tmp_path / "env.txt").read_text()
    assert "## uv pip freeze" in env and "google-genai==" in env
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["source"]["sha256"] == repro.sha256_file(run.racecard.VIDEO_DIR / "n9Gdr-BcDC4.mp4")
    assert cfg["source"]["alignment"]["start_offset_s"] == "6.85" and cfg["source"]["probe"]["fps"] == 60.0
    assert set(cfg["data_files"]) == set(run.DATA_FILES) and cfg["save_media"] is True
    req = json.loads((tmp_path / f"requests/{stem}/012.json").read_text())
    parts = req["media"]["parts"]
    assert [p["src_frame"] for p in parts] == list(range(2061, 2197, 15))  # race 0:27.5, every 15th 60 fps frame
    assert all(p["sha256"] == repro.sha256_file(tmp_path / req["media"]["dir"] / p["file"]) for p in parts)
    assert req["media"]["cut"]["ffmpeg_args"].count("{SRC}") == 1
    assert str(tmp_path) not in json.dumps(req["media"]["cut"])
    assert req["request"]["body"]["messages"][1]["content"][1]["image_url"]["url"].endswith(parts[0]["sha256"])
    assert "RACE CARD" in req["request"]["body"]["messages"][1]["content"][0]["text"]
    call = json.loads((tmp_path / "calls" / f"{stem}.jsonl").read_text())
    assert llm.response_content((tmp_path / call["response_file"]).read_text()) == call["raw_text"]
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["status"] == "done" and man["totals"]["calls"] == 2 and man["providers"] == ["mock"]
    assert man["model"] == "google/gemini-3.5-flash-lite" and man["cli_args"]["fps"] == 4.0
    assert "not regenerable bit-exactly" in man["nondeterminism"] and "manifest.json" not in man["files"]
    assert man["files"]["config.json"]["sha256"] == repro.sha256_file(tmp_path / "config.json")
    assert man["code_sha256"] == repro.code_hashes()
    rc, rep = _verify(tmp_path, capsys=capsys)
    assert rc == 0 and rep["result"] == "PASS" and rep["skipped"] == [] and rep["extra_files"] == [], rep
    names = [c["check"] for c in rep["checks"]]
    assert f"{stem}: media re-cut from source MP4 bit-exact" in names
    assert rep["info"]["current commentary/ code vs snapshot"] == "identical"
    recut = next(c for c in rep["checks"] if c["check"] == f"{stem}: media re-cut from source MP4 bit-exact")
    assert recut["detail"]["recut_chunks"] == 1


@pytest.mark.parametrize("target", ["line", "response", "media", "code"])
def test_verify_detects_tampering(tmp_path, capsys, target):
    assert _run(tmp_path, jobs="vlm:masked") == 0
    capsys.readouterr()
    stem = f"{RACE}.vlm.masked"
    path = {"line": tmp_path / f"{stem}.jsonl", "response": tmp_path / f"responses/{stem}/012.json",
            "media": tmp_path / f"media/{stem}/012/f_003.jpg", "code": tmp_path / "code/prompt.py"}[target]
    path.write_bytes(path.read_bytes() + b" ")
    rc, rep = _verify(tmp_path, capsys=capsys)
    failed = {c["check"] for c in rep["checks"] if c["status"] == "fail"}
    assert rep["result"] == "FAIL"
    assert rc == 1 and "files match manifest sha256" in failed
    expect = {"line": f"{stem}: commentary lines re-derived byte-identical",
              "response": f"{stem}: raw responses hold the logged replies",
              "media": f"{stem}: saved media match the sent sha256",
              "code": "code snapshot matches its SHA256SUMS"}[target]
    if target != "response":  # a trailing space keeps the JSON content equal; the hash check still catches it
        assert expect in failed, failed


def test_no_save_media_keeps_hashes_and_recut_still_verifies(tmp_path, capsys):
    assert _run(tmp_path, "--no-save-media", jobs="vlm:masked") == 0
    capsys.readouterr()
    assert not list((tmp_path / "media").rglob("*.jpg")) if (tmp_path / "media").exists() else True
    req = json.loads((tmp_path / f"requests/{RACE}.vlm.masked/012.json").read_text())
    assert req["media"]["saved"] is False and len(req["media"]["parts"]) == 10 and "dir" not in req["media"]
    rc, rep = _verify(tmp_path, capsys=capsys)
    assert rc == 0 and rep["result"] == "PASS"
    assert rep["skipped"] == [f"{RACE}.vlm.masked: saved media match the sent sha256"]


def test_pipeline_and_full_schedule_verify_without_recut(tmp_path, capsys, monkeypatch):
    import test_openrouter as t
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    assert _run(tmp_path, jobs="vlm:ticker,pipeline:stub-oracle", chunk=None) == 0
    capsys.readouterr()
    assert len(list((tmp_path / f"requests/{RACE}.pipeline.stub-oracle").glob("*.json"))) == 38
    assert "checkpoint_timeline.csv" in json.loads((tmp_path / "config.json").read_text())["data_files"]
    rc, rep = _verify(tmp_path, "--no-recut", capsys=capsys)
    assert rc == 0 and rep["result"] == "PASS", rep
    assert set(rep["skipped"]) == {f"{RACE}.vlm.ticker: media re-cut from source MP4 bit-exact",
                                   f"{RACE}.pipeline.stub-oracle: media checks"}
    cover = [c for c in rep["checks"] if c["check"].endswith("calls cover the schedule")]
    assert [c["detail"]["planned"] for c in cover] == [38, 38] and all(c["status"] == "pass" for c in cover)


def test_resume_refuses_changed_code(tmp_path, monkeypatch, capsys):
    import test_openrouter as t
    first = t._FlakyMock(fail_at=2)
    monkeypatch.setattr(run, "make_backend", lambda args: first)
    argv = ["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
            "--chunk-index", "12"]
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    assert run.main(argv) == 0
    real = repro.code_hashes()
    monkeypatch.setattr(run.repro, "code_hashes", lambda: {**real, "run.py": "0" * 64})
    with pytest.raises(SystemExit, match="code differs from the snapshot"):
        run.main([*argv, "--resume"])


def test_verify_partial_after_budget_stop_and_reused_dir_refused(tmp_path, capsys):
    rc = _run(tmp_path, "--budget-usd", "0.0001", jobs="vlm:masked")
    assert rc == 1
    capsys.readouterr()
    rc, rep = _verify(tmp_path, capsys=capsys)
    assert rc == 3 and rep["result"] == "PARTIAL" and rep["run_status"].startswith("failed: RuntimeError: budget stop")
    cover = next(c for c in rep["checks"] if c["check"].endswith("calls cover the schedule"))
    assert cover["status"] == "partial" and cover["detail"]["missing_chunks"] == [12]
    assert next(c for c in rep["checks"] if "re-cut" in c["check"])["status"] == "skipped"
    with pytest.raises(SystemExit, match="already used by a run"):
        _run(tmp_path, jobs="vlm:masked")  # 0 calls, but the dir is not silently reused


def test_verify_reports_missing_files_and_recut_errors(tmp_path, capsys, monkeypatch):
    assert _run(tmp_path, jobs="vlm:masked") == 0
    capsys.readouterr()
    stem = f"{RACE}.vlm.masked"
    (tmp_path / f"responses/{stem}/012.json").unlink()
    (tmp_path / f"media/{stem}/012/f_002.jpg").unlink()

    def broken(*a, **k):
        raise RuntimeError("[34.35, 36.85): 10 files, 9 showinfo rows, 10 planned")

    monkeypatch.setattr(run.video, "cut_frames", broken)
    rc, rep = _verify(tmp_path, capsys=capsys)
    by = {c["check"]: c for c in rep["checks"]}
    assert rc == 1 and rep["result"] == "FAIL"
    assert by[f"{stem}: raw responses hold the logged replies"]["detail"]["missing_files"] == [12]
    assert by[f"{stem}: saved media match the sent sha256"]["detail"]["bad"] == [[12, "f_002.jpg", "missing"]]
    recut = by[f"{stem}: media re-cut from source MP4 bit-exact"]
    assert recut["status"] == "fail" and "9 showinfo rows" in recut["detail"]["errors"]["12"]


def test_resume_refuses_thinking_level_and_media_resolution_changes(tmp_path, monkeypatch):
    import test_openrouter as t
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock(fail_at=1))
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    argv = ["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
            "--chunk-index", "12"]
    assert run.main(argv) == 1  # 402 on the first call
    for extra, key in ((["--thinking-level", "high"], "thinking_level"), (["--media-resolution", "low"],
                                                                          "media_resolution")):
        with pytest.raises(SystemExit, match=f"settings differ.*{key}"):
            run.main([*argv, "--resume", *extra])


def test_attempt_files_for_retry_and_payment_error(tmp_path, monkeypatch, capsys):
    import test_openrouter as t
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    key_ok = (200, {"data": {"is_free_tier": False}})
    retry = (429, {"error": {"code": 429, "message": "slow down"}}, '{"error":{"code":429}}', {"Retry-After": "2",
                                                                                              "Set-Cookie": "x"})
    b = t._backend([key_ok, retry, (200, t.OK_RESPONSE)])
    monkeypatch.setattr(run, "make_backend", lambda args: b)
    argv = ["run", str(tmp_path / "a"), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
            "--chunk-index", "12"]
    assert run.main(argv) == 0
    stem = f"{RACE}.vlm.masked"
    at = json.loads((tmp_path / f"a/responses/{stem}/012.run1.attempt1.json").read_text())
    assert at["status"] == 429 and at["body"] == '{"error":{"code":429}}' and at["headers"] == {"retry-after": "2"}
    call = json.loads((tmp_path / "a/calls" / f"{stem}.jsonl").read_text())
    assert [x["status"] for x in call["attempts_log"]] == [429, 200] and call["response_kind"] == "http_body"
    b = t._backend([key_ok, (402, {"error": {"code": 402, "message": "Insufficient credits"}})])
    monkeypatch.setattr(run, "make_backend", lambda args: b)
    assert run.main(["run", str(tmp_path / "b"), *argv[2:]]) == 1
    at = json.loads((tmp_path / f"b/responses/{stem}/012.run1.attempt1.json").read_text())
    assert at["status"] == 402 and "Insufficient credits" in at["body"]
    m = json.loads((tmp_path / "b/metrics.json").read_text())
    assert m["in_flight"]["chunk"] == 12 and m["jobs"][0]["complete"] is False and m["jobs"][0]["n_calls"] == 0
    capsys.readouterr()
    rc, rep = _verify(tmp_path / "b", capsys=capsys)
    assert rc == 3 and rep["info"][f"{stem}: requests without a completed call"] == ["012.json"]


def test_interrupt_still_writes_metrics_and_manifest(tmp_path, monkeypatch):
    import test_openrouter as t

    class Interrupting(t._FlakyMock):
        def generate(self, *a, **k):
            raise KeyboardInterrupt

    monkeypatch.setattr(run, "make_backend", lambda args: Interrupting())
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    with pytest.raises(KeyboardInterrupt):
        run.main(["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
                  "--chunk-index", "12"])
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["status"] == "interrupted: KeyboardInterrupt" and man["in_flight"]["chunk"] == 12
    assert json.loads((tmp_path / "metrics.json").read_text())["in_flight"]["request_file"].endswith("012.json")


def test_parse_showinfo_tolerates_interleaving_and_needs_time_base():
    err = ("[Parsed_showinfo_2 @ 0x1] config in time_base: 1/15360, frame_rate: 60/1\n"
           "[Parsed_showinfo_2 @ 0x1] n:   0 pts: 527616 pts_time:34.35 duration: 256\n"
           "frame=    1 fps=0.0 q=2.0 size=N/A time=00:00:34.35 bitrate=N/A speed=N/A    "
           "[Parsed_showinfo_2 @ 0x1] n:   1 pts: 531456 pts_time:34.6\n"
           "[Parsed_showinfo_2 @ 0x1] n:   1 pts: 531456 pts_time:34.6\n")
    rows = run.video.parse_showinfo(err, 60.0)
    assert [(r["n"], r["src_frame"]) for r in rows] == [(0, 2061), (1, 2076)]
    with pytest.raises(RuntimeError, match="time_base"):
        run.video.parse_showinfo(err.split("\n", 1)[1], 60.0)
