"""Round-2 review cases: partial multi-job runs, guards before writes, attempt logs, corrupt records, paths, SIGTERM."""

import json
import os
import signal
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_openrouter as t

import llm
import repro
import run

RACE = "1-20261107-04"
KEY_OK = (200, {"data": {"is_free_tier": False}})
PAY = (402, {"error": {"code": 402, "message": "Insufficient credits"}})


def _verify(rd, capsys, *extra):
    capsys.readouterr()
    rc = run.main(["verify", str(rd), *extra])
    return rc, json.loads(capsys.readouterr().out)


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def _argv(rd, jobs="vlm:ticker,vlm:masked", *extra):
    return ["run", str(rd), "--race", RACE, "--backend", "openrouter", "--jobs", jobs, "--chunk-index", "12", *extra]


def test_A_two_job_run_stopped_in_job_one_is_partial(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "make_backend", lambda args: t._backend([KEY_OK, PAY]))
    assert run.main(_argv(tmp_path)) == 1
    rc, rep = _verify(tmp_path, capsys)
    assert rc == 3 and rep["result"] == "PARTIAL", rep
    by = {c["check"]: c for c in rep["checks"]}
    assert by[f"{RACE}.vlm.masked: commentary lines re-derived byte-identical"] == \
        {"check": f"{RACE}.vlm.masked: commentary lines re-derived byte-identical", "status": "partial",
         "detail": "job not started"}
    assert by[f"{RACE}.vlm.masked: calls cover the schedule"]["status"] == "partial"
    assert not any(c["status"] == "fail" for c in rep["checks"])


def test_C_refused_rerun_or_resume_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    argv = _argv(tmp_path, "vlm:masked,pipeline:stub-oracle")
    assert run.main(argv) == 0
    before = repro.file_table(tmp_path)
    stub = tmp_path / f"{RACE}.stub-oracle-stream.jsonl"
    stub.write_text(stub.read_text())  # same bytes; any rewrite by a refused run would show in mtime only
    mtime = stub.stat().st_mtime_ns

    class NoPreflight(t._FlakyMock):
        def preflight(self):
            raise AssertionError("a refused run must not pay for a preflight")

    monkeypatch.setattr(run, "make_backend", lambda args: NoPreflight())
    with pytest.raises(SystemExit, match="already used by a run"):
        run.main(argv)
    with pytest.raises(SystemExit, match="settings differ.*fps"):
        run.main([*argv, "--resume", "--fps", "2"])
    assert repro.file_table(tmp_path) == before and stub.stat().st_mtime_ns == mtime
    rc, rep = _verify(tmp_path, capsys, "--no-recut")
    assert rc == 0 and rep["result"] == "PASS"


def test_D2_error_choice_transport_errors_and_interrupted_sleep(tmp_path, monkeypatch):
    err_choice = (200, {"id": "gen-x", "choices": [{"error": {"code": 502, "message": "upstream"}}]})
    b = t._backend([KEY_OK, err_choice])
    monkeypatch.setattr(run, "make_backend", lambda args: b)
    assert run.main(_argv(tmp_path / "a", "vlm:masked")) == 1
    at = json.loads((tmp_path / f"a/responses/{RACE}.vlm.masked/012.run1.attempt1.json").read_text())
    assert at["status"] == 200 and "upstream" in at["body"]

    calls = []

    def flaky(method, url, headers, body, timeout):
        calls.append(url)
        if url.endswith("/key"):
            return KEY_OK
        if len(calls) == 2:
            raise urllib.error.URLError("connection reset")
        return (200, t.OK_RESPONSE)

    b = llm.OpenRouterBackend(t.KEY, transport=flaky)
    monkeypatch.setattr(run, "make_backend", lambda args: b)
    assert run.main(_argv(tmp_path / "b", "vlm:masked")) == 0
    at = json.loads((tmp_path / f"b/responses/{RACE}.vlm.masked/012.run1.attempt1.json").read_text())
    assert at["status"] is None and "URLError" in at["error"]
    call = json.loads((tmp_path / f"b/calls/{RACE}.vlm.masked.jsonl").read_text())
    assert [x["status"] for x in call["attempts_log"]] == [None, 200]

    def interrupt(s):
        raise KeyboardInterrupt

    monkeypatch.setattr(llm.time, "sleep", interrupt)
    b = t._backend([(429, {"error": {"code": 429, "message": "slow"}})])
    with pytest.raises(KeyboardInterrupt) as e:
        b.generate("S", "C", "T")
    assert [x["status"] for x in e.value.attempts] == [429] and e.value.attempts[0]["body"]


def test_attempt_files_are_named_per_run_attempt(tmp_path, monkeypatch):
    slow = (429, {"error": {"code": 429, "message": "slow"}})
    monkeypatch.setattr(run, "make_backend", lambda args: t._backend([KEY_OK, slow, PAY]))
    argv = _argv(tmp_path, "vlm:masked")
    assert run.main(argv) == 1
    monkeypatch.setattr(run, "make_backend", lambda args: t._backend([KEY_OK, slow, (200, t.OK_RESPONSE)]))
    assert run.main([*argv, "--resume"]) == 0
    names = sorted(p.name for p in (tmp_path / f"responses/{RACE}.vlm.masked").glob("*.attempt*.json"))
    assert names == ["012.run1.attempt1.json", "012.run1.attempt2.json", "012.run2.attempt1.json"]


@pytest.mark.parametrize("target", ["response", "calls", "request"])
def test_E_corrupt_records_are_failed_checks(tmp_path, monkeypatch, capsys, target):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main(_argv(tmp_path, "vlm:masked")) == 0
    stem = f"{RACE}.vlm.masked"
    path = {"response": tmp_path / f"responses/{stem}/012.json", "calls": tmp_path / f"calls/{stem}.jsonl",
            "request": tmp_path / f"requests/{stem}/012.json"}[target]
    path.write_text(path.read_text()[:40])  # truncated JSON
    rc, rep = _verify(tmp_path, capsys, "--no-recut")
    failed = {c["check"] for c in rep["checks"] if c["status"] == "fail"}
    assert rc == 1 and rep["result"] == "FAIL"
    want = {"response": f"{stem}: raw responses hold the logged replies", "calls": f"{stem}: calls file readable",
            "request": f"{stem}: request records readable"}[target]
    assert want in failed, failed


def test_F_resume_with_relative_or_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "make_backend", lambda args: t._backend([KEY_OK, PAY]))
    rel = ["run", "rundir", "--race", RACE, "--backend", "openrouter", "--jobs", "pipeline:stub-oracle",
           "--chunk-index", "3"]
    assert run.main(rel) == 1
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main(["run", str(tmp_path / "rundir"), *rel[2:], "--resume"]) == 0
    cfg = json.loads((tmp_path / "rundir/config.json").read_text())
    assert cfg["stream"]["path"] == str(tmp_path / "rundir" / f"{RACE}.stub-oracle-stream.jsonl")


def test_chunk_index_out_of_range_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    for bad in ("38", "-1"):
        with pytest.raises(SystemExit, match="out of range: the schedule has 38 chunks"):
            run.main(["run", str(tmp_path / "x"), "--race", RACE, "--mock", "--jobs", "vlm:masked",
                      "--chunk-index", bad])
    assert not (tmp_path / "x").exists()


def test_sigterm_records_manifest(tmp_path, monkeypatch):
    class Killed(t._FlakyMock):
        def generate(self, *a, **k):
            os.kill(os.getpid(), signal.SIGTERM)
            raise AssertionError("SIGTERM handler should have raised")

    monkeypatch.setattr(run, "make_backend", lambda args: Killed())
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt):
        run.main(_argv(tmp_path, "vlm:masked"))
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["status"] == "interrupted: Terminated" and man["in_flight"]["chunk"] == 12
    assert signal.getsignal(signal.SIGTERM) is before  # handler restored


def test_verify_reports_ffmpeg_build(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main(_argv(tmp_path, "vlm:masked")) == 0
    rc, rep = _verify(tmp_path, capsys, "--no-recut")
    assert rc == 0 and rep["info"]["ffmpeg now vs run"] == "identical"


def test_offline_guard_blocks_real_keys_and_network(tmp_path):
    import socket
    assert llm.load_api_key(name="OPENROUTER_API_KEY") is None and llm.load_api_key(name="GEMINI_API_KEY") is None
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY not set"):  # no make_backend patch: still no call
        run.main(["run", str(tmp_path / "r"), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
                  "--chunk-index", "12"])
    b = llm.OpenRouterBackend("dummy", retries=1)
    assert b.base_url == "http://127.0.0.1:9/api/v1"
    with pytest.raises(llm.OpenRouterError) as e:  # closed local port, never openrouter.ai
        b.generate("S", "C", "T")
    assert e.value.status is None and e.value.attempts[0]["status"] is None
    for host in ("openrouter.ai", "generativelanguage.googleapis.com"):
        with pytest.raises(OSError, match="network disabled"):
            socket.getaddrinfo(host, 443)
    with pytest.raises(OSError, match="network disabled"):
        socket.create_connection(("8.8.8.8", 443), timeout=1)
    g = llm.GeminiBackend("dummy")
    assert "127.0.0.1:9" in str(g.client._api_client._http_options.base_url)
