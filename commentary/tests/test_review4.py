"""Round-4 review probes as tests: SDK endpoint env, paid reply not recorded, signal handlers in the records
phase, server closing during the upload."""

import json
import os
import signal
import socket
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_openrouter as t

import llm
import run

RACE = "1-20261107-04"
ARGV = ["--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked", "--chunk-index", "12"]


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def serve(loopback, mode):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if mode == "early_close":  # close (RST) after 1000 bytes of the upload
                seen.append(("partial", len(self.rfile.read(min(n, 1000))), n))
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
                self.connection.close()
                self.close_connection = True
                return
            self.rfile.read(n)
            seen.append(("full", n, n))
            self.send_response(500)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    return loopback(H), seen


def test_A_sdk_base_env_cannot_redirect_gemini(loopback, monkeypatch):
    srv, seen = serve(loopback, "full")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{srv.server_port}")
    g = llm.GeminiBackend("dummy")
    assert g.base_url == llm.api_base("gemini") == "http://127.0.0.1:9"  # recorded base (conftest)
    with pytest.raises(Exception) as e:
        g.generate("S", "C", "T")
    assert seen == [] and [a["outcome"] for a in e.value.attempts] == [llm.NOT_SENT] * 3


def test_default_gemini_url_join_matches_the_sdk(monkeypatch):
    from google import genai
    for v in ("GEMINI_API_BASE", "GOOGLE_GEMINI_BASE_URL"):
        monkeypatch.delenv(v, raising=False)
    path = "models/gemini-3.5-flash-lite:generateContent"
    ours = llm.GeminiBackend("dummy").client._api_client._build_request("post", path, {}, None).url
    sdk = genai.Client(api_key="dummy")._api_client._build_request("post", path, {}, None).url
    assert ours == sdk and ours.startswith("https://generativelanguage.googleapis.com/")


def test_vertex_env_is_refused_and_sdk_env_recorded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-real")
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    with pytest.raises(SystemExit, match="GOOGLE_GENAI_USE_VERTEXAI is set"):
        run.main(["run", str(tmp_path / "g"), "--race", RACE, "--jobs", "vlm:masked", "--chunk-index", "12"])
    assert run.main(["probe", "--backend", "gemini"]) == 2 and "GOOGLE_GENAI_USE_VERTEXAI" in capsys.readouterr().out
    assert not (tmp_path / "g").exists()
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://example.invalid")
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main(["run", str(tmp_path / "m"), "--race", RACE, "--jobs", "vlm:masked", "--chunk-index", "12"]) == 0
    bc = json.loads((tmp_path / "m/config.json").read_text())["backend_config"]
    assert bc["sdk_endpoint_env_ignored"] == {"GOOGLE_GEMINI_BASE_URL": "http://example.invalid"}


@pytest.mark.parametrize("exc", [KeyboardInterrupt, OSError])
def test_B_paid_reply_is_kept_when_recording_fails(tmp_path, monkeypatch, exc):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())

    def boom(*a, **k):
        raise exc("stopped right after the reply")

    monkeypatch.setattr(run, "write_attempts", boom)
    if exc is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            run.main(["run", str(tmp_path), *ARGV])
    else:
        assert run.main(["run", str(tmp_path), *ARGV]) == 1
    mb = [json.loads(x) for x in (tmp_path / "maybe_billed.jsonl").read_text().splitlines()]
    assert [r["outcome"] for r in mb] == [llm.COMPLETED_UNRECORDED] and mb[0]["est_cost_usd"] > 0
    assert mb[0]["request_id"].startswith("mock-")
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["total_cost_usd"] == pytest.approx(mb[0]["est_cost_usd"]) and m["in_flight"]["chunk"] == 12
    assert not (tmp_path / f"calls/{RACE}.vlm.masked.jsonl").read_text().strip()


def test_C_handlers_restored_when_writing_records_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}

    def bad(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(run, "write_manifest", bad)
    with pytest.raises(OSError, match="disk full"):
        run.main(["run", str(tmp_path), *ARGV])
    assert {s: signal.getsignal(s) for s in before} == before


def test_signal_during_error_logging_still_writes_records(tmp_path, monkeypatch):
    class Failing(t._FlakyMock):
        def generate(self, *a, **k):
            raise RuntimeError("provider down")

    monkeypatch.setattr(run, "make_backend", lambda args: Failing())
    real_error = run.log.error

    def error_then_sigterm(*a, **k):
        os.kill(os.getpid(), signal.SIGTERM)
        return real_error(*a, **k)

    monkeypatch.setattr(run.log, "error", error_then_sigterm)
    with pytest.raises(run.Terminated, match="while writing the run records"):
        run.main(["run", str(tmp_path), *ARGV])
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "failed: RuntimeError: provider down"


def test_sigint_is_deferred_while_records_are_written(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    real = run.write_manifest

    def sigint_during(*a, **k):
        os.kill(os.getpid(), signal.SIGINT)
        return real(*a, **k)

    monkeypatch.setattr(run, "write_manifest", sigint_during)
    with pytest.raises(KeyboardInterrupt, match="SIGINT while writing the run records"):
        run.main(["run", str(tmp_path), *ARGV])
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "done"
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@pytest.mark.parametrize("backend", ["openrouter", "gemini"])
def test_D_server_closing_during_upload_never_gets_a_full_request(loopback, monkeypatch, backend):
    srv, seen = serve(loopback, "early_close")
    big = {"kind": "frames", "data": [os.urandom(2_000_000)], "seconds": 0.25}
    if backend == "openrouter":
        b = llm.OpenRouterBackend("dummy", base_url=f"http://127.0.0.1:{srv.server_port}", timeout=5)
    else:
        monkeypatch.setenv("GEMINI_API_BASE", f"http://127.0.0.1:{srv.server_port}")
        b = llm.GeminiBackend("dummy")
    with pytest.raises(BaseException) as e:
        b.generate("S", "C", "T", big)
    assert seen and all(kind == "partial" for kind, _, _ in seen)  # the body never arrived in full
    outcomes = [a["outcome"] for a in e.value.attempts]
    if backend == "openrouter":  # reset during send: URLError, not sent, retried; if the kernel had taken the whole
        # body, the reset surfaces in getresponse() and counts as sent (charged, never retried after that)
        assert all(o == llm.NOT_SENT for o in outcomes[:-1]) and outcomes[-1] in (llm.NOT_SENT, llm.SENT)
        assert len(outcomes) == len(seen) <= 3
    else:  # httpx2 reports RemoteProtocolError, indistinguishable from a drop after sending: charged, no retry
        assert outcomes == [llm.SENT] and len(seen) == 1


def test_resume_replay_never_drops_paid_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    argv = ["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked"]
    first = t._FlakyMock(fail_at=6)
    monkeypatch.setattr(run, "make_backend", lambda args: first)
    assert run.main(argv) == 1
    calls_path = tmp_path / f"calls/{RACE}.vlm.masked.jsonl"
    paid = calls_path.read_text().splitlines()
    assert len(paid) == 5
    real = run.write_call
    n = {"calls": 0}

    def interrupt_mid_replay(*a, **k):
        n["calls"] += 1
        if n["calls"] == 3:  # Ctrl-C while the earlier attempt's rows are being replayed
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(run, "write_call", interrupt_mid_replay)
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    with pytest.raises(KeyboardInterrupt):
        run.main([*argv, "--resume"])
    rows = [json.loads(x) for x in calls_path.read_text().splitlines()]
    assert sorted(r["t_chunk_start"] for r in rows) == sorted(json.loads(x)["t_chunk_start"] for x in paid)


def test_gemini_preflight_on_unreachable_base_fails_cleanly(tmp_path, monkeypatch):
    assert llm.GeminiBackend("dummy").preflight()[1]["status"] == "unreachable"  # closed port, no traceback
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-not-real")
    with pytest.raises(SystemExit, match="preflight failed"):
        run.main(["run", str(tmp_path / "g"), "--race", RACE, "--jobs", "vlm:masked", "--chunk-index", "12",
                  "--allow-custom-base"])
    assert not (tmp_path / "g").exists()
