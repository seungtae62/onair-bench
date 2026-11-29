"""Round-3 review cases: no retry after the server accepted a request, signal/log handling, custom API bases,
wrong-shape records in verify, resume history."""

import json
import logging
import os
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_openrouter as t

import llm
import run

RACE = "1-20261107-04"
KEY_OK = (200, {"data": {"is_free_tier": False}})


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(run.video, "cut_frames", t._fake_frames)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def serve(loopback, mode):
    """Loopback server that reads a full POST (an upstream would bill it) and then misbehaves."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(self.path)
            if mode == "drop":
                self.close_connection = True
                self.connection.shutdown(2)
                return
            if mode == "slow":
                threading.Event().wait(1.5)
            body = (json.dumps({"candidates": [{"content": {"role": "model", "parts": [{"text": "{}"}]}}],
                                "usageMetadata": {"promptTokenCount": "abc"}}) if mode == "badparse" else "{}").encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return loopback(H), seen


@pytest.mark.parametrize("mode", ["drop", "slow"])
def test_openrouter_never_retries_after_the_server_accepted(loopback, mode):
    srv, seen = serve(loopback, mode)
    b = llm.OpenRouterBackend("dummy", base_url=f"http://127.0.0.1:{srv.server_port}", timeout=1)
    with pytest.raises(llm.OpenRouterError) as e:
        b.generate("S", "C", "T")
    assert len(seen) == 1 and len(e.value.attempts) == 1
    assert e.value.attempts[0]["outcome"] == llm.SENT and llm.maybe_billed(e.value) is e.value.attempts[0]


@pytest.mark.parametrize("mode", ["drop", "badparse"])
def test_gemini_never_retries_after_the_server_accepted(loopback, monkeypatch, mode):
    srv, seen = serve(loopback, mode)
    monkeypatch.setenv("GEMINI_API_BASE", f"http://127.0.0.1:{srv.server_port}")
    g = llm.GeminiBackend("dummy")
    with pytest.raises(Exception) as e:
        g.generate("S", "C", "T")
    assert len(seen) == 1, (len(seen), type(e.value).__name__)
    assert [a["outcome"] for a in e.value.attempts] == [llm.SENT]


def test_connect_errors_are_retried_and_not_billed():
    b = llm.OpenRouterBackend("dummy")  # conftest: closed port 127.0.0.1:9
    with pytest.raises(llm.OpenRouterError) as e:
        b.generate("S", "C", "T")
    assert [a["outcome"] for a in e.value.attempts] == [llm.NOT_SENT] * 3 and llm.maybe_billed(e.value) is None
    g = llm.GeminiBackend("dummy")
    with pytest.raises(Exception) as e:
        g.generate("S", "C", "T")
    assert [a["outcome"] for a in e.value.attempts] == [llm.NOT_SENT] * 3


def test_maybe_billed_request_is_charged_and_kept_across_resume(tmp_path, monkeypatch):
    def reset_after_send(method, url, headers, body, timeout):
        if url.endswith("/key"):
            return KEY_OK
        raise ConnectionResetError("connection reset after the request was sent")

    monkeypatch.setattr(run, "make_backend", lambda args: llm.OpenRouterBackend("dummy", transport=reset_after_send))
    argv = ["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
            "--chunk-index", "12"]
    assert run.main(argv) == 1
    mb = [json.loads(x) for x in (tmp_path / "maybe_billed.jsonl").read_text().splitlines()]
    assert len(mb) == 1 and mb[0]["chunk"] == 12 and mb[0]["est_cost_usd"] > 0 and "reset" in mb[0]["error"]
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["maybe_billed_cost_usd"] == pytest.approx(mb[0]["est_cost_usd"])
    assert m["total_cost_usd"] == pytest.approx(m["calls_cost_usd"] + m["maybe_billed_cost_usd"] + m["preflight_cost_usd"])
    assert m["this_attempt_cost_usd"] == pytest.approx(mb[0]["est_cost_usd"])
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["totals"]["maybe_billed_requests"] == 1 and man["totals"]["cost_usd"] == pytest.approx(m["total_cost_usd"])
    at = json.loads((tmp_path / f"responses/{RACE}.vlm.masked/012.run1.attempt1.json").read_text())
    assert at["outcome"] == llm.SENT
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main([*argv, "--resume"]) == 0
    res = [json.loads(x) for x in (tmp_path / "resumes.jsonl").read_text().splitlines()]
    prev = res[0]["previous_attempt"]
    assert prev["status"].startswith("failed: OpenRouterError") and prev["in_flight"]["chunk"] == 12
    assert prev["attempt_cost_usd"] == pytest.approx(mb[0]["est_cost_usd"])
    m2 = json.loads((tmp_path / "metrics.json").read_text())
    assert m2["maybe_billed_cost_usd"] == pytest.approx(mb[0]["est_cost_usd"])  # still counted after the resume


def test_malformed_choices_are_logged_not_typeerror():
    b = t._backend([(200, {"id": "gen-x", "choices": "not-a-list"})])
    with pytest.raises(llm.OpenRouterError) as e:
        b.generate("S", "C", "T")
    assert e.value.attempts[0]["status"] == 200 and "not-a-list" in e.value.attempts[0]["body"]


def test_run_in_a_worker_thread_does_not_touch_signals(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    before, out = signal.getsignal(signal.SIGTERM), {}
    th = threading.Thread(target=lambda: out.setdefault("rc", run.main(
        ["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
         "--chunk-index", "12"])))
    th.start()
    th.join()
    assert out["rc"] == 0 and signal.getsignal(signal.SIGTERM) is before


def test_sigterm_while_records_are_written_is_deferred(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    real = run.write_manifest

    def killed_during(*a, **k):
        os.kill(os.getpid(), signal.SIGTERM)
        return real(*a, **k)

    monkeypatch.setattr(run, "write_manifest", killed_during)
    with pytest.raises(run.Terminated, match="while writing the run records"):
        run.main(["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
                  "--chunk-index", "12"])
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "done"


def test_run_log_handler_is_removed_after_the_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    argv = ["--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked", "--chunk-index", "12"]
    assert run.main(["run", str(tmp_path / "a"), *argv]) == 0
    assert not [h for h in logging.getLogger().handlers if isinstance(h, logging.FileHandler)]
    logging.getLogger("commentary").error("a later line from the same process")
    assert run.main(["run", str(tmp_path / "b"), *argv]) == 0
    capsys.readouterr()
    rc = run.main(["verify", str(tmp_path / "a"), "--no-recut"])
    assert rc == 0, capsys.readouterr().out


def test_custom_api_base_is_recorded_and_refused_for_real_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-not-real")
    argv = ["run", str(tmp_path / "r"), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
            "--chunk-index", "12"]
    with pytest.raises(SystemExit, match="not the default endpoint"):
        run.main(argv)
    with pytest.raises(SystemExit, match="preflight failed"):  # allowed, but the closed port answers nothing
        run.main([*argv, "--allow-custom-base"])
    assert not (tmp_path / "r").exists()
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main(argv) == 0
    assert json.loads((tmp_path / "r/config.json").read_text())["base_url"] == "http://127.0.0.1:9/api/v1"
    monkeypatch.setenv("OPENROUTER_API_BASE", "http://127.0.0.1:8/api/v1")
    with pytest.raises(SystemExit, match="settings differ.*base_url"):
        run.main([*argv, "--resume"])


@pytest.mark.parametrize("damage", ["calls_row", "manifest_files", "cfg_jobs", "request_parts"])
def test_verify_wrong_shape_records_are_failed_checks(tmp_path, monkeypatch, capsys, damage):
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main(["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
                     "--chunk-index", "12"]) == 0
    stem = f"{RACE}.vlm.masked"

    def edit(rel, fn):
        p = tmp_path / rel
        obj = json.loads(p.read_text())
        fn(obj)
        p.write_text(json.dumps(obj))

    if damage == "calls_row":
        edit(f"calls/{stem}.jsonl", lambda o: o.pop("t_chunk_start"))
    elif damage == "manifest_files":
        edit("manifest.json", lambda o: o.pop("files"))
    elif damage == "cfg_jobs":
        edit("config.json", lambda o: o.pop("jobs"))
    else:
        edit(f"requests/{stem}/012.json", lambda o: o["media"].pop("parts"))
    capsys.readouterr()
    rc = run.main(["verify", str(tmp_path)])
    rep = json.loads(capsys.readouterr().out)
    assert rc == 1 and rep["result"] == "FAIL"
    failed = {c["check"] for c in rep["checks"] if c["status"] == "fail"}
    want = {"calls_row": f"{stem}: records well-formed", "manifest_files": "files match manifest sha256",
            "cfg_jobs": "jobs listed in config.json", "request_parts": f"{stem}: records well-formed"}[damage]
    assert want in failed, failed


def test_negative_max_recut_is_rejected(tmp_path):
    with pytest.raises(SystemExit, match="--max-recut must be >= 0"):
        run.main(["verify", str(tmp_path), "--max-recut", "-1"])


def test_interrupted_in_flight_request_is_charged_and_kept_after_resume(tmp_path, monkeypatch):
    class Interrupting(t._FlakyMock):
        def generate(self, *a, **k):
            raise KeyboardInterrupt

    monkeypatch.setattr(run, "make_backend", lambda args: Interrupting())
    argv = ["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
            "--chunk-index", "12"]
    with pytest.raises(KeyboardInterrupt):
        run.main(argv)
    mb = [json.loads(x) for x in (tmp_path / "maybe_billed.jsonl").read_text().splitlines()]
    assert len(mb) == 1 and mb[0]["outcome"] == llm.INTERRUPTED and mb[0]["chunk"] == 12 and mb[0]["est_cost_usd"] > 0
    m1 = json.loads((tmp_path / "metrics.json").read_text())
    assert m1["maybe_billed_cost_usd"] == pytest.approx(mb[0]["est_cost_usd"]) == pytest.approx(m1["this_attempt_cost_usd"])
    assert m1["in_flight"]["chunk"] == 12
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main([*argv, "--resume"]) == 0  # the chunk is re-requested and completes
    assert [json.loads(x)["outcome"] for x in (tmp_path / "maybe_billed.jsonl").read_text().splitlines()] == \
        [llm.INTERRUPTED]  # the interrupted request stays as possibly billed
    m2 = json.loads((tmp_path / "metrics.json").read_text())
    calls = [json.loads(x) for x in (tmp_path / f"calls/{RACE}.vlm.masked.jsonl").read_text().splitlines()]
    assert len(calls) == 1 and m2["calls_cost_usd"] == pytest.approx(calls[0]["cost_usd"])
    assert m2["total_cost_usd"] == pytest.approx(m2["calls_cost_usd"] + mb[0]["est_cost_usd"] + m2["preflight_cost_usd"])
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["totals"]["maybe_billed_requests"] == 1 and man["totals"]["cost_usd"] == pytest.approx(m2["total_cost_usd"])


def test_resume_budget_is_seeded_with_interrupted_charge(tmp_path, monkeypatch):
    class Interrupting(t._FlakyMock):
        def generate(self, *a, **k):
            raise KeyboardInterrupt

    monkeypatch.setattr(run, "make_backend", lambda args: Interrupting())
    argv = ["run", str(tmp_path), "--race", RACE, "--backend", "openrouter", "--jobs", "vlm:masked",
            "--chunk-index", "12"]
    with pytest.raises(KeyboardInterrupt):
        run.main(argv)
    est = json.loads((tmp_path / "maybe_billed.jsonl").read_text())["est_cost_usd"]
    monkeypatch.setattr(run, "make_backend", lambda args: t._FlakyMock())
    assert run.main([*argv, "--resume", "--budget-usd", f"{est * 1.5:.6f}"]) == 1  # earlier charge counts
    assert "budget stop" in json.loads((tmp_path / "metrics.json").read_text())["status"]
