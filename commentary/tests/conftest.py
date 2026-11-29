"""Offline guard for the whole test session: no real key, no real API base, no non-loopback sockets.

Installed in pytest_configure (before test modules are imported and before any fixture of any scope), so a broken
monkeypatch can never turn a test into a paid call: HOME points at an empty temp dir (so ~/.env and its keys are
invisible), the key variables are removed, both API bases point at the closed port 127.0.0.1:9, and connecting,
sending to or resolving anything other than loopback raises.
"""

import socket
import tempfile

import pytest

LOOPBACK = {"127.0.0.1", "localhost", "::1"}
CLOSED_BASE = "http://127.0.0.1:9"
KEY_VARS = ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "META_MODEL_API_KEY")
_session = {}


def _allowed(address):
    host = address[0] if isinstance(address, tuple) else address
    return isinstance(host, (str, bytes)) and (host in LOOPBACK or str(host).startswith("/"))  # unix sockets


def pytest_configure(config):
    mp = pytest.MonkeyPatch()
    _session["mp"] = mp
    mp.setenv("HOME", tempfile.mkdtemp(prefix="commentary-tests-home-"))
    for name in KEY_VARS:
        mp.delenv(name, raising=False)
    mp.setenv("OPENROUTER_API_BASE", f"{CLOSED_BASE}/api/v1")
    mp.setenv("GEMINI_API_BASE", CLOSED_BASE)
    real = {"connect": socket.socket.connect, "connect_ex": socket.socket.connect_ex,
            "sendto": socket.socket.sendto, "getaddrinfo": socket.getaddrinfo}

    def connect(self, address):
        if not _allowed(address):
            raise OSError(f"network disabled in tests: connect to {address!r}")
        return real["connect"](self, address)

    def connect_ex(self, address):
        if not _allowed(address):
            raise OSError(f"network disabled in tests: connect_ex to {address!r}")
        return real["connect_ex"](self, address)

    def sendto(self, data, *args):
        if not _allowed(args[-1]):
            raise OSError(f"network disabled in tests: sendto {args[-1]!r}")
        return real["sendto"](self, data, *args)

    def getaddrinfo(host, *a, **k):
        if host is None or host in LOOPBACK:
            return real["getaddrinfo"](host, *a, **k)
        raise OSError(f"network disabled in tests: resolve {host!r}")

    mp.setattr(socket.socket, "connect", connect)
    mp.setattr(socket.socket, "connect_ex", connect_ex)
    mp.setattr(socket.socket, "sendto", sendto)
    mp.setattr(socket, "getaddrinfo", getaddrinfo)


def pytest_unconfigure(config):
    if "mp" in _session:
        _session.pop("mp").undo()


@pytest.fixture
def loopback():
    """Start ThreadingHTTPServer(127.0.0.1:0, handler) for a test; skip when loopback cannot be bound or reached
    (e.g. `unshare -rn` with lo down: bind succeeds, connect fails with ENETUNREACH). Shut down after the test."""
    import threading
    from http.server import ThreadingHTTPServer

    servers = []

    def start(handler):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        except OSError as e:
            pytest.skip(f"loopback cannot be bound: {e}")
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            socket.create_connection(("127.0.0.1", srv.server_port), timeout=2).close()
        except OSError as e:
            pytest.skip(f"loopback unreachable: {e}")
        return srv

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


@pytest.fixture(autouse=True)
def _no_live_fallback_user_lines(monkeypatch, tmp_path_factory):
    """Plugins built in a test never read the live prompts/systems/fallback_user_lines.txt (the user's file) or
    confirmed_sheets.txt: both paths point at files that do not exist; a test that needs one sets its own."""
    import sys
    from pathlib import Path
    here = str(Path(__file__).resolve().parents[1])
    if here not in sys.path:
        sys.path.insert(0, here)
    from systems import fallback
    monkeypatch.setattr(fallback, "USER_LINES_FILE", tmp_path_factory.getbasetemp() / "absent-fallback_user_lines.txt")
    monkeypatch.setattr(fallback, "SHEETS_FILE", tmp_path_factory.getbasetemp() / "absent-confirmed_sheets.txt")


# Tests that cut frames from the race video of 1-20261107-04 (n9Gdr-BcDC4.mp4; videos are not in the repository).
# Skipped when that video is absent: fetch it with scripts/restore_videos.sh or point ONAIR_VIDEO_DIR at it.
VIDEO_FILE = "n9Gdr-BcDC4.mp4"
VIDEO_TESTS = {
    'test_modeb.py': {
        'test_confidence_flag_reaches_lines_calls_and_requests',
        'test_ctrl_c_inside_thread_start_keeps_the_call_in_flight',
        'test_dispatch_reserves_before_writing_so_resends_see_it',
        'test_flag_resends_stop_at_the_budget',
        'test_flagged_attempts_before_an_error_are_charged',
        'test_flagged_chunk_becomes_a_failed_call_and_the_run_continues',
        'test_flagged_chunk_under_realtime_overlap',
        'test_flagged_usage_without_cost_is_charged_at_list_price_and_tokens_are_summed',
        'test_interrupt_keeps_the_flagged_attempts_of_calls_in_flight',
        'test_no_flag_resend_after_the_job_stopped',
        'test_non_gemini_routing_flags_and_prices',
        'test_nonrealtime_hybrid_with_oracle_and_stream',
        'test_nonrealtime_vlm_tiles_and_refusals',
        'test_realtime_flag_resends_respect_the_budget_with_calls_in_flight',
        'test_realtime_hybrid_sends_frames_and_the_gated_feed',
        'test_realtime_hybrid_with_tiles_sends_the_newest_frames_quadrants',
        'test_reply_quality_metrics',
        'test_schema_name_flag_changes_only_the_schema_name',
        'test_stream_guards_write_nothing',
    },
    'test_order_stream.py': {
        'test_command_file_records_the_real_cli_arguments_and_estimate_without_calls',
        'test_a_call_that_does_not_return_is_charged_logged_and_recorded',
        'test_budget_stop_before_a_call',
        'test_causality_check_catches_a_still_after_the_dispatch',
        'test_late_dispatches_are_a_warning_not_a_failure',
        'test_short_mock_run_is_causal_and_verifies',
        'test_sigterm_is_recorded_like_an_interrupt',
        'test_unknown_cost_flagged_attempt_in_flight_is_charged_at_the_worst_case',
        'test_verify_re_derives_the_counted_spend',
        'test_verify_rebuilds_the_card_from_racecard',
    },
    'test_offline.py': {
        'test_budget_stop_is_recorded',
        'test_run_mock_writes_contract_lines',
    },
    'test_openrouter.py': {
        'test_chunk_index_runs_one_chunk',
        'test_payment_error_stops_the_run',
        'test_resume_skips_completed_chunks_and_keeps_history',
        'test_run_openrouter_mock_defaults_to_frames',
    },
    'test_realtime.py': {
        'test_budget_stop_under_overlap_waits_for_calls_in_flight',
        'test_failed_call_under_overlap_stops_dispatch_and_records_the_rest',
        'test_latest_skips_chunks_and_its_windows_cover_the_race',
        'test_latest_without_saved_media_verifies_by_recut',
        'test_malformed_config_is_refused_before_anything_is_written',
        'test_missing_precut_record_after_ctrl_c_during_the_cut_or_in_a_done_run',
        'test_missing_precut_record_is_partial_after_a_stop_in_the_first_job',
        'test_non_exception_worker_error_is_charged_once_with_the_calls_in_flight',
        'test_overlap_history_excludes_in_flight_lines',
        'test_queue_lag_grows_when_latency_exceeds_chunk',
        'test_queue_lag_stays_bounded_when_latency_below_chunk',
        'test_sigint_from_worker_charges_calls_in_flight_and_resume_is_refused',
        'test_verify_fails_on_tampered_realtime_records',
        'test_worker_thread_that_cannot_start_stops_the_run_without_hanging',
    },
    'test_repro.py': {
        'test_attempt_files_for_retry_and_payment_error',
        'test_interrupt_still_writes_metrics_and_manifest',
        'test_mock_run_writes_full_record_and_verify_passes',
        'test_no_save_media_keeps_hashes_and_recut_still_verifies',
        'test_pipeline_and_full_schedule_verify_without_recut',
        'test_resume_refuses_changed_code',
        'test_resume_refuses_thinking_level_and_media_resolution_changes',
        'test_verify_detects_tampering',
        'test_verify_partial_after_budget_stop_and_reused_dir_refused',
        'test_verify_reports_missing_files_and_recut_errors',
    },
    'test_review2.py': {
        'test_A_two_job_run_stopped_in_job_one_is_partial',
        'test_C_refused_rerun_or_resume_writes_nothing',
        'test_D2_error_choice_transport_errors_and_interrupted_sleep',
        'test_E_corrupt_records_are_failed_checks',
        'test_attempt_files_are_named_per_run_attempt',
        'test_chunk_index_out_of_range_writes_nothing',
        'test_offline_guard_blocks_real_keys_and_network',
        'test_sigterm_records_manifest',
        'test_verify_reports_ffmpeg_build',
    },
    'test_review3.py': {
        'test_custom_api_base_is_recorded_and_refused_for_real_runs',
        'test_interrupted_in_flight_request_is_charged_and_kept_after_resume',
        'test_maybe_billed_request_is_charged_and_kept_across_resume',
        'test_resume_budget_is_seeded_with_interrupted_charge',
        'test_run_in_a_worker_thread_does_not_touch_signals',
        'test_run_log_handler_is_removed_after_the_run',
        'test_sigterm_while_records_are_written_is_deferred',
        'test_verify_wrong_shape_records_are_failed_checks',
    },
    'test_review4.py': {
        'test_B_paid_reply_is_kept_when_recording_fails',
        'test_C_handlers_restored_when_writing_records_fails',
        'test_gemini_preflight_on_unreachable_base_fails_cleanly',
        'test_resume_replay_never_drops_paid_rows',
        'test_sigint_is_deferred_while_records_are_written',
        'test_signal_during_error_logging_still_writes_records',
        'test_vertex_env_is_refused_and_sdk_env_recorded',
    },
    'test_sys_harness.py': {
        'test_budget_stop_inside_a_step_keeps_the_paid_round',
        'test_emit_by_caps_fallback_lines_only_and_replays',
        'test_harness_errors_are_not_swallowed_by_plugins',
        'test_offline_video2text_feedback_variant_every_chunk_no_holds',
        'test_plugins_do_not_see_when_the_window_ends',
        'test_precommit_only_before_the_first_call',
        'test_realtime_dynamic_video2text_holds_waits_force_and_verify',
        'test_step_may_not_send_frames_it_was_not_shown',
        'test_tool_rounds_logged_per_round_cost_summed_and_replayed',
    },
}


def pytest_collection_modifyitems(config, items):
    import sys
    from pathlib import Path
    here = str(Path(__file__).resolve().parents[1])
    if here not in sys.path:
        sys.path.insert(0, here)
    import racecard
    video = racecard.VIDEO_DIR / VIDEO_FILE
    if video.exists():
        return
    skip = pytest.mark.skip(reason=f"race video {VIDEO_FILE} not found in {racecard.VIDEO_DIR} (set ONAIR_VIDEO_DIR)")
    for item in items:
        if getattr(item, "originalname", item.name) in VIDEO_TESTS.get(item.path.name, ()):
            item.add_marker(skip)
