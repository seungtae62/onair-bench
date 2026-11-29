"""tests/loadguard.py: the scheduling delay measured from realtime call rows and the timing-bound decision (pass,
skip within the measured delay, fail beyond it or without one). Pure, no clock."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loadguard  # noqa: E402


def row(avail, dispatch, response, not_before=None):
    return {"realtime": {"available_wall": avail, "dispatch_wall": dispatch, "response_wall": response,
                         "latency_s": round(response - dispatch, 3), "not_before_wall": not_before}}


def test_lateness_is_the_largest_per_call_delay_capped_at_a_chunk():
    calls = [row(0.25, 0.25, 0.35), row(0.5, 0.52, 0.65), row(0.75, 0.75, 0.86)]  # mock latency 0.1
    assert loadguard.lateness(calls, "queue", 0.1) == 0.05  # call 2: 0.02 late + 0.03 slow
    late_prev = [row(0.25, 0.25, 0.6), row(0.5, 0.6, 0.7)]  # waiting for the previous reply is not lateness
    assert loadguard.lateness(late_prev, "queue", 0.1) == 0.25
    assert loadguard.lateness(late_prev, "overlap", 0.1) == 0.25  # overlap: call 2 is 0.1 late, call 1 0.25 slow
    assert loadguard.lateness([row(0.25, 2.03, 2.03, not_before=2.0)], "dynamic") == 0.03
    assert loadguard.lateness([row(0.25, 0.25, 1.35)], "queue", 0.1, chunk_s=0.25) == 0.25  # capped at one chunk


def test_timing_pass_skip_and_fail():
    tm = loadguard.Timing(0.2)
    tm.lt(0.1, 0.25, "lag")
    tm.done()  # nothing over: no skip
    tm.lt(0.3, 0.25, "lag")  # over by 0.05 <= 0.2 measured
    assert tm.over and "lag 0.3 >= 0.25" in tm.over[0]
    with pytest.raises(pytest.skip.Exception, match="not checkable in this run"):
        tm.done()
    with pytest.raises(pytest.fail.Exception, match="largest per-call scheduling delay"):
        loadguard.Timing(0.2).lt(0.5, 0.25, "lag")


def test_without_a_measured_delay_the_bound_is_strict():
    tm = loadguard.Timing(loadguard.MIN_SLACK_S - 0.001)  # an undisturbed run: the original bound
    assert tm.slack == 0.0
    with pytest.raises(pytest.fail.Exception):
        tm.lt(0.25, 0.25, "lag")  # at the bound fails, as `assert value < bound` did
    with pytest.raises(pytest.fail.Exception):
        loadguard.Timing(0.0).exceed(0.0, "no reading waiting")
