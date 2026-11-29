"""Wall-clock bounds of the realtime tests under host load (notes/baselines_plan.md pre-run TODO 5).

The realtime runs use the real clock, so a busy host delays dispatches and stretches the mock latencies. A test
measures that delay in its own run (lateness: the largest per-call scheduling delay in the call rows, capped at one
chunk) and checks each timing bound with Timing:
- a value under the bound passes, as before;
- a value at or over the bound by no more than the measured delay is recorded, and the test is skipped at the end
  with the numbers (the timing property could not be checked in this run);
- a value over the bound by more than the measured delay fails at once.
A measured delay under MIN_SLACK_S counts as none: then any value at or over the bound fails, as in the original tests
(per-call delays at normal load are a few ms)."""

import os

import pytest

MIN_SLACK_S = 0.05  # per-call scheduling delay below which a run counts as undisturbed (normal load: ~0.002-0.01 s)


def lateness(calls, policy, latency_s=0.0, chunk_s=None):
    """Largest scheduling delay of one call in a realtime run (call rows with their `realtime` record), capped at
    chunk_s: a dispatch later than the moment it could go (its chunk's available_wall; the previous response_wall
    unless the policy is overlap; not_before_wall under dynamic) plus a latency beyond the mock latency latency_s."""
    rows = sorted((c["realtime"] for c in calls), key=lambda r: r["dispatch_wall"])
    worst, prev = 0.0, None
    for r in rows:
        ready = [r["available_wall"]] + ([r["not_before_wall"]] if r.get("not_before_wall") is not None else [])
        if prev is not None and policy != "overlap":
            ready.append(prev["response_wall"])
        worst = max(worst, max(0.0, r["dispatch_wall"] - max(ready)) + max(0.0, r["latency_s"] - latency_s))
        prev = r
    return round(min(worst, chunk_s) if chunk_s is not None else worst, 3)


def load():
    try:
        return f"load average {os.getloadavg()[0]:.1f} on {os.cpu_count()} CPUs"
    except OSError:
        return "load average unavailable"


class Timing:
    """Timing bounds checked against the scheduling delay `slack` measured in the same run (see the module)."""

    def __init__(self, slack):
        self.slack, self.over = (slack if slack >= MIN_SLACK_S else 0.0), []

    def lt(self, value, bound, what):
        if value < bound:
            return
        self.exceed(value - bound, f"{what} {value} >= {bound}")

    def ge(self, value, bound, what):
        if value >= bound:
            return
        self.exceed(bound - value, f"{what} {value} < {bound}")

    def exceed(self, by, what):
        if self.slack == 0.0 or by > self.slack:
            pytest.fail(f"{what}: over by {by:.3f} s; largest per-call scheduling delay measured in this run "
                        f"{self.slack} s ({load()})")
        self.over.append(f"{what} (over by {by:.3f} s)")

    def done(self):
        if self.over:
            pytest.skip(f"timing bound not checkable in this run: {'; '.join(self.over)}; each within the largest "
                        f"per-call scheduling delay measured in the run ({self.slack} s; {load()}, for information)")
