"""Real-time replay against a wall clock: dispatch policies, frame subsampling, the per-job realtime metrics block
and the dispatch-plan checks used by `run.py verify`. Pure functions; the engine that calls the model is
run.run_realtime_job.

Clock: wall t = 0 when the replay starts (all chunks are cut before), video time = schedule start + wall t.
Chunk k is available at wall b_k - schedule start. A reply arriving at wall r is spoken at video time
schedule start + r (t_video of the line); lag = t_video - end of the window shown.
  queue    one call at a time, every chunk in order; lag grows when latency > chunk_s
  latest   one call at a time; a call shows everything from the last shown point up to the newest available chunk
           end, subsampled to one chunk's frame count; the older chunks of that window are "skipped" (no own call)
  overlap  a call at every chunk end, several in flight; history = lines whose replies arrived before dispatch
  dynamic  sys:<name> jobs only: like latest (one step at a time, everything new up to the newest available chunk),
           and the next step is not dispatched before the previous step's StepResult.next_dispatch_at (video time)
           nor before its emission + hold_s: dispatch at max(next chunk boundary, next_dispatch_at, emission + hold_s)
"""

import statistics
import time

POLICIES = ("queue", "latest", "overlap", "dynamic")
MULTI_CHUNK = ("latest", "dynamic")  # a call may take several chunks (all available ones)
TOL = 0.002  # s; wall times are recorded rounded to 1 ms
SLOPE_BOUNDED = 0.05  # s of lag per s of race: below this the backlog is not growing
NOTE = ("Realtime timings (dispatch / response wall, latency, queue wait, lag) were measured on this machine's monotonic "
        "clock and cannot be re-derived: verify checks that they are consistent with each other and that the dispatches "
        "followed the policy; a rerun gives different lags. The OpenRouter backend opens a new HTTPS connection per call "
        "(urllib, no keep-alive), so latency includes connect and TLS setup; calls with attempts > 1 are listed in "
        "retried_calls.")


class Clock:
    """Seconds since the replay started (monotonic)."""

    def __init__(self):
        self._t0 = time.monotonic()

    def now(self):
        return time.monotonic() - self._t0


def available(sched):
    """Wall time at which each chunk of the schedule [(a, b)] has been fully seen."""
    start = sched[0][0]
    return [round(b - start, 3) for _, b in sched]


def next_window(policy, next_k, avail, now, n_in_flight, not_before=None):
    """Chunk indices to dispatch at wall time `now` (oldest first), or None to wait. not_before (dynamic): wall time
    before which nothing is dispatched."""
    if next_k >= len(avail) or avail[next_k] > now:
        return None
    if policy != "overlap" and n_in_flight:
        return None
    if policy == "dynamic" and not_before is not None and now < not_before:
        return None
    j = next_k
    if policy in MULTI_CHUNK:
        while j + 1 < len(avail) and avail[j + 1] <= now:
            j += 1
    return list(range(next_k, j + 1))


def subsample(n_available, n_target):
    """Frames sent out of n_available: the last frame of each of n_target equal groups (the newest frame is always
    kept; exact spacing when n_available is a multiple of n_target). All frames if there are no more than n_target."""
    if n_available <= n_target:
        return list(range(n_available))
    return [(2 * (i + 1) * n_available + n_target) // (2 * n_target) - 1 for i in range(n_target)]


def _pct(xs, q):
    xs = sorted(xs)
    return round(xs[int(q * (len(xs) - 1))], 3) if xs else None


def _covered(windows, lo, hi):
    """Length of [lo, hi] inside the union of [a, b) windows."""
    tot, end = 0.0, lo
    for a, b in sorted(windows):
        a, b = max(a, end), min(b, hi)
        if b > a:
            tot += b - a
            end = b
    return tot


def _slope(xs, ys):
    if len(xs) < 2 or len(set(xs)) < 2:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return round(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs), 4)


def summary(calls, policy, chunk_s, sched, start_offset_s, finish_video_s, g1f_video_s=None, precut_s=None,
            wall_s=None):
    """Realtime block of one job from its call rows (emission order). Times in seconds; lag = t_video - window end.
    Emission stats (lag*, lag_at_*, final_*, last_line_*, coverage, backlog trend) use the calls that returned a reply;
    flagged calls (no reply, no line) count only in the dispatch stats (n_calls, latency, queue wait, frames, in
    flight, history staleness) and in n_flagged. Silent sys steps (`silent`: no line spoken, e.g. WAIT) are left out of
    the emission stats too but count as replies for coverage (their window was processed). retried_calls = HTTP /
    connect retries; flag_resent_calls apart."""
    all_calls, replied = calls, [c for c in calls if not c.get("flagged")]
    calls = [c for c in replied if not c.get("silent")]
    all_rts, rts = [c["realtime"] for c in all_calls], [c["realtime"] for c in calls]
    lag = [r["lag_s"] for r in rts]

    def at(t):
        if t is None:
            return None
        c = next((c for c in calls if c["t_chunk_start"] <= t < c["t_chunk_end"]), None)
        return None if c is None else {"chunk": c["k"], "lag_s": c["realtime"]["lag_s"],
                                       "t_video": c["realtime"]["t_emit"],
                                       "delay_from_moment_s": round(c["realtime"]["t_emit"] - t, 3),
                                       "lag_from_window_start_s": round(c["realtime"]["t_emit"] - c["t_chunk_start"], 3)}

    by_end = sorted(calls, key=lambda c: c["t_chunk_end"])
    stale = [c["t_chunk_start"] - r["history_last_t"] for c, r in zip(all_calls, all_rts)
             if r["history_last_t"] is not None]
    race_len = finish_video_s - start_offset_s
    shown = [(c["t_chunk_start"], c["t_chunk_end"]) for c in replied]
    final = rts[-1]["lag_s"] if rts else None
    slope = _slope([c["t_chunk_end"] for c in by_end], [c["realtime"]["lag_s"] for c in by_end])
    from_start = [r["t_emit"] - c["t_chunk_start"] for c, r in zip(calls, rts)]
    # wait of the last call that still had a later chunk in the schedule: the final chunk has no successor, so its
    # wait (up to one latency under latest) is not a backlog
    before_last = [r for r in all_rts if r["chunks"][-1] < len(sched) - 1]
    backlog_wait = max(before_last or all_rts, key=lambda r: r["chunks"][-1])["queue_wait_s"] if all_rts else None
    return {
        "policy": policy, "chunk_s": chunk_s, "n_chunks": len(sched), "n_calls": len(all_calls),
        "n_flagged": len(all_calls) - len(replied), "n_silent": len(replied) - len(calls), "n_skipped": sum(len(r["skipped"]) for r in all_rts),
        "lag_s": {"p50": _pct(lag, 0.5), "p90": _pct(lag, 0.9), "max": max(lag) if lag else None,
                  "mean": round(statistics.fmean(lag), 3) if lag else None},
        "lag_from_window_start_s": {"p50": _pct(from_start, 0.5), "p90": _pct(from_start, 0.9),
                                    "max": round(max(from_start), 3) if from_start else None},
        "lag_slope_s_per_s": slope,
        "lag_at_g1f": at(g1f_video_s), "lag_at_finish": at(finish_video_s),
        "lag_series": [[round(c["t_chunk_end"] - start_offset_s, 3), c["realtime"]["lag_s"]] for c in by_end],
        "final_lag_s": final, "final_lag_below_chunk": final is not None and final < chunk_s,
        # the backlog does not grow: that wait is below one chunk, or lag has no trend over the race
        "backlog_wait_s": backlog_wait,
        "backlog_bounded": bool(rts) and backlog_wait is not None and (
            backlog_wait < chunk_s or (slope is not None and abs(slope) < SLOPE_BOUNDED)),
        "coverage": round(_covered(shown, start_offset_s, finish_video_s) / race_len, 4) if race_len > 0 else None,
        "frames_sent": sum(r["frames_sent"] for r in all_rts),
        "frames_available": sum(r["frames_available"] for r in all_rts),
        "latency_s": {"p50": _pct([r["latency_s"] for r in all_rts], 0.5),
                      "p90": _pct([r["latency_s"] for r in all_rts], 0.9),
                      "max": max((r["latency_s"] for r in all_rts), default=None)},
        "queue_wait_s": {"p50": _pct([r["queue_wait_s"] for r in all_rts], 0.5),
                         "max": max((r["queue_wait_s"] for r in all_rts), default=None)},
        "history_staleness_s": {"mean": round(statistics.fmean(stale), 3) if stale else None,
                                "max": round(max(stale), 3) if stale else None, "n": len(stale)},
        "max_in_flight": max((r["in_flight"] + 1 for r in all_rts), default=0),
        "retried_calls": [c["k"] for c in all_calls if (c.get("attempts") or 1) - 1 - (c.get("flag_resends") or 0) > 0],
        "flag_resent_calls": [c["k"] for c in all_calls if c.get("flag_resends")],
        "last_line_after_video_end_s": round(rts[-1]["t_emit"] - sched[-1][1], 3) if rts else None,
        "precut_s": precut_s, "replay_wall_s": wall_s,
    }


def check_plan(policy, sched, dispatches, calls):
    """Dispatch records (request files: chunk, t_chunk_start, t_chunk_end, realtime) sorted by chunk, and call rows in
    file (emission) order -> (plan problems, call problems, dispatched chunks without a call row, chunks never shown).
    Wall times cannot be re-derived; this checks that they are consistent with each other and with the policy."""
    avail, start = available(sched), sched[0][0]
    plan, rows, nxt = [], [], 0
    by_k = {c["k"]: c for c in calls}
    for n, d in enumerate(dispatches):
        rt, k = d["realtime"], d["chunk"]
        ks = rt["chunks"]
        if rt["policy"] != policy:
            plan.append([k, f"policy {rt['policy']}"])
        if not ks or ks != list(range(nxt, nxt + len(ks))) or ks[-1] != k:
            plan.append([k, f"window {ks} does not continue from chunk {nxt}"])
            continue
        nxt = k + 1
        if [d["t_chunk_start"], d["t_chunk_end"]] != [sched[ks[0]][0], sched[k][1]]:
            plan.append([k, "window bounds differ from the schedule"])
        if policy not in MULTI_CHUNK and len(ks) != 1:
            plan.append([k, "more than one chunk in a call"])
        if rt["skipped"] != ks[:-1]:
            plan.append([k, "skipped list"])
        if rt["available_wall"] != avail[k] or rt["dispatch_wall"] < avail[k] - TOL:
            plan.append([k, "dispatched before the chunk was available"])
        if rt["queue_wait_s"] != round(rt["dispatch_wall"] - avail[k], 3):
            plan.append([k, "queue_wait_s"])
        if policy in MULTI_CHUNK and k + 1 < len(sched) and avail[k + 1] <= rt["dispatch_wall"] - TOL:
            plan.append([k, "a newer chunk was available but not taken"])
        if policy == "dynamic" and rt.get("not_before_wall") is not None and \
                rt["dispatch_wall"] < rt["not_before_wall"] - TOL:
            plan.append([k, "dispatched before the previous step's next_dispatch_at / hold"])
        if policy != "overlap":
            prev = by_k.get(dispatches[n - 1]["chunk"]) if n else None
            if rt["in_flight"] != 0 or (n and (prev is None or
                                               prev["realtime"]["response_wall"] > rt["dispatch_wall"] + TOL)):
                plan.append([k, "dispatched while the previous call was in flight"])
        p = rt["n_prior"]
        if p > len(calls) or any(c["realtime"]["response_wall"] > rt["dispatch_wall"] + TOL for c in calls[:p]) \
                or any(c["realtime"]["response_wall"] < rt["dispatch_wall"] - TOL for c in calls[p:]):
            plan.append([k, f"history boundary: n_prior {p} does not split replies at dispatch"])
    dk = {d["chunk"]: d for d in dispatches}
    prev_rw = float("-inf")
    for c in calls:
        rt, d = c["realtime"], dk.get(c["k"])
        if d is None:
            rows.append([c["k"], "call without a dispatch record"])
            continue
        if {x: rt.get(x) for x in d["realtime"]} != d["realtime"] or \
                [c["t_chunk_start"], c["t_chunk_end"]] != [d["t_chunk_start"], d["t_chunk_end"]]:
            rows.append([c["k"], "call row differs from its dispatch record"])
        rw, dw = rt["response_wall"], rt["dispatch_wall"]
        if rw < dw:
            rows.append([c["k"], "response before dispatch"])
        if rt["latency_s"] != round(rw - dw, 3) or c["latency_s"] != rt["latency_s"]:
            rows.append([c["k"], "latency_s"])
        if rt["t_emit"] != round(start + rw, 3) or rt["lag_s"] != round(rt["t_emit"] - c["t_chunk_end"], 3):
            rows.append([c["k"], "t_emit / lag_s"])
        if abs(rt["lag_s"] - rt["queue_wait_s"] - rt["latency_s"]) > 3 * TOL:
            rows.append([c["k"], "lag != queue wait + latency"])
        if rw < prev_rw:
            rows.append([c["k"], "rows not in emission order"])
        prev_rw = rw
    missing = [d["chunk"] for d in dispatches if d["chunk"] not in by_k]
    return plan, rows, missing, list(range(nxt, len(sched)))
