"""Claim verdicts against official truth (notes/pipeline_design.md sections 2-3).

Tie rule: a claim is supported if some ordering inside the abreast groups makes it true.
Multi-subject semantics: leads / top_k / last are joint (all subjects inside the first |S| / k or the
last |S| places), ahead_of means every subject ahead of every object, rank / gaining / fading /
wins / finish_rank must hold for each subject.

gaining / fading (lead decision 2026-11-20), between a start state A and an end state B:
- gap rule (primary): gaining if the rank improves (tie-aware), or the strict rank is unchanged and
  the margin improves: the leader's time lead over 2nd grows, anyone else's time gap to the runner
  directly ahead shrinks. fading mirrors it (rank worsens, or same rank and the margin worsens).
  Same rank with a margin change of at most min_delta (0.1 s = one timing quantum at checkpoints,
  eps at continuous times) is unverifiable "margin_unchanged"; a rank change the other way contradicts.
- v0 segment: (previous checkpoint of c, c) for the matched checkpoint c; (S1F, next) when c is S1F.
  Secondary columns: the gap rule on (c, next), and rank-only on the primary segment
  (unverifiable "at_ceiling" / "at_floor" when every subject is a singleton 1st / last at both ends).
- continuous: A = t - lag_max, B = t + lead_max (clipped to [first checkpoint, winner finish];
  unverifiable when under min_span_s), margins from the interpolated curves, change above eps.
wins / finish_rank: the official result, but unverifiable when spoken before the start ("pre_start_form")
or before the first runner reaches G1F ("finish_claim_before_G1F": a prediction, not a call).
"""

from __future__ import annotations

from dataclasses import dataclass

from truth import ContinuousOrder, RaceTruth, fmt_groups

SUP, CON, UNV, EXC = "supported", "contradicted", "unverifiable", "excluded"
ORDER_PREDS = {"leads", "rank", "top_k", "ahead_of", "last"}
TREND_PREDS = {"gaining", "fading"}
FINISH_PREDS = {"wins", "finish_rank"}
UNCHECKABLE = {"lateral", "other"}
NEEDS_K = {"rank", "top_k", "finish_rank"}
PREDICATES = ORDER_PREDS | TREND_PREDS | FINISH_PREDS | UNCHECKABLE
CP_MIN_DELTA = 0.1  # official times are on a 0.1 s grid: one quantum is not a margin change


def spans(groups):
    """runner -> (first rank, last rank, group index) given abreast groups."""
    out, start = {}, 1
    for gi, g in enumerate(groups):
        for r in g:
            out[r] = (start, start + len(g) - 1, gi)
        start += len(g)
    return out


def holds_order(pred, subj, k, obj, groups) -> bool:
    sp = spans(groups)
    n = sum(len(g) for g in groups)
    per_group: dict[int, int] = {}
    for s in subj:
        per_group[sp[s][2]] = per_group.get(sp[s][2], 0) + 1
    first = {gi: sp[groups[gi][0]][0] for gi in per_group}
    last = {gi: sp[groups[gi][0]][1] for gi in per_group}
    if pred in ("leads", "top_k"):
        kk = len(subj) if pred == "leads" else k
        return all(first[gi] + c - 1 <= kk for gi, c in per_group.items())
    if pred == "last":
        return all(last[gi] - c + 1 >= n - len(subj) + 1 for gi, c in per_group.items())
    if pred == "rank":
        return all(sp[s][0] <= k <= sp[s][1] for s in subj)
    if pred == "ahead_of":
        return all(sp[s][2] <= sp[o][2] for s in subj for o in obj)
    raise ValueError(pred)


def holds_trend(pred, subj, groups_now, groups_next) -> bool:
    """Rank-only, tie-aware: some orderings make the rank better (gaining) / worse (fading)."""
    a, b = spans(groups_now), spans(groups_next)
    if pred == "gaining":
        return all(b[s][0] < a[s][1] for s in subj)
    return all(b[s][1] > a[s][0] for s in subj)


@dataclass
class TrendState:
    name: str
    groups: list[list[int]]
    order: list[int]  # strict, front first
    margin: dict[int, float]  # rank 1: lead over 2nd (s); others: gap to the runner directly ahead (s)


def cp_state(cp) -> TrendState:
    t, o = cp.times, cp.order
    m = {r: (t[o[1]] - t[r] if len(o) > 1 else 0.0) if j == 0 else t[r] - t[o[j - 1]] for j, r in enumerate(o)}
    return TrendState(cp.name, cp.groups, o, m)


def cont_state(co: ContinuousOrder, i: int) -> TrendState:
    return TrendState(f"t{co.grid[i]:.1f}", co.groups_at_index(i), co.strict_order(i), co.margins(i))


def trend_gap(pred, subj, a: TrendState, b: TrendState, min_delta: float) -> tuple[str, str]:
    """Gap-rule verdict (SUP / CON / UNV for margin_unchanged) and a per-subject note."""
    sa, sb = spans(a.groups), spans(b.groups)
    outcomes, notes = [], []
    for s in subj:
        ra, rb = a.order.index(s) + 1, b.order.index(s) + 1
        ma, mb = a.margin[s], b.margin[s]
        rank_ok = sb[s][0] < sa[s][1] if pred == "gaining" else sb[s][1] > sa[s][0]
        if rank_ok:
            outcomes.append(SUP)
        elif ra != rb:
            outcomes.append(CON)
        elif abs(mb - ma) <= min_delta + 1e-6:
            outcomes.append(UNV)
        else:
            better = mb > ma if ra == 1 else mb < ma
            outcomes.append(SUP if better == (pred == "gaining") else CON)
        kind = "lead" if ra == rb == 1 else "gap"
        notes.append(f"#{s} rank {ra}->{rb} {kind} {ma:.2f}->{mb:.2f}")
    verdict = CON if CON in outcomes else UNV if UNV in outcomes else SUP
    return verdict, "; ".join(notes)


def trend_rank(pred, subj, a: TrendState, b: TrendState) -> tuple[str, str]:
    sa, sb = spans(a.groups), spans(b.groups)
    na, nb = len(a.order), len(b.order)
    if pred == "gaining" and all(sa[s][:2] == (1, 1) and sb[s][:2] == (1, 1) for s in subj):
        return UNV, "at_ceiling"
    if pred == "fading" and all(sa[s][:2] == (na, na) and sb[s][:2] == (nb, nb) for s in subj):
        return UNV, "at_floor"
    return (SUP if holds_trend(pred, subj, a.groups, b.groups) else CON), "checkpoint_rank"


def _ints(x):
    if x is None:
        return []
    if isinstance(x, (int, float)):
        return [int(x)]
    return [int(v) for v in x]


def static_check(c: dict, rt: RaceTruth | None, label_lag_s: float = 0.0):
    """Checks that need no time. Returns (verdict, reason, truth_str) or None to continue."""
    pred = c.get("predicate")
    subj, obj, k = _ints(c.get("subject")), _ints(c.get("object")), c.get("k")
    if rt is None:
        return UNV, "race_not_in_records", ""
    if rt.excluded:
        return EXC, "race_excluded", rt.excluded
    if c.get("_drop"):  # extractor v3.2 running-only reading after a real finish call (score.apply_switch_rule)
        return EXC, "running_only_after_finish_call", ""
    if pred not in PREDICATES:
        return UNV, "unknown_predicate", ""
    if pred in UNCHECKABLE:
        return UNV, "predicate_not_checkable", ""
    if not subj or c.get("resolver") == "unresolved":
        return UNV, "unresolved_subject", ""
    if not set(subj) <= rt.field:
        return UNV, "subject_not_in_field", f"field {sorted(rt.field)}"
    if pred in NEEDS_K and (k is None or int(k) < 1):
        return UNV, "missing_k", ""
    if pred == "ahead_of":
        if not obj:
            return UNV, "missing_object", ""
        if not set(obj) <= rt.field:
            return UNV, "object_not_in_field", f"field {sorted(rt.field)}"
        if set(obj) & set(subj):
            return UNV, "object_overlaps_subject", ""
    if pred in FINISH_PREDS:
        fin = {s: rt.finish_ord[s] for s in subj}
        truth = "finish " + " ".join(f"{s}:{fin[s] if fin[s] else rt.unplaced_note.get(s, 'unplaced')}" for s in subj)
        if rt.start_offset_s is not None and c.get("t_video") is not None:
            t = claim_t_race(c, rt, label_lag_s)
            g1f = next((cp.t_race for cp in rt.checkpoints if cp.name == "G1F"), None)
            if t < 0:
                return UNV, "pre_start_form", truth  # race-card talk before the start (past form)
            if g1f is not None and t < g1f:
                return UNV, "finish_claim_before_G1F", truth
        if any(v is None for v in fin.values()):
            return CON, "subject_did_not_finish", truth
        want = 1 if pred == "wins" else int(k)
        return (SUP if all(v == want for v in fin.values()) else CON), "official_result", truth
    if rt.start_offset_s is None:
        return UNV, "no_alignment", ""
    if c.get("t_video") is None:
        return UNV, "missing_time", ""
    return None


def claim_t_race(c: dict, rt: RaceTruth, label_lag_s: float) -> float:
    """Race-clock time of the claim; label_lag_s > 0 moves the truth earlier relative to the video."""
    return float(c["t_video"]) - rt.start_offset_s + label_lag_s


def _unranked_reason(subj, obj, present):
    if not set(subj) <= present:
        return "subject_unranked"
    if not set(obj) <= present:
        return "object_unranked"
    return None


def _trend_on(pred, subj, a, b, gap: bool, min_delta: float = CP_MIN_DELTA):
    """Verdict for one checkpoint segment (a, b); gap=False gives the rank-only verdict."""
    if a is None or b is None:
        return UNV, "no_next_checkpoint", ""
    bad = _unranked_reason(subj, [], set(a.order) & set(b.order))
    if bad:
        return UNV, bad, ""
    sa, sb = cp_state(a), cp_state(b)
    truth = f"{a.name} {fmt_groups(a.groups)} -> {b.name} {fmt_groups(b.groups)}"
    if not gap:
        v, r = trend_rank(pred, subj, sa, sb)
        return v, r, truth
    v, note = trend_gap(pred, subj, sa, sb, min_delta)
    return v, ("margin_unchanged" if v == UNV else "checkpoint_gap"), f"{truth} | {note}"


def judge_checkpoint(c: dict, rt: RaceTruth, lag_max=3.0, lead_max=1.0, label_lag_s=0.0,
                     min_delta=CP_MIN_DELTA, strict=False) -> dict:
    """v0: nearest non-duplicate checkpoint with claim_t - lag_max <= t_cp <= claim_t + lead_max.

    Returns the primary verdict plus next_* (gap rule on (c, next)) and rank_* (rank-only on the primary
    segment); for non-trend predicates the secondary columns repeat the primary verdict.
    strict=True judges order predicates on the strict official rank order (no abreast groups)."""
    out = {"verdict": None, "reason": None, "checkpoint": "", "dt_cp": None, "truth": ""}

    def done():
        for p in ("next", "rank"):
            out.setdefault(f"{p}_verdict", out["verdict"])
            out.setdefault(f"{p}_reason", out["reason"])
            out.setdefault(f"{p}_truth", out["truth"])
        return out

    st = static_check(c, rt, label_lag_s)
    if st:
        out["verdict"], out["reason"], out["truth"] = st
        return done()
    t = claim_t_race(c, rt, label_lag_s)
    cands = [cp for cp in rt.checkpoints if t - lag_max - 1e-9 <= cp.t_race <= t + lead_max + 1e-9]
    if not cands:
        reason = ("before_start" if t < 0 else "after_finish" if t > rt.win_time
                  else "no_checkpoint_in_window")
        out["verdict"], out["reason"] = UNV, reason
        return done()
    cp = min(cands, key=lambda x: (abs(x.t_race - t), x.t_race > t))
    out["checkpoint"], out["dt_cp"] = cp.name, round(cp.t_race - t, 2)
    out["truth"] = f"{cp.name} {fmt_groups(cp.groups)}"
    pred, subj, obj, k = c["predicate"], _ints(c.get("subject")), _ints(c.get("object")), c.get("k")
    if pred in TREND_PREDS:
        prev, nxt = rt.prev_checkpoint(cp), rt.next_checkpoint(cp)
        a, b = (prev, cp) if prev is not None else (cp, nxt)  # S1F: (S1F, next)
        out["verdict"], out["reason"], out["truth"] = _trend_on(pred, subj, a, b, True, min_delta)
        out["next_verdict"], out["next_reason"], out["next_truth"] = _trend_on(pred, subj, cp, nxt, True, min_delta)
        out["rank_verdict"], out["rank_reason"], out["rank_truth"] = _trend_on(pred, subj, a, b, gap=False)
        return done()
    bad = _unranked_reason(subj, obj, set(cp.order))
    if bad:
        out["verdict"], out["reason"] = UNV, bad
        return done()
    groups = [[r] for r in cp.order] if strict else cp.groups
    ok = holds_order(pred, subj, int(k) if k is not None else None, obj, groups)
    out["verdict"], out["reason"] = (SUP, "checkpoint") if ok else (CON, "checkpoint")
    return done()


def judge_continuous(c: dict, rt: RaceTruth, co: ContinuousOrder, lo: float, hi: float,
                     label_lag_s=0.0, min_span_s=1.0, eps_s=0.05) -> dict:
    """Continuous truth. Order predicates: supported if the claim holds at some grid time in
    [t - lo, t + hi] (clipped to [first checkpoint, winner finish]); lo = -hi = lag gives a point
    evaluation. gaining / fading: gap rule between the two ends of that clipped window."""
    out = {"verdict": None, "reason": None, "tau": None, "truth": ""}
    st = static_check(c, rt, label_lag_s)
    if st:
        out["verdict"], out["reason"], out["truth"] = st
        return out
    t = claim_t_race(c, rt, label_lag_s)
    idx = co.valid_indices(t - lo, t + hi)
    if not idx:
        reason = ("before_first_checkpoint" if t + hi < co.t0 else "after_finish" if t - lo > co.t_valid_end
                  else "no_time_in_window")
        out["verdict"], out["reason"] = UNV, reason
        return out
    pred, subj, obj, k = c["predicate"], _ints(c.get("subject")), _ints(c.get("object")), c.get("k")
    bad = _unranked_reason(subj, obj if pred in ORDER_PREDS else [], set(co.runners))
    if bad:
        out["verdict"], out["reason"] = UNV, bad
        return out
    if pred in TREND_PREDS:
        ta, tb = max(t - lo, co.t0), min(t + hi, co.t_valid_end)
        if tb - ta < min_span_s - 1e-9:
            out["verdict"], out["reason"] = UNV, "span_too_short"
            return out
        ia, ib = co.index(ta), co.index(tb)
        a, b = cont_state(co, ia), cont_state(co, ib)
        v, note = trend_gap(pred, subj, a, b, eps_s)
        out.update(verdict=v, reason="margin_unchanged" if v == UNV else "continuous_gap",
                   tau=round(float(co.grid[ib]), 2),
                   truth=f"{a.name} {fmt_groups(a.groups)} -> {b.name} {fmt_groups(b.groups)} | {note}")
        return out
    # evaluate nearest-to-claim first so the reported tau is the closest supporting time
    idx = sorted(idx, key=lambda i: abs(co.grid[i] - t))
    for i in idx:
        g = co.groups_at_index(i)
        if holds_order(pred, subj, int(k) if k is not None else None, obj, g):
            out.update(verdict=SUP, reason="continuous", tau=round(float(co.grid[i]), 2), truth=fmt_groups(g))
            return out
    i = idx[0]
    out.update(verdict=CON, reason="continuous", tau=round(float(co.grid[i]), 2),
               truth=fmt_groups(co.groups_at_index(i)))
    return out
