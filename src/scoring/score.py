"""Score commentary claims against official KRA records.

Usage:
    uv run python -I src/scoring/score.py CLAIMS.jsonl OUT_DIR [--lag-max 3] [--lead-max 1]
        [--tie-s 0.1] [--corners est|skip] [--label-lag-s 0] [--min-span-s 1] [--gap-eps-cont 0.05] [--gap-min-cp 0.1]
        [--in-race-pad-s 2] [--no-sweep]

Writes to OUT_DIR: verdicts.csv (one row per claim: checkpoint v0 verdict, v0_next / v0_rank secondary
gaining-fading columns, continuous verdict), metrics.json (per source: headline block, in-race window
block, both truth modes, per predicate / hedge / phase / rule, finish claims by timing, corrections,
per race, lag sweep, shuffled-subject chance control), per_race.csv, switch_times.csv, sweep_<source>.csv, examples.csv
(contradicted claims), config.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from judge import CON, EXC, FINISH_PREDS, ORDER_PREDS, SUP, TREND_PREDS, UNV, _ints, judge_checkpoint, judge_continuous
from truth import PROC, ContinuousOrder, load_truth

OTHER = "other"
SCORER_VERSION = "scorer-v1"  # v1: v3.x switch rule with strict guard + universal post-finish order gate (2026-11-20)
EPS = 1e-6  # race / video times are 0.01 s values: "at" a checkpoint or the finish is not "before" it
SWEEP_LAG = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
SWEEP_LEAD = [0.0, 1.0, 2.0]
SWEEP_POINT = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
SWEEP_TIE = [0.0, 0.05, 0.1, 0.15, 0.2]


def apply_switch_rule(claims, truth, label_lag_s=0.0):
    """Extractor phase-switch rule (lead decision 2026-11-20; strict guard after review4), identical for every
    source. A claim tagged post_switch carries switch_t_video. The running reading (predicate := alt_predicate when
    given; running_only claims kept) is used only when the switch was before the G1F leader time AND the claim itself
    was spoken before the official winner time (race time, no pad): branch premature_switch. A claim spoken at or
    after the winner time after such a switch gets the finish reading (branch finish_call_after_finish); a switch at
    or after G1F is a real finish call (finish_call); without switch_t_video the finish branch applies
    (finish_call_no_switch_time). In every finish branch running_only claims are dropped from every metric (verdict
    excluded, reason running_only_after_finish_call). Claims of excluded races or races without records are left as
    they are (excluded_race / no_race_record). Returns copies with _switch_branch / _predicate_orig (/ _drop)."""
    out = []
    for c in claims:
        c2 = {**c, "_switch_branch": "", "_predicate_orig": c.get("predicate")}
        if c.get("post_switch") is True:
            rt = truth.get(c["race_key"])
            if rt is None or not rt.checkpoints:
                c2["_switch_branch"] = "no_race_record"
            elif rt.excluded:
                c2["_switch_branch"] = "excluded_race"
            else:
                g1f = next((cp.t_race for cp in rt.checkpoints if cp.name == "G1F"), None)
                t_sw, t_c = (None if v is None or rt.start_offset_s is None else float(v) - rt.start_offset_s
                             + label_lag_s for v in (c.get("switch_t_video"), c.get("t_video")))
                premature = t_sw is not None and g1f is not None and t_sw < g1f - EPS
                if premature and t_c is not None and t_c < rt.win_time - EPS:
                    c2["_switch_branch"] = "premature_switch"
                    if c.get("alt_predicate"):
                        c2["predicate"] = c["alt_predicate"]
                else:
                    c2["_switch_branch"] = ("finish_call_after_finish" if premature else
                                            "finish_call" if t_sw is not None else "finish_call_no_switch_time")
                    if c.get("running_only") is True:
                        c2["_drop"] = True
        out.append(c2)
    return out


def switch_rule_counts(d):
    """Per source: post_switch claims by branch and what the rule did with them (excluded races / races without
    records are counted apart and left out of the branch counts)."""
    ps = d[d.switch_branch != ""]
    skip = ps.switch_branch.isin(["excluded_race", "no_race_record"])
    ps = ps[~skip]
    pre = ps[ps.switch_branch == "premature_switch"]
    fin = ps[ps.switch_branch != "premature_switch"]
    return {"post_switch": len(ps), "not_scored_race": int(skip.sum()),
            "premature_switch": {"n": len(pre), "reinterpreted": int((pre.predicate != pre.predicate_orig).sum()),
                                 "running_only_kept": int(pre.running_only.sum())},
            "finish_call": {"n": len(fin), "after_finish_guard": int((fin.switch_branch == "finish_call_after_finish").sum()),
                            "no_switch_time": int((fin.switch_branch == "finish_call_no_switch_time").sum()),
                            "running_only_dropped": int(fin.running_only.sum())}}


def read_claims(path) -> list[dict]:
    claims = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                c = json.loads(line)
                c.setdefault("claim_id", f"{i}")
                claims.append(c)
    return claims


def wilson(s, n, z=1.96):
    if n == 0:
        return None, None
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def prec(v: pd.Series) -> dict:
    v = v[v != EXC]
    n, s, c = len(v), int((v == SUP).sum()), int((v == CON).sum())
    ver = s + c
    lo, hi = wilson(s, ver)
    return {"n": n, "verifiable": ver, "verifiable_share": round(ver / n, 4) if n else None,
            "supported": s, "contradicted": c, "precision": round(s / ver, 4) if ver else None,
            "precision_wilson95": [lo, hi]}


def cluster_boot(df, vcol, reps=2000, seed=0):
    """Race-cluster bootstrap 95% CI of precision."""
    d = df[df[vcol].isin([SUP, CON])]
    if d.empty:
        return [None, None]
    g = d.groupby("race_key")[vcol].agg(sup=lambda x: (x == SUP).sum(), ver="size")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(reps, len(g)))
    s, v = g.sup.to_numpy()[idx].sum(1), g.ver.to_numpy()[idx].sum(1)
    p = s / np.maximum(v, 1)
    return [round(float(np.quantile(p, 0.025)), 4), round(float(np.quantile(p, 0.975)), 4)]


def summarize(df, vcol, rcol):
    """Shares use claims other than predicate 'other' as denominator; 'other' is its own bucket."""
    d_all = df[df[vcol] != EXC]
    d = d_all[d_all.predicate != OTHER]
    out = {"n_all": len(d_all), "n_other": int((d_all.predicate == OTHER).sum()), **prec(d[vcol])}
    out["precision_race_boot95"] = cluster_boot(d, vcol)
    out["by_predicate"] = {p: prec(g[vcol]) for p, g in d_all.groupby("predicate")}
    out["by_hedge"] = {h: prec(g[vcol]) for h, g in d.groupby("hedge")}
    out["by_resolver"] = {h: prec(g[vcol]) for h, g in d.groupby("resolver")}
    out["by_phase"] = {h: prec(g[vcol]) for h, g in d.groupby("phase")}
    out["by_rule"] = {h: prec(g[vcol]) for h, g in d.groupby("rule")} if "rule" in d else {}
    f = d[d.fin_timing != ""] if "fin_timing" in d else d.iloc[:0]
    out["finish_by_timing"] = {h: prec(g[vcol]) for h, g in f.groupby("fin_timing")}
    out["unverifiable_reasons"] = d[d[vcol] == UNV][rcol].value_counts().to_dict()
    return out


def dedup_finish(df):
    """One vote per (race, source, predicate, subject, k) for wins / finish_rank (recaps repeat them)."""
    fin = df.predicate.isin(["wins", "finish_rank"])
    first = df[fin].sort_values("t_video").drop_duplicates(["race_key", "source", "predicate", "subject", "k"])
    return pd.concat([df[~fin], first]).sort_index()


def corrections(df, window_s=15.0):
    """Each correction claim vs the claim it revises: `revises` (claim_id) when given, else the latest
    earlier non-correction claim of the same race/source/predicate within window_s."""
    rows = []
    for _, c in df[df.correction].iterrows():
        if "revises" in df and pd.notna(c.get("revises")):
            prev = df[(df.claim_id.astype(str) == str(c.revises)) & (df.source == c.source)]
        else:
            prev = df[(df.race_key == c.race_key) & (df.source == c.source) & (df.predicate == c.predicate)
                      & (df.t_video < c.t_video) & (df.t_video >= c.t_video - window_s) & ~df.correction]
        r = {"claim_id": c.claim_id, "race_key": c.race_key, "t_video": c.t_video, "text": c.text,
             "verdict": c.v0_verdict, "prev_claim_id": None, "prev_verdict": None, "move": "no_prior_claim"}
        if len(prev):
            p = prev.sort_values("t_video").iloc[-1]
            r.update(prev_claim_id=p.claim_id, prev_verdict=p.v0_verdict)
            vs = (p.v0_verdict, c.v0_verdict)
            r["move"] = ("toward" if vs == (CON, SUP) else "away" if vs == (SUP, CON)
                         else "same" if vs[0] == vs[1] and vs[0] in (SUP, CON) else "n/a")
        rows.append(r)
    moves = pd.Series([r["move"] for r in rows], dtype=object).value_counts().to_dict()
    return {"n_corrections": len(rows), "moves": moves, "pairs": rows}


def run_v0(claims, truth, lag, lead, args):
    return [judge_checkpoint(c, truth.get(c["race_key"]), lag, lead, args.label_lag_s, args.gap_min_cp)
            for c in claims]


def run_cont(claims, truth, cos, lo, hi, args):
    return [judge_continuous(c, truth.get(c["race_key"]), cos.get(c["race_key"]), lo, hi, args.label_lag_s,
                             args.min_span_s, args.gap_eps_cont) for c in claims]


TREND_DISCLOSURE = ("gaining/fading gap rule (2026-11-20) was motivated by contradicted human examples "
                    "(outcome-guided); the segment direction (prev of c, c) was fixed before re-scoring")


def headline_block(d, claims, v0, ct, truth, cos, args):
    """Lead decision: headline = in-race order precision; finish and trend (with chance) beside it."""
    w = d[d.in_race_window & (d.v0_verdict != EXC)]
    tr = set(w[w.predicate.isin(TREND_PREDS)].claim_id.astype(str))
    sel = [i for i, c in enumerate(claims) if str(c["claim_id"]) in tr]
    chance = chance_control([claims[i] for i in sel], {"v0": [v0[i]["verdict"] for i in sel],
                                                       "continuous": [ct[i]["verdict"] for i in sel]},
                            truth, cos, args)["v0"]["precision_mean"]
    w_all_order = w[w.predicate.isin(ORDER_PREDS)]
    wo = w_all_order[~w_all_order.post_finish_order]  # universal post-finish order gate (every source, label)
    by_id = {str(c["claim_id"]): c for c in claims}
    strict = [judge_checkpoint(by_id[str(i)], truth.get(by_id[str(i)]["race_key"]), args.lag_max, args.lead_max,
                               args.label_lag_s, args.gap_min_cp, strict=True)["verdict"] for i in wo.claim_id]
    ok_races = {k for k, rt in truth.items() if rt.align_ok}
    return {"order": prec(wo.v0_verdict),
            "post_finish_placing_calls": prec(w_all_order[w_all_order.post_finish_order].v0_verdict),
            "finish": prec(w[w.predicate.isin(FINISH_PREDS)].v0_verdict),
            "trend": prec(w[w.predicate.isin(TREND_PREDS)].v0_verdict), "trend_chance": chance,
            "sensitivity": {"order_incl_post_finish": prec(w_all_order.v0_verdict),
                            "order_strict_no_ties": prec(pd.Series(strict, dtype=object)),
                            "order_excl_align_not_ok": prec(wo[wo.race_key.isin(ok_races)].v0_verdict),
                            # ignores the v3.2 switch rule: every post_switch / running_only claim left out
                            "order_excl_post_switch": prec(wo[~(wo.post_switch | wo.running_only)].v0_verdict),
                            "n_order_post_switch": int((wo.post_switch | wo.running_only).sum()),
                            "align_not_ok_races": sorted(k for k, rt in truth.items()
                                                         if not rt.align_ok and not rt.excluded)},
            "premature_finish_calls": premature_finish_calls(d, truth, args.label_lag_s),
            "post_switch_rule": switch_rule_counts(d),
            "pad_s": args.in_race_pad_s, "disclosure": TREND_DISCLOSURE}


def premature_finish_calls(d, truth, label_lag_s=0.0):
    """Assertive claims that were wins / finish_rank as extracted (predicate_orig, so a premature call re-read as
    leads still counts) spoken during the race before the first runner reaches G1F, and before the official finish
    (0 <= t_race < winner time, unrounded; includes the G1F set). Scored as unverifiable or not at all elsewhere, so
    this is where a wrong early call shows. correct = the named horse won / finished at the claimed rank in the
    official result; unresolved = no subject. Share = n / all finish claims of the source."""
    f = d[d.predicate_orig.isin(FINISH_PREDS) & (d.v0_reason != "race_excluded")
          & d.race_key.map(lambda k: k in truth and bool(truth[k].checkpoints) and truth[k].start_offset_s is not None)]
    if f.empty:  # a source with no finish claims: mapping an empty frame yields str dtype, which cannot subtract
        empty = {"n": 0, "share": None, "correct": 0, "wrong": 0, "unresolved": 0}
        return {"finish_claims": 0, "pre_start": 0, "hedged_in_race_before_finish": 0,
                "before_G1F": dict(empty), "before_finish": dict(empty)}
    t = f.t_video.astype(float) - f.race_key.map(lambda k: truth[k].start_offset_s) + label_lag_s
    g1f = f.race_key.map(lambda k: next(cp.t_race for cp in truth[k].checkpoints if cp.name == "G1F"))
    win = f.race_key.map(lambda k: truth[k].win_time)
    out = {"finish_claims": len(f), "pre_start": int((t < 0).sum()), "hedged_in_race_before_finish": 0}

    def correct(r):
        subj = [int(x) for x in str(r.subject).split()] if isinstance(r.subject, str) else []
        if not subj:
            return None
        want = 1 if r.predicate_orig == "wins" else (int(r.k) if pd.notna(r.k) else None)
        return want is not None and all(truth[r.race_key].finish_ord.get(x) == want for x in subj)

    early = (t >= 0) & (t < win - EPS)
    out["hedged_in_race_before_finish"] = int((early & (f.hedge != "assertive")).sum())
    for name, mask in (("before_G1F", (t >= 0) & (t < g1f - EPS)), ("before_finish", early)):
        g = f[mask & (f.hedge == "assertive")]
        ok = [correct(r) for r in g.itertuples()]
        out[name] = {"n": len(g), "share": round(len(g) / len(f), 4) if len(f) else None,
                     "correct": sum(x is True for x in ok), "wrong": sum(x is False for x in ok),
                     "unresolved": sum(x is None for x in ok)}
    return out


def switch_times(d, truth, label_lag_s=0.0):
    """Per race of the source: the phase-switch times the extractor recorded (distinct switch_t_video of tagged
    claims, race time) and, from the claims themselves, the first assertive wins / finish call (predicate_orig). A
    switch only shows where a tagged claim follows it; past-tense calls ("X beat Y", "he's won") never switch, which is
    why "premature switches" (switches before G1F) and premature_finish_calls (early calls) can differ."""
    rows = []
    for rk, g in d[d.v0_reason != "race_excluded"].groupby("race_key"):
        rt = truth.get(rk)
        if rt is None or not rt.checkpoints or rt.start_offset_s is None:
            continue
        g1f = next(cp.t_race for cp in rt.checkpoints if cp.name == "G1F")
        sw = sorted({round(float(x) - rt.start_offset_s + label_lag_s, 2)
                     for x in g.get("switch_t_video", pd.Series(dtype=float)).dropna()})
        fc = g[g.predicate_orig.isin(FINISH_PREDS) & (g.hedge == "assertive")]
        t_fc = (fc.t_video.astype(float) - rt.start_offset_s + label_lag_s)
        t_w = t_fc[fc.predicate_orig == "wins"]
        rows.append({"race_key": rk, "g1f_t_race": g1f, "winner_t_race": rt.win_time,
                     "switch_t_race": " ".join(f"{x:.2f}" for x in sw), "n_switches": len(sw),
                     "n_premature_switches": sum(x < g1f - EPS for x in sw),
                     "n_tagged_claims": int(g.post_switch.sum()),
                     "first_assertive_win_t_race": round(float(t_w.min()), 2) if len(t_w) else None,
                     "first_assertive_finish_call_t_race": round(float(t_fc.min()), 2) if len(t_fc) else None,
                     "first_finish_call_before_g1f": bool(len(t_fc) and t_fc.min() >= 0 and t_fc.min() < g1f - EPS)})
    return rows


def window_block(d, pad_s):
    """Claims with 0 <= t_race <= winner time + pad_s (start to the end of a stream at the finish + pad_s); order
    claims spoken at or after the winner time are left out (post-finish order gate)."""
    w = d[d.in_race_window & (d.v0_verdict != EXC) & (d.predicate != OTHER) & ~d.post_finish_order]
    cols = {"checkpoint_v0": "v0_verdict", "checkpoint_v0_trend_next": "v0_next_verdict",
            "checkpoint_v0_trend_rank": "v0_rank_verdict", "continuous_window": "cont_verdict"}
    out = {"pad_s": pad_s}
    for name, col in cols.items():
        out[name] = {"all": prec(w[col]), "order_trend": prec(w[w.predicate.isin(ORDER_PREDS | TREND_PREDS)][col]),
                     "order": prec(w[w.predicate.isin(ORDER_PREDS)][col]),
                     "trend": prec(w[w.predicate.isin(TREND_PREDS)][col]),
                     "finish": prec(w[w.predicate.isin(FINISH_PREDS)][col])}
    out["checkpoint_v0_dedup_finish"] = {"all": prec(dedup_finish(w).v0_verdict)}
    return out


def chance_control(claims, verdicts, truth, cos, args, reps=20, seed=0):
    """Chance level: the claims that were verifiable in each mode, with subject (and object) replaced
    by random distinct runners of the ranked field; same times, predicates and k."""
    rng = np.random.default_rng(seed)
    out = {}
    for mode in ("v0", "continuous"):
        base = [c for c, v in zip(claims, verdicts[mode]) if v in (SUP, CON)]
        precs, by_pred = [], {}
        for _ in range(reps):
            fake = []
            for c in base:
                rt = truth[c["race_key"]]
                subj, obj = _ints(c.get("subject")), _ints(c.get("object"))
                c2 = dict(c)
                if len(rt.ranked) >= len(subj) + len(obj):
                    pick = rng.choice(sorted(rt.ranked), size=len(subj) + len(obj), replace=False).tolist()
                    c2["subject"], c2["object"] = pick[:len(subj)], (pick[len(subj):] or None)
                fake.append(c2)
            verd = (run_v0(fake, truth, args.lag_max, args.lead_max, args) if mode == "v0" else
                    run_cont(fake, truth, cos, args.lag_max, args.lead_max, args))
            v = pd.Series([x["verdict"] for x in verd], dtype=object)
            precs.append(prec(v)["precision"])
            preds = pd.Series([c["predicate"] for c in fake], dtype=object)
            for p in preds.unique():
                by_pred.setdefault(p, []).append(prec(v[preds == p])["precision"])
        out[mode] = {"n_base": len(base), "precision_mean": _mean(precs),
                     "by_predicate": {p: _mean(xs) for p, xs in by_pred.items()}, "reps": reps, "seed": seed}
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def sweep(claims, truth, cos_by_tie, args):
    rows = []
    for lead in SWEEP_LEAD:
        for lag in SWEEP_LAG:
            v = pd.Series([x["verdict"] for x in run_v0(claims, truth, lag, lead, args)])
            rows.append({"mode": "checkpoint_v0", "lag_max": lag, "lead_max": lead, "tie_s": None, **prec(v)})
            v = pd.Series([x["verdict"] for x in run_cont(claims, truth, cos_by_tie[args.tie_s], lag, lead, args)])
            rows.append({"mode": "continuous_window", "lag_max": lag, "lead_max": lead, "tie_s": args.tie_s, **prec(v)})
    for lag in SWEEP_POINT:
        v = pd.Series([x["verdict"] for x in run_cont(claims, truth, cos_by_tie[args.tie_s], lag, -lag, args)])
        rows.append({"mode": "continuous_point", "lag_max": lag, "lead_max": -lag, "tie_s": args.tie_s, **prec(v)})
    for tie in SWEEP_TIE:
        v = pd.Series([x["verdict"] for x in run_cont(claims, truth, cos_by_tie[tie], args.lag_max, args.lead_max,
                                                      args)])
        rows.append({"mode": "continuous_window", "lag_max": args.lag_max, "lead_max": args.lead_max,
                     "tie_s": tie, **prec(v)})
    df = pd.DataFrame(rows)
    df["precision_wilson95"] = df.precision_wilson95.map(lambda x: f"{x[0]}-{x[1]}" if x[0] is not None else "")
    return df


def sweep_filenames(sources):
    """Stable per-source sweep file names: sweep_<source with unsafe characters replaced>.csv; a name that two
    sources would share gets a short hash of the source appended."""
    names, used = {}, {}
    for src in sources:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", src) or "_"
        if safe in used and used[safe] != src:
            safe = f"{safe}_{hashlib.sha256(src.encode()).hexdigest()[:8]}"
        used[safe] = src
        names[src] = f"sweep_{safe}.csv"
    return names


def order_agreement(truth, cos):
    """Continuous model groups vs official abreast groups (order-string checkpoints) at each
    checkpoint's leader time, counted over runner pairs."""
    cnt = {"same_strict": 0, "both_tied": 0, "model_tied_only": 0, "official_tied_only": 0, "opposite": 0}
    for key, co in cos.items():
        for cp in truth[key].checkpoints:
            i = co.index(cp.t_race)
            if i is None or cp.group_source != "order_string":
                continue
            mg = {r: gi for gi, g in enumerate(co.groups_at_index(i)) for r in g}
            og = {r: gi for gi, g in enumerate(cp.groups) for r in g}
            rs = sorted(set(mg) & set(og))
            for a in range(len(rs)):
                for b in range(a + 1, len(rs)):
                    do, dm = og[rs[a]] - og[rs[b]], mg[rs[a]] - mg[rs[b]]
                    key2 = ("both_tied" if do == 0 and dm == 0 else "official_tied_only" if do == 0
                            else "model_tied_only" if dm == 0 else "same_strict" if (do > 0) == (dm > 0)
                            else "opposite")
                    cnt[key2] += 1
    return cnt


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("claims")
    ap.add_argument("out_dir")
    ap.add_argument("--lag-max", type=float, default=3.0)
    ap.add_argument("--lead-max", type=float, default=1.0)
    ap.add_argument("--tie-s", type=float, default=0.1)
    ap.add_argument("--step-s", type=float, default=0.1)
    ap.add_argument("--min-span-s", type=float, default=1.0)
    ap.add_argument("--gap-eps-cont", type=float, default=0.05)
    ap.add_argument("--gap-min-cp", type=float, default=0.1)
    ap.add_argument("--in-race-pad-s", type=float, default=2.0)
    ap.add_argument("--corners", choices=["est", "skip"], default="est")
    ap.add_argument("--label-lag-s", type=float, default=0.0)
    ap.add_argument("--correction-window-s", type=float, default=15.0)
    ap.add_argument("--n-examples", type=int, default=10)
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--proc", default=str(PROC))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proc = Path(args.proc)

    claims = read_claims(args.claims)
    truth = load_truth(proc, args.corners)
    claims = apply_switch_rule(claims, truth, args.label_lag_s)
    ties =sorted(set(SWEEP_TIE) | {args.tie_s}) if not args.no_sweep else [args.tie_s]
    cos_by_tie = {tie: {k: ContinuousOrder(rt, tie, args.step_s)
                        for k, rt in truth.items() if rt.curves and not rt.excluded} for tie in ties}
    cos = cos_by_tie[args.tie_s]
    print(f"claims={len(claims)} races_in_claims={len({c['race_key'] for c in claims})} truth_races={len(truth)}")
    for k, rt in truth.items():
        for n in rt.notes:
            print(f"note {k}: {n}")

    v0 = run_v0(claims, truth, args.lag_max, args.lead_max, args)
    ct = run_cont(claims, truth, cos, args.lag_max, args.lead_max, args)
    rows = []
    for c, a, b in zip(claims, v0, ct):
        rt = truth.get(c["race_key"])
        t_race = (float(c["t_video"]) - rt.start_offset_s + args.label_lag_s
                  if rt is not None and rt.start_offset_s is not None and c.get("t_video") is not None else None)
        phase = ("" if t_race is None else "pre_start" if t_race < 0
                 else "running" if rt.checkpoints and t_race <= rt.win_time else "post_finish")
        fin_timing = ""
        if c.get("predicate") in FINISH_PREDS and t_race is not None and rt.checkpoints:
            g1f = next((cp.t_race for cp in rt.checkpoints if cp.name == "G1F"), rt.win_time)
            fin_timing = ("pre_start" if t_race < 0 else "before_G1F" if t_race < g1f
                          else "G1F_to_finish" if t_race <= rt.win_time else "post_finish")
        in_window = bool(t_race is not None and rt.checkpoints and 0 <= t_race <= rt.win_time + args.in_race_pad_s)
        post_finish_order = bool(c.get("predicate") in ORDER_PREDS and t_race is not None and rt.checkpoints
                                 and t_race >= rt.win_time - EPS)
        rows.append({
            "claim_id": c["claim_id"], "source": c.get("source", ""), "race_key": c["race_key"],
            "t_video": c.get("t_video"), "t_race": None if t_race is None else round(t_race, 2), "phase": phase,
            "fin_timing": fin_timing, "in_race_window": in_window, "post_finish_order": post_finish_order,
            "predicate": c.get("predicate"), "subject": " ".join(map(str, _ints(c.get("subject")))),
            "k": c.get("k"), "object": " ".join(map(str, _ints(c.get("object")))),
            "hedge": c.get("hedge", ""), "correction": bool(c.get("correction", False)),
            "resolver": c.get("resolver", ""), "rule": c.get("rule", ""), "revises": c.get("revises"),
            "post_switch": c.get("post_switch") is True, "running_only": c.get("running_only") is True,
            "switch_branch": c["_switch_branch"], "predicate_orig": c["_predicate_orig"],
            "switch_t_video": c.get("switch_t_video"),
            "text": c.get("text", ""),
            "race_has_unranked": bool(rt and rt.unranked),
            "v0_verdict": a["verdict"], "v0_reason": a["reason"], "v0_checkpoint": a["checkpoint"],
            "v0_dt_cp": a["dt_cp"], "v0_truth": a["truth"],
            "v0_next_verdict": a["next_verdict"], "v0_next_reason": a["next_reason"], "v0_next_truth": a["next_truth"],
            "v0_rank_verdict": a["rank_verdict"], "v0_rank_reason": a["rank_reason"], "v0_rank_truth": a["rank_truth"],
            "cont_verdict": b["verdict"], "cont_reason": b["reason"], "cont_tau": b["tau"], "cont_truth": b["truth"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "verdicts.csv", index=False)

    metrics = {"scorer_version": SCORER_VERSION, "claims_file": str(args.claims), "n_lines": len(claims),
               "modes": {"checkpoint_v0": "primary: nearest non-duplicate checkpoint in [t - lag_max, t + lead_max]",
                         "continuous_window": "upper bound (lenient): supported if the claim holds at any 0.1 s "
                                              "grid time in [t - lag_max, t + lead_max]",
                         "continuous_point": "sweep only: claim checked at the single time t - L",
                         "checkpoint_v0_dedup_finish": "v0 with wins / finish_rank deduplicated per "
                                                       "(race, subject, predicate, k)",
                         "checkpoint_v0_trend_next": "v0 with gaining / fading by the gap rule on (c, next)",
                         "checkpoint_v0_trend_rank": "v0 with gaining / fading rank-only on the primary segment",
                         "in_race_window": "claims with 0 <= t_race <= winner time + in_race_pad_s",
                         "headline": "in-race ORDER precision (leads, rank, top_k, ahead_of, last; v0; "
                                     "0 <= t_race <= winner time + in_race_pad_s); next to it in-race finish "
                                     "precision and in-race trend precision with its chance level "
                                     "(lead decision 2026-11-20, fixed before any model output)",
                         "trend_disclosure": TREND_DISCLOSURE,
                         "denominator": "n, verifiable_share, by_* and sweep exclude predicate 'other' "
                                        "(n_other reported separately); by_predicate lists it"},
               "continuous_vs_official_groups_at_checkpoints": {str(t): order_agreement(truth, c)
                                                                for t, c in cos_by_tie.items()},
               "sources": {}}
    sweep_files = sweep_filenames(sorted(df.source.unique()))
    switch_rows = []
    for src, d in df.groupby("source"):
        m = {"n_claims_total": len(d), "n_excluded": int((d.v0_reason == "race_excluded").sum()),
             "post_switch_rule": switch_rule_counts(d),
             "races": int(d[d.v0_verdict != EXC].race_key.nunique()),
             "checkpoint_v0": summarize(d, "v0_verdict", "v0_reason"),
             "continuous_window": summarize(d, "cont_verdict", "cont_reason"),
             "checkpoint_v0_dedup_finish": summarize(dedup_finish(d), "v0_verdict", "v0_reason"),
             "checkpoint_v0_trend_next": summarize(d, "v0_next_verdict", "v0_next_reason"),
             "checkpoint_v0_trend_rank": summarize(d, "v0_rank_verdict", "v0_rank_reason"),
             "in_race_window": window_block(d, args.in_race_pad_s),
             "corrections_v0": corrections(d[d.v0_verdict != EXC], args.correction_window_s)}
        pr = []
        for key, g in d[d.v0_verdict != EXC].groupby("race_key"):
            n_other = int((g.predicate == OTHER).sum())
            g = g[g.predicate != OTHER]
            a, b = prec(g.v0_verdict), prec(g.cont_verdict)
            pr.append({"source": src, "race_key": key, "n_other": n_other, "n": a["n"],
                       "verifiable_v0": a["verifiable"],
                       "supported_v0": a["supported"], "contradicted_v0": a["contradicted"],
                       "precision_v0": a["precision"], "verifiable_cont": b["verifiable"],
                       "precision_cont": b["precision"]})
        m["per_race"] = pr
        st = switch_times(d, truth, args.label_lag_s)
        m["switch_times"] = {"races_with_switch": sum(r["n_switches"] > 0 for r in st),
                             "premature_switches": sum(r["n_premature_switches"] for r in st),
                             "races_first_finish_call_before_g1f": sum(r["first_finish_call_before_g1f"] for r in st)}
        switch_rows += [{"source": src, **r} for r in st]
        ii = [i for i, c in enumerate(claims) if c.get("source", "") == src]
        src_claims = [claims[i] for i in ii]
        m["chance_control"] = chance_control(src_claims, {"v0": [v0[i]["verdict"] for i in ii],
                                                          "continuous": [ct[i]["verdict"] for i in ii]},
                                             truth, cos, args)
        m = {"headline": headline_block(d, src_claims, [v0[i] for i in ii], [ct[i] for i in ii], truth, cos, args),
             **m}
        if not args.no_sweep:
            sw = sweep([c for c in src_claims if c.get("predicate") != OTHER], truth, cos_by_tie, args)
            sw.insert(0, "source", src)
            sw.to_csv(out / sweep_files[src], index=False)
            m["sweep"] = sw.drop(columns="source").to_dict("records")
        metrics["sources"][src] = m
    pd.DataFrame([r for m in metrics["sources"].values() for r in m["per_race"]]).to_csv(out / "per_race.csv", index=False)
    pd.DataFrame(switch_rows, columns=["source", "race_key", "g1f_t_race", "winner_t_race", "switch_t_race",
                                       "n_switches", "n_premature_switches", "n_tagged_claims",
                                       "first_assertive_win_t_race", "first_assertive_finish_call_t_race",
                                       "first_finish_call_before_g1f"]).to_csv(out / "switch_times.csv", index=False)

    con = df[df.v0_verdict == CON]
    if len(con):
        # spread examples over predicates and races
        con = con.sample(frac=1.0, random_state=0)
        con = con.assign(_r=con.groupby("predicate").cumcount()).sort_values(["_r", "race_key"])
        con.drop(columns="_r").head(args.n_examples).to_csv(out / "examples.csv", index=False)

    cfg = {k: v for k, v in vars(args).items()}
    cfg.update(truth_conventions="src/scoring/truth.py docstring; judge.py docstring",
               excluded_races=sorted(k for k, rt in truth.items() if rt.excluded),
               corner_dist_est={k: rt.corner_dist for k, rt in truth.items() if rt.corner_dist},
               inputs_sha256_16={p: sha(p) for p in [args.claims, str(proc / "checkpoint_timeline.csv"),
                                                      str(proc / "records/races.csv"),
                                                      str(proc / "records/checkpoints.csv"),
                                                      str(proc / "records/runners.csv")]})
    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=1, ensure_ascii=False)
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False, default=str)

    for src, m in metrics["sources"].items():
        v0s, w = m["checkpoint_v0"], m["in_race_window"]
        run, ded = v0s["by_phase"].get("running", {}), m["checkpoint_v0_dedup_finish"]
        f = lambda x: f"{x.get('supported')}/{x.get('verifiable')} = {x.get('precision')}"
        h = m["headline"]
        sens = h["sensitivity"]
        print(f"{src} HEADLINE in-race order precision (v0, order claims 0 <= t < winner time; {SCORER_VERSION}) "
              f"{f(h['order'])} | in-race finish {f(h['finish'])} | in-race trend {f(h['trend'])} "
              f"(chance {h['trend_chance']})")
        print(f"{src} post-finish placing calls (order claims at winner time .. +{w['pad_s']} s, not in the "
              f"headline) {f(h['post_finish_placing_calls'])} | sensitivity order incl. post-finish "
              f"{f(h['sensitivity']['order_incl_post_finish'])}")
        pf = h["premature_finish_calls"]
        pm = lambda x, tot=pf["finish_claims"]: (f"{x['n']}/{tot} ({x['correct']} correct, {x['wrong']} wrong, "
                                                 f"{x['unresolved']} unresolved)")
        print(f"{src} premature finish calls (assertive): before G1F {pm(pf['before_G1F'])} | before the official "
              f"finish {pm(pf['before_finish'])}")
        sr = h["post_switch_rule"]
        print(f"{src} post_switch rule: {sr['post_switch']} tagged | premature switch {sr['premature_switch']['n']} "
              f"(reinterpreted {sr['premature_switch']['reinterpreted']}, running-only kept "
              f"{sr['premature_switch']['running_only_kept']}) | finish call {sr['finish_call']['n']} (after-finish "
              f"guard {sr['finish_call']['after_finish_guard']}, running-only dropped "
              f"{sr['finish_call']['running_only_dropped']}, no switch time {sr['finish_call']['no_switch_time']}) | "
              f"not scored race {sr['not_scored_race']}")
        print(f"{src} sensitivity: order excl. post_switch claims ({sens['n_order_post_switch']} in the window) "
              f"{f(sens['order_excl_post_switch'])}")
        print(f"{src} sensitivity: order strict (no tie groups) {f(sens['order_strict_no_ties'])} | order excl. "
              f"align_ok=false races {', '.join(sens['align_not_ok_races'])} {f(sens['order_excl_align_not_ok'])}")
        print(f"{src} also: in-running v0 {f(run)} | overall {f(v0s)} | dedup {f(ded)} | "
              f"in-race all {f(w['checkpoint_v0']['all'])}")
        print(f"{src} note: {TREND_DISCLOSURE}")
        for mode in ("checkpoint_v0", "checkpoint_v0_trend_next", "checkpoint_v0_trend_rank", "continuous_window"):
            s = m[mode]
            print(f"{src} {mode}: n={s['n']} verifiable={s['verifiable']} ({s['verifiable_share']}) "
                  f"precision={s['precision']} wilson={s['precision_wilson95']} race_boot={s['precision_race_boot95']}")
        print(f"{src} chance: v0={m['chance_control']['v0']['precision_mean']} "
              f"continuous={m['chance_control']['continuous']['precision_mean']}")
    print(f"continuous vs official groups (tie_s={args.tie_s}): "
          f"{metrics['continuous_vs_official_groups_at_checkpoints'][str(args.tie_s)]}")
    return df, metrics


if __name__ == "__main__":
    main()
