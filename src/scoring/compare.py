"""Compare two scored runs of the same source (e.g. claims before / after an extractor fix).

Usage:
    uv run python -I src/scoring/compare.py PRE_RUN_DIR POST_RUN_DIR OUT_DIR [--key race_key,source,text,subject]
        [--tol-s 5]

Claims are matched in two stages: first on --key plus (predicate, k, object, rule), then the rest on
--key alone (default race_key,source,t_video,subject). Within a key, claims are paired greedily by the
nearest t_video (|dt| <= tol_s, each claim used once); a claim left on one side counts as removed /
added. Use a key without t_video when the claim time convention changed. Writes OUT_DIR/compare.json (headline blocks side by side, transition counts) and
OUT_DIR/changes.csv (every claim whose predicate, k, object, rule or v0 verdict differs), and
OUT_DIR/change_counts.csv (grouped by pre / post rule, predicate and verdict).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

COLS = ["claim_id", "t_video", "predicate", "k", "object", "rule", "hedge", "text", "v0_verdict", "v0_reason",
        "cont_verdict"]


SIG = ["predicate", "k", "object", "rule"]


def load(run):
    v = pd.read_csv(Path(run) / "verdicts.csv", dtype={"subject": str, "object": str})
    v = v[v.v0_verdict != "excluded"].copy()
    v["subject"] = v.subject.fillna("")
    v["_sig"] = v[SIG].astype("string").fillna("").agg("|".join, axis=1)
    return v.sort_values(["race_key", "t_video"]).reset_index(drop=True), json.load(open(Path(run) / "metrics.json"))


def _pair(pre, post, on, cols, tol_s):
    """Pair rows with equal `on`, nearest t_video first (|dt| <= tol_s), each row at most once."""
    a, b = pre.reset_index(drop=True), post.reset_index(drop=True)
    ca, cb = a[on].assign(_t=a.t_video, _ia=a.index), b[on].assign(_t=b.t_video, _ib=b.index)
    cand = ca.merge(cb, on=on, suffixes=("_a", "_b"))
    cand["_dt"] = (cand._t_b - cand._t_a).abs()
    cand = cand[cand._dt <= tol_s + 1e-9].sort_values(["_dt", "_ia", "_ib"])
    used_a, used_b, pairs = set(), set(), []
    for ia, ib in zip(cand._ia, cand._ib):
        if ia not in used_a and ib not in used_b:
            used_a.add(ia)
            used_b.add(ib)
            pairs.append((ia, ib))
    ia, ib = [x for x, _ in pairs], [y for _, y in pairs]
    ra, rb = [i for i in a.index if i not in used_a], [i for i in b.index if i not in used_b]
    part = lambda df, idx, sfx: df.loc[idx, cols].add_suffix(sfx).reset_index(drop=True)
    both = pd.concat([a.loc[ia, on].reset_index(drop=True), part(a, ia, "_pre"), part(b, ib, "_post")], axis=1)
    left = pd.concat([a.loc[ra, on].reset_index(drop=True), part(a, ra, "_pre")], axis=1)
    right = pd.concat([b.loc[rb, on].reset_index(drop=True), part(b, rb, "_post")], axis=1)
    return pd.concat([both.assign(_merge="both"), left.assign(_merge="left_only"), right.assign(_merge="right_only")],
                     ignore_index=True)


def headline(m):
    out = {}
    for src, s in m["sources"].items():
        v0 = s["checkpoint_v0"]
        pick = lambda x: {k: x.get(k) for k in ("supported", "verifiable", "precision")}
        h = s.get("headline")
        out[src] = {"headline": {k: pick(h[k]) for k in ("order", "finish", "trend")} | {"trend_chance": h["trend_chance"]}
                    if h else None,
                    "in_running_v0": pick(v0["by_phase"].get("running", {})), "overall_v0": pick(v0),
                    "dedup_v0": pick(s["checkpoint_v0_dedup_finish"]),
                    "in_race_window_v0": {k: pick(x) for k, x in s["in_race_window"]["checkpoint_v0"].items()}
                    if "in_race_window" in s else None,
                    "by_predicate_v0": {p: pick(x) for p, x in v0["by_predicate"].items()},
                    "n": v0["n"], "n_other": v0.get("n_other")}
    return out


def main(pre_dir, post_dir, out_dir, key=("race_key", "source", "t_video", "subject"), tol_s=5.0):
    key = list(key)
    cols = [c for c in COLS if c not in key]
    pre, mpre = load(pre_dir)
    post, mpost = load(post_dir)
    pre["_i"], post["_i"] = range(len(pre)), range(len(post))
    s1 = _pair(pre, post, key + ["_sig"], cols + ["_i"], tol_s)
    both = s1[s1._merge == "both"]
    rest_pre = pre[~pre._i.isin(both._i_pre)]
    rest_post = post[~post._i.isin(both._i_post)]
    s2 = _pair(rest_pre, rest_post, key, cols + ["_i"], tol_s)
    j = pd.concat([both.drop(columns=["_sig"]), s2], ignore_index=True)
    j["change"] = j["_merge"].map({"left_only": "removed", "right_only": "added", "both": "kept"})
    same = lambda a, b: (j[a].astype("string").fillna("") == j[b].astype("string").fillna(""))
    kept = j.change == "kept"
    diff = ~(same("predicate_pre", "predicate_post") & same("k_pre", "k_post") & same("object_pre", "object_post")
             & same("rule_pre", "rule_post"))
    j.loc[kept & diff, "change"] = "modified"
    j.loc[kept & ~diff & ~same("v0_verdict_pre", "v0_verdict_post"), "change"] = "verdict_only"
    ch = j[j.change != "kept"].drop(columns=["_merge", "_i_pre", "_i_post"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ch.sort_values(key).to_csv(out / "changes.csv", index=False)
    grp = ["change", "rule_pre", "rule_post", "predicate_pre", "predicate_post", "v0_verdict_pre", "v0_verdict_post"]
    counts = ch.fillna({c: "" for c in grp}).groupby(grp).size().rename("n").reset_index()
    counts.to_csv(out / "change_counts.csv", index=False)
    trans = ch.fillna({"v0_verdict_pre": "-", "v0_verdict_post": "-"}).groupby(
        ["v0_verdict_pre", "v0_verdict_post"]).size()
    if "t_video_pre" in j:
        dt = (j.t_video_post - j.t_video_pre)[j.change != "removed"].dropna()
        t_shift = {"n_matched": len(dt), "n_shifted": int((dt.abs() > 1e-6).sum()),
                   "median_s": round(float(dt.median()), 3) if len(dt) else None,
                   "min_s": round(float(dt.min()), 3) if len(dt) else None,
                   "max_s": round(float(dt.max()), 3) if len(dt) else None}
    else:
        t_shift = None
    # hedge changes on matched claims are counted separately (they do not change the change type)
    hb = j[j._merge == "both"]
    hc = hb[~(hb.hedge_pre.astype("string").fillna("") == hb.hedge_post.astype("string").fillna(""))]
    hedge = {"n": len(hc), "transitions": {f"{a} -> {b}": int(n) for (a, b), n in
                                           hc.groupby(["hedge_pre", "hedge_post"]).size().items()},
             "verifiable_v0_post": int(hc.v0_verdict_post.isin(["supported", "contradicted"]).sum())}
    res = {"pre": str(pre_dir), "post": str(post_dir), "key": key, "tol_s": tol_s, "t_video_shift": t_shift,
           "hedge_changes": hedge,
           "headline_pre": headline(mpre), "headline_post": headline(mpost),
           "n_kept_unchanged": int((j.change == "kept").sum()),
           "change_types": ch.change.value_counts().to_dict(),
           "v0_transitions": {f"{a} -> {b}": int(n) for (a, b), n in trans.items()}}
    with open(out / "compare.json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("key", "t_video_shift", "hedge_changes", "n_kept_unchanged", "change_types",
                                          "v0_transitions")}, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pre_dir")
    ap.add_argument("post_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--key", default="race_key,source,t_video,subject")
    ap.add_argument("--tol-s", type=float, default=5.0)
    a = ap.parse_args()
    main(a.pre_dir, a.post_dir, a.out_dir, a.key.split(","), a.tol_s)
