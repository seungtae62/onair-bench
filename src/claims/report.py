"""Claim statistics and precision / recall against a hand-checked gold set.

  uv run python -I src/claims/report.py CLAIMS.jsonl GOLD.jsonl OUT_DIR [--tol 2.5]
Writes OUT_DIR/stats<tag>.json, OUT_DIR/gold_eval<tag>.json and OUT_DIR/gold_errors<tag>.txt.
"""
import argparse
import collections
import json
from pathlib import Path

PREDS = ["leads", "rank", "top_k", "ahead_of", "last", "gaining", "fading", "wins", "finish_rank", "lateral"]


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def stats(claims):
    by_race = collections.Counter(c["race_key"] for c in claims)
    non_other = [c for c in claims if c["predicate"] != "other"]
    out = {
        "n_claims": len(claims), "n_races": len(by_race),
        "n_claims_excl_other": len(non_other),
        "per_predicate": dict(collections.Counter(c["predicate"] for c in claims).most_common()),
        "resolver_all": dict(collections.Counter(c["resolver"] for c in claims).most_common()),
        "resolver_excl_other": dict(collections.Counter(c["resolver"] for c in non_other).most_common()),
        "unresolved_share_excl_other": round(sum(c["resolver"] == "unresolved" for c in non_other)
                                             / max(1, len(non_other)), 4),
        "hedged_excl_other": sum(c["hedge"] == "hedged" for c in non_other),
        "corrections": sum(c["correction"] for c in claims),
        "per_rule": dict(collections.Counter(c.get("rule", "?") for c in non_other).most_common()),
    }
    per_race = {}
    for rk in sorted(by_race):
        cs = [c for c in claims if c["race_key"] == rk]
        cnt = collections.Counter(c["predicate"] for c in cs)
        per_race[rk] = {"n": len(cs), "n_excl_other": len(cs) - cnt.get("other", 0), **dict(cnt)}
    vals = sorted(v["n_excl_other"] for v in per_race.values())
    out["claims_per_race_excl_other"] = {"min": vals[0], "median": vals[len(vals) // 2], "max": vals[-1],
                                         "mean": round(sum(vals) / len(vals), 2)}
    out["per_race"] = per_race
    return out


def key(c):
    obj = tuple(c["object"] or ()) if c["predicate"] == "ahead_of" else ()
    k = c["k"] if c["predicate"] in {"rank", "top_k", "finish_rank"} else None
    return (c["race_key"], c["predicate"], tuple(c["subject"]), k, obj)


def match(gold, pred, tol):
    """Greedy one-to-one matching on (race, predicate, subject, k, object) with |dt| <= tol."""
    pairs, used = [], set()
    cands = sorted(((abs(g["t_video"] - p["t_video"]), gi, pi) for gi, g in enumerate(gold)
                    for pi, p in enumerate(pred) if key(g) == key(p) and abs(g["t_video"] - p["t_video"]) <= tol))
    gdone = set()
    for dt, gi, pi in cands:
        if gi in gdone or pi in used:
            continue
        gdone.add(gi)
        used.add(pi)
        pairs.append((gi, pi))
    return pairs


def evaluate(claims, gold, tol, rule=None):
    races = sorted({g["race_key"] for g in gold})
    if rule:
        claims = [c for c in claims if c.get("rule") == rule]
    pred = [c for c in claims if c["race_key"] in races and c["predicate"] != "other"
            and c["resolver"] != "unresolved"]
    unres = [c for c in claims if c["race_key"] in races and c["predicate"] != "other"
             and c["resolver"] == "unresolved"]
    pairs = match(gold, pred, tol)
    mg = {gi for gi, _ in pairs}
    mp = {pi for _, pi in pairs}

    def pr(gsel, psel):
        gi = [i for i, g in enumerate(gold) if gsel(g) and not g.get("uncertain")]  # uncertain gold is optional
        pi = [i for i, p in enumerate(pred) if psel(p)]
        tp_r = sum(i in mg for i in gi)
        tp_p = sum(i in mp for i in pi)
        return {"n_gold": len(gi), "n_pred": len(pi), "tp": tp_p,
                "precision": round(tp_p / len(pi), 3) if pi else None,
                "recall": round(tp_r / len(gi), 3) if gi else None}

    res = {"races": races, "tol_s": tol, "n_unresolved_pred": len(unres)}
    res["all"] = pr(lambda g: True, lambda p: True)
    res["all_explicit_gold"] = pr(lambda g: not g["implicit"], lambda p: True)
    checkable = {"leads", "rank", "top_k", "ahead_of", "last", "gaining", "fading", "wins", "finish_rank"}
    res["checkable"] = pr(lambda g: g["predicate"] in checkable, lambda p: p["predicate"] in checkable)
    res["checkable_explicit_gold"] = pr(lambda g: g["predicate"] in checkable and not g["implicit"],
                                        lambda p: p["predicate"] in checkable)
    res["per_predicate"] = {q: pr(lambda g, q=q: g["predicate"] == q, lambda p, q=q: p["predicate"] == q)
                            for q in PREDS}
    res["per_predicate_explicit_gold_recall"] = {
        q: pr(lambda g, q=q: g["predicate"] == q and not g["implicit"], lambda p, q=q: p["predicate"] == q)["recall"]
        for q in PREDS}
    res["per_resolver"] = {r: pr(lambda g, r=r: g["resolver"] == r, lambda p, r=r: p["resolver"] == r)
                           for r in ["name", "pronoun", "number", "colour"]}
    agree_h = sum(gold[gi]["hedge"] == pred[pi]["hedge"] for gi, pi in pairs)
    agree_c = sum(gold[gi]["correction"] == pred[pi]["correction"] for gi, pi in pairs)
    res["matched_attribute_agreement"] = {"n": len(pairs), "hedge": agree_h, "correction": agree_c}
    lines = []
    for i, p in enumerate(pred):
        if i not in mp:
            lines.append(f"FP {p['race_key']} {p['t_video']:6.1f} {p['predicate']} {p['subject']} k={p['k']} "
                         f"obj={p['object']} [{p['rule']}] | {p['text']}")
    for i, g in enumerate(gold):
        if i not in mg:
            lines.append(f"FN {g['race_key']} {g['t_video']:6.1f} {g['predicate']} {g['subject']} k={g['k']} "
                         f"obj={g['object']} implicit={g['implicit']} | {g['text']}")
    for c in unres:
        lines.append(f"UNRES {c['race_key']} {c['t_video']:6.1f} {c['predicate']} [{c['rule']}] | {c['text']}")
    return res, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("claims")
    ap.add_argument("gold")
    ap.add_argument("out_dir")
    ap.add_argument("--tol", type=float, default=2.5)
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    ap.add_argument("--rule", default=None, help="score only predictions of this rule (e.g. list_order)")
    a = ap.parse_args()
    claims, gold = load(a.claims), load(a.gold)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st = stats(claims)
    (out / f"stats{a.tag}.json").write_text(json.dumps(st, indent=1))
    ev, lines = evaluate(claims, gold, a.tol, a.rule)
    (out / f"gold_eval{a.tag}.json").write_text(json.dumps(ev, indent=1))
    (out / f"gold_errors{a.tag}.txt").write_text("\n".join(sorted(lines)) + "\n")
    print(json.dumps({k: st[k] for k in ["n_claims", "n_claims_excl_other", "per_predicate",
                                         "resolver_excl_other", "unresolved_share_excl_other",
                                         "claims_per_race_excl_other"]}, indent=1))
    print(json.dumps({k: ev[k] for k in ["all", "all_explicit_gold", "checkable", "checkable_explicit_gold",
                                         "per_predicate", "matched_attribute_agreement",
                                         "n_unresolved_pred"]}, indent=1))


if __name__ == "__main__":
    main()
