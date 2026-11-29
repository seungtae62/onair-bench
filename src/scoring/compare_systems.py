"""Paired comparison of systems scored by metrics_v1 (notes/metrics_spec.md section 0): per headline metric, the
race-level difference system - reference with a paired race bootstrap 95% CI (10,000 resamples), a paired
sign-flip permutation p (exact over all 2^n sign patterns when 2^n <= reps, else Monte Carlo) and Holm's correction
across the systems compared with the reference (one family per metric).

Usage:
    uv run python -I -B src/scoring/compare_systems.py OUT_DIR --dirs METRICS_DIR [METRICS_DIR ...] --reference REF
        [--systems SUB ...] [--metrics COL ...] [--reps 10000]

A system is one source of a metrics_v1 output dir (per_race.csv); REF and --systems match a source exactly or as a
unique substring. Refuses when the race sets of the systems differ, when a source appears in two dirs, when a dir was
scored with a non-frozen extractor or with texts missing embedding vectors, when a dir's metrics_v1.json /
per_race.csv / facts.jsonl differ from its manifest outputs_sha256, or when the dirs differ in their scoring
signature (metrics version, parameters, embedding models, release manifest sha256, sha256 of the facts of the
compared races, per-race sheet, ambiguity-stream and Whisper-reference sha256 incl. the floor races), and dirs
embedded with the fake embedder unless --allow-fake. The human reference row (human_asr) is never a ranked
competitor: it is left out by default and, when named with --systems, reported as descriptive outside Holm. Next to
state tau-b, TTM and CIU the full-state rate, the miss rate and the silence share are reported; dirs scored before
the v1.3 TOR rename get tor* columns copied from cir*. Writes compare.json, compare.csv, manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPS = 10000
# per_race.csv column -> label; primary metrics of each group first
HEADLINE = {"ciu": "CIU (confirmed-information utterance rate, v1.3 group 1 primary; n/a races dropped pairwise)",
            "cf_precision": "confirmed-fact precision (race level)",
            "tor": "TOR (timely order-fact recall, formerly CIR)", "utility": "U", "p_assert": "P_assert (race level)",
            "ttm_median": "TTM median (s, lower is faster)", "miss_rate": "miss rate",
            "heard_top1": "heard top-1 (3b)", "heard_recall3": "heard recall@3 (3b)", "heard_fagin": "heard Fagin (3b)",
            "state_tau_b": "state tau-b, full states (3a)", "state_fagin": "state Fagin (3a)",
            "state_top1": "state top-1 (3a)", "text_dtrace": "dTRACE (group 4 primary)"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def holm(ps):
    """Holm step-down adjusted p values, same order as ps (None stays None)."""
    idx = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    out, run, m = [None] * len(ps), 0.0, len(idx)
    for j, (p, i) in enumerate(idx):
        run = max(run, min(1.0, (m - j) * p))
        out[i] = run
    return out


def paired(d, reps=REPS, seed=0):
    """Mean difference, paired race bootstrap 95% CI and two-sided sign-flip permutation p."""
    d = np.asarray(d, float)
    n = len(d)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, n, size=(reps, n))].mean(1)
    if 2 ** n <= reps:
        signs = np.array(list(product((1.0, -1.0), repeat=n)))
        p, exact = float(np.mean(np.abs((signs * d).mean(1)) >= obs - 1e-12)), True
    else:
        signs = rng.choice((1.0, -1.0), size=(reps, n))
        p, exact = float((np.sum(np.abs((signs * d).mean(1)) >= obs - 1e-12) + 1) / (reps + 1)), False
    return {"n_races": n, "diff": float(d.mean()), "ci95": [float(np.quantile(boot, 0.025)),
                                                           float(np.quantile(boot, 0.975))],
            "p_perm": p, "p_exact": exact}


def resolve(name, systems):
    if name in systems:
        return name
    hits = [s for s in systems if name in s]
    if len(hits) != 1:
        raise SystemExit(f"{name!r} matches {len(hits)} systems: {hits or sorted(systems)}")
    return hits[0]


CHECKED = ("metrics_v1.json", "per_race.csv", "facts.jsonl")  # re-hashed against the dir's manifest


def signature(d, allow_fake=False):
    """Scoring signature of one metrics_v1 dir; refuses files that differ from the dir's manifest outputs_sha256, a
    non-frozen extractor, texts without embedding vectors, and a fake embedder ('fake:' model) unless allow_fake."""
    man = json.loads((d / "manifest.json").read_text())
    outs = man.get("outputs_sha256") or {}
    bad = [f for f in CHECKED if outs.get(f) is None or sha256(d / f) != outs[f]]
    if bad:
        raise SystemExit(f"{d}: {bad} differ from (or are missing in) the manifest outputs_sha256; refusing")
    m = json.loads((d / "metrics_v1.json").read_text())
    if not (man.get("frozen_extractor") or {}).get("match"):
        raise SystemExit(f"{d}: scored with a non-frozen extractor; refusing")
    models = []
    for key in ("model", "model2"):
        st = (man.get("embeddings") or {}).get(key)
        if st and st.get("missing"):
            raise SystemExit(f"{d}: {st['missing']} texts had no {st['model']} vector; refusing")
        if st and str(st.get("model", "")).startswith("fake:") and not allow_fake:
            raise SystemExit(f"{d}: embedded with the fake embedder {st['model']} (mock only); refusing "
                             "(--allow-fake to compare mock dirs)")
        models.append(st["model"] if st else None)
    return {"metrics_version": m["metrics_version"], "params": m["params"], "embed_models": models,
            "release_manifest_sha256": (man.get("races") or {}).get("manifest_sha256")}


def facts_sha(d, races):
    """sha256 of the facts.jsonl lines of the given races (sorted), so dirs with more races still compare."""
    keep = set(races)
    rows = sorted(x for x in (Path(d) / "facts.jsonl").read_text().splitlines()
                  if x.strip() and json.loads(x)["race_key"] in keep)
    return hashlib.sha256("".join(r + "\n" for r in rows).encode()).hexdigest()


def ciu_shas(d, races):
    """Per-race sha256 of the compared races' confirmed-fact sheets, ambiguity streams (metrics_v1.json ciu_inputs)
    and Whisper similarity references (group4_reference); None when the dir was scored without them."""
    m = json.loads((Path(d) / "metrics_v1.json").read_text())
    ci, g4 = m.get("ciu_inputs") or {}, m.get("group4_reference") or {}
    pick = lambda blk, k: {r: (blk.get(k) or {}).get(r) for r in races} if blk.get(k) is not None else None
    return {"sheet_sha256": pick(ci, "sheet_sha256"), "ambiguity_stream_sha256": pick(ci, "ambiguity_stream_sha256"),
            "whisper_sha256": pick(g4, "whisper_sha256"), "whisper_floor": pick(g4, "floor")}


def load(dirs, allow_fake=False):
    """source -> (dir, per-race frame indexed by race_key); refuses dirs with different scoring signatures."""
    systems, sig = {}, {}
    for d in dirs:
        d = Path(d)
        sig[str(d)] = json.dumps(signature(d, allow_fake), sort_keys=True)
        pr = pd.read_csv(d / "per_race.csv")
        for c in [c for c in pr.columns if c.startswith("cir") and "tor" + c[3:] not in pr.columns]:
            pr["tor" + c[3:]] = pr[c]  # v1.3 names for dirs scored before the TOR rename (same values)
        for src, g in pr.groupby("source"):
            if src in systems:
                raise SystemExit(f"source {src!r} appears in two dirs")
            systems[src] = (str(d), g.set_index("race_key"))
    if len(set(sig.values())) > 1:
        raise SystemExit("dirs differ in metrics version, parameters, embedding models or release: "
                         + "; ".join(f"{d}: {v}" for d, v in sig.items()))
    return systems


COMPANION = {"state_tau_b": "state_full_rate", "ttm_median": "miss_rate", "ciu": "silence_share"}  # reported beside
DESCRIPTIVE = {"human_asr"}  # reference rows: left out by default; when named, reported outside the Holm family


def compare(systems, ref, names, metrics, reps=REPS):
    races = sorted(systems[ref][1].index)
    for s in names:
        if sorted(systems[s][1].index) != races:
            raise SystemExit(f"race sets differ: {s} {sorted(systems[s][1].index)} vs reference {ref} {races}")
    shas = {d: facts_sha(d, races) for d in {systems[s][0] for s in [ref, *names]}}
    if len(set(shas.values())) > 1:
        raise SystemExit(f"facts of the compared races differ between dirs: {shas}")
    cis = {d: json.dumps(ciu_shas(d, races), sort_keys=True) for d in shas}
    if len(set(cis.values())) > 1:
        raise SystemExit(f"confirmed-fact sheets, ambiguity streams or Whisper references of the compared races "
                         f"differ between dirs: {cis}")
    out, rows = {}, []
    for col in metrics:
        res = {}
        for s in names:
            a, b = systems[s][1], systems[ref][1]
            if col not in a or col not in b:
                res[s] = {"n_races": 0, "note": "metric not available"}
                continue
            both = [r for r in races if pd.notna(a.at[r, col]) and pd.notna(b.at[r, col])]
            if not both:
                res[s] = {"n_races": 0, "note": "no race with values for both"}
                continue
            d = [float(a.at[r, col]) - float(b.at[r, col]) for r in both]
            res[s] = {**paired(d, reps), "system_mean": float(a.loc[both, col].mean()),
                      "reference_mean": float(b.loc[both, col].mean())}
            cc = COMPANION.get(col)
            if cc:  # over all races, not only the paired ones
                res[s][f"system_{cc}"] = float(a[cc].mean()) if cc in a and a[cc].notna().any() else None
                res[s][f"reference_{cc}"] = float(b[cc].mean()) if cc in b and b[cc].notna().any() else None
        ranked = [s for s in names if s not in DESCRIPTIVE]
        adj = dict(zip(ranked, holm([res[s].get("p_perm") for s in ranked])))
        for s in names:
            res[s]["p_holm"] = adj.get(s)
            if s in DESCRIPTIVE:
                res[s]["descriptive"] = True  # the human reference: not a ranked competitor, outside Holm
            rows.append({"metric": col, "system": s, "reference": ref, "descriptive": s in DESCRIPTIVE,
                         **{k: res[s].get(k) for k in ("n_races", "system_mean", "reference_mean", "diff", "p_perm",
                                                       "p_exact", "p_holm")},
                         "companion": COMPANION.get(col),
                         "system_companion": res[s].get(f"system_{COMPANION.get(col)}"),
                         "reference_companion": res[s].get(f"reference_{COMPANION.get(col)}"),
                         "ci95_lo": (res[s].get("ci95") or [None, None])[0],
                         "ci95_hi": (res[s].get("ci95") or [None, None])[1]})
        out[col] = {"label": HEADLINE.get(col, col), "systems": res}
    return out, rows, races


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--dirs", nargs="+", required=True, help="metrics_v1 output dirs")
    ap.add_argument("--reference", required=True, help="reference system (source name or unique substring)")
    ap.add_argument("--systems", nargs="+", help="systems to compare (default: every other source)")
    ap.add_argument("--metrics", nargs="+", default=list(HEADLINE), help="per_race.csv columns")
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--allow-fake", action="store_true", help="compare dirs embedded with the fake embedder (mock)")
    args = ap.parse_args(argv)
    systems = load(args.dirs, args.allow_fake)
    ref = resolve(args.reference, systems)
    names = [resolve(s, systems) for s in args.systems] if args.systems else \
        sorted(set(systems) - {ref} - DESCRIPTIVE)  # the human row only when named (descriptive)
    names = [s for s in dict.fromkeys(names) if s != ref]
    if not names:
        raise SystemExit("no system to compare with the reference")
    res, rows, races = compare(systems, ref, names, args.metrics, args.reps)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dirs_used = sorted({systems[s][0] for s in [ref, *names]})
    doc = {"reference": ref, "systems": names, "descriptive_systems": [s for s in names if s in DESCRIPTIVE],
           "allow_fake": args.allow_fake, "races": races, "n_races": len(races), "reps": args.reps, "seed": 0,
           "signature": signature(Path(dirs_used[0]), args.allow_fake), "facts_sha256": facts_sha(dirs_used[0], races),
           "test": "paired race bootstrap CI of the mean difference (system - reference); two-sided paired sign-flip "
                   "permutation p (exact when 2^n <= reps); Holm across the ranked systems within each metric (the "
                   "human reference row, when named, is descriptive and outside the Holm family)",
           "note": "race-level values from per_race.csv (p_assert is the per-race ratio, races without verifiable "
                   "assertive claims dropped pairwise); n_races per comparison = races with values for both",
           "metrics": res}
    (out / "compare.json").write_text(json.dumps(doc, indent=1) + "\n")
    pd.DataFrame(rows).to_csv(out / "compare.csv", index=False)
    inputs = {f"{d}/{f}": sha256(Path(d) / f) for d in args.dirs
              for f in ("metrics_v1.json", "per_race.csv", "manifest.json", "facts.jsonl")}
    (out / "manifest.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "invocation": ["python", "-I", "-B", "src/scoring/compare_systems.py",
                       *(argv if argv is not None else sys.argv[1:])],
        "code_sha256": {"src/scoring/compare_systems.py": sha256(__file__)}, "inputs_sha256": inputs,
        "outputs_sha256": {f: sha256(out / f) for f in ("compare.json", "compare.csv")}}, indent=1) + "\n")
    f = lambda x, n=3: "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"
    print(f"reference {ref}; {len(races)} races; {args.reps} resamples")
    for r in rows:
        print(f"{r['metric']:<14} {r['system'][:60]:<60} n={r['n_races']} diff {f(r['diff'])} "
              f"[{f(r['ci95_lo'])}, {f(r['ci95_hi'])}] p {f(r['p_perm'])} holm {f(r['p_holm'])}"
              + (" (descriptive)" if r["descriptive"] else ""))
    return doc


if __name__ == "__main__":
    main()
