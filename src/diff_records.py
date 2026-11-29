"""Compare API214_1 tables with the page-derived tables, field by field.

Usage:
    uv run python -I src/diff_records.py [--page-dir data/processed/records]
                                         [--api-dir data/processed/records_api]
                                         [--timeline data/processed/checkpoint_timeline.csv] [--out CSV] [--strict]

Compares the races in the API races table (races_compared): joins races on race_key, runners on
(race_key, chulNo), checkpoints on (race_key, chulNo, checkpoint) and writes every mismatch (after the
documented normalisation below) to --out (default <api-dir>/diff_vs_page.csv) plus <out>.summary.json:
races_compared, sha256 of the six input tables and the timeline (src/freeze_dataset.py api_check uses
them to detect a stale summary), counts per race and table.field, and the two races that need a check:
  1-20261101-01  page furlong total 1:01.8 vs winner time 61.6 (on-screen clock froze at 1:01.8)
  1-20261108-03  video gate-to-wire ~0.6 s longer than the official times
Rows present on one side only are listed with field "(row)". Checkpoint rows that the timeline marks
duplicate_of=S1F (the page repeats the S1F values there; not scored) carry duplicate_of and are counted
separately (unscored_duplicate_by_race). A compared column missing from either side is an error.
--strict exits 1 on any mismatch.

Normalisation (format differences only, values are never rounded beyond 0.1 s / 0.01):
  numbers compared as numbers; '', '-', 0 for rating/jkAllowance/ordBigo/diffUnit/gear = empty;
  age '3세' == '3'; wgBudam '*52.5' == '52.5' (marker in API wgBudamBigo); name_origin '한' == '한국' (page value is a prefix of the API value);
  ordBigo 'unplaced:주행중지' == '주행중지'; jkAllowance compared as absolute kg;
  age_sex_cond '2세 성별오픈' == '2세' (API value is the first token of the page value);
  whitespace inside gear/names removed.
"""

import argparse
import hashlib
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "data/processed/records")
API = os.path.join(ROOT, "data/processed/records_api")
TIMELINE = os.path.join(ROOT, "data/processed/checkpoint_timeline.csv")
TABLES = ("races", "runners", "checkpoints")
WATCH = {"1-20261101-01": "furlong total 1:01.8 vs winner time 61.6", "1-20261108-03": "video ~0.6 s longer"}

NUM = {"rcDist", "n_runners", "ilsu", "ord", "chulNo", "wgBudam", "rating", "winOdds", "plcOdds", "rcTime",
       "acc_time_s"}
FIELDS = {
    "races": (["race_key"], ["ilsu", "weather", "track", "rank", "rcDist", "budam", "race_kind", "rating_band",
                             "age_sex_cond", "n_runners"]),
    "runners": (["race_key", "chulNo"], ["ord", "ordBigo", "hrName", "hrNo", "name_origin", "sex", "age", "wgBudam",
                                         "rating", "jkName", "jkAllowance", "jkNo", "trName", "trNo", "owName", "owNo",
                                         "diffUnit", "wgHr", "winOdds", "plcOdds", "gear", "rcTime"]),
    "checkpoints": (["race_key", "chulNo", "checkpoint"], ["rank", "acc_time_s"]),
}
EMPTY_IF_ZERO = {"rating", "jkAllowance", "ordBigo", "diffUnit", "gear", "rank", "acc_time_s", "ord", "rcTime"}


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _rel(path):
    a = os.path.abspath(path)
    return os.path.relpath(a, ROOT) if a.startswith(ROOT + os.sep) else a


def _read(d, table):
    return pd.read_csv(os.path.join(d, f"{table}.csv"), dtype=str, keep_default_na=False)


def input_paths(page_dir, api_dir, timeline=TIMELINE):
    """Summary input role -> path (page_races .. api_checkpoints, timeline)."""
    return {**{f"{side}_{t}": os.path.join(d, f"{t}.csv") for side, d in (("page", page_dir), ("api", api_dir))
               for t in TABLES}, "timeline": timeline}


def races_compared(api_dir):
    return sorted(set(_read(api_dir, "races").race_key))


def duplicates(timeline):
    """(race_key, checkpoint) -> duplicate_of for the timeline rows that repeat another checkpoint (not scored)."""
    tl = pd.read_csv(timeline, dtype=str, keep_default_na=False)
    return {(r.race_key, r.checkpoint): r.duplicate_of for r in tl.itertuples() if r.duplicate_of}


def _s(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    return str(v).strip()


def _f(v):
    try:
        return float(v)
    except ValueError:
        return None


def equal(table, field, page, api):
    """-> (equal, rule) after normalisation; rule names a non-exact match."""
    p, a = _s(page), _s(api)
    if field in EMPTY_IF_ZERO:
        p = "" if p in ("-", "0", "0.0") else p
        a = "" if a in ("-", "0", "0.0") else a
    if p == a:
        return True, ""
    if not p or not a:
        return False, ""
    if field == "wgBudam" and p.startswith("*"):  # page marks the weight, API has it in wgBudamBigo
        fp, fa = _f(p[1:]), _f(a)
        return fp is not None and fa is not None and abs(fp - fa) < 1e-9, "budam_mark"
    if field == "age":
        return p.rstrip("세") == a.rstrip("세"), "age_suffix"
    if field == "name_origin":
        return a.startswith(p) or p.startswith(a), "origin_prefix"
    if field == "ordBigo":
        return p.removeprefix("unplaced:") == a, "unplaced_prefix"
    if field == "jkAllowance":
        fp, fa = _f(p), _f(a)
        return fp is not None and fa is not None and abs(abs(fp) - abs(fa)) < 1e-9, "abs_kg"
    if field == "age_sex_cond":
        return p.split()[0] == a, "first_token"
    if field in ("gear", "hrName", "jkName", "trName", "owName", "weather", "track", "race_kind"):
        return p.replace(" ", "") == a.replace(" ", ""), "whitespace"
    if field in NUM or (table == "checkpoints" and field == "rank"):
        fp, fa = _f(p), _f(a)
        tol = 1e-6 if field in ("rank", "ord", "chulNo", "rcDist", "n_runners", "ilsu") else 0.005
        return fp is not None and fa is not None and abs(fp - fa) <= tol, "numeric"
    return False, ""


def compare(page_dir, api_dir, timeline=TIMELINE):
    rows = []
    races = set(races_compared(api_dir))  # races the API was fetched for
    dup = duplicates(timeline)
    for table, (keys, fields) in FIELDS.items():
        pg, ap = _read(page_dir, table), _read(api_dir, table)
        for side, df in (("page", pg), ("api", ap)):
            missing = [c for c in keys + fields if c not in df.columns]
            if missing:
                raise ValueError(f"{side} {table}.csv lacks compared columns {missing}")
        pg = pg[pg.race_key.isin(races)].copy()
        for df in (pg, ap):
            if "chulNo" in df:
                df["chulNo"] = df.chulNo.astype(int).astype(str)
        m = pg.merge(ap, on=keys, how="outer", suffixes=("_page", "_api"), indicator=True)
        for _, r in m.iterrows():
            key = {k: r[k] for k in keys}
            cp = key.get("checkpoint", "")
            base = {"table": table, "race_key": r["race_key"], "chulNo": key.get("chulNo", ""), "checkpoint": cp,
                    "duplicate_of": dup.get((r["race_key"], cp), "") if cp else ""}
            if r["_merge"] != "both":
                rows.append({**base, "field": "(row)", "page": "present" if r["_merge"] == "left_only" else "",
                             "api": "present" if r["_merge"] == "right_only" else "", "rule": "missing"})
                continue
            for f in fields:
                pv, av = r[f"{f}_page"], r[f"{f}_api"]
                ok, rule = equal(table, f, pv, av)
                if not ok:
                    rows.append({**base, "field": f, "page": _s(pv), "api": _s(av), "rule": rule})
    return pd.DataFrame(rows, columns=["table", "race_key", "chulNo", "checkpoint", "duplicate_of", "field", "page",
                                       "api", "rule"])


def by_race(diff):
    """race_key -> {"table.field": n}."""
    out = {}
    for (k, t, f), n in diff.groupby(["race_key", "table", "field"]).size().items():
        out.setdefault(k, {})[f"{t}.{f}"] = int(n)
    return out


def watch_report(page_dir, api_dir, timeline=TIMELINE):
    out = {}
    pr = pd.read_csv(os.path.join(page_dir, "races.csv"), dtype=str, keep_default_na=False).set_index("race_key")
    pu = pd.read_csv(os.path.join(page_dir, "runners.csv"), dtype=str, keep_default_na=False)
    pc = pd.read_csv(os.path.join(page_dir, "checkpoints.csv"), dtype=str, keep_default_na=False)
    au = pd.read_csv(os.path.join(api_dir, "runners.csv"), dtype=str, keep_default_na=False)
    ac = pd.read_csv(os.path.join(api_dir, "checkpoints.csv"), dtype=str, keep_default_na=False)
    tl = pd.read_csv(timeline, dtype=str, keep_default_na=False) if os.path.exists(timeline) else None
    for k, why in WATCH.items():
        if k not in set(au.race_key):
            out[k] = {"why": why, "status": "not fetched"}
            continue
        win_p = pu[(pu.race_key == k) & (pu.ord == "1")]
        win_a = au[(au.race_key == k) & (au.ord == "1")]
        furl = pr.loc[k, "furlong_acc"].split()[-1] if k in pr.index and pr.loc[k, "furlong_acc"] else ""
        rec = {"why": why,
               "page_winner": win_p[["chulNo", "rcTime"]].to_dict("records"),
               "api_winner": win_a[["chulNo", "rcTime"]].to_dict("records"),
               "page_furlong_total": furl,
               "clock_final": tl[tl.race_key == k].clock_final.iloc[0] if tl is not None and (tl.race_key == k).any() else ""}
        j = pc[pc.race_key == k].merge(ac[ac.race_key == k], on=["race_key", "chulNo", "checkpoint"],
                                       suffixes=("_page", "_api"))
        tp = pd.to_numeric(j.acc_time_s_page, errors="coerce")
        ta = pd.to_numeric(j.acc_time_s_api, errors="coerce")
        d = (ta - tp).dropna()
        rec["time_diff_api_minus_page_s"] = {"n": int(d.size), "max_abs": round(float(d.abs().max()), 3) if d.size else None,
                                             "mean": round(float(d.mean()), 3) if d.size else None}
        lead = j[j.rank_page == "1"][["checkpoint", "chulNo", "acc_time_s_page", "acc_time_s_api", "rank_api"]]
        rec["leader_times"] = lead.to_dict("records")
        out[k] = rec
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--page-dir", default=PAGE)
    ap.add_argument("--api-dir", default=API)
    ap.add_argument("--timeline", default=TIMELINE, help="checkpoint_timeline.csv (duplicate_of tags)")
    ap.add_argument("--out")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.api_dir, "diff_vs_page.csv")
    if not os.path.exists(os.path.join(a.api_dir, "races.csv")):
        sys.exit(f"no API tables in {a.api_dir}; run src/kra_api.py fetch + parse first")
    inputs = {role: {"path": _rel(p), "sha256": sha256_file(p)}
              for role, p in input_paths(a.page_dir, a.api_dir, a.timeline).items()}
    diff = compare(a.page_dir, a.api_dir, a.timeline)
    diff.to_csv(out, index=False)
    dup = diff.duplicate_of != ""
    summary = {
        "summary_version": 2,
        "races_compared": races_compared(a.api_dir),
        "inputs": inputs,
        "n_mismatches": int(len(diff)),
        "n_unscored_duplicate": int(dup.sum()),
        "by_table_field": {f"{t}.{f}": int(n) for (t, f), n in diff.groupby(["table", "field"]).size().items()},
        "races_with_mismatch": sorted(diff.race_key.unique().tolist()),
        "mismatches_by_race": by_race(diff[~dup]),
        "unscored_duplicate_by_race": by_race(diff[dup]),
        "watch": watch_report(a.page_dir, a.api_dir, a.timeline),
    }
    with open(out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("watch", "inputs", "races_compared",
                                                                       "mismatches_by_race")},
                     indent=1, ensure_ascii=False))
    print(f"races compared: {len(summary['races_compared'])}")
    for k, v in summary["watch"].items():
        print(k, json.dumps(v, ensure_ascii=False, default=str))
    print(f"mismatches -> {out}")
    return 1 if a.strict and len(diff) else 0


if __name__ == "__main__":
    sys.exit(main())
