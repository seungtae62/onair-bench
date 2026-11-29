"""Build the confirmed-information sheets (data/interim/sheets/<race_key>.json) for the eval races.

Usage:
    uv run python -I src/confirmed/build_sheets.py --local [--run-dir results/<YYYYMMDD-HHMM>-sheets-local]
    uv run python -I src/confirmed/build_sheets.py --api [--months 36] [--dry-run | --offline] [--force]
    (from src/ without -I also: python -m confirmed.build_sheets ...; -I drops the cwd, so the module form needs it)

--local: card lines from the saved KRA result pages (status card; weather/going post; trainer runners calc, once
per trainer with >= 2 runners).
Computed lines (career, form, wins in the last year) need history the local data does not hold; they are skipped.
--api: the same card lines + API26_2 / API214_1 lines. Fetches API26_2 per race day, API4_3 per race and API214_1 by
month (--months >= 1 before 2026-11-01 plus the race months; meets fixed in kra_more_api.HISTORY_MEETS) into
data/raw/records/<api>/, then builds. It refuses a race whose card differs from the release or from the race's own
API214_1 rows (ids per saddle number). API26_2 career counts stay unused until its field names are confirmed
(kra_more_api.CONFIRMED). Without DATA_GO_KR_SERVICE_KEY it refuses (exit 2) before any request. --dry-run
prints the plan (no key, no network); --offline builds from saved responses only. API26_2 / API4_3 field names
are unconfirmed: the run prints a field report per API (kra_more_api.field_report) to check against the first real
response.
Writes every sheet only when all races build and validate; bytes are deterministic (same inputs -> same files).
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import urllib.parse
from collections import Counter

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)  # -I drops the script dir; src/ holds dataset, kra_api and this package

from confirmed import local_sources, sheet  # noqa: E402
from confirmed.facts import card_facts, computed_facts  # noqa: E402

ROOT = os.path.dirname(SRC)
OUT = os.path.join(ROOT, "data/interim/sheets")
HISTORY_END = "20261101"  # history months are counted back from the first eval race day
HISTORY_MONTHS = 36  # covers the whole career of Korean-bred runners aged <= 4 in Nov 2026 (draft default)
LOCAL_MISSING = {  # fact -> why the local build skips it
    "horse.career": "needs API26_2 or a full API214_1 history; the local pages hold only 2026-11-01..15",
    "horse.wins_1y": "needs 12 months of results before the race (API214_1 history)",
    "horse.debut": "needs the career start count (API26_2) or a full history",
    "horse.layoff": "needs the previous start date (API214_1 history)",
    "horse.last_finish": "needs the previous start (API214_1 history)",
    "horse.distance_record": "needs the full career at this distance (API214_1 history)",
    "jockey.career_wins": "API27_1 totals are as of the query day (leak for past races); no dated source approved",
    "jockey.wins_1y": "needs 12 months of results (API214_1 history)",
    "jockey.with_horse": "needs the horse's full career (API214_1 history)",
    "trainer.career_wins": "API27_1 totals are as of the query day (leak for past races); no dated source approved",
    "trainer.wins_1y": "needs 12 months of results (API214_1 history)",
}


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


class Log:
    def __init__(self):
        self.lines = []

    def __call__(self, *parts, err=False):
        msg = " ".join(str(p) for p in parts)
        self.lines.append(msg)
        print(msg, file=sys.stderr if err else sys.stdout, flush=True)


def eval_races(split="eval"):
    import dataset
    return dataset.load_races(split)


def release_problems(card, race):
    """Card field vs the frozen release field: same saddle numbers, horse ids and English names."""
    out = []
    rel = {r.chulNo: r for r in race.runners}
    got = {r["no"]: r for r in card["runners"]}
    if set(rel) != set(got) or race.n_runners != len(got):
        out.append(f"runners {sorted(got)} != release {sorted(rel)}")
    for n in set(rel) & set(got):
        if rel[n].hrNo != got[n]["hrNo"] or local_sources.proper(rel[n].hrNameEn) != got[n]["horse"]:
            out.append(f"runner {n}: {got[n]['hrNo']} {got[n]['horse']} != release {rel[n].hrNo} {rel[n].hrNameEn}")
    return out


def finish(sheets, races, out_dir, log):
    """Validate every sheet against the release field, then write all (or none). Returns {race_key: sha256}."""
    bad = []
    release = {r.race_key: {u.chulNo for u in r.runners} for r in races}
    for k, (sh, runners) in sheets.items():
        if runners != release.get(k):
            bad.append(f"{k}: card field {sorted(runners)} != release {sorted(release.get(k) or [])}")
        bad += [f"{k}: {p}" for p in sheet.validate(sh, release.get(k))]
    if bad:
        for b in bad[:30]:
            log("INVALID", b, err=True)
        raise SystemExit(f"{len(bad)} validation problem(s); no sheet written")
    os.makedirs(out_dir, exist_ok=True)
    shas, n_changed = {}, 0
    for k, (sh, _) in sorted(sheets.items()):
        data = sheet.dumps(sh)
        path = os.path.join(out_dir, f"{k}.json")
        old = read_bytes(path) if os.path.exists(path) else None
        if old != data:
            with open(path + ".tmp", "wb") as f:
                f.write(data)
            os.replace(path + ".tmp", path)
            n_changed += 1
        shas[k] = hashlib.sha256(data).hexdigest()
    log(f"sheets: {len(sheets)} in {os.path.relpath(out_dir, ROOT)} ({n_changed} written, "
        f"{len(sheets) - n_changed} unchanged)")
    return shas


def summary(sheets):
    """Counts for metrics.json: facts per race, usable share, per-field coverage (race lines over races, horse and
    jockey lines over runners, trainer lines over distinct trainers per race), status and source counts."""
    per_race = [len(sh["facts"]) for sh, _ in sheets.values()]
    facts = [f for sh, _ in sheets.values() for f in sh["facts"]]
    n_runners = sum(len(rs) for _, rs in sheets.values())
    n_trainers = sum(len({f["value"] for f in sh["facts"] if f["id"].endswith(".trainer")}) for sh, _ in
                     sheets.values())
    by_field = {}
    for f in facts:
        t = f["subject"]["type"]
        key = f"race.{f['field']}" if t == "race" else f"{t}.N.{f['field']}"
        e = by_field.setdefault(key, {"facts": 0, "usable": 0, "words": [], "sources": set()})
        e["facts"] += 1
        e["sources"].add(f["source"])
        e["usable"] += f["usable"]
        e["words"].append(f["words"])
    cov = {}
    for key, e in sorted(by_field.items()):
        denom = len(sheets) if key.startswith("race.") else n_trainers if key.startswith("trainer.") else n_runners
        cov[key] = {"facts": e["facts"], "of": denom, "coverage": round(e["facts"] / denom, 4),
                    "usable_share": round(e["usable"] / e["facts"], 4),
                    "words_min": min(e["words"]), "words_max": max(e["words"]), "sources": sorted(e["sources"])}
    return {"races": len(sheets), "runners": n_runners, "trainers": n_trainers, "facts": len(facts),
            "facts_per_race": {"min": min(per_race), "median": statistics.median(per_race), "max": max(per_race)},
            "usable": sum(f["usable"] for f in facts), "usable_share": round(sum(f["usable"] for f in facts) /
                                                                             len(facts), 4),
            "status": dict(Counter(f["status"] for f in facts)), "source": dict(Counter(f["source"] for f in facts)),
            "fields": cov}


def inventory(races, cov):
    """Field -> source -> coverage over the races: fact fields (from the sheets) and pre-race fields kept out."""
    runners = [u for r in races for u in r.runners]
    n, nr = len(runners), len(races)

    def share(k, of):
        return f"{k}/{of} ({100 * k / of:.0f}%)"

    rows = [(k, "fact", v["of"] and share(v["facts"], v["of"])) for k, v in cov.items()]
    extra = [
        ("post time", "kra_en_html / kra_html header", share(sum(bool(r.race_fields["post_time"]) for r in races), nr),
         "pre-race; not in the fact list"),
        ("weight rule (handicap / special weight)", "kra_en_html header / kra_html budam",
         share(sum(bool(r.race_fields["budam"]) for r in races), nr), "pre-race; not in the fact list"),
        ("age / sex condition", "kra_html age_sex_cond", share(sum(bool(r.race_fields["age_sex_cond"])
                                                                   for r in races), nr),
         "pre-race; not in the fact list"),
        ("rating band", "kra_html rating_band", share(sum(bool(r.race_fields["rating_band"]) for r in races), nr),
         "pre-race; not in the fact list"),
        ("race name (Korean)", "kra_html race_kind",
         share(sum(r.race_fields["race_kind"] != "일반" for r in races), nr),
         "stakes only; English name only on the English page"),
        ("apprentice allowance", "kra_html jkAllowance / English jockey prefix",
         share(sum(u.jkAllowance is not None for u in runners), n), "pre-race; not in the fact list"),
        ("gear", "kra_en_html Gear / kra_html", share(sum(bool(u.gear) for u in runners), n),
         "pre-race; excluded by the spec (not a one-sentence fact)"),
        ("body weight", "kra_en_html HorseWeight", share(sum(bool(u.wgHr) for u in runners), n),
         "race-day weigh-in before the race; not in the fact list"),
        ("owner", "kra_en_html / kra_html", share(sum(bool(u.owName) for u in runners), n),
         "excluded by the definition (not a participant)"),
        ("sire / dam", "kra_en_html Winner row", share(nr, nr) + " (winner only)", "post-race (names the winner)"),
        ("odds, finish, margin, times, sections", "both pages", "-", "post-race / excluded"),
    ]
    md = ["| field | kind | source | coverage (52 eval races) | note |", "|---|---|---|---|---|"]
    notes = {"horse.N.age_sex": "sex from the Korean race record, age from both pages",
             "race.weather": "status post", "race.track": "status post",
             "trainer.N.runners_here": "status calc; once per trainer, only with >= 2 runners (of: trainers)",
             "horse.N.rating": "blank for unrated runners", "race.name": "English name on the page (stakes only)"}
    for k, kind, c in rows:
        md.append(f"| {k} | fact | {', '.join(cov[k]['sources'])} | {c} | {notes.get(k, '')} |")
    for k, why in LOCAL_MISSING.items():
        md.append(f"| {k.replace('.', '.N.', 1) if not k.startswith('race') else k} | fact | API (see note) | "
                  f"0 (local) | {why} |")
    for name, src, c, note in extra:
        md.append(f"| {name} | not used | {src} | {c} | {note} |")
    return "\n".join(md) + "\n"


def build_local(races, log):
    sheets, changes, names_kr, sex_diff = {}, 0, [], []
    for race in races:
        card, built_from, info = local_sources.load_card(race.race_key)
        bad = release_problems(card, race)
        if bad:
            raise SystemExit(f"{race.race_key}: card differs from the release: {bad[:5]}")
        changes += info["jockey_changes"]
        sex_diff += [f"{race.race_key} gate {g}: English {en} vs race record {kr}"
                     for g, en, kr in info["sex_differences"]]
        if info["race_name_kr"] not in ("", "일반") and not card["race_name"]:
            names_kr.append(f"{race.race_key} {info['race_name_kr']}")
        sh = sheet.assemble(race.race_key, built_from, card_facts(card))
        sheets[race.race_key] = (sh, {r["no"] for r in card["runners"]})
    log(f"jockey changes on the Korean pages: {changes} (all applied in the cards)")
    for x in names_kr:
        log(f"race name only in Korean (no English name on the page; race.name skipped): {x}")
    for x in sex_diff:
        log(f"sex differs between pages (sheet uses the Korean race record): {x}")
    return sheets, {"jockey_changes_applied": changes, "race_name_korean_only": names_kr,
                    "sex_differences_en_vs_record": sex_diff}


def _digest(paths):
    """sha256 of one file, or of the sorted 'relpath sha256' lines when a source has several files."""
    hs = sorted((os.path.relpath(p, ROOT), hashlib.sha256(read_bytes(p)).hexdigest()) for p in paths)
    return hs[0][1] if len(hs) == 1 else hashlib.sha256("\n".join(f"{a} {b}" for a, b in hs).encode()).hexdigest()


def race_rows_problems(card, history):
    """The race's own API214_1 rows (meet 1, its date and number) vs the card: same saddle numbers with the same
    horse, jockey and trainer ids. History joins by these ids, so any difference stops the build."""
    _, d, rc_no = card["race_key"].split("-")
    got = {h["chulNo"]: (h["hrNo"], h["jkNo"], h["trNo"]) for h in history
           if h["rcDate"] == d and h["meet"] == 1 and h["rcNo"] == int(rc_no)}
    want = {r["no"]: (r["hrNo"], r["jkNo"], r["trNo"]) for r in card["runners"]}
    if not got:
        return ["no API214_1 rows for the race itself"]
    return [f"gate {n}: API214_1 {got.get(n)} != card {want.get(n)}" for n in sorted(set(got) | set(want))
            if got.get(n) != want.get(n)]


def build_api(races, a, log, raw=None):
    import kra_api
    from confirmed import kra_more_api as K
    raw = raw or K.RAW
    keys = [r.race_key for r in races]
    months = K.months_before(HISTORY_END, a.months)
    planned = K.plan(keys, months)
    log(f"plan: {len(planned)} requests (API26_2 {sum(p[0] == 'API26_2' for p in planned)}, API4_3 "
        f"{sum(p[0] == 'API4_3' for p in planned)}, API214_1 months {sum(p[0] == 'API214_1' for p in planned)}); "
        f"history {months[0]}..{months[-1]} + race months, meets {' '.join(K.HISTORY_MEETS)} (4 = probe)")
    if a.dry_run:
        for api, name, params_of in planned:
            q = urllib.parse.urlencode(params_of(1))
            log(f"  {api} {name}: GET {K.APIS[api]['url']}?{q}&{K.APIS[api]['key_param']}=*** -> "
                f"{os.path.relpath(K.page_path(api, name, 1, raw), ROOT)}")
        log("dry run: no request sent")
        return None, {}
    if not a.offline:
        if not kra_api.load_key():
            log(f"{kra_api.KEY_ENV} is not set (environment or ~/.env); --api refuses: nothing fetched, "
                f"no sheet written", err=True)
            raise SystemExit(2)
        n_new, n_skip, failed = K.fetch(planned, raw=raw, force=a.force)
        log(f"pages fetched={n_new} skipped(existing)={n_skip} failed={len(failed)}")
        for f in failed:
            log("  FAILED", *f, err=True)
        if failed:
            raise SystemExit(1)
    history, hist_paths, seen, reports, empty = [], [], set(), {}, []
    for api, name, _ in planned:
        if api != "API214_1":
            continue
        items, _ = K.load_pages(api, name, raw)
        if items:
            reports.setdefault(api, K.field_report(api, items))
        hist_paths += K.page_files(api, name, raw)
        rows = K.history_rows(items)
        if not rows and name.split("-")[0] != "4":  # meets 1 and 3 race every month: an empty month is a gap
            empty.append(name)
        for h in rows:
            k = (h["rcDate"], h["meet"], h["rcNo"], h["chulNo"])
            if k not in seen:
                seen.add(k)
                history.append(h)
    if empty:
        log(f"REFUSED: API214_1 returned no rows for {len(empty)} meet-month(s) of meets 1/3: {empty[:12]} "
            f"(no-data must not drop a month; only Yeongcheon, meet 4, may be empty)", err=True)
        raise SystemExit(f"{len(empty)} empty history month(s) for meets 1/3; no sheet written")
    n_yc = sum(h["meet"] == 4 for h in history)
    log(f"Yeongcheon (meet 4) rows returned in the window: {n_yc}" + (" (used)" if n_yc else ""))
    use_entry = "API26_2" in K.CONFIRMED
    if not use_entry:
        log("API26_2 career counts ignored: API26_2 field names are not confirmed (kra_more_api.CONFIRMED)")
    window_from = f"{months[0]}01"
    sheets, conflicts, trusted, bad = {}, [], 0, []
    for race in races:
        k = race.race_key
        _, d, rc_no = k.split("-")
        card, built_from, _ = local_sources.load_card(k)
        bad += [f"{k}: {p}" for p in release_problems(card, race) + race_rows_problems(card, history)]
        e_items, fetched = K.load_pages("API26_2", f"1-{d}", raw)
        reports.setdefault("API26_2", K.field_report("API26_2", e_items))
        ent = {chul: row for (no, chul), row in K.entry_by_race(e_items).items() if no == int(rc_no)}
        n_items, _ = K.load_pages("API4_3", k, raw)
        reports.setdefault("API4_3", K.field_report("API4_3", n_items))
        names = K.english_names(n_items)
        for r in card["runners"]:
            e, nm = ent.get(r["no"], {}), names.get(r["no"], {})
            for what, api_v, card_v in (("hrNo", e.get("hrNo"), r["hrNo"]), ("jkNo", e.get("jkNo"), r["jkNo"]),
                                        ("trNo", e.get("trNo"), r["trNo"]),
                                        ("hrNameEn", nm.get("hrNameEn") and local_sources.proper(nm["hrNameEn"]),
                                         r["horse"])):
                if api_v and api_v != card_v:
                    conflicts.append(f"{k} gate {r['no']} {what}: API {api_v!r} != page {card_v!r}")
            if e.get("hrNo") and e["hrNo"] != r["hrNo"]:
                ent.pop(r["no"], None)  # entry row for another horse: not used
        ok = K.fetched_before(fetched, d)
        trusted += ok
        facts = card_facts(card) + computed_facts(card, history, window_from, ent if use_entry else None,
                                                  entry_trusted=ok)
        built_from.update({"API26_2": _digest(K.page_files("API26_2", f"1-{d}", raw)),
                           "API4_3": _digest(K.page_files("API4_3", k, raw)), "API214_1": _digest(hist_paths)})
        sheets[k] = (sheet.assemble(k, built_from, facts), {r["no"] for r in card["runners"]})
    if bad:
        for b in bad[:30]:
            log("REFUSED", b, err=True)
        raise SystemExit(f"{len(bad)} card / release / API214_1 id problem(s); no sheet written")
    for api, rep in sorted(reports.items()):
        log(f"field report {api}: matched {rep['matched']}; missing {rep['missing']}; unmapped {rep['unmapped']}")
    for c in conflicts[:50]:
        log("CONFLICT", c)
    log(f"history rows={len(history)} window_from={window_from}; entry sheets fetched before the race day: "
        f"{trusted}/{len(races)}; API/page conflicts={len(conflicts)}")
    return sheets, {"field_reports": reports, "conflicts": conflicts, "history_rows": len(history),
                    "yeongcheon_rows": n_yc, "window_from": window_from, "entry_trusted_races": trusted,
                    "api26_2_career_used": use_entry}


def write_run(run_dir, a, argv, metrics, log, inv_md):
    os.makedirs(run_dir, exist_ok=True)
    import lxml
    import pandas
    cfg = {"mode": "local" if a.local else "api", "split": a.split, "out": os.path.relpath(a.out, ROOT),
           "words_per_s": sheet.WORDS_PER_S, "cap_s": sheet.CAP_S, "max_usable_words": int(sheet.CAP_S *
                                                                                         sheet.WORDS_PER_S),
           "as_of": sheet.AS_OF, "template_version": sheet.TEMPLATE_VERSION,
           "template_status": sheet.TEMPLATE_STATUS, "min_runners_here": sheet.MIN_RUNNERS_HERE,
           "dedupe_key": "fact key = race:<field> or <type>:<KRA id>:<field>, unique per sheet",
           "release": "data/release/onair-v1",
           "release_manifest_sha256": hashlib.sha256(read_bytes(os.path.join(
               ROOT, "data/release/onair-v1/manifest.json"))).hexdigest(),
           "sources": ["data/raw/records/kra_en_html", "data/raw/records/kra_html"], "seed": None,
           "models": None, "network": False, "local_missing": LOCAL_MISSING}
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1, ensure_ascii=False)
    with open(os.path.join(run_dir, "command.txt"), "w", encoding="utf-8") as f:
        f.write("uv run python -I src/confirmed/build_sheets.py " + " ".join(argv) + "\n")  # from the repository root
    with open(os.path.join(run_dir, "env.txt"), "w", encoding="utf-8") as f:
        f.write(f"python {platform.python_version()} ({sys.executable})\nlxml {lxml.__version__}\n"
                f"pandas {pandas.__version__}\nplatform {platform.platform()}\nGPU: not used\n")
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False)
    with open(os.path.join(run_dir, "inventory.md"), "w", encoding="utf-8") as f:
        f.write(inv_md)
    with open(os.path.join(run_dir, "build.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log.lines) + "\n")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--api", action="store_true")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--race", nargs="*", default=[], help="subset of the split's race keys")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--run-dir", help="results/<YYYYMMDD-HHMM>-<name>: config, command, env, metrics, log")
    ap.add_argument("--months", type=int, default=HISTORY_MONTHS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.months < 1:
        ap.error("--months must be >= 1 (wins in the last year need >= 12)")
    log = Log()
    races = eval_races(a.split)
    if a.race:
        unknown = sorted(set(a.race) - {r.race_key for r in races})
        if unknown:
            raise SystemExit(f"not in split {a.split}: {unknown}")
        races = [r for r in races if r.race_key in set(a.race)]
    log(f"{len(races)} races ({a.split}); cap {sheet.CAP_S} s at {sheet.WORDS_PER_S} words/s "
        f"(<= {int(sheet.CAP_S * sheet.WORDS_PER_S)} words usable); templates: {sheet.TEMPLATE_STATUS}")
    if a.local:
        sheets, extra = build_local(races, log)
    else:
        sheets, extra = build_api(races, a, log)
        if sheets is None:
            return 0
    shas = finish(sheets, races, a.out, log)
    m = summary(sheets)
    m.update({"cap_s": sheet.CAP_S, "words_per_s": sheet.WORDS_PER_S, "template_status": sheet.TEMPLATE_STATUS,
              **extra, "sheet_sha256": shas})
    if a.local:
        m["missing_locally"] = LOCAL_MISSING
    log(f"facts={m['facts']} per race min/median/max {m['facts_per_race']['min']}/{m['facts_per_race']['median']}/"
        f"{m['facts_per_race']['max']}; usable {m['usable']}/{m['facts']} ({100 * m['usable_share']:.1f}%); "
        f"status {m['status']}")
    for k, v in m["fields"].items():
        log(f"  {k}: {v['facts']}/{v['of']} coverage {v['coverage']:.3f}, usable {v['usable_share']:.3f}, "
            f"words {v['words_min']}-{v['words_max']}")
    inv_md = inventory(races, m["fields"]) if a.local else ""
    if a.run_dir:
        write_run(a.run_dir, a, argv, m, log, inv_md)
        log(f"run dir: {os.path.relpath(a.run_dir, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
