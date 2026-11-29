"""Build and verify a frozen ON-AIR release (labels + manifest; no media).

Usage:
    uv run python -I src/freeze_dataset.py build  [--config data/release/config/onair-v1.json] [--force]
                                                  [--api-summary PATH]
    uv run python -I src/freeze_dataset.py verify [data/release/onair-v1] [--no-videos] [--strict]
                                                  [--expect-sha SHA256]

build reads the split config (version, splits, excluded races + reasons, touched races) and writes
data/release/<version>/:
    manifest.json   per race: video id/url, mp4 sha256/bytes, duration, resolution, fps, frame count,
                    start_offset_s, align_ok, split, excluded + reason, touched, label source, raw record
                    page hashes; sha256 of every release file; sha256 of the build code and source tables
    labels/         races.csv, runners.csv, checkpoints.csv, checkpoint_timeline.csv, videos.csv
                    (rows of the release races only, columns and values exactly as in data/processed)
    splits.json     copy of the config
    README.md       contents, licence, how to verify
Labels come from the KRA result pages (label_source kra_page). If data/processed/records_api/
diff_vs_page.csv.summary.json exists (src/kra_api.py + src/diff_records.py), api_check() records it as
api214_check over the release races only: pending (no summary), stale (summary inputs differ from the
release sources or the API tables changed since), label_mismatch (a label field differs on a scored row;
the build stops, the timeline would have to be rebuilt), partial (some release race not compared),
non_label_mismatch (other fields, or duplicate_of=S1F rows, which are not scored and only reported), match.
An existing release is never overwritten without --force (the previous build is moved aside, not deleted).
The alignment start_offset_s of every race must equal its timeline start_offset_s.

verify: release integrity decides the exit code (1 on any difference): every release file, manifest races
vs splits.json (split, excluded, touched), every mp4 (unless --no-videos), the caption files and the
recorded raw record pages (KRA html, API214_1 xml), plus the manifest sha256 with --expect-sha. Drift is
a warning (exit 1 only with --strict): build code and the whole-workspace source tables changed since the
build, raw record pages added since the build; the release files themselves are unaffected by drift.
manifest.json records created_utc, so every rebuild changes the manifest sha256 even when the labels are
identical (compare its files/races entries for that).
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "data/release/config/onair-v1.json")
REC = "data/processed/records"
MP4 = "data/raw/video/mp4"
API_SUMMARY = "data/processed/records_api/diff_vs_page.csv.summary.json"
API_RAW = "data/raw/records/api214"
RAW_PAGES = {"kra_html": "data/raw/records/kra_html", "kra_en_html": "data/raw/records/kra_en_html"}
SOURCES = [f"{REC}/races.csv", f"{REC}/runners.csv", f"{REC}/checkpoints.csv", "data/processed/checkpoint_timeline.csv",
           "data/processed/video_alignment.csv", "data/processed/video_index.csv"]
CAPTIONS = "data/interim/captions"
CAPTION_NOTE = ("YouTube auto captions (ASR of the human English commentary), used as-is as the human reference; "
                "not for redistribution")
CODE = ["src/fetch_kra_results.py", "src/build_video_index.py", "src/align_clock.py", "src/build_checkpoint_timeline.py",
        "src/parse_vtt.py",
        "src/kra_api.py", "src/diff_records.py", "src/dataset.py", "src/freeze_dataset.py",
        "scripts/download_videos.sh", "scripts/restore_videos.sh"]
VIDEO_COLS = ["race_key", "video_id", "url", "duration_s", "start_offset_s", "offset_mad_s", "offset_p10_s",
              "offset_p90_s", "clock_final", "align_ok"]
# fields whose API/page mismatch changes the labels (diff_records.py table.field)
LABEL_FIELDS = {"checkpoints.rank", "checkpoints.acc_time_s", "checkpoints.(row)", "runners.ord", "runners.rcTime",
                "runners.ordBigo", "runners.(row)", "races.rcDist"}
# diff_records summary input role -> release source it must equal (else the summary is stale)
PAGE_INPUTS = {"page_races": f"{REC}/races.csv", "page_runners": f"{REC}/runners.csv",
               "page_checkpoints": f"{REC}/checkpoints.csv", "timeline": "data/processed/checkpoint_timeline.csv"}
API_INPUTS = ("api_races", "api_runners", "api_checkpoints")
LICENCE = """\
- Records (labels/): official KRA race results, parsed from the public KRA result pages. The official
  data.go.kr dataset 15063979 (API214_1, licence "이용허락범위 제한 없음", no restriction) carries the same
  records; that these labels equal the API values is unverified until api214_check = match
  (this build: {api}).
- Not redistributed: race videos, audio, captions (incl. the caption-derived human reference), owner
  silk images. The release holds only YouTube
  video ids, URLs, timestamps and hashes; users fetch the videos themselves (scripts/restore_videos.sh)
  and check them against manifest.json.
"""


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def write_rows(path, cols, data):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())


def probe(path):
    """Header fields + frame count by stream copy (no decode). ffmpeg from imageio-ffmpeg."""
    import imageio_ffmpeg
    err = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", path, "-map", "0:v:0", "-c", "copy",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    d = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    v = re.search(r"Video: (\w+)[^\n]*?, (\d+)x(\d+)[^\n]*?, ([\d.]+) fps", err)
    fr = re.findall(r"frame=\s*(\d+)", err)
    if not (d and v and fr):
        raise RuntimeError(f"cannot probe {path}")
    return {"duration_s": round(int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]), 3), "codec": v[1],
            "width": int(v[2]), "height": int(v[3]), "fps": float(v[4]), "frame_count": int(fr[-1])}


def _num(v):
    if v in ("", None):
        return None
    f = float(v)
    return int(f) if f.is_integer() and "." not in v else f


def _rel(path):
    a = os.path.abspath(path)
    return os.path.relpath(a, ROOT) if a.startswith(ROOT + os.sep) else a


def source_hashes():
    return {s: sha256_file(os.path.join(ROOT, s)) for s in SOURCES}


def api_pages(k):
    d = os.path.join(ROOT, API_RAW)
    return sorted(f for f in os.listdir(d) if f.startswith(k + ".p") and f.endswith(".xml")) if os.path.isdir(d) else []


def check_config(cfg, known):
    splits = cfg["splits"]
    seen = {}
    for s, keys in splits.items():
        for k in keys:
            if k in seen:
                sys.exit(f"{k} is in splits {seen[k]} and {s}")
            seen[k] = s
    excluded = cfg.get("excluded", {})
    for k in excluded:
        if k in seen:
            sys.exit(f"excluded race {k} is also in split {seen[k]}")
    races = sorted(set(seen) | set(excluded))
    bad = [k for k in races if k not in known]
    if bad:
        sys.exit(f"races without page records: {bad}")
    bad = [k for k in cfg.get("touched", []) if k not in races]
    if bad:
        sys.exit(f"touched races not in the release: {bad}")
    return races, seen


def api_check(races, sources, summary_path=None):
    """API214_1 check of the release races from a src/diff_records.py summary (statuses: module docstring).
    sources: release source path -> sha256 (source_hashes())."""
    path = summary_path or os.path.join(ROOT, API_SUMMARY)
    if not os.path.exists(path):
        return {"status": "pending", "note": "API214_1 not fetched yet (no data.go.kr key)"}
    s = read_json(path)
    rec = {"summary": _rel(path), "summary_sha256": sha256_file(path)}
    need = ("races_compared", "inputs", "mismatches_by_race", "unscored_duplicate_by_race")
    if any(f not in s for f in need):
        return {"status": "stale", **rec, "stale_inputs": ["summary has no races_compared / input hashes; rerun "
                                                           "src/diff_records.py"]}
    stale = [f"{role} differs from {src}" for role, src in PAGE_INPUTS.items()
             if s["inputs"].get(role, {}).get("sha256") != sources[src]]
    for role in API_INPUTS:
        meta = s["inputs"].get(role) or {}
        p = meta.get("path") and os.path.join(ROOT, meta["path"])  # absolute paths stay absolute
        if not p or not os.path.exists(p) or sha256_file(p) != meta.get("sha256"):
            stale.append(f"{role} {meta.get('path')} changed since the diff")
    if stale:
        return {"status": "stale", **rec, "stale_inputs": stale}
    rs, compared = set(races), set(s["races_compared"])
    label, other, unscored = {}, {}, {}
    for k in sorted(rs & compared):
        for tf, n in s["mismatches_by_race"].get(k, {}).items():
            d = label if tf in LABEL_FIELDS else other
            d[tf] = d.get(tf, 0) + n
        for tf, n in s["unscored_duplicate_by_race"].get(k, {}).items():
            unscored[tf] = unscored.get(tf, 0) + n
    not_compared = sorted(rs - compared)
    status = ("label_mismatch" if label else "partial" if not_compared else
              "non_label_mismatch" if other or unscored else "match")
    return {"status": status, **rec, "n_release_races": len(rs), "n_compared": len(rs & compared),
            "not_compared": not_compared, "label_field_mismatches": label, "other_field_mismatches": other,
            "unscored_duplicate_mismatches": unscored,
            "release_races_with_mismatch": sorted(k for k in rs & compared if s["mismatches_by_race"].get(k)
                                                  or s["unscored_duplicate_by_race"].get(k))}


def build(config_path, force=False, release_root=None, api_summary=None):
    cfg = read_json(config_path)
    version = cfg["version"]
    out = os.path.join(release_root or os.path.join(ROOT, "data/release"), version)
    if os.path.exists(os.path.join(out, "manifest.json")) and not force:
        sys.exit(f"{os.path.relpath(out, ROOT)} exists (frozen); pass --force to rebuild")
    rc_cols, races_rows = rows(os.path.join(ROOT, f"{REC}/races.csv"))
    races, split_of = check_config(cfg, {r["race_key"] for r in races_rows})
    rs = set(races)
    sources = source_hashes()
    apic = api_check(races, sources, api_summary)
    if apic["status"] == "label_mismatch":
        sys.exit(f"API214_1 disagrees with the page labels {apic['label_field_mismatches']}; rebuild the "
                 "records/timeline from the API (decision needed) before freezing")
    if apic["status"] in ("stale", "partial"):
        print(f"warning: api214_check={apic['status']} "
              f"{apic.get('stale_inputs') or apic.get('not_compared')}; recorded as such", flush=True)

    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "labels"))
    for name, src in (("races", f"{REC}/races.csv"), ("runners", f"{REC}/runners.csv"),
                      ("checkpoints", f"{REC}/checkpoints.csv"),
                      ("checkpoint_timeline", "data/processed/checkpoint_timeline.csv")):
        cols, data = rows(os.path.join(ROOT, src))
        write_rows(os.path.join(tmp, "labels", f"{name}.csv"), cols, [r for r in data if r["race_key"] in rs])

    _, vidx = rows(os.path.join(ROOT, "data/processed/video_index.csv"))
    vid = {}
    for r in vidx:
        if r["race_key"] in rs:
            if r["race_key"] in vid:
                sys.exit(f"{r['race_key']} has two uploads; choose one in the config first")
            vid[r["race_key"]] = r
    _, al = rows(os.path.join(ROOT, "data/processed/video_alignment.csv"))
    al = {r["video_id"]: r for r in al}
    _, tl = rows(os.path.join(ROOT, "data/processed/checkpoint_timeline.csv"))
    tl_first, tl_offsets = {}, {}
    for r in tl:
        tl_first.setdefault(r["race_key"], r)
        tl_offsets.setdefault(r["race_key"], set()).add(_num(r["start_offset_s"]))
    videos = []
    for k in races:
        if k not in vid or vid[k]["video_id"] not in al or k not in tl_first:
            sys.exit(f"{k}: missing video index, alignment or timeline row")
        a, v = al[vid[k]["video_id"]], vid[k]
        if tl_offsets[k] != {_num(a["start_offset_s"])}:
            sys.exit(f"{k}: alignment start_offset_s {a['start_offset_s']} != timeline {sorted(tl_offsets[k], key=str)}")
        videos.append({"race_key": k, "video_id": v["video_id"], "url": v["url"], "duration_s": v["duration_s"],
                       **{c: a[c] for c in VIDEO_COLS[4:9]}, "align_ok": tl_first[k]["align_ok"]})
    write_rows(os.path.join(tmp, "labels", "videos.csv"), VIDEO_COLS, videos)
    shutil.copyfile(config_path, os.path.join(tmp, "splits.json"))

    n_runners = {}
    for r in rows(os.path.join(ROOT, f"{REC}/runners.csv"))[1]:
        n_runners[r["race_key"]] = n_runners.get(r["race_key"], 0) + 1
    rc = {r["race_key"]: r for r in races_rows}
    excluded = cfg.get("excluded", {})
    per_race = []
    for vrow in videos:
        k = vrow["race_key"]
        mp4 = os.path.join(ROOT, MP4, f"{vrow['video_id']}.mp4")
        if not os.path.exists(mp4):
            sys.exit(f"{k}: {os.path.relpath(mp4, ROOT)} missing")
        p = probe(mp4)
        page = {f"{d}_sha256": (sha256_file(f) if os.path.exists(f := os.path.join(ROOT, f"{base}/{k}.html")) else None)
                for d, base in RAW_PAGES.items()}
        vid_ = vrow["video_id"]
        cap = {"words": f"{CAPTIONS}/{vid_}.words.json", "vtt": f"{MP4}/{vid_}.en-orig.vtt"}
        for c in cap.values():
            if not os.path.exists(os.path.join(ROOT, c)):
                sys.exit(f"{k}: human reference {c} missing")
        human_ref = {"source": "youtube_auto_captions", "track": "en-orig", "redistribute": False,
                     **{f"{n}_path": c for n, c in cap.items()},
                     **{f"{n}_sha256": sha256_file(os.path.join(ROOT, c)) for n, c in cap.items()}}
        api_raw = api_pages(k)
        per_race.append({
            "race_key": k, "video_id": vrow["video_id"], "url": vrow["url"],
            "mp4": f"{MP4}/{vrow['video_id']}.mp4", "mp4_sha256": sha256_file(mp4), "mp4_bytes": os.path.getsize(mp4),
            **p, "start_offset_s": _num(vrow["start_offset_s"]), "align_ok": vrow["align_ok"] == "True",
            "clock_final": _num(vrow["clock_final"]), "win_time_s": _num(tl_first[k]["win_time_s"]),
            "split": split_of.get(k), "excluded": k in excluded, "excluded_reason": excluded.get(k, ""),
            "touched": k in cfg.get("touched", []), "distance_m": int(rc[k]["rcDist"]), "n_runners": n_runners[k],
            "label_source": "kra_page", **page, "human_reference": human_ref,
            "api214_raw_sha256": {f: sha256_file(os.path.join(ROOT, API_RAW, f)) for f in api_raw},
        })
        print(f"  {k} {vrow['video_id']} {p['width']}x{p['height']}@{p['fps']:g} {p['duration_s']}s", flush=True)

    readme = README.format(version=version, n=len(races),
                           splits=", ".join(f"{s} {len(v)}" for s, v in cfg["splits"].items()),
                           excluded="; ".join(f"{k}: {r}" for k, r in excluded.items()) or "none",
                           touched=", ".join(cfg.get("touched", [])) or "none",
                           licence=LICENCE.format(api=apic["status"]), api=apic["status"])
    with open(os.path.join(tmp, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)
    files = {}
    for dp, _, fns in os.walk(tmp):
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, tmp)
            n = len(rows(p)[1]) if fn.endswith(".csv") else None
            files[rel] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p), **({"rows": n} if n is not None else {})}
    manifest = {
        "dataset": "onair", "version": version, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "description": cfg.get("description", ""), "split_decision": cfg.get("split_decision", ""),
        "splits": cfg["splits"], "excluded": excluded, "touched": cfg.get("touched", []),
        "label_source": "kra_page", "api214_check": apic,
        "human_reference_note": CAPTION_NOTE + "; per race human_reference: words.json from src/parse_vtt.py "
                                "([{t, w}], t = video seconds) and its source .en-orig.vtt, both outside the release",
        "label_note": "checkpoint_timeline duplicate_of=S1F rows repeat the S1F times and are not scored; "
                      "video time of official time T = start_offset_s + T (clock graphic lags the picture "
                      "0.1-0.2 s, not corrected; notes/data_inventory.md section 4)",
        "races": per_race,
        "files": dict(sorted(files.items())),
        "sources": sources,
        "code": {c: sha256_file(os.path.join(ROOT, c)) for c in CODE},
        "verify": f"uv run python -I src/freeze_dataset.py verify data/release/{version}",
    }
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
        f.write("\n")
    if os.path.exists(out):
        old = base = out + ".replaced-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        i = 1
        while os.path.exists(old):  # two rebuilds within a second
            old, i = f"{base}-{i}", i + 1
        os.replace(out, old)  # --force keeps the previous build next to the new one
        print(f"previous build moved to {os.path.relpath(old, ROOT)}")
    os.replace(tmp, out)
    print(f"{os.path.relpath(out, ROOT)}: {len(races)} races, {len(files)} files, api214_check={apic['status']}, "
          f"manifest sha256 {sha256_file(os.path.join(out, 'manifest.json'))}")
    return 0


def _dataset():
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import dataset
    return dataset


def verify(release, videos=True, strict=False, expect_sha=None):
    """Integrity differences -> exit 1; drift (code, whole-workspace source tables, raw pages added after the
    build) -> warning, exit 1 only with strict. See the module docstring."""
    man_path = os.path.join(release, "manifest.json")
    man = read_json(man_path)
    man_sha = sha256_file(man_path)
    bad, drift = [], []
    if expect_sha and man_sha != expect_sha.strip().lower():
        bad.append(("manifest", "manifest.json", f"sha256 {man_sha} != expected {expect_sha}"))
    on_disk = {os.path.relpath(os.path.join(dp, fn), release) for dp, _, fns in os.walk(release) for fn in fns}
    for rel, meta in man["files"].items():
        p = os.path.join(release, rel)
        if not os.path.exists(p):
            bad.append(("file", rel, "missing"))
        elif sha256_file(p) != meta["sha256"]:
            bad.append(("file", rel, "sha256 differs"))
    for rel in sorted(on_disk - set(man["files"]) - {"manifest.json"}):
        bad.append(("file", rel, "not in manifest"))
    cfg_path = os.path.join(release, "splits.json")
    if os.path.exists(cfg_path):  # missing splits.json is reported by the file check
        bad += [("splits", "manifest.json", p) for p in _dataset().config_problems(man, read_json(cfg_path))]
    n_vid = 0
    if videos:
        for r in man["races"]:
            p = os.path.join(ROOT, r["mp4"])
            n_vid += 1
            if not os.path.exists(p):
                bad.append(("video", r["race_key"], f"{r['mp4']} missing"))
            elif sha256_file(p) != r["mp4_sha256"]:
                bad.append(("video", r["race_key"], "mp4 sha256 differs"))
    n_cap = n_raw = 0
    for r in man["races"]:
        k = r["race_key"]
        h = r.get("human_reference", {})
        for n in ("words", "vtt"):
            if f"{n}_path" not in h:
                continue
            n_cap += 1
            p = os.path.join(ROOT, h[f"{n}_path"])
            if not os.path.exists(p):
                bad.append(("caption", k, f"{h[f'{n}_path']} missing"))
            elif sha256_file(p) != h[f"{n}_sha256"]:
                bad.append(("caption", k, f"{h[f'{n}_path']} sha256 differs"))
        recorded = r.get("api214_raw_sha256", {})
        pages = {f"{base}/{k}.html": r.get(f"{d}_sha256") for d, base in RAW_PAGES.items()}
        pages.update({f"{API_RAW}/{fn}": sha for fn, sha in recorded.items()})
        for rel, sha in pages.items():
            p = os.path.join(ROOT, rel)
            if sha is None:
                if os.path.exists(p):
                    drift.append(("raw", k, f"{rel} added after the build"))
                continue
            n_raw += 1
            if not os.path.exists(p):
                bad.append(("raw", k, f"{rel} missing"))
            elif sha256_file(p) != sha:
                bad.append(("raw", k, f"{rel} sha256 differs"))
        for fn in sorted(set(api_pages(k)) - set(recorded)):
            drift.append(("raw", k, f"{API_RAW}/{fn} added after the build"))
    for group in ("sources", "code"):
        for rel, h in man[group].items():
            p = os.path.join(ROOT, rel)
            if not os.path.exists(p):
                drift.append((group, rel, "missing"))
            elif sha256_file(p) != h:
                drift.append((group, rel, "sha256 differs"))
    print(f"manifest sha256 {man_sha}" + (" (expected)" if expect_sha and man_sha == expect_sha.strip().lower() else ""))
    print(f"integrity: files={len(man['files'])} races={len(man['races'])} (split config) videos={n_vid} "
          f"caption files={n_cap} raw record pages={n_raw}" + ("" if videos else " (videos skipped)"))
    print(f"drift (warning{'; --strict: fails' if strict else ''}): sources={len(man['sources'])} "
          f"code={len(man['code'])} new raw pages")
    for b in bad:
        print("  MISMATCH", *b)
    for d in drift:
        print("  DRIFT", *d)
    fail = len(bad) + (len(drift) if strict else 0)
    note = f" ({len(drift)} drift warning(s))" if drift else ""
    print("verify:", "PASS" + note if not fail else f"FAIL ({len(bad)} mismatch(es), {len(drift)} drift)")
    return 1 if fail else 0


README = """\
# ON-AIR dataset {version}

Live horse-race commentary benchmark labels: Seoul (KRA meet 1) races, official checkpoint orders
aligned to public race videos. Built by `src/freeze_dataset.py build`; check with
`uv run python -I src/freeze_dataset.py verify data/release/{version}` (re-hashes labels, videos, captions
and raw record pages; exit 1 on any difference). Changed build code or source tables are reported as drift
warnings (`--strict` makes them fail). `--expect-sha <sha256>` pins one build: manifest.json records
`created_utc`, so every rebuild has a new manifest sha256 even when the labels are identical.

## Contents

- {n} races; splits: {splits}. Split assignment: `splits.json` (copy of the build config).
- Excluded (kept in labels, `excluded` in the manifest, not in any split): {excluded}
- Touched (used repeatedly in model comparisons before the freeze): {touched}
- `manifest.json`: per race video id, URL, mp4 sha256/bytes, duration, resolution, fps, frame count,
  `start_offset_s` (video time of the official start), `align_ok`, split, excluded + reason, touched,
  label source and raw record page hashes; sha256 of every file here, of the source tables and of the build code.
- `labels/races.csv`: race conditions, leader furlong splits, official corner order strings.
- `labels/runners.csv`: race card (saddle number, horse, jockey, trainer, owner, weights, gear, odds) and result.
- `labels/checkpoints.csv`: per runner x checkpoint (S1F, 1C, 2C, 3C, G3F, 4C, G1F, FIN) rank and cumulative time.
- `labels/checkpoint_timeline.csv`: per race x checkpoint official order and video time
  (`t_video = start_offset_s + t_race`); rows with `duplicate_of=S1F` repeat S1F times and are not scored.
- `labels/videos.csv`: race -> video id, URL, duration, alignment.
- Human reference (not in this release, not for redistribution): YouTube auto captions of the broadcast
  commentary, as-is; per race the word timings `data/interim/captions/<video_id>.words.json` and the
  source `.en-orig.vtt`, with sha256 in `manifest.json` (`human_reference`).
- Load with `src/dataset.py` (`load_races("eval")`). Systems under evaluation receive only
  `Race.card()` (pre-race card, saddle order) and the video; every other field is an answer-key label.

Label source: KRA result pages (kra_page); check against the official API214_1: {api}.

## Licence and redistribution

{licence}"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--config", default=CONFIG)
    b.add_argument("--force", action="store_true")
    b.add_argument("--out-root", help="parent dir of the release (default data/release)")
    b.add_argument("--api-summary", help=f"diff_records summary (default {API_SUMMARY})")
    v = sub.add_parser("verify")
    v.add_argument("release", nargs="?", default=os.path.join(ROOT, "data/release/onair-v1"))
    v.add_argument("--no-videos", action="store_true")
    v.add_argument("--strict", action="store_true", help="drift (code, source tables, new raw pages) fails too")
    v.add_argument("--expect-sha", help="expected manifest.json sha256")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        return build(a.config, a.force, a.out_root, a.api_summary)
    return verify(a.release, not a.no_videos, a.strict, a.expect_sha)


if __name__ == "__main__":
    sys.exit(main())
