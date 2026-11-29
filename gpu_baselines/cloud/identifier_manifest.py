"""What the team-identifier (v12) instance gets, and how each part is checked there. Stdlib only; it hashes the team
runtime as bytes and never imports or runs it.

Groups (remote place):
  code     repo subset -> $REMOTE_ROOT: the identifier instance scripts, this file and the release manifest (race
           durations for the deadline check), and
           ONAIR_IDENT_CODE (default: team_model/identifier/*.py commentary/video.py; globs, space separated)
  runtime  the team runtime dir (RT) -> ~/rt: every file, plus the release's own RT/SHA256SUMS (sha256sum -c there)
  videos   the mp4s of the races (all lanes: the 52 eval races) by file name -> ~/videos, checked against the release
           manifest's mp4_sha256
  cards    the cards dir built locally beforehand -> ~/cards
  races    the races file -> ~/races.tsv: make_cards.py's races.tsv (header race_key, mp4, mp4_sha256; default
           <cards>/races.tsv) or eval race keys one per line; checked against the release manifest and written as
           races.tsv (run_races.py's --races-file); lane 1 also gets smoke.tsv (the smoke race's row)
Lanes (LANES=N, LANE=K; N parallel instances): the races file is split into N disjoint lanes balanced by video
duration + 60 s per race (longest first, each to the lane with the least so far; the smoke race is pinned to lane
1); lane K gets only its races and their videos (lane 1 also the smoke race's video); lanes.json records the split,
and a build refuses when another lane's lanes.json (--check-lanes) shows a different split.

Usage: python3 -I gpu_baselines/cloud/identifier_manifest.py build OUT_DIR [--check-lanes FILE...]
           (writes code.txt, videos.txt and <group>.sha256, races.tsv, smoke.tsv (lane 1), lanes.json)
       python3 -I gpu_baselines/cloud/identifier_manifest.py summary [--allow-missing]   (writes nothing)
       python3 -I gpu_baselines/cloud/identifier_manifest.py split [--races-file F]   (prints the lanes; default all eval)
       python3 -I gpu_baselines/cloud/identifier_manifest.py merge OUT_DIR --lanes-json F... --lane-out DIR...
           (lanes' out/ -> OUT_DIR: race dirs by path, each lane's top-level files under _laneK/; a race counts with
           live.json + DONE (run_races.py); exit 1 and nothing written when a race is missing, not DONE, duplicated or
           unknown, or two lanes hold different files at one path; built aside, an older OUT_DIR kept as .prev-*)
       python3 -I gpu_baselines/cloud/identifier_manifest.py estimate (--races-file F | --race KEY | --all-eval) [--overhead S]
           [--skip KEYS] [--lanes N --lane K] [--count]
           (seconds: race durations + overhead per race; default overhead ONAIR_IDENT_OVERHEAD_S or 60)
Inputs: --runtime RT --videos DIR --cards DIR --races-file F --lanes N --lane K --smoke-race R (default:
ONAIR_IDENT_RUNTIME, ONAIR_IDENT_VIDEOS, ONAIR_IDENT_CARDS, ONAIR_IDENT_RACES, LANES or 1, LANE or 1,
ONAIR_IDENT_SMOKE_RACE or 1-20261101-01).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "data/release/onair-v1/manifest.json"
CODE_ALWAYS = ["gpu_baselines/cloud/identifier_setup.sh", "gpu_baselines/cloud/identifier_plan.sh",
               "gpu_baselines/cloud/identifier_manifest.py", "gpu_baselines/cloud/identifier.requirements.txt", RELEASE]
CODE_DEFAULT = "team_model/identifier/*.py commentary/video.py"
RACE_KEY = re.compile(r"^[0-9]-[0-9]{8}-[0-9]{2}$")
OVERHEAD_S = 60  # per race: python + torch start, model load, clock read, output write (estimate)
SMOKE_RACE = "1-20261101-01"
RACE_IN_PATH = re.compile(r"(?<![0-9])[0-9]-[0-9]{8}-[0-9]{2}(?![0-9])")


def die(msg):
    raise SystemExit(f"ERROR: {msg}")


def release():
    m = json.loads((ROOT / RELEASE).read_text(encoding="utf-8"))
    ev = set(m["splits"]["eval"])
    return {r["race_key"]: r for r in m["races"] if r["race_key"] in ev}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def safe_name(rel):
    if "\n" in rel or "\\" in rel or rel.startswith("-"):
        die(f"file name not allowed in a sha256 list: {rel!r}")
    return rel


def tree(d, what):
    """Every regular file under d, relative; refuses symlinks and special files (rsync -a would copy them as such)."""
    d = Path(d)
    if not d.is_dir() or d.is_symlink():
        die(f"{what} {d} is not a directory")
    out = []
    for cur, dirs, files in os.walk(d):
        for n in dirs + files:
            p = Path(cur) / n
            if p.is_symlink():
                die(f"{what}: symlink {p} (copy real files only)")
            if n in files and not p.is_file():
                die(f"{what}: not a regular file: {p}")
        out += [safe_name(str((Path(cur) / n).relative_to(d))) for n in files]
    if not out:
        die(f"{what} {d} is empty")
    return sorted(out)


def code_files(allow_missing=False):
    pats = CODE_ALWAYS + os.environ.get("ONAIR_IDENT_CODE", CODE_DEFAULT).split()
    out = []
    for pat in pats:
        hits = sorted(p for p in ROOT.glob(pat) if p.is_file() and not p.is_symlink())
        if not hits:
            if not allow_missing:
                die(f"code pattern matches no file: {pat} (set ONAIR_IDENT_CODE)")
            print(f"WARNING: code pattern matches no file yet: {pat} (dry run only)", file=sys.stderr)
        out += [safe_name(str(p.relative_to(ROOT))) for p in hits]
    return list(dict.fromkeys(out))


TSV_HEADER = "race_key\tmp4\tmp4_sha256"


def tsv_row(k, eval_races):  # one races.tsv row (run_races.py / make_cards.py format) from the release manifest
    r = eval_races[k]
    return f"{k}\t{Path(r['mp4']).name}\t{r['mp4_sha256']}"


def read_races(path, eval_races):
    """Race keys of a races.tsv (make_cards.py; its mp4 and sha256 must equal the release manifest) or a key list."""
    p = Path(path)
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    if lines and lines[0] == TSV_HEADER:
        rows = [ln.split("\t") for ln in lines[1:]]
        keys = [r[0] for r in rows]
        bad_rows = [r[0] for r in rows if len(r) != 3 or r[0] not in eval_races or "\t".join(r) != tsv_row(r[0], eval_races)]
        if bad_rows:
            die(f"{p}: rows differ from the release manifest (mp4 / sha256) or are not eval races: {bad_rows[:5]}")
    else:
        keys = [ln.strip() for ln in lines]
    bad = [k for k in keys if not RACE_KEY.match(k) or k not in eval_races]
    if bad:
        die(f"{p}: not eval race keys: {bad[:5]}")
    if len(set(keys)) != len(keys):
        die(f"{p}: duplicate race keys")
    if not keys:
        die(f"{p}: no race keys")
    return keys


def videos(vdir, eval_races, keys, hash_local):
    """(file name, expected sha256, bytes) per race of keys; the local copy must match (size, and sha256 if asked)."""
    out = []
    for k, r in sorted((k, eval_races[k]) for k in keys):
        name = Path(r["mp4"]).name
        p = Path(vdir) / name
        if p.is_symlink() or not p.is_file():
            die(f"video for {k} missing or not a regular file: {p}")
        if p.stat().st_size != r["mp4_bytes"]:
            die(f"{p}: {p.stat().st_size} bytes, release manifest says {r['mp4_bytes']}")
        if hash_local and sha256(p) != r["mp4_sha256"]:
            die(f"{p}: sha256 differs from the release manifest")
        out.append((name, r["mp4_sha256"], r["mp4_bytes"]))
    return out


def runtime_check(rt):
    """The release's own SHA256SUMS, verified here as bytes (the files are never loaded)."""
    sums = Path(rt) / "SHA256SUMS"
    if not sums.is_file():
        die(f"{sums} missing")
    n = 0
    for ln in sums.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        h, rel = ln.split(None, 1)
        rel = rel.lstrip("*")
        if sha256(Path(rt) / rel) != h:
            die(f"runtime {rel}: sha256 differs from {sums}")
        n += 1
    return n


def inputs(a):
    for k, env in (("runtime", "ONAIR_IDENT_RUNTIME"), ("videos", "ONAIR_IDENT_VIDEOS"), ("cards", "ONAIR_IDENT_CARDS"),
                   ("races_file", "ONAIR_IDENT_RACES")):
        if not getattr(a, k):
            setattr(a, k, os.environ.get(env, ""))
    if not a.races_file and a.cards:
        a.races_file = str(Path(a.cards) / "races.tsv")  # make_cards.py writes it next to the cards
    return a


def build(a):
    ev = release()
    out = Path(a.out_dir)
    for k in ("runtime", "videos", "cards", "races_file"):
        if not getattr(a, k):
            die(f"--{k.replace('_', '-')} (or its ONAIR_IDENT_* variable) is required")
    spec = lanes_spec(read_races(a.races_file, ev), ev, a.lanes, a.smoke_race)
    if not 1 <= a.lane <= a.lanes:
        die(f"lane {a.lane} not in 1..{a.lanes}")
    for f in a.check_lanes:  # the other lanes must have been synced with the same split
        if Path(f).is_file() and json.loads(Path(f).read_text(encoding="utf-8")) != spec:
            die(f"{f} records another lane split (other races file or LANES): sync every lane from the same inputs")
    races = spec["split"][a.lane - 1]
    code = code_files()
    rt = tree(a.runtime, "runtime")
    n_sums = runtime_check(a.runtime)
    cards = tree(a.cards, "cards")
    vids = videos(a.videos, ev, sorted(set(races) | ({a.smoke_race} if a.lane == 1 else set())), hash_local=True)
    out.mkdir(parents=True, exist_ok=True)
    w = lambda name, lines: (out / name).write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")  # noqa: E731
    w("code.txt", code)
    w("code.sha256", [f"{sha256(ROOT / f)}  {f}" for f in code])
    w("runtime.sha256", [f"{sha256(Path(a.runtime) / f)}  {f}" for f in rt])
    w("cards.sha256", [f"{sha256(Path(a.cards) / f)}  {f}" for f in cards])
    w("videos.txt", [v[0] for v in vids])
    w("videos.sha256", [f"{v[1]}  {v[0]}" for v in vids])
    w("races.tsv", [TSV_HEADER] + [tsv_row(k, ev) for k in races])
    if a.lane == 1:
        w("smoke.tsv", [TSV_HEADER, tsv_row(a.smoke_race, ev)])
    (out / "lanes.json").write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    size = lambda d, fs: sum((Path(d) / f).stat().st_size for f in fs)  # noqa: E731
    print(f"code {len(code)} files {size(ROOT, code) / 1e6:.1f} MB; runtime {len(rt)} files {size(a.runtime, rt) / 1e6:.0f} MB "
          f"(SHA256SUMS {n_sums} OK here); videos {len(vids)} {sum(v[2] for v in vids) / 1e9:.2f} GB (sha256 = release "
          f"manifest, OK here); cards {len(cards)} files; lane {a.lane}/{a.lanes}: races {len(races)} of "
          f"{len(spec['all'])} (~{spec['seconds'][a.lane - 1] / 60:.0f} min) -> {out}", file=sys.stderr)


def lanes_spec(keys, ev, lanes, smoke_race=SMOKE_RACE):
    """Disjoint lanes balanced by duration + OVERHEAD_S (fixed, so every lane's build gets the same split)."""
    if not 1 <= lanes <= 9:
        die(f"lanes {lanes} not in 1..9")
    if smoke_race not in ev:
        die(f"smoke race {smoke_race} is not an eval race")
    cost = {k: ev[k]["duration_s"] + OVERHEAD_S for k in keys}
    split, tot = [[] for _ in range(lanes)], [0.0] * lanes
    order = sorted(keys, key=lambda k: (-cost[k], k))
    if smoke_race in cost:  # the smoke runs on lane 1: its video is there anyway
        order.remove(smoke_race)
        order.insert(0, smoke_race)
    for i, k in enumerate(order):
        j = 0 if i == 0 and k == smoke_race else min(range(lanes), key=lambda x: (tot[x], x))
        split[j].append(k)
        tot[j] += cost[k]
    return {"lanes": lanes, "all": sorted(keys), "split": [sorted(x) for x in split], "seconds": [round(t) for t in tot],
            "overhead_s": OVERHEAD_S, "smoke_race": smoke_race}


def split_cmd(a):
    ev = release()
    keys = read_races(a.races_file, ev) if a.races_file else sorted(ev)
    spec = lanes_spec(keys, ev, a.lanes, a.smoke_race)
    for i, (ks, sec) in enumerate(zip(spec["split"], spec["seconds"]), 1):
        print(f"lane {i}: {len(ks)} races, ~{sec / 60:.0f} min ({sec} s incl. {OVERHEAD_S} s per race): {' '.join(ks)}")


def race_of(rel, path, vid2race):
    """The race of a live.json: a race key in its path, else the video id in its "video" field."""
    hits = set(RACE_IN_PATH.findall(str(rel.parent)))
    if len(hits) == 1:
        return hits.pop()
    try:
        video = str(json.loads(path.read_text(encoding="utf-8")).get("video", ""))
    except (OSError, ValueError, AttributeError):
        return None
    keys = {k for v, k in vid2race.items() if v in video}
    return keys.pop() if len(keys) == 1 else None


def merge(a):
    specs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in a.lanes_json]
    if not specs or any(x != specs[0] for x in specs[1:]):
        die("the lanes' lanes.json differ (or none given): the lanes were synced with different splits")
    want, n = specs[0]["all"], specs[0]["lanes"]
    if len(a.lane_out) != n:
        die(f"{len(a.lane_out)} lane out dirs for {n} lanes")
    vid2race = {r["video_id"]: k for k, r in release().items()}
    found, files, unknown, conflicts, incomplete = {}, {}, [], [], []
    for i, d in enumerate(map(Path, a.lane_out), 1):
        if not d.is_dir() or d.is_symlink():
            die(f"lane {i} out dir missing: {d}")
        for cur, dirs, fs in os.walk(d):
            dirs[:] = sorted(x for x in dirs if not (Path(cur) / x).is_symlink())
            for name in sorted(fs):
                p = Path(cur) / name
                if p.is_symlink() or not p.is_file() or name == ".run_races.lock":
                    continue
                rel, h = p.relative_to(d), sha256(p)
                if not RACE_IN_PATH.search(str(rel.parent)) and name != "live.json":
                    rel = Path(f"_lane{i}") / rel  # the lane's own records (run_races.py status.tsv, env.txt, ...)
                if rel in files and files[rel][1] != h:
                    conflicts.append(f"{rel} (lanes {files[rel][0]} and {i})")
                files.setdefault(rel, (i, h, p))
                if name == "live.json":
                    k = race_of(p.relative_to(d), p, vid2race)
                    if not k:
                        unknown.append(f"lane {i}: {rel}")
                    elif not (p.parent / "DONE").is_file():
                        incomplete.append(f"{k} (lane {i}: {rel.parent} has no DONE)")
                    else:
                        found.setdefault(k, []).append(f"lane {i}: {rel}")
    missing = [k for k in want if k not in found]
    dup = {k: v for k, v in sorted(found.items()) if len(v) > 1}
    extra = sorted(k for k in found if k not in want)
    bad = [f"missing ({len(missing)}): {' '.join(missing)}"] if missing else []
    bad += [f"duplicated: {k}: {'; '.join(v)}" for k, v in dup.items()]
    bad += [f"not in the races file: {' '.join(extra)}"] if extra else []
    bad += [f"race unknown: {u}" for u in unknown] + [f"different files at the same path: {c}" for c in conflicts]
    bad += [f"not DONE (failed or incomplete): {x}" for x in incomplete]
    if bad:
        print("MERGE FAILED\n" + "\n".join(bad), file=sys.stderr)
        raise SystemExit(1)
    out = Path(a.out_dir)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    for rel, (_, _, p) in sorted(files.items()):
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, tmp / rel)
    rec = {"races": {k: v[0] for k, v in sorted(found.items())}, "lanes": n, "files": len(files)}
    (out.parent / "merge.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    if out.exists():
        out.rename(out.with_name(f"{out.name}.prev-{time.strftime('%Y%m%d-%H%M%S')}"))
    tmp.rename(out)
    print(f"merged {len(found)} races from {n} lanes ({len(files)} files) -> {out}; each race exactly once")


def summary(a):
    ev = release()
    code = code_files(allow_missing=a.allow_missing)
    parts = [f"code {len(code)} files"]
    for k, what in (("runtime", "runtime"), ("cards", "cards")):
        d = getattr(a, k)
        if d and Path(d).is_dir():
            fs = tree(d, what)
            parts.append(f"{what} {len(fs)} files {sum((Path(d) / f).stat().st_size for f in fs) / 1e6:.0f} MB")
        elif a.allow_missing:
            parts.append(f"{what} not given or missing (dry run)")
        else:
            die(f"{what} dir missing: {d!r}")
    vdir = Path(a.videos) if a.videos else None
    have = [r for r in ev.values() if vdir and (vdir / Path(r["mp4"]).name).is_file()]
    if len(have) != len(ev) and not a.allow_missing:
        die(f"{len(ev) - len(have)} of {len(ev)} eval videos missing in {a.videos!r}")
    parts.append(f"videos {len(have)}/{len(ev)} eval mp4 {sum(r['mp4_bytes'] for r in ev.values()) / 1e9:.2f} GB")
    if a.races_file and Path(a.races_file).is_file():
        keys = read_races(a.races_file, ev)
    elif a.allow_missing:
        keys = sorted(ev)
        parts.append("races file not given or missing (dry run: all eval races)")
    else:
        die(f"races file missing: {a.races_file!r}")
    spec = lanes_spec(keys, ev, a.lanes, a.smoke_race)
    parts.append(f"lane {a.lane}/{a.lanes}: races {len(spec['split'][a.lane - 1])} of {len(keys)} "
                 f"(~{spec['seconds'][a.lane - 1] / 60:.0f} min)")
    print("; ".join(parts))


def estimate(a):
    ev = release()
    keys = [a.race] if a.race else sorted(ev) if a.all_eval else read_races(a.races_file, ev)
    bad = [k for k in keys if k not in ev]
    if bad:
        die(f"not eval races: {bad}")
    if a.lanes > 1:  # this lane's share (the smoke race pinned to lane 1, as in build)
        keys = lanes_spec(keys, ev, a.lanes, os.environ.get("ONAIR_IDENT_SMOKE_RACE") or SMOKE_RACE)["split"][a.lane - 1]
    keys = [k for k in keys if k not in set(a.skip.replace(",", " ").split())]
    print(len(keys) if a.count else int(sum(ev[k]["duration_s"] + a.overhead for k in keys) + 0.999))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out_dir")
    b.add_argument("--check-lanes", nargs="*", default=[], help="other lanes' lanes.json: must hold the same split")
    s = sub.add_parser("summary")
    s.add_argument("--allow-missing", action="store_true")
    sp = sub.add_parser("split")
    for p in (b, s, sp):
        for k in ("--runtime", "--videos", "--cards", "--races-file"):
            p.add_argument(k, default="")
        p.add_argument("--lanes", type=int, default=int(os.environ.get("LANES") or 1))
        p.add_argument("--lane", type=int, default=int(os.environ.get("LANE") or 1))
        p.add_argument("--smoke-race", default=os.environ.get("ONAIR_IDENT_SMOKE_RACE") or SMOKE_RACE)
    m = sub.add_parser("merge")
    m.add_argument("out_dir")
    m.add_argument("--lanes-json", nargs="+", required=True)
    m.add_argument("--lane-out", nargs="+", required=True)
    e = sub.add_parser("estimate")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--races-file")
    g.add_argument("--race")
    g.add_argument("--all-eval", action="store_true")
    e.add_argument("--overhead", type=float, default=float(os.environ.get("ONAIR_IDENT_OVERHEAD_S", OVERHEAD_S)))
    e.add_argument("--skip", default="", help="race keys to leave out (done earlier), space or comma separated")
    e.add_argument("--lanes", type=int, default=1, help="with --lane: estimate that lane's share of the races")
    e.add_argument("--lane", type=int, default=1)
    e.add_argument("--count", action="store_true", help="print the number of races instead of seconds")
    a = ap.parse_args(argv)
    if a.cmd == "estimate":
        return estimate(a)
    if a.cmd == "merge":
        return merge(a)
    a = inputs(a)
    if a.lanes == 1:
        a.lane = 1
    return {"build": build, "summary": summary, "split": split_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
