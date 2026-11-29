"""What the team-identifier (v12) instance gets, and how each part is checked there. Stdlib only; it hashes the team
runtime as bytes and never imports or runs it.

Groups (remote place):
  code     repo subset -> $REMOTE_ROOT: the identifier instance scripts, this file and the release manifest (race
           durations for the deadline check), and
           ONAIR_IDENT_CODE (default: team_model/identifier/*.py commentary/video.py; globs, space separated)
  runtime  the team runtime dir (RT) -> ~/rt: every file, plus the release's own RT/SHA256SUMS (sha256sum -c there)
  videos   the 52 eval mp4s by file name -> ~/videos, checked against the release manifest's mp4_sha256
  cards    the cards dir built locally beforehand -> ~/cards
  races    the races file (eval race keys, one per line) -> ~/races.txt

Usage: python3 -I gpu_baselines/cloud/identifier_manifest.py build OUT_DIR  (writes <group>.txt / <group>.sha256, races.txt)
       python3 -I gpu_baselines/cloud/identifier_manifest.py summary [--allow-missing]   (writes nothing)
       python3 -I gpu_baselines/cloud/identifier_manifest.py estimate (--races-file F | --race KEY | --all-eval) [--overhead S]
           [--skip KEYS]
           (seconds: race durations + overhead per race; default overhead ONAIR_IDENT_OVERHEAD_S or 60)
Inputs: --runtime RT --videos DIR --cards DIR --races-file F (default: ONAIR_IDENT_RUNTIME, ONAIR_IDENT_VIDEOS,
ONAIR_IDENT_CARDS, ONAIR_IDENT_RACES).
"""

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE = "data/release/onair-v1/manifest.json"
CODE_ALWAYS = ["gpu_baselines/cloud/identifier_setup.sh", "gpu_baselines/cloud/identifier_plan.sh",
               "gpu_baselines/cloud/identifier_manifest.py", "gpu_baselines/cloud/identifier.requirements.txt", RELEASE]
CODE_DEFAULT = "team_model/identifier/*.py commentary/video.py"
RACE_KEY = re.compile(r"^[0-9]-[0-9]{8}-[0-9]{2}$")
OVERHEAD_S = 60  # per race: python + torch start, model load, clock read, output write (estimate)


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


def read_races(path, eval_races):
    p = Path(path)
    keys = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    bad = [k for k in keys if not RACE_KEY.match(k) or k not in eval_races]
    if bad:
        die(f"{p}: not eval race keys: {bad[:5]}")
    if len(set(keys)) != len(keys):
        die(f"{p}: duplicate race keys")
    if not keys:
        die(f"{p}: no race keys")
    return keys


def videos(vdir, eval_races, hash_local):
    """(file name, expected sha256, bytes) for every eval race; the local copy must match (size, and sha256 if asked)."""
    out = []
    for k, r in sorted(eval_races.items()):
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
    return a


def build(a):
    ev = release()
    out = Path(a.out_dir)
    for k in ("runtime", "videos", "cards", "races_file"):
        if not getattr(a, k):
            die(f"--{k.replace('_', '-')} (or its ONAIR_IDENT_* variable) is required")
    races = read_races(a.races_file, ev)
    code = code_files()
    rt = tree(a.runtime, "runtime")
    n_sums = runtime_check(a.runtime)
    cards = tree(a.cards, "cards")
    vids = videos(a.videos, ev, hash_local=True)
    out.mkdir(parents=True, exist_ok=True)
    w = lambda name, lines: (out / name).write_text("".join(f"{x}\n" for x in lines), encoding="utf-8")  # noqa: E731
    w("code.txt", code)
    w("code.sha256", [f"{sha256(ROOT / f)}  {f}" for f in code])
    w("runtime.txt", rt)
    w("runtime.sha256", [f"{sha256(Path(a.runtime) / f)}  {f}" for f in rt])
    w("cards.txt", cards)
    w("cards.sha256", [f"{sha256(Path(a.cards) / f)}  {f}" for f in cards])
    w("videos.txt", [v[0] for v in vids])
    w("videos.sha256", [f"{v[1]}  {v[0]}" for v in vids])
    w("races.txt", races)
    size = lambda d, fs: sum((Path(d) / f).stat().st_size for f in fs)  # noqa: E731
    print(f"code {len(code)} files {size(ROOT, code) / 1e6:.1f} MB; runtime {len(rt)} files {size(a.runtime, rt) / 1e6:.0f} MB "
          f"(SHA256SUMS {n_sums} OK here); videos {len(vids)} {sum(v[2] for v in vids) / 1e9:.2f} GB (sha256 = release "
          f"manifest, OK here); cards {len(cards)} files; races {len(races)} -> {out}", file=sys.stderr)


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
        parts.append(f"races {len(read_races(a.races_file, ev))}")
    elif a.allow_missing:
        parts.append("races file not given or missing (dry run)")
    else:
        die(f"races file missing: {a.races_file!r}")
    print("; ".join(parts))


def estimate(a):
    ev = release()
    keys = [a.race] if a.race else sorted(ev) if a.all_eval else read_races(a.races_file, ev)
    keys = [k for k in keys if k not in set(a.skip.replace(",", " ").split())]
    bad = [k for k in keys if k not in ev]
    if bad:
        die(f"not eval races: {bad}")
    print(int(sum(ev[k]["duration_s"] + a.overhead for k in keys) + 0.999))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("out_dir")
    s = sub.add_parser("summary")
    s.add_argument("--allow-missing", action="store_true")
    for p in (b, s):
        for k in ("--runtime", "--videos", "--cards", "--races-file"):
            p.add_argument(k, default="")
    e = sub.add_parser("estimate")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--races-file")
    g.add_argument("--race")
    g.add_argument("--all-eval", action="store_true")
    e.add_argument("--overhead", type=float, default=float(os.environ.get("ONAIR_IDENT_OVERHEAD_S", OVERHEAD_S)))
    e.add_argument("--skip", default="", help="race keys to leave out (done earlier), space or comma separated")
    a = ap.parse_args(argv)
    if a.cmd == "estimate":
        return estimate(a)
    a = inputs(a)
    return build(a) if a.cmd == "build" else summary(a)


if __name__ == "__main__":
    main()
