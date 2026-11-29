"""Files a GPU-baseline instance needs, relative to the project root: gpu_baselines code, the commentary modules it
imports, the processed race tables, and the pre-encoded clips of one profile for the 52 eval races. No source MP4s
(the clips are cut locally by preencode.py). Stdlib only.

Usage: python3 gpu_baselines/cloud/manifest.py --profile livecc|proactvl-qwen3vl|proactvl-liveccbase
           [--conditions ticker,masked] --list | --sha256 | --summary [--allow-missing]
"""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gpu_baselines"))
import core  # noqa: E402

CODE = ["gpu_baselines/*.py", "gpu_baselines/livecc/*.py", "gpu_baselines/proactvl/*.py", "gpu_baselines/tests/*.py",
        "gpu_baselines/env/*", "gpu_baselines/cloud/*.sh", "gpu_baselines/cloud/*.py", "gpu_baselines/README.md",
        "commentary/racecard.py", "commentary/realtime.py", "commentary/video.py"]
DATA = [f"data/processed/{f}" for f in core.DATA_FILES]


def clips(profile, conditions):
    out = []
    for rk in core.eval_races():
        for c in conditions:
            rec = core.clip_record(profile, rk, c)
            out += [rec, rec.with_name(f"{rk}.{c}.mp4")]
    return out


def files(profile, conditions, allow_missing=False):
    out = []
    for pat in CODE + DATA:
        hits = sorted(p for p in ROOT.glob(pat) if p.is_file())
        if not hits:
            raise FileNotFoundError(pat)
        out += hits
    cl = clips(profile, conditions)
    missing = [str(p.relative_to(ROOT)) for p in cl if not p.exists()]
    if missing and allow_missing:
        print(f"WARNING: {len(missing)} of {len(cl)} clip files missing (dry run only)", file=sys.stderr)
        cl = [p for p in cl if p.exists()]
    elif missing:
        raise FileNotFoundError(f"{len(missing)} clip files missing (run preencode.py --all --profiles {profile}): "
                                f"{missing[:4]}")
    return [p.relative_to(ROOT) for p in dict.fromkeys(out + cl)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", required=True)
    ap.add_argument("--conditions", default="ticker,masked")
    ap.add_argument("--allow-missing", action="store_true", help="--summary only: report missing clips (dry runs)")
    g = ap.add_mutually_exclusive_group(required=True)
    for m in ("--list", "--sha256", "--summary"):
        g.add_argument(m, action="store_true")
    a = ap.parse_args(argv)
    if a.allow_missing and not a.summary:
        ap.error("--allow-missing only with --summary")
    fs = files(a.profile, [c for c in a.conditions.split(",") if c], a.allow_missing)
    if a.list:
        print("\n".join(str(p) for p in fs))
    elif a.sha256:
        for p in fs:
            print(f"{hashlib.sha256((ROOT / p).read_bytes()).hexdigest()}  {p}")
    else:
        mp4 = [p for p in fs if p.suffix == ".mp4"]
        size = sum((ROOT / p).stat().st_size for p in fs)
        print(f"{len(fs)} files, {size / 1e6:.0f} MB; {len(mp4)} pre-encoded clips ({a.profile}, "
              f"{sum((ROOT / p).stat().st_size for p in mp4) / 1e6:.0f} MB), 0 source MP4")


if __name__ == "__main__":
    main()
