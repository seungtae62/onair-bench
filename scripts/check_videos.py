"""Check downloaded race videos against data/release/onair-v1/manifest.json before reusing its clock alignment.

start_offset_s (video time of the official start) was measured on the recorded files. A fresh download can differ in
bytes (re-muxing) while showing the same timeline; the alignment holds when resolution, fps and video frame count
match. sha256 equality is reported but not required.

Usage: uv run python -I -B scripts/check_videos.py [--races R ...] [--video-dir DIR]   (default: ONAIR_VIDEO_DIR or
data/raw/video/mp4). Exit 1 if any video is missing or its timeline differs.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/release/onair-v1/manifest.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--races", nargs="+")
    ap.add_argument("--video-dir", default=os.environ.get("ONAIR_VIDEO_DIR", str(ROOT / "data/raw/video/mp4")))
    a = ap.parse_args(argv)
    races = json.loads(MANIFEST.read_text())["races"]
    if a.races:
        races = [r for r in races if r["race_key"] in set(a.races)]
    bad = same_bytes = 0
    for r in races:
        p = Path(a.video_dir) / f"{r['video_id']}.mp4"
        if not p.is_file():
            print(f"MISSING  {r['race_key']} {p.name}")
            bad += 1
            continue
        reader = imageio_ffmpeg.read_frames(str(p))
        meta = next(reader)
        reader.close()
        n, secs = imageio_ffmpeg.count_frames_and_secs(str(p))
        got = (tuple(meta["size"]), round(meta["fps"], 3), n)
        want = ((r["width"], r["height"]), round(r["fps"], 3), r["frame_count"])
        ok = got == want
        same = sha256(p) == r["mp4_sha256"]
        same_bytes += same
        print(f"{'OK      ' if ok else 'DIFFERS '} {r['race_key']} {p.name} size {got[0]} fps {got[1]} frames {n} "
              f"video {secs:.2f} s" + ("" if ok else f" (manifest {want[0]} {want[1]} {want[2]})")
              + ("; same bytes" if same else "; bytes differ"))
        bad += not ok
    print(f"{len(races)} videos, {bad} missing or different timeline, {same_bytes} byte-identical")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
