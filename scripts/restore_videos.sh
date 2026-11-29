#!/usr/bin/env bash
# Download the race videos (they are not in the repository) and check their format.
# An existing download_archive.txt is trimmed to the ids whose mp4 is present, so missing videos are fetched again.
#
# Source: YouTube playlist PL3XMsroaMWUHOVPZi8uZy49iSWr0UwaPT ("SEOUL RACE",
# channel "KRBC International", English commentary).
# Race index: data/processed/video_index.csv; details: docs/data.md.
# Format: 1080p60 H.264 + original English AAC, merged to mp4 (scripts/download_videos.sh).
#
# Usage: scripts/restore_videos.sh [FROM_YYYYMMDD TO_YYYYMMDD [MEET]]
#   default: the pilot set, Seoul 2026-11-01 .. 2026-11-15 (53 races)
# Needs uv (`uv run` installs the project env: yt-dlp, deno, ffmpeg) and outbound access to
# YouTube and GitHub (yt-dlp fetches its EJS challenge solver from GitHub).
set -euo pipefail
cd "$(dirname "$0")/.."

FROM=${1:-20261101}
TO=${2:-20261115}
MEET=${3:-1}
OUT=data/raw/video/mp4
ARCHIVE=data/raw/video/download_archive.txt
LIST=data/raw/video/batch_${FROM}_${TO}_m${MEET}.txt

# A copied archive lists every id as done, so download_videos.sh would skip them.
# Keep only the ids whose mp4 is present on this machine.
if [[ -f $ARCHIVE ]]; then
  tmp=$(mktemp)
  trap 'rm -f "$tmp"' EXIT
  while read -r site id || [[ -n $site ]]; do
    if [[ -s $OUT/$id.mp4 ]]; then printf '%s %s\n' "$site" "$id"; fi
  done <"$ARCHIVE" >"$tmp"
  echo "archive: dropped $(( $(wc -l <"$ARCHIVE") - $(wc -l <"$tmp") )) ids without an mp4"
  cat "$tmp" >"$ARCHIVE"  # keeps the archive's inode and mode
fi

rc=0
scripts/download_videos.sh "$FROM" "$TO" "$MEET" || rc=$?
[[ -f $LIST ]] || { echo "no batch list $LIST" >&2; exit $((rc ? rc : 1)); }

# Every batch video must exist and match the format recorded in its .info.json
# (yt-dlp falls back to a low-resolution mp4 when the 1080p60 stream is unavailable).
uv run python -I - "$OUT" "$LIST" <<'PY' || rc=1
import json, os, sys
import imageio_ffmpeg

out, lst = sys.argv[1], sys.argv[2]
urls = open(lst).read().split()
bad = 0
for url in urls:
    vid = url.rsplit("v=", 1)[1]
    path = f"{out}/{vid}.mp4"
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        print("missing:", url); bad += 1; continue
    try:
        info = json.load(open(f"{out}/{vid}.info.json"))
        want = (info["width"], info["height"], round(info["fps"]))
    except (OSError, KeyError, TypeError, ValueError):
        want = (1920, 1080, 60)
    try:
        frames = imageio_ffmpeg.read_frames(path)
        meta = next(frames)
        frames.close()
    except Exception as e:
        print("unreadable:", path, e); bad += 1; continue
    got = (*meta["size"], round(meta["fps"]))
    if got != want:
        print("wrong format:", path, "got", got, "want", want); bad += 1
print(f"{len(urls)} videos in range, {bad} missing or wrong")
sys.exit(1 if bad else 0)
PY
exit "$rc"
