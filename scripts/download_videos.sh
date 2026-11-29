#!/usr/bin/env bash
# Download race videos listed in data/processed/video_index.csv for a date range.
# Usage: scripts/download_videos.sh FROM_YYYYMMDD TO_YYYYMMDD [MEET]
# Output: data/raw/video/mp4/<video_id>.mp4 (+ .info.json, English captions)
# Resumable: finished ids are recorded in data/raw/video/download_archive.txt;
# missing captions are retried on every run.
set -euo pipefail
cd "$(dirname "$0")/.."

FROM=${1:?from date YYYYMMDD}
TO=${2:?to date YYYYMMDD}
MEET=${3:-1}
OUT=data/raw/video/mp4
LIST=data/raw/video/batch_${FROM}_${TO}_m${MEET}.txt
mkdir -p "$OUT"

uv run python -I - "$FROM" "$TO" "$MEET" "$LIST" <<'PY'
import csv, sys
lo, hi, meet, dst = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = [r for r in csv.DictReader(open("data/processed/video_index.csv", encoding="utf-8"))
        if lo <= r["rc_date"] <= hi and r["meet"] == meet]
with open(dst, "w") as f:
    for r in rows:
        f.write(r["url"] + "\n")
print(f"{len(rows)} videos -> {dst}")
PY

SUBS=(--write-subs --write-auto-subs --sub-langs "en,en-US,en-orig" --sub-format vtt)

# 1080p60 H.264 video + original-language (English) AAC audio, merged to mp4.
rc=0
uv run yt-dlp \
  --js-runtimes deno --remote-components ejs:github \
  -f "bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a][format_note*=original]/bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/b[ext=mp4]" \
  --merge-output-format mp4 \
  --ffmpeg-location "$(uv run python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" \
  --write-info-json --no-write-playlist-metafiles \
  "${SUBS[@]}" \
  --download-archive data/raw/video/download_archive.txt \
  --sleep-interval 2 --max-sleep-interval 5 \
  --no-overwrites --ignore-errors \
  -o "$OUT/%(id)s.%(ext)s" \
  -a "$LIST" || rc=$?

# A failed caption fetch (e.g. HTTP 429) is only a warning and the id still enters the
# archive, so retry captions, without the archive, for batch videos with an mp4 but no .vtt.
missing=()
while read -r url; do
  id=${url##*v=}
  [[ -f "$OUT/$id.mp4" ]] || continue
  [[ -f "$OUT/$id.en-orig.vtt" ]] || missing+=("$url")  # en-orig is the track parse_vtt prefers
done <"$LIST"
echo "${#missing[@]} downloaded videos without captions"
if ((${#missing[@]})); then
  uv run yt-dlp \
    --js-runtimes deno --remote-components ejs:github \
    --skip-download "${SUBS[@]}" \
    --sleep-subtitles 5 --sleep-interval 2 --max-sleep-interval 5 \
    --ignore-errors \
    -o "$OUT/%(id)s.%(ext)s" \
    "${missing[@]}" || rc=$?
fi
exit "$rc"
