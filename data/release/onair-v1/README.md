# ON-AIR dataset onair-v1

Live horse-race commentary benchmark labels: Seoul (KRA meet 1) races, official checkpoint orders
aligned to public race videos. Built by `src/freeze_dataset.py build`; check with
`uv run python -I src/freeze_dataset.py verify data/release/onair-v1` (re-hashes labels, videos, captions
and raw record pages; exit 1 on any difference). Changed build code or source tables are reported as drift
warnings (`--strict` makes them fail). `--expect-sha <sha256>` pins one build: manifest.json records
`created_utc`, so every rebuild has a new manifest sha256 even when the labels are identical.

## Contents

- 53 races; splits: eval 52. Split assignment: `splits.json` (copy of the build config).
- Excluded (kept in labels, `excluded` in the manifest, not in any split): 1-20261108-03: video gate-to-wire about 0.6 s longer than the official times; excluded from timing-based scoring until checked against API214_1 or the KRA replay (notes/data_inventory.md section 4, user decision 2026-11-20); stays excluded unless the API214_1 diff resolves the gap (report, do not flip)
- Touched (used repeatedly in model comparisons before the freeze): 1-20261101-01, 1-20261101-02, 1-20261101-03, 1-20261101-04, 1-20261101-06, 1-20261107-07, 1-20261107-09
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

Label source: KRA result pages (kra_page); check against the official API214_1: pending.

## Licence and redistribution

- Records (labels/): official KRA race results, parsed from the public KRA result pages. The official
  data.go.kr dataset 15063979 (API214_1, licence "이용허락범위 제한 없음", no restriction) carries the same
  records; that these labels equal the API values is unverified until api214_check = match
  (this build: pending).
- Not redistributed: race videos, audio, captions (incl. the caption-derived human reference), owner
  silk images. The release holds only YouTube
  video ids, URLs, timestamps and hashes; users fetch the videos themselves (scripts/restore_videos.sh)
  and check them against manifest.json.
