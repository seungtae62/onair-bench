# Data

Paths are relative to the repository root. Third-party and team data are marked; see the README "Before publishing"
list for what may be redistributed.

## 1. Frozen release `data/release/onair-v1`

- 53 Seoul (KRA meet 1) races of 2026-11-01 to 2026-11-15, aligned to public race videos (YouTube playlist
  PL3XMsroaMWUHOVPZi8uZy49iSWr0UwaPT, channel KRBC International, English commentary).
- Split `eval` = 52 races (`splits.json`). Excluded: `1-20261108-03` (section 4). Touched (used in model comparisons
  before the freeze, flagged for transparency only): 7 races listed in `splits.json`.
- `labels/races.csv` (race conditions, leader furlong splits, official corner order strings), `labels/runners.csv`
  (race card + result), `labels/checkpoints.csv` (rank and cumulative time per runner x checkpoint),
  `labels/checkpoint_timeline.csv` (per race x checkpoint: official order and video time
  `t_video = start_offset_s + t_race`; rows with `duplicate_of = S1F` repeat S1F and are not scored),
  `labels/videos.csv` (video id, URL, duration, alignment).
- `manifest.json`: per race video id, URL, mp4 sha256 / bytes, duration, resolution, fps, frame count,
  `start_offset_s`, `align_ok`, split, label source and raw page hashes; sha256 of every release file, of the source
  tables and of the build code. The release `README.md` is part of the hashed release and is kept as built.
- Loader: `src/dataset.py` (`load_races("eval")`). A system under evaluation receives only `Race.card()` (pre-race
  card, saddle order) and the video; every other field is an answer-key label.
- Check: `uv run python -I -B src/freeze_dataset.py verify data/release/onair-v1 --no-videos` (labels, splits,
  captions, raw record pages); without `--no-videos` also the mp4 sha256 (videos fetched, section 3). Build code that
  is not shipped is reported as drift (warning, see `docs/reproducibility.md`).
- Labels come from the official KRA result pages (`data/raw/records/kra_html`, `kra_en_html`, one Korean and one
  English page per race; third-party: Korea Racing Authority). The API214_1 cross-check is pending (no key yet).

## 2. Checkpoints, scoring window, conditions

- Checkpoints (Seoul order): S1F, 1C, 2C, 3C, G3F, 4C, G1F, FIN; median 6 scored per race.
- Race window `[start_offset_s - 2.5 s, start_offset_s + winner time + 2 s]` (harness and scorer).
- Conditions: `ticker` = video as broadcast; `masked` = the bottom running-order band blacked out
  (box x 540, y 962, w 1200, h 90 at 1080p, `commentary/video.py`). The band shows the live top-5 order from about
  13-17 s into the race until just after 4C, so in `ticker` a system can read the order off the screen. The first
  evaluation is masked only.

## 3. Videos (not in the repository)

- Fetch: `scripts/restore_videos.sh` (default: the 53 pilot races; yt-dlp + deno + ffmpeg from the root uv env;
  1080p60 H.264 + original English audio) into `data/raw/video/mp4/<video_id>.mp4`. Or point `ONAIR_VIDEO_DIR` at a
  folder that already holds them (read by `src/dataset.py` and `commentary/racecard.py`; `src/freeze_dataset.py`
  always reads `data/raw/video/mp4`).
- Check: `uv run python -I -B scripts/check_videos.py`. The clock alignment (`start_offset_s`) is reused as recorded,
  so a fresh download must show the same timeline: resolution, fps and video frame count must equal the manifest. A
  re-muxed file can differ in bytes; sha256 equality is reported but not required by this check.
- Third-party: race videos and audio belong to the broadcaster / KRA. Do not redistribute.

## 4. Clock alignment and the excluded race

(Release files cite this as `notes/data_inventory.md section 4`.)

- `start_offset_s` = video time of the official start, estimated by OCR of the on-screen race clock (2 fps, running
  readings only). Official cumulative time T happens at video time `start_offset_s + T`. Precision: p10-p90 of the
  per-frame offsets <= 0.1 s; single readings reach +-0.2 s in 21 of 53 videos.
- `align_ok` (|frozen clock - official winner time| <= 0.5 s) holds in 50 of 53 races. Checked on 9 races at 10 fps:
  the clock graphic lags the picture by 0.1-0.2 s (not corrected).
- `1-20261108-03`: the video's gate-to-200 m and gate-to-wire times are both about 0.6 s longer than the official
  times, so labels would be about 0.55 s early. Excluded from timing-based scoring until checked against API214_1 or
  the KRA replay.
- The OCR tool and its cache are not shipped; the alignment is reused from `data/processed/video_alignment.csv` and
  the release manifest.

## 5. Human reference

- YouTube auto captions of the broadcast commentary (track en-orig), as-is: word timings
  `data/interim/captions/<video_id>.words.json` (`[{t, w}]`, t = video seconds) and their source
  `data/raw/video/mp4/<video_id>.en-orig.vtt` (hashed in the manifest). Third-party (YouTube-derived): not for
  redistribution without permission.
- Human reference row: the frozen extractor's claims from these captions (`metrics_v1.py --human-claims`) hold
  caption excerpts and are not part of the public repository, so the scoring commands here have no human row.
  Optional, for local use: they rebuild byte for byte into the git-ignored `data/processed/claims/` with
  `uv run python -I -B src/claims/extract.py --version v3.3 --out data/processed/claims/human_asr_v3.3.jsonl`
  (`--version v2` likewise, v1a with `commentary/_v1a_snapshot/extract.py`); the legacy scorer
  `src/scoring/score_run.py` needs all three.
- Whisper transcripts (team data, not in the public repository): openai/whisper-large-v3-turbo segments of the KRBC
  International audio, one JSON per video (`out/<day folder>/R<nn>_<video_id>.json`, segments with start / end on
  the video clock and text), 283 videos of 28 race days. The benchmark uses the 31 eval races they cover (11-01:
  11/11, 11-07: 10/10, 11-14: 10/10; 11-08 and 11-15 absent) as the group-4 similarity reference. The repository
  keeps only `data/raw/krbc_whisper/SHA256SUMS` (the 31 files the scorer reads) and a `README.md`. To score group 4,
  extract the team's Whisper share there so the files land at `data/raw/krbc_whisper/out/<day folder>/`
  (`README.md` in that folder); the scorer checks each used file against `SHA256SUMS`. Without them `metrics_v1.py`
  refuses group 4; score with `--no-text` instead (groups 1 to 3 and CIU, group 4 omitted).

## 6. Confirmed-information sheets

`data/interim/sheets/<race_key>.json`: pre-race facts per race (`docs/confirmed_info.md`), built from the KRA pages of
section 1; deterministic (`build_sheets.py --local` rebuilds them byte for byte).

## 7. Processed tables read at run time

| File | Read by |
|---|---|
| `data/processed/video_index.csv` | `commentary/racecard.py`, `src/claims/names.py`, `scripts/download_videos.sh` (whole playlist index: race key, video id, title, URL) |
| `data/processed/video_alignment.csv` | `commentary/racecard.py` (start offset per video) |
| `data/processed/records/{races,runners,checkpoints}.csv` | harness card (pre-race fields only), `src/scoring/truth.py` |
| `data/processed/checkpoint_timeline.csv` | scorer, oracle stub stream, GPU replay windows |
| `data/processed/cap_colors.csv` | harness card (saddle number -> cap colour) |

These equal the release labels for the 53 races (the freeze copies them) and are hashed in the manifest `sources`.
