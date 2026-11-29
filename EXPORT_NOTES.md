# Export notes

This repository is a cleaned copy of the project workspace, made to run and score the benchmark on its own. This
file lists what was left out, what was changed in copied files, and where internal references point.

## Left out

| Item | Why |
|---|---|
| race videos (`*.mp4`), stills, clips, owner silk images and archives | not redistributable; videos are fetched by `scripts/restore_videos.sh` |
| `results/` (run outputs), `reports/`, design review screenshots | run artefacts; only the two frozen extractor hash lists the scorer reads are kept (`results/20261120-2143-claims-v3.3/`, `results/20261120-2157-claims-v3.4/`) |
| `notes/` (internal design notes) | replaced by `docs/` (mapping below) |
| `subtitle/`, `vision/`, `vision_api/`, root `cloud/` | earlier experiments (subtitle and box detection probes, a separate cloud run); nothing kept imports them. The one test that compared against `vision/rankeval.py` skips |
| `src/align_clock.py`, `build_video_index.py`, `build_checkpoint_timeline.py`, `parse_vtt.py` | one-off label pipeline (clock OCR, playlist index, timeline, caption parsing); their outputs are the shipped tables. `freeze_dataset.py verify` lists them as drift (warning) |
| `src/build_silk_index.py`, `src/match_runner_silks.py`, `data/processed/silks/`, `runner_silks.csv` | owner silk matching, not used by the harness or scorer |
| `data/interim/clock/` (OCR cache), `data/interim/captions/*.txt` | not read at run time |
| `data/raw/records/api214/` (API214_1 spec copies), `data/raw/video/*.info.json`, batch lists, logs | not read at run time |
| `data/processed/records/stewards.csv` | not read at run time |
| team Whisper transcripts: `data/raw/krbc_whisper/out/` (283 files), its Korean `README.md` and `SOURCE.txt` | team data, kept out of the public repository (user decision). `SHA256SUMS` is trimmed to the 31 transcripts the scorer reads, and a new English `README.md` says where the team's copy goes. Without them `metrics_v1.py` refuses group 4 (`--no-text` scores the rest) |
| human claim files `data/processed/claims/` (`human_asr_v3.3`, `v2`, `v1a`; all other versions were already left out) | they hold caption excerpts (user decision). Scoring commands have no `--human-claims`, so there is no human row; the legacy scorer needs them. They rebuild byte for byte from the shipped captions (`docs/data.md` section 5) |
| `data/external/nltk_data` (WordNet, 36 MB) | downloaded by `scripts/fetch_nltk_data.sh` (pinned sha256 in `docs/reproducibility.md`) |
| `commentary/analysis/filler_analyze.py` and its test | analysis script, not imported (`realtime_analyze.py` is kept: the harness tests import it) |
| `.venv`, caches, `gpu_baselines/clips/`, `gpu_baselines/cloud/state*/` (also `ONAIR_STATE_DIR` copies such as `state-b2/`), archived keys `*.pem.deleted-*` | generated or local state; state dirs hold the caller's public IP and instance keys |

## Kept although not run directly

- `src/kra_api.py`, `src/fetch_kra_results.py`, `src/diff_records.py`: imported by the sheet builder and the
  dataset tests (KRA page parsing, API client).
- `commentary/_v1a_snapshot/`, `src/scoring/score_run.py`, `score.py`, `compare.py`, `content_time.py`: the legacy
  scorer and its claim snapshot (imported by tests and by `realtime_analyze.py`).
- Raw KRA result pages (`data/raw/records/kra_html`, `kra_en_html`, 53 + 53 pages, 8 MB) and the caption `.vtt`
  files (53, 1.2 MB): the sheet builder reads the pages, and `freeze_dataset.py verify` checks both.

## Changes to copied files

- `commentary/racecard.py`: repository root from the file location or `ONAIR_ROOT` (was an absolute path);
  `ONAIR_VIDEO_DIR` overrides the video folder (as `src/dataset.py`).
- `commentary/run.py`: exports `ONAIR_ROOT` so code snapshots replayed from a run dir read the repository tables.
- `gpu_baselines/cloud/*.sh`, `env/remote_setup.sh`: account id, protected resource ids, Project / CreatedBy tags,
  AWS profile and the remote path are settings (`ONAIR_*`, `AWS_PROFILE`) instead of fixed values; the repository
  root is derived from the script location. `gpu_baselines/README.md` documents them. `remote_plan.sh` also takes
  `ONAIR_CONDITIONS` (default `ticker,masked`, as before; `masked` for the first evaluation). Real (non-dry) runs
  refuse to start unless `ONAIR_PROTECTED_IDS` is set (`none` allowed). The `runs.md` row `remote_plan.sh` prints
  names `metrics_v1.py` instead of the legacy `score_run.py` (which needs the human claim files).
- `gpu_baselines/preencode.py`: a source video outside the repository (`ONAIR_VIDEO_DIR`) is recorded as
  `$ONAIR_VIDEO_DIR/<file>` in the clip record instead of failing on the relative path.
- `src/confirmed/build_sheets.py`: the recorded command no longer names a local path.
- `src/scoring/metrics_v1.py` (made here, applied in the original workspace too): the embeddings key is read from
  `OPENROUTER_API_KEY` in the environment first, then `~/.env` if it exists, with a clear refusal otherwise (no score
  change; test `TestEmbedKey`). The fix for line states written as `{"order": [...]}` came from the original
  workspace and is in this copy.
- `src/scoring/metrics_v1.py` is byte-identical to the original workspace's, which also fixed the silence share of
  GPU turn rows (a turn row with a `text` field is silent only when the text is empty; test
  `test_step_state_gpu_turn_rows`). Before, every turn that spoke into a multi-turn line counted as silent.
- `src/scoring/metrics_v1.py` (made here, mirrored in the original workspace): `whisper_files` refuses with a message
  naming `data/raw/krbc_whisper/out/`, `docs/data.md` and `--no-text` when `SHA256SUMS` is missing or no eval race
  has a transcript (before: a crash on the missing file, or group 4 silently on 0 races); no other change. Test
  `test_refusal_without_transcripts`; the Whisper tests now skip when a transcript listed in `SHA256SUMS` is absent
  (same edit in the original workspace).
- `scripts/restore_videos.sh`: header comments only.
- Tests: `commentary/tests/conftest.py` skips the tests that need the race video `n9Gdr-BcDC4.mp4` when it is
  absent; `src/tests_dataset/test_dataset.py` skips the release-build tests without their two videos;
  `src/scoring/test_metrics_v1.py` reads the B3 / B4 mock output from `src/scoring/fixtures/b3b4_mock/` and skips
  the WordNet and `vision/rankeval.py` tests when those are absent, and `test_main_with_sheets` passes
  `--human-claims` and checks the human ASR row only when `data/processed/claims/human_asr_v3.3.jsonl` exists; `gpu_baselines/tests/test_cloud_dry_run.py`
  uses fake protected ids and the generic defaults; `commentary/tests/test_sys_harness.py` uses `/nonexistent/x`
  instead of `/tmp/x` as an argv placeholder; `commentary/tests/test_sys_fallback_phase.py` has one docstring line
  updated (data resolve through `ONAIR_ROOT`).
- `gpu_baselines/README.md`: settings for a generic AWS account, the masked-only plan, metrics_v1 scoring of a GPU
  run (no `--human-claims`; the legacy `score_run.py` commands are dropped), no internal notes or account details.
- New: `commentary/systems/team_template.py`, `commentary/tests/test_team_template.py`, `team_model/`,
  `scripts/check_videos.py`, `scripts/fetch_nltk_data.sh`, `docs/`, this file, `README.md`, `.gitignore`,
  `.python-version`, `commentary/.python-version`.
- Unchanged on purpose: the frozen extractor (`src/claims/extract.py`, `names.py`, checked by sha256), the release,
  the prompt files (their hashes go into run configs), and the scorer code (identical to the original workspace's),
  so runs here stay comparable with runs made there.

## Internal references in code comments

| Cited as | Public version |
|---|---|
| `notes/metrics_spec.md` (sections 0-7) | `docs/metrics.md` (same section numbers) |
| `notes/baselines_plan.md`, `notes/baselines_lit.md` | `docs/baselines.md` |
| `notes/confirmed_info_spec.md` (sections 1-7) | `docs/confirmed_info.md` (same section numbers) |
| `notes/data_inventory.md`, `notes/dataset_v1.md` | `docs/data.md` (alignment and the excluded race: section 4) |
| `notes/pipeline_design.md` (claim schema, judge rules) | `docs/metrics.md` section 0; the code (`src/claims/extract.py`, `src/scoring/judge.py`) is the reference |
| `results/<run>` paths in comments | earlier internal runs, not shipped |

## Data to decide on before publishing

| Item | Size | Owner / origin |
|---|---|---|
| `data/release/onair-v1` (labels, manifest) | 0.4 MB | derived from KRA official records |
| `data/processed/records/`, `checkpoint_timeline.csv`, `video_alignment.csv`, `cap_colors.csv` | 0.3 MB | KRA records; alignment and cap colours are ours |
| `data/raw/records/kra_html`, `kra_en_html` | 8.0 MB | KRA web pages, as fetched |
| `data/interim/sheets/`, `commentary/prompts/systems/confirmed_sheets.txt` | 1.8 MB | derived from the KRA pages |
| `data/raw/video/mp4/*.en-orig.vtt`, `data/interim/captions/*.words.json` | 1.9 MB | YouTube auto captions of the KRBC International broadcast |
| `commentary/prompts/systems/verifier_vocab.txt` | 0.1 MB | token sets built from those captions and card names |
| `data/processed/video_index.csv` | 0.7 MB | YouTube playlist index (4,529 videos: titles, ids, URLs) |

## Secret and path scan

```
grep -rnIE "sk-or-v1-|sk-[A-Za-z0-9]{32,}|hf_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|ghp_|github_pat_|PRIVATE KEY" \
  --exclude-dir=.venv --exclude-dir=__pycache__ .
grep -rnIE "/home/|/Users/|/tmp/" --exclude-dir=.venv --exclude-dir=__pycache__ .   # expected: /home/ubuntu defaults and this file
```
