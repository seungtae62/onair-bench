# Reproducibility

## Rules

- Mock first. Every harness, stream and GPU path has an offline mode (`--mock`, `--fake`, `--dry-run`) that builds the
  exact requests without a key or a network call. Run it, `verify` it, and read the estimate before any paid run.
- Paid calls need an explicit opt-in and a budget: `commentary/run.py run` sends requests only without `--mock` and
  with `OPENROUTER_API_KEY` set (environment, or a `KEY=VALUE` line in `~/.env`; keys are never printed or written to
  run dirs), and stops at `--budget-usd` (default 1.0, per run dir; every call is pre-checked against the request's
  maximum cost). `commentary/order_stream.py run` needs `--paid --budget-usd B --price-in P --price-out P`.
  `commentary/realtime_matrix.py` splits `--budget-total` over runs (`--per-run-cap`) and stops when it is spent.
  GPU scripts only print their calls with `--dry-run`; real runs need AWS settings (`gpu_baselines/README.md`).
- One run dir per run: `results/<YYYYMMDD-HHMM>-<name>/` (git-ignored). A finished or failed run dir is never
  reused; realtime runs cannot be resumed.
- Every eval race is scored for every system; `--races` is for smoke tests only.

## What a run dir holds

`commentary/run.py run RUN_DIR ...` writes, also on failure, Ctrl-C or SIGTERM:

- `code/` (snapshot of `commentary/` code and prompts + `SHA256SUMS`), `config.json` (all settings, prompt file
  hashes, source video sha256), `command.txt`, `env.txt` (`uv pip freeze`), `run.log`;
- per job: `<race>.<job>.jsonl` (lines), `calls/<race>.<job>.jsonl` (one row per step or call: request id, provider,
  usage, cost, latency, raw reply, step meta), `requests/`, `responses/`, `media/` (cut stills, unless
  `--no-save-media`), `realtime/` cut records;
- `metrics.json` (cost, realtime lag / coverage per job) and `manifest.json` (sha256 of every file).

`run.py verify RUN_DIR` re-checks every record, re-cuts media from the source video (`--max-recut N`, 0 = none) and
replays every `sys:` step from the logged replies with the run's own code snapshot (same requests, same lines).
Exit 0 PASS, 1 FAIL, 3 PARTIAL. `order_stream.py verify` and `gpu_baselines/core.py verify` do the same for the
stream and GPU runs.

## Scoring

- `src/scoring/metrics_v1.py OUT_DIR --lines ...` writes `manifest.json` with the sha256 of the code, every input
  (lines, claims, calls, streams, sheets, Whisper files), the release manifest, `uv.lock`, the WordNet zip, and the
  outputs. It refuses a non-frozen claim extractor.
- `src/scoring/compare_systems.py` refuses dirs scored with different signatures (metrics version, parameters,
  embedders, release, facts, sheets, references) and dirs whose outputs differ from their manifest.
- Embeddings for group 4 are paid (OpenRouter) and called only with `--embed` (cap `--embed-budget-usd`, default
  0.05); vectors are cached per text hash (`--embed-cache`). `--embed-fake` is for mock runs and tests;
  compare_systems refuses fake-embedded dirs unless `--allow-fake`.
- Legacy scorer: `src/scoring/score_run.py RUN_DIR` (claims + v0 scores in one versioned dir; `--verify` replays it).
  It needs the human claim files, which are not in the repository (rebuild: `docs/data.md` section 5).

## Pinned inputs

| Item | Pin |
|---|---|
| Release labels | `data/release/onair-v1/manifest.json` sha256 `301405e0cc940e69b16cb398113866e5333e9624783ac7f09fe02247e5e7f2f5` (`freeze_dataset.py verify --expect-sha ...`) |
| Claim extractor v3.3 | `results/20261120-2143-claims-v3.3/code_sha256.txt` (`extract.py`, `names.py`); v3.4 list kept for the legacy scorer |
| Whisper reference | `data/raw/krbc_whisper/SHA256SUMS` (the 31 transcripts the scorer reads; the transcripts are team data, not in the repository) |
| WordNet (METEOR) | `wordnet.zip` `cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59`, `omw-1.4.zip` `3b941e664852f3297b6040236626065796a2aaf7d7f9eec8779a3beaa1096c2d` (`scripts/fetch_nltk_data.sh` prints both) |
| Python environments | `uv.lock` (scorer, data tools), `commentary/uv.lock` (harness), `gpu_baselines/env/*.requirements.txt` + `expected_weights.json` (GPU, Hub revisions and weight sha256) |

`freeze_dataset.py verify` also reports drift (warning only): build code listed in the manifest that is not shipped
(`src/align_clock.py`, `src/build_video_index.py`, `src/build_checkpoint_timeline.py`, `src/parse_vtt.py`) and
`scripts/restore_videos.sh` (comments edited). Labels and splits are checked byte for byte.

## Timing-sensitive tests

A few realtime tests bound wall-clock lag. On a loaded machine they skip through `commentary/tests/loadguard.py`
instead of failing; a skip there means "re-run on an idle machine", not a pass.

## Results layout for experiment runs

Each run dir also gets, when created by a person or a driver script: `config.yaml` or `config.json` (settings,
dataset / model versions, seed), `command.txt` (the exact command; commit hash and `git status --short`), `env.txt`
(Python, packages, GPU), `metrics.json`, and the full log. Failed and stopped runs are kept and listed with a reason.
