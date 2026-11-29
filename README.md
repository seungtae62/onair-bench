# ON-AIR: live horse-race commentary benchmark

ON-AIR measures live commentary systems on real horse races. A system watches a Seoul (KRA) race video as if live,
with the on-screen running-order band masked, and speaks timed lines; the benchmark extracts claims from every line
and scores them against the official KRA records at the official checkpoints. Four metric groups:
confirmed-information utterance rate (CIU: does the system say correct pre-race facts when it cannot see the order
with confidence), latency, accuracy of the stated order, and similarity to the broadcast commentary. The release
holds 52 evaluation races (2026-11-01 to 2026-11-15), six baselines from the prior work (B1-B6), a shared scorer, and
a slot for the team's own model.

## Layout

```
commentary/            live harness: run.py (offline / realtime replay, budget, verify), order_stream.py (shared
                       VLM order stream for B3/B4), systems/ (baseline plugins B1 B3 B4 B5, floor, oracle, team
                       template), prompts/, tests/; own uv project
gpu_baselines/         B2 LiveCC and B6 Proact-VL runners, cloud scripts (AWS, dry-run first), env pins, CPU tests
src/
  dataset.py           loader of the frozen release (systems get only Race.card() + the video)
  freeze_dataset.py    release build and verify
  claims/              frozen rule-based claim extractor (v3.3)
  scoring/             metrics_v1.py (the metric suite), compare_systems.py, judge / truth / facts, legacy score_run.py
  confirmed/           confirmed-information sheet builder
  tests_*/             builder and dataset tests
team_model/            contract, adapter (convert.py) and demo for the team's own model
data/
  release/onair-v1/    frozen labels, splits, manifest (hashes of everything)
  processed/           tables the harness and scorer read (records, alignment, video index, cap colours)
  interim/sheets/      confirmed-information sheets (one JSON per race)
  interim/captions/    YouTube caption word timings (human reference)
  raw/records/         KRA result pages per race (sheet builder input, verify)
  raw/video/mp4/       caption .vtt files; race videos go here (not in the repository)
  raw/krbc_whisper/    SHA256SUMS and README for the team Whisper transcripts (group-4 reference; not included)
docs/                  metrics.md, baselines.md, confirmed_info.md, data.md, reproducibility.md
scripts/               video download / check, WordNet fetch
results/               run outputs (git-ignored, except the frozen extractor hash lists)
```

Code comments cite internal design notes (`notes/*.md`); their public versions are in `docs/` (mapping in
`EXPORT_NOTES.md`).

## Setup

- [uv](https://docs.astral.sh/uv/) and Python 3.14 (pinned in `.python-version` and `commentary/.python-version`; `uv sync`
  fetches it when missing; the harness accepts 3.13-3.14).
  ffmpeg comes with the `imageio-ffmpeg` package; no system ffmpeg is needed.
- Two environments, both from their lock files:

```
uv sync --frozen                    # repository root: scorer, data tools (src/, scripts/, team_model/)
(cd commentary && uv sync --frozen) # harness and its tests (also runs the gpu_baselines CPU tests)
scripts/fetch_nltk_data.sh          # WordNet for METEOR (similarity group), into data/external/nltk_data
```

- Optional GPU environment for B2 / B6: built on a rented GPU instance by `gpu_baselines/env/remote_setup.sh`
  (pinned requirements and weight hashes in `gpu_baselines/env/`); see `gpu_baselines/README.md`.
- Keys, only for paid runs: `OPENROUTER_API_KEY` (harness, order stream, embeddings) in the environment or as a
  `KEY=VALUE` line in `~/.env`; never printed or written to run dirs. Optional: `HF_TOKEN` (Proact-VL weights),
  `DATA_GO_KR_SERVICE_KEY` (sheet builder API path).

## Data preparation

```
uv run python -I -B src/freeze_dataset.py verify data/release/onair-v1 --no-videos   # labels, splits, captions, pages
scripts/restore_videos.sh                                                           # the 53 race videos (~4.7 GB)
uv run python -I -B scripts/check_videos.py                                         # timeline matches the manifest
```

Videos are not redistributed. The release holds their YouTube ids and URLs (`labels/videos.csv`); the clock alignment
(`start_offset_s`, video time of the official start) is reused as recorded, so a downloaded video must match the
manifest's resolution, fps and frame count (`check_videos.py`). With the videos elsewhere, set `ONAIR_VIDEO_DIR`.
Details: `docs/data.md`.

## Quick start (mock, one race, no keys)

Without any video (the plugins below read no frames):

```
team_model/examples/run_demo.sh                 # template plugin + adapter, verified and scored
cd commentary
uv run python -I run.py run ../results/$(date +%Y%m%d-%H%M)-floor-oracle --race 1-20261107-04 --mock \
  --backend openrouter --model openai/gpt-6-luna --provider-only openai --price-in 0.1 --price-out 0.5 \
  --oracle-stream --jobs sys:floor_colour:masked,sys:oracle_template:masked
uv run python -I run.py verify ../results/<that dir>
```

With the video of race `1-20261107-04` (`n9Gdr-BcDC4.mp4`), every baseline has a mock mode: replace `--race` and the
jobs in the commands of the next section and keep `--mock`.

## Running the baselines (masked condition)

Run from `commentary/`, one run dir per race and system. Mock first (add `--mock`, plus `--mock-latency-s` /
`--mock-jitter-s` for realtime runs), `run.py verify` each run dir, then paid: no `--mock`, `--budget-usd` set.

```
LUNA="--backend openrouter --model openai/gpt-6-luna --provider-only openai --price-in 0.1 --price-out 0.5 --reasoning-effort low"
# B1 Video2Text-style pause-aware prompting
uv run python -I run.py run RUN_DIR --race R $LUNA --jobs sys:video2text:masked --realtime dynamic --chunk-s 1.0 --fps 2
# B5 agentic VLM, one tool round (primary: unbounded, no stream)
uv run python -I run.py run RUN_DIR --race R $LUNA --jobs sys:agentic_vlm:masked --realtime latest --chunk-s 2.5 \
  --fps 2 --sys-opt variant=unbounded
# B3 ungated writer and B4 verifier-gated writer, reading the shared order stream (next section; realtime only)
uv run python -I run.py run RUN_DIR --race R $LUNA --jobs sys:writer_ungated:masked,sys:verifier_gated:masked \
  --stream STREAM_DIR/stream.jsonl --realtime queue --chunk-s 2.5
```

B2 LiveCC and B6 Proact-VL run on a rented GPU: pre-encode the clips locally
(`commentary/.venv/bin/python -I gpu_baselines/preencode.py --all --profiles livecc,proactvl-qwen3vl` from the
repository root), then follow `gpu_baselines/README.md` (every cloud script has `--dry-run`; the plan runs masked only
with `PLAN_ENV="ONAIR_CONDITIONS=masked"`).

`run.py estimate --race R --jobs ...` prints a cost estimate before a paid run. `realtime_matrix.py MATRIX_DIR
--races ... --variants FILE.json --budget-total B` runs races x systems one after another under one budget (see its
docstring; `--dry-run` prints every command). Before reading a stream, check that its window (`config.json`
`policy.pre_s` / `post_s`) equals the B3 / B4 run's (`--pre-s` / `--post-s`, defaults 2.5 / 2.0).

B3 and B4 differ only in the gate (B4 verifies each line against the newest reading, retries, and falls back to an
inventory line). Method details and logged deviations: `docs/baselines.md`.

### Through the Vercel AI Gateway

The gateway takes the harness's OpenRouter request body unchanged. `scripts/vercel_gateway_shim.py` serves it on
localhost: it answers the harness preflight, books the gateway's billed cost as `usage.cost`, and reads
`AI_GATEWAY_API_KEY` (environment or `~/.env`). `run.py`, `realtime_matrix.py` and `order_stream.py run` accept the
redirect only with `--allow-custom-base`.

```
uv run python -I -B scripts/vercel_gateway_shim.py --port 18787 [--cafile CA.pem]   # repository root, keep running
export OPENROUTER_API_BASE=http://127.0.0.1:18787/v1 OPENROUTER_API_KEY=vercel-shim
uv run python -I realtime_matrix.py MATRIX_DIR --races ... --variants FILE.json --budget-total B --allow-custom-base
uv run python -I order_stream.py run STREAM_DIR --race R ... --paid --budget-usd B --price-in P --price-out P \
  --allow-custom-base
```

### Shared order stream (B3, B4)

`commentary/order_stream.py` reads the running order from the newest three masked stills (plus the race card) with
`openai/gpt-6-luna` at reasoning effort low (defaults), one call in flight, at least 2 s apart, replayed on the video
clock. Each row records when the reading existed (`t_available` = dispatch + measured latency), so B3 and B4 see it
only after it would have existed live. One run can cover many races (`--race` repeated); every row carries its race.

```
uv run python -I order_stream.py run STREAM_DIR --race R [--race R ...] --mock --mock-latency-s 2.5 --mock-jitter-s 0.5
uv run python -I -B order_stream.py verify STREAM_DIR           # files, snapshot, causality, budget, bit-exact re-cut, replay
uv run python -I order_stream.py estimate STREAM_DIR [--latency-s 3.0]   # per race and for the 52 eval races
# paid: --paid with --budget-usd B --price-in 0.1 --price-out 0.5 (refused without a budget and prices > 0)
uv run python -I order_stream.py run STREAM_DIR --race R ... --paid --budget-usd B --price-in 0.1 --price-out 0.5
```

Estimated cost for the 52 eval races at luna's measured median latency (about 3 s per call): $1.4-2.1. The stream
keeps the model's own per-runner confidences; B3 / B4 treat a confidence <= 0.5 as unsure. For luna this flag is
uninformative (on 44 probe checkpoints its confidences were nearly all above 0.5 and did not rank right above wrong
orders), and luna's masked-frame order reading is weak (tau-b about 0.21), so B3 / B4 order scores will be low; this
is reported as a limitation, not corrected.

## Scoring and comparing

From the repository root:

```
uv run python -I -B src/scoring/metrics_v1.py results/<ts>-score-<system> --lines RUN_DIRS/*.sys-<system>.masked.jsonl \
  --sheets data/interim/sheets --embed [--gated SOURCE]
uv run python -I -B src/scoring/compare_systems.py results/<ts>-compare --dirs <score dirs> --reference <source>
```

`metrics_v1.py` scores every eval race for every source (no `--races` outside smoke tests), runs the frozen
extractor, and writes `metrics_v1.json`, `per_race.csv` and a manifest of every input hash. `--embed` calls the
embeddings API for group 4 (paid, capped by `--embed-budget-usd`, default $0.05); `--embed-fake` is for mock runs.
B4 is recognised as gated by its step records; any other gated source needs `--gated`. GPU runs (B2, B6) are scored
the same way from their variant dirs. Metric definitions: `docs/metrics.md`.

Two references are not part of this repository. Group 4 (similarity) needs the team's Whisper transcripts in
`data/raw/krbc_whisper/out/` (31 eval races; `data/raw/krbc_whisper/README.md`); without them `metrics_v1.py` refuses
to score unless run with `--no-text`, which leaves group 4 out. The human reference row (claims from the broadcast
captions, `--human-claims`) is not included either; `docs/data.md` section 5 covers both.

## Adding the team model

See `team_model/README.md`: a harness plugin (`commentary/systems/team_template.py`, `sys:<name>`) or, for a model
that runs its own live loop, a JSONL line format with a validator / converter (`team_model/convert.py`). Both are
scored by `metrics_v1.py` exactly like the baselines, including the gate meta contract of the CIU metric.

## Cost estimates (not measured; list prices of 2026-11-28)

| Item | Estimate |
|---|---|
| Shared order stream, openai/gpt-6-luna, 52 races | ~$1.4-2.1 |
| B1 + B3 + B4 + B5 on luna, masked, 52 races | ~$5-6 (about one tenth of the gpt-6.1-terra estimates: B1 ~$12.5, B3 ~$4, B4 <= $11, B5 ~$18-28); the order stream above is extra, not included here |
| B2 LiveCC, g6.xlarge (L4) | ~$4 (cap ~$5.1); ~$9 more if the L4 is too slow and the run moves to an L40S (measured 2026-11-29: L4 smoke RTF 1.087, so the run moved to g6e.xlarge (L40S); masked, `CLOCK=sim`, ~1.05 instance-hours, ~$2.1 at list prices, `results/20261129-gpu-livecc-runs.md`) |
| B6 Proact-VL, g6e.xlarge (L40S), optional | ~$16-32 depending on seeds and the sensitivity run |
| Group-4 embeddings (all-mpnet-base-v2) | well under $0.05 |

The GPU figures assume both conditions; the first evaluation runs masked only (`PLAN_ENV="ONAIR_CONDITIONS=masked"`,
`gpu_baselines/README.md`), which roughly halves the replay hours. Reasoning tokens at effort low are not in the API
estimates yet; read them from the first paid smoke run.

## Tests

```
(cd commentary && uv run python -m pytest tests -q)                       # harness (video tests skip without the video)
commentary/.venv/bin/python -m pytest gpu_baselines/tests -q              # GPU runners with CPU fakes, cloud dry runs
uv run python -I -B src/claims/test_claims.py
uv run python -I -B src/scoring/test_scoring.py
uv run python -I -B src/scoring/test_metrics_v1.py
uv run python -I -B src/scoring/test_confirmed_facts.py
uv run python -I -B src/tests_confirmed/test_confirmed.py
uv run python -I -B src/tests_confirmed/test_no_order_claims.py           # about 4 min
uv run python -I -B src/tests_dataset/test_dataset.py
uv run python -I -B team_model/tests/test_convert.py
```

Skips (each with its reason) until the input exists locally: the race video `n9Gdr-BcDC4.mp4` (harness), the videos
of `1-20261101-01` and `1-20261108-03` (release build), a pre-encoded GPU clip, WordNet (`scripts/fetch_nltk_data.sh`),
the team's Whisper transcripts (group-4 tests), and the internal `vision/rankeval.py` (parity test, never shipped).
Without the human claim files, `test_main_with_sheets` runs its system checks only. The realtime queue timing tests
in `commentary/tests/test_modeb.py` can fail on a loaded machine; rerun them alone
(`(cd commentary && uv run python -m pytest tests/test_modeb.py -k queue -q)`).

## Third-party components and licences

- LiveCC (B2): code showlab/livecc and weights chenjoya/LiveCC-7B-Instruct, Apache-2.0. Downloaded on the GPU
  instance at pinned revisions; not redistributed here.
- Proact-VL (B6): code microsoft/AnthropomorphicIntelligence (Proact-VL), MIT; weights oaaoaa/proactvl_base_qwen3vl
  (and the fallback proactvl_base_liveccbase), CC-BY-NC-4.0, gated on Hugging Face (accept the terms with your own
  account); base Qwen/Qwen3-VL-8B-Instruct, Apache-2.0. Not redistributed here.
- Video2Text (B1): the repository anum94/Video2Text has no licence, so its harness was reimplemented from the paper
  and the behaviour of its code; no code or text was copied from the repository. Only the paper's prompt wording
  (arXiv 2603.02655, Tables 8-9) is quoted, with citation and logged changes
  (`commentary/prompts/systems/video2text_SOURCE.txt`).
- Python dependencies: see the two `uv.lock` files.
- No LICENSE file is included on purpose: the licence for this repository's own code is still to be chosen.

## Before publishing

- [ ] Data rights. Decide per item what may be public (sizes in `EXPORT_NOTES.md`):
  - KRA records: release labels, `data/processed/records/`, raw result pages `data/raw/records/kra_html` and
    `kra_en_html` (Korea Racing Authority; the same records are on data.go.kr under dataset 15063979, whose licence
    is listed as unrestricted; the pages themselves are KRA web content).
  - YouTube-derived: caption files `data/raw/video/mp4/*.en-orig.vtt`, word timings `data/interim/captions/` (the
    human claim files left out of this copy rebuild from them, `docs/data.md` section 5), the playlist index
    `data/processed/video_index.csv` (titles, URLs of the whole playlist).
  - Caption-derived and read at run time: `commentary/prompts/systems/verifier_vocab.txt` (token sets built from the
    captions and card names; B4's verifier loads it).
  - Derived: confirmed-information sheets and `commentary/prompts/systems/confirmed_sheets.txt` (from the KRA pages).
- [ ] Personal data: the KRA runner tables (`labels/runners.csv`, `data/processed/records/runners.csv`, columns
  `owName`, `owNo`) and the raw KRA pages carry horse owner names and ids, many of them private persons. The harness
  and the scorer never read them. Options: publish as is, or strip them; stripping changes the release labels and
  the processed tables, so the release must be re-frozen and its hashes (manifest, sources) re-recorded. Decide
  before any paid run, since run configs record those hashes. Nothing is stripped in this copy.
- [ ] Without the captions or the KRA pages, `freeze_dataset.py verify` reports them missing and the sheet builder
  cannot rebuild; the shipped sheets still work.
- [ ] Licence: choose one for the code and add `LICENSE` (none included).
- [ ] Affiliation, authorship and any institutional IP approval for a public release.
- [ ] Run the secret scan again on the final tree (`EXPORT_NOTES.md` has the commands), then `git init`, review
  `git status`, commit and push.
