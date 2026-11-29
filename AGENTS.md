# AGENTS.md

Instructions for coding agents in this repository. Human documentation: `README.md` and `docs/`.

## Project

ON-AIR is a benchmark for live horse-race commentary.
A system watches a KRA race video as if live, with the running-order band masked, and speaks timed lines.
Each line is scored against the official records.
The repository holds six baselines (B1-B6), a replay harness, a shared scorer and a slot for the team's own model.

## Layout

- `commentary/`: harness (`run.py`), shared order stream (`order_stream.py`), system plugins (`systems/`),
  prompts and tests. It is a separate uv project.
- `gpu_baselines/`: B2 LiveCC and B6 Proact-VL runners and the AWS scripts.
- `src/`: release loader (`dataset.py`), frozen claim extractor (`claims/`), scorer (`scoring/metrics_v1.py`),
  confirmed-information sheet builder (`confirmed/`).
- `team_model/`: how to score the team's model, either as a plugin or via the converter.
- `data/release/onair-v1/`: frozen labels and hashes.

## Setup and checks

```
uv sync --frozen && (cd commentary && uv sync --frozen) && scripts/fetch_nltk_data.sh
(cd commentary && uv run python -m pytest tests -q)
commentary/.venv/bin/python -m pytest gpu_baselines/tests -q
uv run python -I -B src/scoring/test_metrics_v1.py      # the other src suites are listed in README "Tests"
uv run python -I -B team_model/tests/test_convert.py
```

- Run the suites for the code you touched.
- After a harness or plugin change, `run.py verify` must also PASS on a fresh `--mock` run dir.
- Skips are expected when a video (`ONAIR_VIDEO_DIR`), a pre-encoded clip (`gpu_baselines/clips/`), WordNet,
  the team's Whisper transcripts or the human claims are absent.
- Code comments cite internal notes (`notes/*.md`); `EXPORT_NOTES.md` maps them to `docs/`.

## Rules

- Keep unchanged, so new runs stay comparable with the baseline runs:
  `commentary/run.py`, `repro.py`, `llm.py`, `systems/base.py` (plugin contract),
  `src/claims/extract.py` and `names.py`, `data/release/onair-v1/`.
  - The extractor is hash-checked (`results/*/code_sha256.txt`); `metrics_v1.py` refuses to score otherwise.
  - The release is pinned by its manifest.
  - Each run snapshots its code, so old runs still verify; `run.py --resume` refuses after a code change.
  - Propose a change to these instead of making it.
- A score-changing edit to `src/scoring/metrics_v1.py` needs a note in `docs/metrics.md`.
- A baseline's prompts (`commentary/prompts/systems/`) and settings define it.
  Change them only together with a note in `docs/baselines.md`.
- Causality: a system may use only frames and data that exist when it speaks.
  The harness logs and replays this.
- New system:
  - Copy `commentary/systems/team_template.py`.
  - A confidence-gated system logs `meta.order_abstain` on every step and is declared with `--gated` when scored.
  - A model with its own live loop goes through `team_model/convert.py`: top-level `order_abstain` per row,
    `convert.py --gated`, then `metrics_v1.py --gated team:<name>`.
- Paid calls only when the user asks for them.
  - Develop with `--mock`, `--embed-fake` and `--fake` (GPU).
  - Real runs are capped by `--budget-usd`; the order stream also needs `--paid`.
  - `metrics_v1.py --embed` is paid too (cap `--embed-budget-usd`). Without the team's Whisper transcripts
    (`data/raw/krbc_whisper/README.md`) score with `--no-text`.
  - Run every cloud script with `--dry-run` first.
- Secrets (`OPENROUTER_API_KEY`, `HF_TOKEN`, `DATA_GO_KR_SERVICE_KEY`) come from the environment or `~/.env`.
  Never print, log or commit them.
- Never commit videos, clips, run outputs (`results/<run>/`), `.venv` or team data
  (Whisper transcripts, human claims).
- Run scripts as `uv run python -I -B` (pytest as in the commands above).
  Write code, comments and docs in English.
