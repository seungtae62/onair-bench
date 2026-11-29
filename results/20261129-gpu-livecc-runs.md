# B2 LiveCC GPU run (2026-11-29)

B2 (LiveCC-7B-Instruct, official weights, upstream `live_cc` unchanged, zero-shot) on all 52 eval races, masked condition only, `CLOCK=sim`, queue policy, on an AWS g6e.xlarge (NVIDIA L40S 48 GB) in ap-northeast-2. Scored with `src/scoring/metrics_v1.py` (metrics-v1.3) without group 4 (`--no-text`), as the terra run set (`results/20261129-terra-runs.md`). B6 (Proact-VL) is not part of this run.

## Headline metrics

Macro mean over the 52 races with the 95% race-bootstrap CI. Definitions: `docs/metrics.md`. Columns as in the terra table.

| System | TOR | P_assert | TTM median (s) | Miss rate | Heard top-1 | Recall@3 | CIU | CF precision |
|---|---|---|---|---|---|---|---|---|
| B2 LiveCC-7B-Instruct | 0.038 [0.024, 0.053] | 0.177 [0.138, 0.220] | 3.26 [0.41, 3.79] | 0.962 [0.947, 0.976] | 0.019 [0.006, 0.034] | 0.028 [0.016, 0.042] | 0.022 [0.011, 0.035] | 1.000 [1.000, 1.000] |

- TTM covers the 25 facts B2 stated in time. P_assert is 72 / 407 checkable claims. CIU counts all 1,114 units (prompt mechanism, no gate). CF precision rests on 21 card-fact mentions.
- 225 finish claims, 113 of them before the G1F checkpoint (`group1.headline_passthrough` in `metrics_v1.json`).
- Emission lag over all 2,171 lines: p50 0.44 s, p90 0.74 s, max 3.23 s.
- The backbone and the clock differ from the terra rows (API models, wall clock), so this row sits next to that table only as a reference. It is not a paired comparison.

## Runs, timings and cost

All times 2026-11-29 KST, from `20261129-1837-gpu-b2-ops/command.txt`, the run logs and `cloud_instance.txt`.

| Step | Instance | Time | Result |
|---|---|---|---|
| Setup + smoke (race 1-20261101-01, ticker, sim) | g6.xlarge (L4 24 GB) | launched 18:44, terminated about 19:01 (0.28 h) | RTF 1.087: first turn 9.52 s with warm-up, the other turns 62.22 s for 63 s of media (0.988); latency p50 / p90 0.98 / 1.37 s |
| Move to the L40S | - | 19:00 | applied at the setup smoke, ahead of the plan's 3-race RTF check (rule in the `gpu_baselines/README.md` cost table: RTF > 1 on the L4 -> rerun on g6e.xlarge) |
| Setup + smoke (same race) | g6e.xlarge (L40S 48 GB) | launched 19:10:48, setup 19:11-19:16 | RTF 0.474; latency p50 / p90 0.36 / 0.47 s |
| Plan: 52 races, masked, `PLAN_ENV="ONAIR_CONDITIONS=masked CLOCK=sim"` | g6e.xlarge | 19:17:00-19:56:08 (39.1 min) | 52 / 52 complete; pooled RTF 0.467 (per race 0.344-0.673); compute 2,265 s for 4,849 s of media; 4,745 turns, 2,171 lines, 26 silent turns |
| Fetch + teardown | g6e.xlarge | 19:56:14, terminated about 19:57 (0.77 h since launch) | `core.py verify` PASS (`logs/verify-livecc.log`) |

Cost is the instance hours above times the on-demand list prices in `gpu_baselines/README.md` (2026-11-23, not re-checked). It is not a billed figure: the agent's IAM user cannot read billing.

| Item | Hours | Rate (USD/h) | Cost (USD) |
|---|---|---|---|
| g6.xlarge (L4), smoke only | 0.28 | 0.990 | 0.28 |
| g6e.xlarge (L40S), smoke + plan | 0.77 | 2.288 | 1.76 |
| EBS 200 GB gp3 + public IPv4, both instances | 1.05 | ~0.030 | 0.03 |
| Total | | | ~2.1 |

The estimate before the run was ~$1 + ~$8.8 for this L4-then-L40S path with the wall clock and both conditions. Masked only and `CLOCK=sim` (RTF 0.47) cut the plan to 39 minutes.

## Settings

- Runner: `gpu_baselines/livecc/run_livecc.py --clock sim --conditions masked --rtf-after 3 --rtf-max 1.0` (`command.txt`, `livecc/config.json`). Turns: first [0, 3) s (6 frames), then 1 s turns (2 frames), 2 fps, 728x392, intra-only x264 clips pre-encoded locally (`gpu_baselines/preencode.py`). Per frame, the GPU-side decode matched the clip record's rgb sha256 (52 / 52 races).
- Generation: 16 new tokens per turn, greedy, repetition penalty 1.15, KV cache kept across turns. The race card sits in the previous-commentary slot (`docs/baselines.md`, B2).
- Weights `chenjoya/LiveCC-7B-Instruct` at revision `dbe7415c`, upstream `showlab/livecc` at commit `fdaa91e0`. Every weight file matched `gpu_baselines/env/expected_weights.json` (`livecc/manifest.json`).
- Environment: Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.11 (Ubuntu 24.04), Python 3.11.17, torch 2.6.0+cu124, transformers 4.50.0, flash-attn 2.7.4.post1. The package versions come from `livecc/manifest.json` (`env`). The `pip freeze` in `env.txt` is empty (`uv` was not on the PATH of the remote shell).
- `CLOCK=sim`: virtual time advances by the measured compute of each turn, with the same inputs and emission formula as the wall clock and no idle wait (`gpu_baselines/README.md`, "Clocks").
- Scoring: `metrics_v1.py results/20261129-2004-score-livecc --lines results/20261129-1916-gpu-livecc/livecc/*.masked.jsonl --sheets data/interim/sheets --no-text --hardware 'model:livecc-7b-instruct:sys-livecc:masked=NVIDIA L40S 48 GB (AWS g6e.xlarge, ap-northeast-2), torch 2.6.0+cu124, CLOCK=sim'` (free, no API calls).

## Fixes made during the run

They are applied in this repository in the same commit series:
- `gpu_baselines/cloud/network.sh`: the AZ list from `--output text` is tab-separated, so the first AZ failed the space-delimited match. The output is now piped through `tr '\t' ' '`.
- `gpu_baselines/env/{livecc,proactvl}.requirements.txt`: `setuptools==75.8.0` is pinned. triton 3.2.0 imports it at runtime, and a uv venv on Python 3.11 does not seed it.

## Limitations

- KV cache beyond the trained length: upstream `live_cc` keeps every turn in the KV cache and never trims it. 36 of 52 races passed the model's 32,768-token limit (max_position_embeddings), and transformers warned once (`logs/livecc.log`). 712 of the 4,745 turns (15%) were generated past that point, with a maximum context of 60,495 tokens (`tokens.context_after` in `livecc/calls/`). Output past the trained length may degrade. We kept upstream unchanged (no trimming or sliding window), so this is part of the baseline as released.
- `CLOCK=sim` measures compute on the L40S. A wall-clock live run on the same GPU should give the same schedule up to timing noise, because the per-race RTF stayed below 1 (max 0.673). This was not checked with a wall-clock run.
- One run with greedy decoding (seed 0): no seed variance. The smokes ran on the ticker condition and are not part of the scored set.
- Group 4 (similarity to the broadcast) is not scored, and there is no human reference row (as in the terra set).
- The run records hold absolute paths of the machine and instance that ran them (`command.txt`, `config.json`, `manifest.json`, logs). They are kept as recorded, because the manifest and verify cover them.

## Layout and verification

- `20261129-1916-gpu-livecc/`: the run dir as fetched from the instance:
  - `config.yaml`, `command.txt`, `env.txt`, `cloud_instance.txt`, `runs_row.md`, `PLAN_DONE`.
  - `livecc/`: the scored variant dir. It holds one line file per race, `calls/` (one row per turn, with the frames read, causality and timing), `prompts/`, `config.json`, `metrics.json` and `manifest.json`.
  - `setup_smoke/`: the L40S smoke.
  - `logs/`: plan, runner, verify and `nvidia_smi.csv` (peak 23,549 MiB, median utilisation 98%).
- `20261129-1837-gpu-b2-ops/`: `command.txt` (every cloud command, with the two fixes and the L4 -> L40S decision), `test_cloud_dry_run.log` and `l4_setup_smoke/` (the L4 smoke run dir).
- `20261129-2004-score-livecc/`: the `metrics_v1.py` outputs.
- Not committed:
  - The per-run code snapshot under `code/`. Only `code/SHA256SUMS` is kept, and the snapshot holds the original workspace's copies. Byte-identical to this commit: `core.py`, `run_livecc.py`, `run_proactvl.py`, `fakes.py`, `realtime.py`, `video.py`, `cloud/manifest.py`, both requirements files and `expected_weights.json`. The cloud shell scripts (`cloud/*.sh`), `remote_setup.sh`, `preencode.py` and `racecard.py` differ by the export edits listed in `EXPORT_NOTES.md`.
  - The preflight output, the other ops logs and the ops dir's `config.yaml`, `env.txt` and `metrics.json` (`metrics.json` holds the quota request and case ids and an older cost figure). They hold the account id, public IPs, key paths and other resource ids. The instance and AMI ids and the private hostname left in the committed records are harmless.
  - `gpu_baselines/cloud/state*/`, which is ignored.
  - `runs_row.md` names the legacy `score_run.py` (printed by the original workspace's `remote_plan.sh`). Score with `metrics_v1.py` as above.
- To re-verify: `commentary/.venv/bin/python -I -B gpu_baselines/core.py verify results/20261129-1916-gpu-livecc/livecc` (PASS on the committed copy). It reads the clip records from the recorded clip path when they exist, and otherwise rebuilds the turn schedule from the race tables.
