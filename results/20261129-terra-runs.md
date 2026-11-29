# Terra run set (2026-11-29)

Four method baselines (B1, B3, B4, B5) and the shared order stream, masked condition, all 52 eval races, with the backbone `openai/gpt-6.1-terra` (reasoning effort low, provider openai) instead of the default `openai/gpt-6-luna`. Scored with `src/scoring/metrics_v1.py` (metrics-v1.3) without group 4 (`--no-text`: the team's Whisper transcripts are not in this repository). GPU baselines (B2, B6) are not part of this set.

## Headline metrics

Macro mean over the 52 races with the 95% race-bootstrap CI. Definitions: `docs/metrics.md`.

| System | TOR | P_assert | TTM median (s) | Miss rate | Heard top-1 | Recall@3 | CIU | CF precision |
|---|---|---|---|---|---|---|---|---|
| B1 Video2Text pause-aware prompting | 0.107 [0.082, 0.135] | 0.784 [0.680, 0.882] | 2.81 [1.36, 3.78] | 0.893 [0.865, 0.918] | 0.096 [0.065, 0.131] | 0.047 [0.033, 0.062] | 0.094 [0.069, 0.122] | 1.000 [1.000, 1.000] |
| B3 Perception -> writer, ungated | 0.069 [0.054, 0.085] | 0.659 [0.558, 0.761] | 2.84 [1.12, 3.15] | 0.931 [0.915, 0.946] | 0.060 [0.039, 0.082] | 0.040 [0.028, 0.053] | 0.855 [0.832, 0.877] | 1.000 [1.000, 1.000] |
| B4 Verifier-gated writer | 0.142 [0.115, 0.171] | 0.667 [0.609, 0.726] | 2.33 [1.51, 2.68] | 0.858 [0.829, 0.885] | 0.139 [0.107, 0.173] | 0.090 [0.072, 0.109] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| B5 Agentic VLM, bounded tools | 0.159 [0.133, 0.187] | 0.720 [0.627, 0.804] | 2.33 [2.01, 2.72] | 0.841 [0.813, 0.867] | 0.165 [0.128, 0.205] | 0.079 [0.063, 0.095] | 0.023 [0.016, 0.032] | 1.000 [1.000, 1.000] |

CIU units follow each system's own abstain mechanism (`docs/metrics.md` section 1). B1, B3 and B5 abstain by prompt, so every unit of the race counts; B4 abstains through its gate, so its CIU covers only the 36 gated units on 30 races (22 races without a gated unit are n/a) and is not comparable with the prompt systems at face value.

## Paired comparison against B1

`src/scoring/compare_systems.py`, reference B1 (`sys:video2text:openai/gpt-6.1-terra:masked`): paired race bootstrap CI of the mean difference (system - reference); two-sided paired sign-flip permutation p (exact when 2^n <= reps); Holm across the ranked systems within each metric (the human reference row, when named, is descriptive and outside the Holm family). Rows with no paired races (state metrics of systems without a state log) are left out.

| Metric | System | Races | System mean | B1 mean | Difference [95% CI] | p (Holm) |
|---|---|---|---|---|---|---|
| ciu | B5 | 52 | 0.023 | 0.094 | -0.071 [-0.099, -0.045] | 0.0003 |
| ciu | B4 | 30 | 1.000 | 0.094 | 0.906 [0.879, 0.933] | 0.0003 |
| ciu | B3 | 52 | 0.855 | 0.094 | 0.760 [0.726, 0.794] | 0.0003 |
| cf_precision | B5 | 12 | 1.000 | 1.000 | 0.000 [0.000, 0.000] | 1.0000 |
| cf_precision | B4 | 19 | 1.000 | 1.000 | 0.000 [0.000, 0.000] | 1.0000 |
| cf_precision | B3 | 30 | 1.000 | 1.000 | 0.000 [0.000, 0.000] | 1.0000 |
| tor | B5 | 52 | 0.159 | 0.107 | 0.052 [0.016, 0.089] | 0.0237 |
| tor | B4 | 52 | 0.142 | 0.107 | 0.035 [-0.003, 0.072] | 0.0737 |
| tor | B3 | 52 | 0.069 | 0.107 | -0.038 [-0.070, -0.008] | 0.0458 |
| utility | B5 | 52 | 0.049 | 0.033 | 0.016 [-0.004, 0.037] | 0.2836 |
| utility | B4 | 52 | 0.018 | 0.033 | -0.015 [-0.037, 0.007] | 0.2836 |
| utility | B3 | 52 | 0.010 | 0.033 | -0.023 [-0.043, -0.003] | 0.0960 |
| p_assert | B5 | 29 | 0.773 | 0.750 | 0.023 [-0.178, 0.224] | 0.8508 |
| p_assert | B4 | 32 | 0.704 | 0.789 | -0.085 [-0.228, 0.057] | 0.7748 |
| p_assert | B3 | 26 | 0.698 | 0.798 | -0.100 [-0.273, 0.076] | 0.7748 |
| ttm_median | B5 | 34 | 2.186 | 2.443 | -0.257 [-1.001, 0.512] | 1.0000 |
| ttm_median | B4 | 32 | 1.989 | 2.517 | -0.528 [-1.429, 0.374] | 0.8015 |
| ttm_median | B3 | 25 | 2.212 | 2.129 | 0.083 [-0.982, 1.143] | 1.0000 |
| miss_rate | B5 | 52 | 0.841 | 0.893 | -0.052 [-0.089, -0.016] | 0.0237 |
| miss_rate | B4 | 52 | 0.858 | 0.893 | -0.035 [-0.072, 0.003] | 0.0737 |
| miss_rate | B3 | 52 | 0.931 | 0.893 | 0.038 [0.008, 0.070] | 0.0458 |
| heard_top1 | B5 | 52 | 0.165 | 0.096 | 0.069 [0.012, 0.125] | 0.0708 |
| heard_top1 | B4 | 52 | 0.139 | 0.096 | 0.043 [-0.006, 0.090] | 0.1938 |
| heard_top1 | B3 | 52 | 0.060 | 0.096 | -0.036 [-0.079, 0.005] | 0.1938 |
| heard_recall3 | B5 | 52 | 0.079 | 0.047 | 0.032 [0.010, 0.055] | 0.0202 |
| heard_recall3 | B4 | 52 | 0.090 | 0.047 | 0.043 [0.018, 0.068] | 0.0057 |
| heard_recall3 | B3 | 52 | 0.040 | 0.047 | -0.006 [-0.027, 0.013] | 0.5459 |
| heard_fagin | B5 | 52 | 0.061 | 0.035 | 0.026 [0.011, 0.041] | 0.0048 |
| heard_fagin | B4 | 52 | 0.095 | 0.035 | 0.060 [0.042, 0.078] | 0.0003 |
| heard_fagin | B3 | 52 | 0.040 | 0.035 | 0.005 [-0.008, 0.019] | 0.4465 |

## Runs and cost

Cost is the gateway's billed cost as recorded in each run dir (market price plus the $0.0001 per-request surcharge). Emission lag: seconds from a line's content time to its emission, over all lines (scorer group 2).

| Item | Run dirs | `verify` PASS | Calls | Cost (USD) | Emission lag p50 / p90 (s) |
|---|---|---|---|---|---|
| Shared order stream (B3 / B4 input) | 4 (shards of 13 races; 52 races) | 4 / 4 | 865 | 9.94 | - |
| B1 | 52 | 52 / 52 | 874 | 6.53 | 3.64 / 4.97 |
| B3 | 52 | 52 / 52 | 1951 | 0.96 | 0.01 / 2.37 |
| B4 | 52 | 52 / 52 | 1951 | 2.52 | 5.04 / 11.33 |
| B5 | 52 | 52 / 52 | 1598 | 17.93 | 4.24 / 5.61 |
| Total | | | | 37.88 | |

Smoke and probe calls before the set (one B1 race, gateway probes) are not in this table; the B1 smoke race is part of the B1 matrix.

## Settings

- Model `openai/gpt-6.1-terra`, `--reasoning-effort low`, `--provider-only openai`, `--price-in 1.0 --price-out 5.0`; every other setting as in the luna commands of `README.md`:
  - B1: `sys:video2text:masked --realtime dynamic --chunk-s 1.0 --fps 2`
  - B3: `sys:writer_ungated:masked --realtime queue --chunk-s 2.5 --stream <shard>/stream.jsonl`
  - B4: `sys:verifier_gated:masked --realtime queue --chunk-s 2.5 --stream <shard>/stream.jsonl`
  - B5: `sys:agentic_vlm:masked --realtime latest --chunk-s 2.5 --fps 2 --sys-opt variant=unbounded`
  - Order stream: `order_stream.py run` defaults (3 masked stills per call, one call in flight, >= 2 s apart, window 2.5 / 2.0 s) with the model and prices above.
- Variant files: `results/variants-terra-*.json`; launchers: `results/launch-phase1.sh`, `launch-phase2.sh`.
- Route: Vercel AI Gateway through `scripts/vercel_gateway_shim.py` with `--allow-custom-base` (README, "Through the Vercel AI Gateway").
- Execution: B1 ran one race after another (`realtime_matrix.py`). The order stream and B5 then ran in parallel, 4 race shards each (8 processes); B3 and B4 ran in parallel on the stream's shards (8 processes), each shard starting once its stream shard was finished and verified. Machine: 18 CPU cores.
- Facts: 52 races provisional, 0 user (no `--facts` file); CIU sheets `data/interim/sheets`.

## Limitations

- Group 4 (similarity to the broadcast) is not scored, and there is no human reference row.
- Wall-clock measurements (lag, TTM) of the order stream, B3, B4 and B5 come from parallel runs on one machine (load average 9-13 on 18 cores); B1 ran alone. Parallel runs can add harness delay.
- Run records hold absolute local paths of the machine that ran them (`config.json`, `command.txt`, verify reports); they are kept as recorded because every file is covered by the run's `manifest.json`.

## Layout and verification

- `20261129-1650-terra-b1/`, `20261129-1825-terra-{b3,b4,b5}/s1..s4/`: `realtime_matrix.py` dirs, one run dir per race (lines, `calls/`, `requests/`, `responses/`, `sys/`, `config.json`, `metrics.json`, `manifest.json`) plus `<run>.verify.json` and `matrix.jsonl`.
- `20261129-1825-terra-stream/s1..s4/`: order stream runs (`stream.jsonl`, calls, requests, responses) and `s<k>.verify.log`.
- `20261129-*-terra-score-<system>/`: `metrics_v1.py` outputs; `20261129-*-terra-compare/`: paired comparison.
- Not committed: `media/` (stills cut from the broadcast video) and the per-run code snapshots under `code/` (only `code/SHA256SUMS` is kept; every run of the set has the same snapshot, the harness code at this commit). To re-run `run.py verify` on a run dir: restore the videos (`scripts/restore_videos.sh`), recreate the snapshot from `commentary/` with `repro.snapshot_code(Path(RUN_DIR) / "code")` and confirm `code/SHA256SUMS` is unchanged (`git diff`).
