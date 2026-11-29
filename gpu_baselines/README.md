# GPU streaming baselines: B2 LiveCC-7B-Instruct, B6 Proact-VL (optional)

Runners that replay each onair-v1 race (52 eval races x ticker / masked) through an open-weights streaming
commentator on a rented AWS GPU and write the harness line schema, so the metrics suite (`src/scoring/metrics_v1.py`)
reads them like a `commentary/run.py` realtime run. Nothing here launches by itself; see "After approval".

## Layout

| Path | What |
|---|---|
| `core.py` | races, causal frame guard, wall / sim clock, queue replay, line assembly, outputs, `verify` |
| `preencode.py` | race window -> 2 fps clip at the model input size, ticker + masked, per-frame sha256 (CPU, local) |
| `livecc/run_livecc.py` | B2 adapter around `LiveCCDemoInfer.live_cc` (showlab/livecc @ fdaa91e) |
| `proactvl/run_proactvl.py` | B6 adapter around `MultiAssistantStreamInference.infer_one_chunk` (AnthropomorphicIntelligence @ ff6a7d8) |
| `fakes.py` | CPU fakes of both upstream objects (`--fake`, tests); the LiveCC fake ports the upstream frame-selection code |
| `env/` | pinned requirements per model, `expected_weights.json` (Hub revisions + sha256), `remote_setup.sh` |
| `cloud/` | copies of `cloud/*.sh` adapted per model (network, launch, sync, run, fetch, teardown, remote_plan); `identifier_*` = the team identifier v12 mode (section below) |
| `tests/` | CPU tests (no torch), incl. dry runs of every cloud script and local runs of `remote_plan.sh` |
| `clips/` | pre-encoded clips (generated; `clips/<profile>/<race>.<cond>.{mp4,frames.json}`) |

## Replay contract (both models)

- Window: official start - 2.5 s to winner time + 2 s (as `commentary/run.py`), cut to whole seconds (the last
  partial second is dropped; the finish is always inside). Clip time 0 = window start.
- Frames: slot i = the latest source frame at or before t0 + i / 2 (checked against ffmpeg showinfo pts; a test traces
  frames of a synthetic video back to their source index). Mask = ticker band (540, 962, 1740, 1052) at 1080p before
  scaling. Sizes are qwen-vl-utils `smart_resize` of 1080p with each model's own limits: LiveCC 728x392, Proact-VL
  Qwen3-VL 864x480 (fallback LiveCC-Base 840x476). The GPU runner re-decodes and compares every frame's sha256.
- Turns: LiveCC first turn [0, 3) s (6 frames), then 1 s turns (2 frames); Proact-VL 1 s turns. A turn is dispatched
  only after its end has passed on the replay clock (as `commentary/realtime.py`: a chunk is available at its end).
  Policy `queue`: one turn at a time, all turns in order, lag grows when compute > 1 s.
- Causality: a turn can read only its own frames and only frames with t <= now (`TurnFrames`, else `CausalityError`);
  every frame read is logged in the turn row with its time, `now` and sha256. The clips are intra-only x264
  (`keyint=1:bframes=0:rc-lookahead=0:mbtree=0`, checked: every decoded frame is type I), so no decoded frame is shaped
  by a later one. `core.py verify` rebuilds the turn schedule from the race tables, the clip record and
  `first_turn_s`, checks the queue rules (`realtime.check_plan`) and causality, that every speaking turn sits in exactly
  one line, and that the line file equals the lines re-assembled from calls/.
- Clocks: `wall` (default; the race plays while the model computes) or `sim` (virtual time advanced by measured compute,
  same inputs and emission formula, no idle wait; saves time only when RTF < 1).
- Lines (rule pre-registered in docs/metrics.md section 7): turn texts are joined into lines that close on
  . ! ?, after 2 consecutive silent turns (one silent turn neither closes nor counts), or at 3 speaking turns. The
  closing turn = the line's last speaking turn: t_video = its emission time, t_chunk_start / t_chunk_end = its window
  (content time; latency / window span stays a per-turn ratio), t_line_start = the first turn's start. Needed because
  the claim extractor ends a sentence at every line end. Line fields = `commentary/run.py` write_call schema
  (+ `t_line_start`, `kind` "claim", `turns`, `close` = punct / silence / cap / end). Lines are a pure function of
  calls/: `python -I gpu_baselines/core.py assemble VARIANT_DIR OUT_DIR --max-turns {1,3,6} --silence-break on|off`
  rebuilds them for the sensitivity (non-default rules get a `-mt<N>-sb<on|off>` system suffix; no GPU time).
- Outputs per variant dir: `<race>.<system>.<cond>.jsonl` (lines), `calls/` (one row per turn: dispatch / response
  wall, latency, lag, tokens, raw text, frames), `prompts/`, `metrics.json` (`jobs[].realtime` = `realtime.summary`,
  `rtf`, `frames_check`), `config.json`, `manifest.json` (code sha256, upstream commit + clean check, Hub revision and
  weight sha256 vs `env/expected_weights.json`, env incl. GPU / torch / transformers, RTF per race-run, output hashes).
- RTF = sum of turn compute / media time. Each variant stops after its first 3 race-runs if pooled RTF > 1 (exit 3)
  and before any race that would end within 20 min of the instance's max-hours shutdown (exit 4).

Sources: `model:livecc-7b-instruct:sys-livecc:<cond>`, `model:proactvl-qwen3vl:sys-proactvl-tau<t>-seed<s>:<cond>`.

## Model settings (logged in every manifest; see docs/baselines.md)

- LiveCC: upstream `live_cc` unchanged, frames from a decord-compatible guarded reader; greedy (`do_sample` False;
  the checkpoint's generation_config has top_k 1, so the demo is greedy too), repetition_penalty 1.15 (evaluation value),
  max_new_tokens 16 (upstream constant), EOS threshold as `demo/cli.py`; `" ..."` = silence. [Con] = the
  LiveSports-3K-CC template: `This is a video titled "Horse racing at Seoul Racecourse, Korea: Race N, date"`, the race
  card (same text as the API pipeline, `racecard.race_card`, odds on) in the "previous commentary" slot,
  "Please continue to comment the video."
- Proact-VL: `infer_one_chunk(sec)` per second, threshold tau 0.3 (paper main) / 0.5 (sensitivity), sampling as the
  gaming driver (T 0.7, top_p 0.9, rep 1.15, max_new_tokens 12) with seed s per race (random / numpy / torch / cuda),
  KV 16,384. System prompt = our prefix "You are a live commentator for a horse race at Seoul Racecourse, Korea." +
  our persona, joined with upstream SOLO_COMMENTARY_PROMPTS[0] like `construct_val_system_prompt` (checked against the
  checkout). Race card in the history slot at second 0 only. Checkpoint `oaaoaa/proactvl_base_qwen3vl` (loads base
  Qwen/Qwen3-VL-8B-Instruct first), fallback `oaaoaa/proactvl_base_liveccbase`.

Deviations (documented, not tunable without a re-run):
- Frames pass ffmpeg bicubic scaling + intra-only x264 CRF 12 instead of decord + torchvision bicubic on the 1080p60
  source.
- Proact-VL frames are the exact 2 fps grid instead of `linspace` over 60 s segments, and their Qwen3-VL timestamps are
  clip-relative (metadata fps 2, frame indices from the clip start = race window start) instead of absolute times in
  the source file.
- LiveCC: the [Con] text follows the evaluation path (`distributed_generate_livecc.py`: title + previous commentary),
  but generation follows the streaming demo (`live_cc`: max_new_tokens 16, KV cache across turns) with the evaluation
  repetition_penalty 1.15 instead of the demo's 1.05 (fewer repeats; 16 tokens keep a turn
  inside 1 s); the evaluation path's 32 tokens are not used.
- The card sits in slots trained on ASR / history text; lines are assembled by the pre-registered rule above.
- `--no-odds` drops the win odds from the card (recorded as `odds_on_card` in config.json); default on, as
  `commentary/run.py`.

## Before approval (local, free)

```
commentary/.venv/bin/python -I gpu_baselines/preencode.py --all --profiles livecc,proactvl-qwen3vl   # ~1.5 h CPU, ~4 GB
commentary/.venv/bin/python -m pytest gpu_baselines/tests -q
```
Clips are generated locally from the race videos (`clips/` is git-ignored). Their `frames.json` records keep the
exact encode / decode commands, with absolute local paths; they never enter git, but `sync.sh` copies them to the GPU
instance. Tests that need the `1-20261101-01` clip
skip until it is pre-encoded (`--races 1-20261101-01`). `sync.sh` refuses to start with clips missing.

## After approval (exact commands, from the project root)

Needs: the AWS CLI with a profile that may create EC2 resources, and these settings (environment, read by
`cloud/common.sh`): `AWS_PROFILE` (default `default`), `ONAIR_AWS_ACCOUNT_ID` (required: the account the profile must
resolve to), optional `ONAIR_REGION` (default `ap-northeast-2`; `ONAIR_AMI` must then be that region's DLAMI id),
`ONAIR_AZ`, `ONAIR_PROJECT_TAG` (Project tag, default `onair-bench`), `ONAIR_CREATED_BY` (CreatedBy tag),
`ONAIR_PROTECTED_IDS` (ids of your own VPC / subnets / route tables / gateways / security groups that no call may
name; required for every real run, `none` when there are none), `ONAIR_REMOTE_ROOT` (repository path on the instance, default `/home/ubuntu/onair-bench`). For Proact-VL also a
Hugging Face token with the gated terms of `oaaoaa/proactvl_base_qwen3vl` accepted, as `HF_TOKEN` in the environment
(or a `HF_TOKEN=` line in `~/.env`; never printed, piped over ssh). Run every script with `--dry-run` first: it
prints each AWS / ssh / rsync call without executing any.

```
# B2 LiveCC, g6.xlarge (L4), hard stop 5 h
gpu_baselines/cloud/network.sh
gpu_baselines/cloud/launch.sh --model livecc --max-hours 5
gpu_baselines/cloud/sync.sh
gpu_baselines/cloud/run.sh setup              # env, weights + hashes, CPU tests, 1-race GPU smoke test with its RTF
PLAN_ENV="ONAIR_CONDITIONS=masked" gpu_baselines/cloud/run.sh plan   # results/YYYYMMDD-HHMM-gpu-livecc; masked only (first evaluation)
gpu_baselines/cloud/run.sh status             # any time
gpu_baselines/cloud/fetch.sh                  # safe mid-run; after PLAN_DONE / PLAN_FAILED appends the runs.md row
gpu_baselines/cloud/teardown.sh               # instance, then network; verifies nothing tagged remains
# score with metrics_v1: "Scoring a GPU run" below

# If the plan stops on RTF > 1 on the L4: teardown, then relaunch the same model on an L40S
gpu_baselines/cloud/launch.sh --model livecc --instance-type g6e.xlarge --max-hours 5

# B6 Proact-VL (optional), g6e.xlarge (L40S), hard stop 14 h
gpu_baselines/cloud/network.sh
gpu_baselines/cloud/launch.sh --model proactvl --max-hours 14
gpu_baselines/cloud/sync.sh
gpu_baselines/cloud/run.sh hf-login
gpu_baselines/cloud/run.sh setup              # setup --fallback = proactvl_base_liveccbase (launch with
                                              # CLIP_PROFILE=proactvl-liveccbase and pre-encode that profile first)
PLAN_ENV="ONAIR_CONDITIONS=masked SEEDS=0,1,2 TAU_SENS=0.5 SENS_SEEDS=0" gpu_baselines/cloud/run.sh plan
gpu_baselines/cloud/fetch.sh && gpu_baselines/cloud/teardown.sh
# score with metrics_v1: "Scoring a GPU run" below
```
`PLAN_ENV` also takes `CLOCK=sim`, `RACES=r1,r2`, `RTF_MAX`, `TAU`, `TAU_SENS=off` (no sensitivity run),
`POST_PLAN_SHUTDOWN_MIN` and `ONAIR_CONDITIONS` (`ticker,masked` by default; `masked` for the first evaluation, which
reports the masked condition only; `remote_plan.sh` refuses any other value). The scripts refuse to start next to
existing resources with the same Project tag. The time and cost table below assumes both conditions; masked only
roughly halves the replay hours (setup, sync and fetch stay the same).

Compute billing stops without anyone running teardown: the instance powers off at `--max-hours` after boot, and also
`POST_PLAN_SHUTDOWN_MIN` (default 45) after the plan ends (PLAN_DONE or PLAN_FAILED), whichever comes first (the later
one never postpones the earlier). Power-off STOPS the instance (instance-initiated shutdown behaviour `stop`): no
compute or public-IPv4 charge, but the 200 GB gp3 volume keeps billing (~$0.025/h, ~$0.60/day) until `teardown.sh`
terminates the instance, which deletes the volume. The results stay on the volume: fetch while the plan runs or
within the window, or later with
```
gpu_baselines/cloud/run.sh start      # start-instances, new public IP recorded, power-off re-armed (default 60 min)
gpu_baselines/cloud/fetch.sh && gpu_baselines/cloud/teardown.sh
```
`teardown.sh` terminates stopped instances too and its final check lists any instance in pending / running /
shutting-down / stopping / stopped and any volume tagged with the Project tag. The network (VPC, subnet, gateway) and
the key pair have no hourly cost.

## Team identifier v12 (`--model identifier`)

The team's identifier (their release `runtime/`: detector and classifier weights, joblib pickles, code) on the 52 eval
races, masked, in real time, through `team_model/identifier/run_races.py`, on one g6.xlarge (L4). The same flow as B2
(network, launch, sync, run, fetch, teardown) with these differences:
- Untrusted: the pickles execute code on load, so the team code runs only on the instance, never here
  (`identifier_manifest.py` and `identifier_gate.py` hash files and read JSON only). `launch.sh` attaches no instance
  profile and checks that none is attached; `identifier_setup.sh` stops if AWS credential variables, `~/.aws`,
  `/root/.aws` or an IMDS instance role exist. SSH from this machine's IP only, root volume DeleteOnTermination, IMDSv2.
  After the setup, `run.sh setup` revokes the security group's egress rule (SSH in keeps working: security groups are
  stateful), checks that no egress rule is left and that the instance reaches no internet host, and records
  `EGRESS=off`; it also disables the instance metadata endpoint (`IMDS=off`), and the last lane's setup turns the
  project VPC's DNS off (hostnames, then DNS support; `run.sh dns-off` if two setups ended together). `smoke` and
  `plan` refuse while egress is open, so the team code runs offline. Nothing later needs egress, metadata or DNS:
  sync, fetch, status and start go over the inbound SSH session by IP, and sudo resolves the host name from
  `/etc/hosts`. Once a smoke or run is recorded, `run.sh setup` refuses (it would give the team code DNS and internet
  again) unless `--reopen-egress-after-untrusted`; it then turns them on for the downloads and off at the end.
- The team code runs as the unprivileged user `ident` (no sudo, no login shell; `identifier_plan.sh` uses
  `sudo -n -u ident --`): it cannot cancel the power-off, edit `~ubuntu/.ssh` or the shell files, or replace rsync.
  The inputs (runtime, videos, cards, races files, repository, venv) are read-only for it, it owns only the out dirs,
  and its leftover processes are killed after every call; `ubuntu` keeps SSH and rsync.
- `backstop.sh`, started on this machine right after launch, stops each lane's instance at LAUNCH_EPOCH + max-hours
  (or the later restart deadline that `run.sh start` records), with the AWS API, only if it is still tagged with the
  Project (and Lane) and running; it logs to `state/backstop.log` and exits once every lane is torn down. It needs this
  machine awake; the instance's own power-off applies anyway.
- Real runs need `ONAIR_CREATED_BY` and `ONAIR_PROJECT_TAG` set explicitly; `network.sh` and `launch.sh` record them in
  their state files, and a state file is refused under other tags. `launch.sh` requires free on-demand G/VT vCPUs
  (quota minus the G/VT vCPUs already running) for this lane and every lane not launched yet.
- `fetch.sh` copies with `rsync -rt --no-links --no-specials --no-devices` (local modes 755 / 644, files over 500 MB
  skipped), `identifier_gate.py` opens regular files only, and remote text shown on the terminal (setup, smoke and
  status output, fetched log lines) has its control characters replaced.
- Guards: `shutdown -h +<max-hours * 60>` at boot (default 3 h = `+180`); `run.sh smoke` / `plan` read the instance's
  scheduled power-off and refuse when the estimate (race durations from the release manifest + 60 s per race
  (`ONAIR_IDENT_OVERHEAD_S`), + 10 min margin) does not fit (`--force` starts anyway); on the instance
  `identifier_plan.sh` starts a race only if it ends 10 min before the power-off, and stops (`PLAN_FAILED`, exit 4)
  otherwise. 30 min after a full run ends the instance powers off (stop, as B2).
- One race per `run_races.py` call, one call at a time (the team model waits while any other GPU process exists):
  per-race logs and time limits (`run_races.py --timeout-s` 2 x (duration + 60 s), an outer limit 300 s more), a
  deadline check between races, and a resume. A failed race is listed in `failed.txt` and the run goes on; 3 failures
  in a row stop it. A second `run.sh plan` (after `fetch.sh` of the first) skips the races done earlier; a failed
  race is rerun and `run_races.py` keeps the earlier attempt (`run.<n>.log`, `live.<n>.json`, ...). One race per call
  into one `--out` is a resume that `run_races.py` accepts: it refuses (exit 2) a changed condition, runtime,
  launcher, interpreter, package set (so no package install between calls), card or video, or a second
  `run_races.py` on the same `--out` (`.run_races.lock`).
- Environment: Python 3.12 (the system `/usr/bin/python3.12` of the Ubuntu 24.04 DLAMI) with the team's exact pins:
  torch 2.12.1+cu132 and torchvision 0.27.1+cu132 from the PyTorch cu132 index, the rest from
  `cloud/identifier.requirements.txt`, versions checked after the install (`team_model/identifier/*.py` need nothing
  else: `masked_live_run.py` reads `TICKER_BAND` from `commentary/video.py` with `ast`); ffmpeg from apt (the team
  code calls `ffprobe`). Setup checks `torch.cuda.is_available()`, the device name
  (L4 on g6, L40S on g6e), a CUDA matmul and a torchvision CUDA nms, and writes `~/ident/env.txt` (with `pip freeze`).

Inputs (environment, read by `sync.sh` through `identifier_manifest.py build`, which checks them here first):

| Variable | What | Check |
|---|---|---|
| `ONAIR_IDENT_RUNTIME` | the team release's `runtime/` | no symlinks; its `SHA256SUMS` here and on the instance; every file by sha256 after the copy |
| `ONAIR_IDENT_VIDEOS` | dir with the source mp4s (`data/raw/video/mp4`) | the 52 eval mp4s against `mp4_sha256` of `data/release/onair-v1/manifest.json`, here and on the instance |
| `ONAIR_IDENT_CARDS` | the cards dir built locally beforehand (`team_model/identifier/make_cards.py --out DIR`) | every file by sha256 |
| `ONAIR_IDENT_RACES` | races file: `make_cards.py`'s `races.tsv` (default `<cards>/races.tsv`) or eval race keys one per line | eval split only, no duplicates, rows equal to the release manifest; written as `races.tsv` for `run_races.py` |
| `ONAIR_IDENT_CODE` | repo files the runner needs (globs; default `team_model/identifier/*.py commentary/video.py`) | every file by sha256, re-checked at each run start |
| `ONAIR_IDENT_DEST` | where `fetch.sh` puts the full run (default `results/<RUN_ID>`) | |

On the instance: `~/rt`, `~/videos`, `~/cards`, `~/races.tsv` (+ `~/smoke.tsv`), `~/out` (full run: `run_races.py` writes
`<race>/` with `live.json`, `mask.json`, `run.log`, `DONE`, and its own `status.tsv`, `env.txt`, `run_manifest.json`),
`~/ident/<ID>/` (records: `command.txt`, `env.txt`, `config.json`, `calls.tsv`, `done.txt`, `failed.txt`, `logs/`,
`PLAN_DONE` or `PLAN_FAILED`; the smoke's `out/` and `mask_check/`). Each call: `cd $ONAIR_REMOTE_ROOT && python -I -B
team_model/identifier/run_races.py --runtime ~/rt --videos ~/videos --cards ~/cards --races-file <one-row races.tsv>
--out ~/out --condition masked`; races with `~/out/<race>/DONE` are skipped, `run_races.py` exit 2 (inputs refused)
stops the run. The smoke's `--mask-check RACE` compares a masked and a ticker run of RACE (both without waiting) and
fails the smoke when they differ, after the real-time race has run.

```
# run from a checkout that has team_model/identifier/*.py; account, tags and protected ids as in "After approval"
export ONAIR_PROJECT_TAG=<project> ONAIR_CREATED_BY=<creator> ONAIR_IDENT_RUNTIME=<runtime dir> \
  ONAIR_IDENT_VIDEOS=<mp4 dir> ONAIR_IDENT_CARDS=<cards dir> ONAIR_IDENT_RACES=<races file>
gpu_baselines/cloud/network.sh
gpu_baselines/cloud/launch.sh --model identifier          # g6.xlarge, power-off after 3 h (--max-hours)
nohup gpu_baselines/cloud/backstop.sh > /dev/null 2>&1 &   # local backstop (state/backstop.log)
gpu_baselines/cloud/sync.sh                               # ~5 GB, checks every sha256 on the instance
gpu_baselines/cloud/run.sh setup                          # then egress revoked and checked
gpu_baselines/cloud/run.sh smoke 1-20261101-01            # --mask-check, then the race in real time (follows the log)
gpu_baselines/cloud/fetch.sh <SMOKE_ID>
python3 -I gpu_baselines/cloud/identifier_gate.py results/<SMOKE_ID>/out --expect 1 --require-finish --max-skip 0.30 --json results/<SMOKE_ID>/gate.json
gpu_baselines/cloud/run.sh plan                           # 52 races, detached; status any time
gpu_baselines/cloud/fetch.sh                              # safe mid-run
python3 -I gpu_baselines/cloud/identifier_gate.py results/<RUN_ID>/out --expect 52 --require-finish --json results/<RUN_ID>/gate.json
gpu_baselines/cloud/teardown.sh
```

`identifier_gate.py` (local, on fetched output) pools the live.json files: point delay p50 (upper median, as the team's
`delay_seconds`) <= 0.5 s, max <= 2.0 s, dense pictures skipped (`skipped_when_behind / (run + skipped_when_behind)`)
<= 20%, every file on the wall clock (`waited_for_the_wall_clock`); `--expect N` files; `--require-finish` a finish
event in each. It prints one row per race and exits 1 on a fail. A failed 52-race gate on the L4 is reported as a
hardware limitation and the run is scored anyway (no rerun). On the team's own RTX 3090 runs (release
`results/live4`, `results/v12/test`) the pooled values are p50 0.255 / 0.259 s, max 0.806 / 0.782 s, skipped 14.5 /
16.9%, but single races reach 21.4 / 25.4% skipped. The one-race smoke therefore uses `--expect 1 --require-finish
--max-skip 0.30` (p50 and max limits unchanged; `--smoke` is the same); the pooled 52-race gate keeps the default
`--max-skip 0.20`.

Time and cost (estimates): media 1.96 h for the 52 eval races (release manifest); the estimate adds 60 s per race
(start, model load, clock read; measure it in the smoke's `calls.tsv`): ~2.8 h for the full run, plus ~0.3 h before it
(boot, sync of ~5 GB at ~15 MB/s, setup, smoke). One g6.xlarge at $0.990/h: ~$3.1 in total, capped at max-hours x
$0.99 (3 h: $2.97; 4 h: $3.96) plus EBS and IPv4. With the default 3 h the full run does not fit after setup and
smoke: launch with `--max-hours 4`, or start it with `--force` and, after the power-off, resume with
`run.sh start 90`, `fetch.sh` and another `run.sh plan` (its estimate counts only the races not done yet).

### Two lanes (`LANES=2`)

Two g6.xlarge in parallel, each with half of the races. Every script takes `LANES=N` (default 1 = the layout above)
and `LANE=K`; `cloud/lanes.sh STEP` runs a step for every lane in turn (with `DRY_RUN=1` it prints both lanes' calls).
- Per lane: its own state dir (`state/laneK`), key pair, security group, instance and max-hours guard; a `Lane=K` tag
  on the instance, volume, ENI, SG and key (names carry `lK`); the "already running" guard, `owned()` and the
  teardown check look at that lane only. The network (`network.sh`) is shared.
- Split (`identifier_manifest.py split`): disjoint lanes balanced by duration + 60 s per race (longest first, each to
  the lane with the least so far), the smoke race pinned to lane 1. For the 52 eval races: 26 / 26 races,
  ~85 min each (5,072 / 5,113 s). Each lane gets only its races and their videos (~2.4 GB); a lane's sync refuses
  when another lane was synced with a different split (`lanes.json`).
- Lane 1 alone runs the smoke. `run.sh plan` on any lane refuses until lane 1's smoke gate passed: `gate.json` in
  the smoke's results dir with `"pass": true` and thresholds at least as strict as the smoke command (finish
  required, one file, `--max-skip` <= 0.30, p50 <= 0.5 s, max <= 2 s); `--skip-gate` overrides.
- The full runs share one run group (`state/ident-group.env`: the first plan's id, `ONAIR_IDENT_DEST` or
  `results/<group>`): lane K runs `<group>-lK` and is fetched into `<group dir>/<group>-lK`. The fetch that completes
  the set merges the lanes' `out/` into `<group dir>/out` (`identifier_manifest.py merge`): exit 1 and no merged dir
  when a race is missing (a failed race, a lane stopped at its deadline), duplicated or unknown, or two lanes hold
  different files at the same path.
- Teardown: `LANE=K teardown.sh` deletes that lane's instance, SG and key; `teardown.sh` without `LANE` then deletes
  the network (refused while a lane state remains) and checks that nothing tagged with the Project remains.

```
export LANES=2   # plus the variables above
gpu_baselines/cloud/lanes.sh network
gpu_baselines/cloud/lanes.sh launch                       # both lanes together, 3 h guard each
nohup gpu_baselines/cloud/backstop.sh > /dev/null 2>&1 &   # local backstop for both lanes (state/backstop.log)
gpu_baselines/cloud/lanes.sh sync
gpu_baselines/cloud/lanes.sh setup                        # each lane: setup, then egress revoked and checked
gpu_baselines/cloud/lanes.sh smoke 1-20261101-01          # lane 1
LANE=1 gpu_baselines/cloud/fetch.sh <SMOKE_ID>
python3 -I gpu_baselines/cloud/identifier_gate.py results/<SMOKE_ID>/out --expect 1 --require-finish --max-skip 0.30 --json results/<SMOKE_ID>/gate.json
gpu_baselines/cloud/lanes.sh plan                         # both lanes; needs that passing gate.json
gpu_baselines/cloud/lanes.sh status
gpu_baselines/cloud/lanes.sh fetch                        # lane dirs, then the merge into results/<group>/out
python3 -I gpu_baselines/cloud/identifier_gate.py results/<group>/out --expect 52 --require-finish --json results/<group>/gate.json
gpu_baselines/cloud/lanes.sh teardown                     # both lanes, then the network
```
Time and cost with two lanes (estimates as above): per lane ~1.4 h of full run (85 min) plus ~0.3 h before it, so
~1.8 h of wall time and ~3.5 instance-hours (~$3.5 at $0.990/h, plus EBS and IPv4), inside the default 3 h guard of
each lane. Both lanes are launched together (lane 2 waits ~15 min for the smoke gate; ~$0.25 if the smoke fails).

## Cost and time estimate (estimates; on-demand list prices of 2026-11-23, ap-northeast-2, not re-checked)

Assumptions: media 4,849 s per condition (52 races, whole seconds), so one variant (2 conditions) = 2.69 h of wall-clock
replay + ~10 s per race-run overhead (clip decode ~4 s measured locally) = ~3.0 h; RTF <= 1 (unmeasured); g6.xlarge
$0.990/h, g6e.xlarge $2.288/h; EBS 200 GB gp3 ~$0.025/h; setup 0.5 h (LiveCC, 17 GB weights) / 0.75 h (Proact-VL,
35 GB incl. base); sync 0.2 h (1.6-2.2 GB of clips); fetch + teardown 0.1 h.

| Run | Instance | Hours | Cost |
|---|---|---|---|
| B2 LiveCC, 1 variant | g6.xlarge | ~3.8 (cap 5) | ~$3.9 (cap ~$5.1) |
| B2 LiveCC if L4 RTF > 1 (stop after 3 race-runs, rerun on L40S) | g6.xlarge then g6e.xlarge | ~1 + ~3.8 | ~$1 + ~$8.8 |
| B6 Proact-VL tau 0.3 x 3 seeds + tau 0.5 x 1 seed | g6e.xlarge | ~13 (cap 14) | ~$30 (cap ~$32.4) |
| B6 reduced: tau 0.3 x 3 seeds, no sensitivity | g6e.xlarge | ~10 | ~$23 |
| B6 reduced: tau 0.3 x 1 seed + tau 0.5 x 1 seed | g6e.xlarge | ~7 | ~$16 |

The wall-clock replay costs at least the media time whatever the GPU speed; `CLOCK=sim` shortens a variant to its
compute time (e.g. RTF 0.6 -> ~1.9 h instead of ~3.0 h) with the same inputs and emission formula.

## Scoring a GPU run

Each variant dir holds the harness line files, so it is scored like the API baselines (from the repository root;
`--embed-fake` instead of `--embed` only for mock or `--fake` runs):
```
uv run python -I -B src/scoring/metrics_v1.py results/<ts>-score-livecc --lines results/<RUN_ID>/livecc/*.masked.jsonl \
  --sheets data/interim/sheets --embed \
  --hardware "model:livecc-7b-instruct:sys-livecc:masked=g6.xlarge L4"
for v in results/<RUN_ID>/proactvl-*; do uv run python -I -B src/scoring/metrics_v1.py "results/<ts>-score-${v##*/}" \
  --lines "$v"/*.masked.jsonl --sheets data/interim/sheets --embed; done
```
Group 4 needs the team's Whisper transcripts (`docs/data.md` section 5); without them use `--no-text` instead of
`--embed`.
