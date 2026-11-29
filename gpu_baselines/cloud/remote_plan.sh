#!/usr/bin/env bash
# On the instance (started detached by gpu_baselines/cloud/run.sh plan). Writes results/RUN_ID/ with command.txt,
# env.txt, config.yaml, code/, logs/, one variant dir per (model, settings) and runs_row.md; PLAN_DONE or PLAN_FAILED
# marks the end. Variants (each: the 52 eval races x ONAIR_CONDITIONS, default ticker,masked, race-major, queue policy):
#   livecc    livecc
#   proactvl  proactvl-tau<TAU>-seed<s> for s in SEEDS (default 0,1,2, TAU 0.3), then proactvl-tau<TAU_SENS>-seed<s>
#             for s in SENS_SEEDS (default 0, TAU_SENS 0.5; TAU_SENS empty or "off" = no sensitivity run)
# Stops: every variant checks the pooled RTF after its first 3 race-runs and stops if > RTF_MAX (default 1.0, exit 3);
# every race is started only if it ends PLAN_MARGIN_MIN before the max-hours shutdown (exit 4). Either stop ends the
# plan with PLAN_FAILED and the reason; the finished variant dirs stay complete and fetchable.
# Billing stop: when the plan ends (PLAN_DONE or PLAN_FAILED) the instance is scheduled to power off POST_PLAN_SHUTDOWN_MIN
# later (default 45, "off" = keep only the max-hours guard), unless the max-hours shutdown is earlier. Power-off = STOP
# (launch.sh): the volume and the results stay; fetch.sh works while it runs, or after gpu_baselines/cloud/run.sh start.
# Usage: remote_plan.sh RUN_ID MODEL   (env: CLOCK=wall|sim, SEEDS, TAU, TAU_SENS, SENS_SEEDS, RTF_MAX, RACES,
#   POST_PLAN_SHUTDOWN_MIN, ONAIR_CONDITIONS=ticker,masked | masked | ticker;
#   tests only: PLAN_FAKE=1 adds --fake, PLAN_RESULTS and SHUTDOWN_FILE override the results dir and the shutdown file)
set -Eeuo pipefail
[[ ${1:-} =~ ^[0-9]{8}-[0-9]{4}-[a-z0-9-]+$ ]] || { echo "usage: remote_plan.sh RUN_ID (YYYYMMDD-HHMM-name) MODEL, got '${1:-}'" >&2; exit 2; }
case ${2:-} in livecc | proactvl) ;; *) echo "usage: remote_plan.sh RUN_ID MODEL (livecc | proactvl), got '${2:-}'" >&2; exit 2 ;; esac
RUN_ID=$1 MODEL=$2
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
G=$ROOT/gpu_baselines
RUN=${PLAN_RESULTS:-$ROOT/results}/$RUN_ID
SHUTDOWN_FILE=${SHUTDOWN_FILE:-/run/systemd/shutdown/scheduled}
CLOCK=${CLOCK:-wall}
SEEDS=${SEEDS:-0,1,2} TAU=${TAU:-0.3} TAU_SENS=${TAU_SENS-0.5} SENS_SEEDS=${SENS_SEEDS:-0} RTF_MAX=${RTF_MAX:-1.0}
POST_PLAN_SHUTDOWN_MIN=${POST_PLAN_SHUTDOWN_MIN:-45}
CONDITIONS=${ONAIR_CONDITIONS:-ticker,masked}
PLAN_MARGIN_MIN=20
[ "$TAU_SENS" != off ] || TAU_SENS=""
num='^[0-9]+(\.[0-9]+)?$'
for x in "$TAU" "$RTF_MAX" ${TAU_SENS:+"$TAU_SENS"}; do [[ $x =~ $num ]] || { echo "bad number '$x' in TAU / TAU_SENS / RTF_MAX" >&2; exit 2; }; done
for x in ${SEEDS//,/ } ${SENS_SEEDS//,/ }; do [[ $x =~ ^[0-9]+$ ]] || { echo "bad seed '$x'" >&2; exit 2; }; done
[[ $POST_PLAN_SHUTDOWN_MIN =~ ^([0-9]+|off)$ ]] || { echo "bad POST_PLAN_SHUTDOWN_MIN '$POST_PLAN_SHUTDOWN_MIN'" >&2; exit 2; }
case $CLOCK in wall | sim) ;; *) echo "bad CLOCK '$CLOCK'" >&2; exit 2 ;; esac
case $CONDITIONS in ticker,masked | masked,ticker | masked | ticker) ;;
  *) echo "bad ONAIR_CONDITIONS '$CONDITIONS' (ticker, masked, or both comma separated)" >&2; exit 2 ;; esac
# shellcheck disable=SC1090
. "$HOME/gpu-baselines-$MODEL.env"  # written by env/remote_setup.sh: VENV, DATA, HF_HOME, HF_TOKEN_PATH, model paths
export HF_HOME HF_TOKEN_PATH HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
PY=("$VENV/bin/python" -I)
mkdir -p "$RUN/logs" "$RUN/code"
exec > >(tee -a "$RUN/logs/plan.log") 2>&1
SMI_PID=""
power_off_after_plan() {  # schedule the billing stop POST_PLAN_SHUTDOWN_MIN after the plan's end, never later than now
  local cur target
  [ "$POST_PLAN_SHUTDOWN_MIN" != off ] || { echo "post-plan shutdown off: only the max-hours guard stops billing"; return 0; }
  cur=$(sed -n 's/^USEC=//p' "$SHUTDOWN_FILE" 2> /dev/null || true)
  target=$(( $(date +%s) + POST_PLAN_SHUTDOWN_MIN * 60 ))
  if [ -n "$cur" ] && [ $(( cur / 1000000 )) -le "$target" ]; then
    echo "max-hours shutdown at $(date -d "@$(( cur / 1000000 ))" -Is) comes first (stop; volume kept): fetch before then"
  elif sudo -n shutdown -h "+$POST_PLAN_SHUTDOWN_MIN" "onair: plan ended, powering off" 2>&1; then
    echo "instance powers off (stops; volume kept) at $(date -d "@$target" -Is): fetch before then, or run.sh start later"
  else
    echo "WARNING: could not schedule the post-plan shutdown; the max-hours guard still applies"
  fi
}
fail() {
  trap - ERR
  echo "PLAN FAILED: $* $(date -Is)"
  touch "$RUN/PLAN_FAILED"
  [ -z "$SMI_PID" ] || kill "$SMI_PID" 2> /dev/null || true
  power_off_after_plan || true
  exit 1
}
trap 'fail "at line $LINENO"' ERR

usec=$(sed -n 's/^USEC=//p' "$SHUTDOWN_FILE" 2> /dev/null || true)
[ -n "$usec" ] || fail "no scheduled shutdown (max-hours guard not armed)"
DEADLINE=$(( usec / 1000000 - PLAN_MARGIN_MIN * 60 ))
echo "plan $RUN_ID model $MODEL clock $CLOCK; shutdown at $(date -d "@$(( usec / 1000000 ))" -Is), last race must end by $(date -d "@$DEADLINE" -Is)"

imds() {
  local tok
  tok=$(curl -fsS --max-time 3 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 300") &&
    curl -fsS --max-time 3 -H "X-aws-ec2-metadata-token: $tok" "http://169.254.169.254/latest/meta-data/$1" || echo unknown
}
env_txt() {  # best effort: a missing probe is written as an error line, never stops the plan
  set +e
  echo "date: $(date -Is)"
  echo "instance: $(imds instance-type) $(imds instance-id) ami $(imds ami-id) az $(imds placement/availability-zone)"
  echo "cpu: $(nproc) vCPU, $(lscpu | sed -n 's/^Model name: *//p'); ram: $(free -g | awk '/^Mem/ { print $2 }') GiB; swap: $(free -g | awk '/^Swap/ { print $2 }') GiB"
  echo "kernel: $(uname -r); uv: $(uv --version 2> /dev/null || echo none)"
  echo "max-hours guard: $(tr '\n' ' ' < "$SHUTDOWN_FILE")"
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  "${PY[@]}" -c "import sys, torch, transformers; print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0)); print('transformers', transformers.__version__)"
  echo "--- pip freeze ($VENV)"
  uv pip freeze --python "$VENV/bin/python"
  return 0
}
trap - ERR
(env_txt) > "$RUN/env.txt" 2>&1
trap 'fail "at line $LINENO"' ERR

(cd "$ROOT" && cp --parents gpu_baselines/*.py gpu_baselines/livecc/*.py gpu_baselines/proactvl/*.py gpu_baselines/cloud/*.sh \
  gpu_baselines/cloud/*.py gpu_baselines/env/* commentary/racecard.py commentary/realtime.py commentary/video.py "$RUN/code/")
(cd "$RUN/code" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
[ ! -d "$DATA/smoke" ] || cp -r "$DATA/smoke" "$RUN/setup_smoke"

COMMON=(--clock "$CLOCK" --conditions "$CONDITIONS" --rtf-after 3 --rtf-max "$RTF_MAX" --deadline-epoch "$DEADLINE")
[ "${PLAN_FAKE:-0}" != 1 ] || COMMON+=(--fake)
# shellcheck disable=SC2206  # race keys: no spaces or globs
[ -z "${RACES:-}" ] || COMMON+=(--races ${RACES//,/ })
VARIANTS=()
if [ "$MODEL" = livecc ]; then
  VARIANTS+=("livecc|$G/livecc/run_livecc.py|--model-dir $MODEL_DIR --repo-dir $REPO_DIR")
else
  for s in ${SEEDS//,/ }; do
    VARIANTS+=("proactvl-tau$TAU-seed$s|$G/proactvl/run_proactvl.py|--checkpoint $CKPT --ckpt-dir $CKPT_DIR --base-dir $BASE_DIR --repo-dir $REPO_DIR --tau $TAU --seed $s")
  done
  if [ -n "$TAU_SENS" ]; then  # empty or "off": no sensitivity run
    for s in ${SENS_SEEDS//,/ }; do
      VARIANTS+=("proactvl-tau$TAU_SENS-seed$s|$G/proactvl/run_proactvl.py|--checkpoint $CKPT --ckpt-dir $CKPT_DIR --base-dir $BASE_DIR --repo-dir $REPO_DIR --tau $TAU_SENS --seed $s")
    done
  fi
fi
cat > "$RUN/config.yaml" << EOF
purpose: 'GPU streaming baselines on onair-v1 (52 races x $CONDITIONS): wall-clock causal replay, queue policy,
  harness line schema (gpu_baselines/README.md)'
run_id: $RUN_ID
model: $MODEL
clock: $CLOCK
conditions: [$CONDITIONS]
variants: [$(printf '%s, ' "${VARIANTS[@]%%|*}" | sed 's/, $//')]
rtf_check: {after_race_runs: 3, max: $RTF_MAX}
deadline: $(date -d "@$DEADLINE" -Is)
races: ${RACES:-all 52 eval races (gpu_baselines/core.py eval_races)}
per_variant_config: '<variant>/config.json, manifest.json (code, weights, upstream commit, env, RTF)'
EOF

nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv -l 5 > "$RUN/logs/nvidia_smi.csv" &
SMI_PID=$!

for v in "${VARIANTS[@]}"; do
  name=${v%%|*} rest=${v#*|}
  script=${rest%%|*} args=${rest#*|}
  # shellcheck disable=SC2206  # args: paths and numbers built above, split on spaces on purpose
  cmd=("${PY[@]}" "$script" "$RUN/$name" $args "${COMMON[@]}")
  printf 'cd %s && %s > %s 2>&1  # %s\n' "$ROOT" "$(printf '%q ' "${cmd[@]}")" "$RUN/logs/$name.log" "$name" >> "$RUN/command.txt"
  echo "=== $name start $(date -Is)"
  rc=0
  (cd "$ROOT" && "${cmd[@]}") > "$RUN/logs/$name.log" 2>&1 || rc=$?  # "|| rc" keeps the ERR trap out of the stop codes
  echo "=== $name rc $rc $(date -Is)"
  tail -n 3 "$RUN/logs/$name.log"
  logtail=$(tail -n 8 "$RUN/logs/$name.log" | tr '\n' ' ' | cut -c1-900)
  case $rc in 0 | 3 | 4) ;; *) fail "$name exited $rc; log tail: $logtail" ;; esac  # a crash: its dir may be partial
  "${PY[@]}" "$G/core.py" verify "$RUN/$name" > "$RUN/logs/verify-$name.log" 2>&1 \
    || fail "verify $name: $(head -n 3 "$RUN/logs/verify-$name.log" | tr '\n' ' ')"
  status=$(grep -o '"status": "[^"]*"' "$RUN/$name/metrics.json" || echo 'no status')
  case $rc in
    3) fail "$name stopped: pooled RTF > $RTF_MAX after 3 race-runs ($status); log tail: $logtail" ;;
    4) fail "$name stopped before the max-hours deadline ($status); log tail: $logtail" ;;
  esac
done
kill "$SMI_PID" 2> /dev/null || true
"${PY[@]}" - "$RUN" "$RUN_ID" "$MODEL" "$CLOCK" "$CONDITIONS" << 'EOF' > "$RUN/runs_row.md"
import json, sys
from pathlib import Path
run, run_id, model, clock, conds = Path(sys.argv[1]), *sys.argv[2:]
parts = []
for m in sorted(run.glob("*/metrics.json")):
    d = json.loads(m.read_text())
    lag = sorted(j["realtime"]["lag_s"]["p50"] for j in d["jobs"]) or [None]
    lines = sum(j["n_lines"] for j in d["jobs"])
    parts.append(f"{m.parent.name}: {len(d['jobs'])} race-runs, RTF {d['pooled_rtf']}, lag p50 median {lag[len(lag) // 2]} s, {lines} lines")
gpu = next((x for x in (run / "env.txt").read_text().splitlines() if "torch" in x and "cuda" in x), "")
print(f"| {run_id} | GPU baseline {model} on 52 eval races x {conds.replace(',', ', ')} ({clock} clock, queue; {gpu.strip()}) | "
      f"{'; '.join(parts)}; score with src/scoring/metrics_v1.py per variant dir (gpu_baselines/README.md) | done |")
EOF
touch "$RUN/PLAN_DONE"
echo "PLAN DONE $(date -Is)"
trap - ERR
power_off_after_plan
