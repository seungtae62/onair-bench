#!/usr/bin/env bash
# Drive the instance.
#   hf-login       proactvl only: copy the Hugging Face token (HF_TOKEN in the environment or ~/.env) to the instance
#                  over ssh stdin into ~/.cache/huggingface/token (600); never printed, never on a command line
#   setup [--fallback]  gpu_baselines/env/remote_setup.sh MODEL: max-hours guard check, venv, flash-attn, upstream
#                  checkout at the pinned commit, weights at the pinned revision + hash check, CPU tests, 1-race GPU
#                  smoke test (sim clock) with its RTF; --fallback = Proact-VL on proactvl_base_liveccbase
#   plan [RUN_ID]  start gpu_baselines/cloud/remote_plan.sh detached (survives SSH drops); RUN_ID default
#                  YYYYMMDD-HHMM-gpu-<model>; PLAN_ENV (e.g. "SEEDS=0,1,2 TAU_SENS=off CLOCK=wall") passed through;
#                  the instance powers off POST_PLAN_SHUTDOWN_MIN (default 45) after the plan ends: fetch before then
#   status         plan log tail, variant dirs, GPU use, max-hours guard, cost so far
#   start [MIN]    start a stopped instance (after the max-hours guard or the post-plan power-off: shutdown = stop) to
#                  fetch its results: start-instances, record the new public IP, wait for SSH, re-arm the power-off MIN
#                  minutes later (default 60; user data does not run again on a restart) unless an earlier power-off is
#                  already scheduled (an instance that was still running keeps its max-hours / post-plan stop)
# Usage: gpu_baselines/cloud/run.sh [--dry-run] hf-login | setup [--fallback] | plan [RUN_ID] | status | start [MIN]
set -Eeuo pipefail
. "$(dirname "$0")/common.sh"
ARGS=()
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done
[ ${#ARGS[@]} -ge 1 ] || die "usage: gpu_baselines/cloud/run.sh [--dry-run] hf-login | setup [--fallback] | plan [RUN_ID] | status | start [MIN]"
banner
load_state
ssh_setup
G=$REMOTE_ROOT/gpu_baselines
case ${ARGS[0]} in
  hf-login)
    [ "$MODEL" = proactvl ] || die "hf-login is only needed for proactvl (LiveCC weights are public)"
    tok=${HF_TOKEN:-}
    if [ -z "$tok" ] && [ -f "$HOME/.env" ]; then tok=$(sed -n 's/^HF_TOKEN=//p' "$HOME/.env" | tail -n 1); fi
    [ -n "$tok" ] || [ "$DRY_RUN" = 1 ] || die "no HF_TOKEN in the environment or ~/.env"
    cmd=(ssh "${SSH_OPTS[@]}" "$REMOTE_USER@$PUBLIC_IP" "umask 077 && mkdir -p ~/.cache/huggingface && cat > ~/.cache/huggingface/token && echo token stored")
    show "${cmd[@]}"
    note "  (stdin <- HF_TOKEN, not shown)"
    if [ "$DRY_RUN" = 0 ]; then printf '%s' "$tok" | "${cmd[@]}"; fi
    ;;
  setup)
    fb=""
    [ "${ARGS[1]:-}" = --fallback ] && fb=--fallback
    remote "bash $G/env/remote_setup.sh $MODEL $SHUTDOWN_MIN $fb"
    note "next: gpu_baselines/cloud/run.sh plan"
    ;;
  plan)
    [ -z "${RUN_ID:-}" ] || [ "$DRY_RUN" = 1 ] || die "a plan was already started (RUN_ID=$RUN_ID); use status / fetch.sh"
    RUN_ID=${ARGS[1]:-$(date +%Y%m%d-%H%M)-gpu-$MODEL}
    [[ $RUN_ID =~ ^[0-9]{8}-[0-9]{4}-[a-z0-9-]+$ ]] || die "bad RUN_ID $RUN_ID"
    [[ ${PLAN_ENV:-} =~ ^([A-Z_]+=[A-Za-z0-9.,_-]*( |$))*$ ]] || die "bad PLAN_ENV '${PLAN_ENV:-}'"  # TAU_SENS= / off ok
    dir=$REMOTE_ROOT/results/$RUN_ID
    record RUN_ID  # before the start: teardown then refuses until this run's results are fetched
    remote "[ ! -e $dir ] || { echo 'exists: $dir' >&2; exit 1; }; mkdir -p $dir/logs; ${PLAN_ENV:+env $PLAN_ENV }nohup setsid bash $G/cloud/remote_plan.sh $RUN_ID $MODEL > $dir/logs/nohup.log 2>&1 < /dev/null &"
    remote "sleep 5; pgrep -f 'remote_plan.sh $RUN_ID' > /dev/null && echo 'plan running' || { tail -n 20 $dir/logs/nohup.log; exit 1; }"
    note "started $RUN_ID; watch: gpu_baselines/cloud/run.sh status; fetch (safe mid-run): gpu_baselines/cloud/fetch.sh"
    note "the instance powers itself off ${POST_PLAN_SHUTDOWN_MIN:-45} min after the plan ends (PLAN_ENV POST_PLAN_SHUTDOWN_MIN): fetch before then"
    ;;
  status)
    [ -n "${RUN_ID:-}" ] || die "no plan started"
    remote "tail -n 25 $REMOTE_ROOT/results/$RUN_ID/logs/plan.log; ls $REMOTE_ROOT/results/$RUN_ID; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; tr '\n' ' ' < /run/systemd/shutdown/scheduled; echo"
    note "$(cost_so_far)"
    ;;
  start)
    mins=${ARGS[1]:-60}
    [[ $mins =~ ^[0-9]+$ ]] && [ "$mins" -ge 5 ] && [ "$mins" -le $((MAX_HOURS_CAP * 60)) ] || die "bad minutes '$mins' (5..$((MAX_HOURS_CAP * 60)))"
    check_account
    owned instance "${INSTANCE_ID:-}" || die "instance ${INSTANCE_ID:-?} is gone (terminated): nothing to start"
    st=$(awsq stopped ec2 describe-instances --instance-ids "$INSTANCE_ID" --query 'Reservations[0].Instances[0].State.Name' --output text)
    case $st in
      stopped) aws_ ec2 start-instances --instance-ids "$INSTANCE_ID" --query 'StartingInstances[0].CurrentState.Name' --output text
        aws_ ec2 wait instance-running --instance-ids "$INSTANCE_ID" ;;
      running) note "instance already running" ;;
      *) die "instance $INSTANCE_ID is $st; wait until it is stopped or running" ;;
    esac
    PUBLIC_IP=$(awsq 203.0.113.11 ec2 describe-instances --instance-ids "$INSTANCE_ID" \
      --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
    record PUBLIC_IP  # a stop releases the public IPv4: the restart gets a new one
    if [ "$DRY_RUN" = 0 ]; then
      for i in $(seq 1 60); do
        if ssh "${SSH_OPTS[@]}" "$REMOTE_USER@$PUBLIC_IP" true 2> /dev/null; then break; fi
        [ "$i" = 60 ] && die "no SSH after 5 min (instance $INSTANCE_ID is running: teardown.sh, or retry)"
        sleep 5
      done
    fi
    remote "$(rearm_cmd "$mins")"  # an already-running instance keeps an earlier scheduled power-off
    note "running at $PUBLIC_IP, powers off (stops) in at most $mins min; next: gpu_baselines/cloud/fetch.sh && gpu_baselines/cloud/teardown.sh"
    note "$(cost_so_far)"
    ;;
  *) die "unknown command: ${ARGS[0]}" ;;
esac
