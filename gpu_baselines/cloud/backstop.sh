#!/usr/bin/env bash
# Local backstop for the instances' own power-off, run in the background on this machine right after launch.sh (the
# team code runs unprivileged and cannot cancel `shutdown -h`; this does not depend on the instance at all). Per lane
# (LANES=N: state/laneK; one lane: the state dir itself) it re-reads instance.env every minute, takes the deadline
# LAUNCH_EPOCH + MAX_HOURS, or GUARD_EPOCH when later (run.sh start records it before a restart), plus --grace-min,
# and once it has passed runs `aws ec2 stop-instances` on the recorded instance id, only if that instance is still
# tagged Project=$ONAIR_PROJECT_TAG (and Lane=K) and pending or running. A stop keeps the volume (fetch later with
# run.sh start). Each deadline is handled once; a lane whose state is archived (teardown.sh) is done; the backstop
# exits when no lane has a state file. Logs to state/backstop.log (--log). --once: one pass, no sleeping (tests,
# checks). DRY_RUN=1 or --dry-run: the AWS calls are printed, not executed, and no log is written.
# Usage: [LANES=N] gpu_baselines/cloud/backstop.sh [--dry-run] [--once] [--grace-min M] [--log FILE]
set -Eeuo pipefail
# shellcheck disable=SC2034  # read when common.sh is sourced
LANE=""
. "$(dirname "$0")/common.sh"
ONCE=0 GRACE=0 LOG=""
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    --once) ONCE=1 ;;
    --grace-min) GRACE=${2:-}; shift ;;
    --log) LOG=${2:-}; shift ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done
[[ $GRACE =~ ^[0-9]+$ ]] || die "bad --grace-min '$GRACE'"
LOG=${LOG:-$BASE_STATE_DIR/backstop.log}
banner
if [ "$DRY_RUN" = 0 ]; then
  mkdir -p "$(dirname "$LOG")"
  exec > >(tee -a "$LOG") 2>&1
fi
log() { note "$(date -Is) $*"; }
check_account
declare -A HANDLED=()
LIVE=0 NEXT=0

one_pass() {  # sets LIVE (lanes with a state file) and NEXT (the earliest deadline still ahead, 0 if none)
  local k f label want vals id launch maxh guard deadline now out st proj lane
  LIVE=0 NEXT=0
  now=$(date +%s)
  for k in $(seq 1 "$LANES"); do
    if [ "$LANES" = 1 ]; then f=$BASE_STATE_DIR/instance.env label=instance want=None
    else f=$BASE_STATE_DIR/lane$k/instance.env label="lane $k" want=$k; fi
    [ -f "$f" ] || { log "$label: no state file (not launched, or torn down)"; continue; }
    LIVE=$((LIVE + 1))
    vals=$(load_file "$f"; printf '%s %s %s %s' "${INSTANCE_ID:-x}" "${LAUNCH_EPOCH:-x}" "${MAX_HOURS:-x}" "${GUARD_EPOCH:-0}")
    read -r id launch maxh guard <<< "$vals"
    if [[ ! $id =~ ^i-[0-9a-zA-Z]+$ || ! $launch =~ ^[0-9]+$ || ! $maxh =~ ^[0-9]+(\.[0-9]+)?$ || ! $guard =~ ^[0-9]+$ ]]; then
      log "$label: no instance id or launch time in $f yet"
      continue
    fi
    deadline=$(awk -v l="$launch" -v h="$maxh" -v g="$guard" -v m="$GRACE" \
      'BEGIN { d = l + h * 3600; if (g > d) d = g; printf "%d", d + m * 60 }')
    [ "${HANDLED[$k]:-}" != "$deadline" ] || continue
    if [ "$now" -lt "$deadline" ]; then
      log "$label: $id deadline $(date -d "@$deadline" -Is), in $(( (deadline - now + 59) / 60 )) min"
      if [ "$NEXT" = 0 ] || [ "$deadline" -lt "$NEXT" ]; then NEXT=$deadline; fi
      continue
    fi
    out=$(try_aws "running $PROJECT $want" ec2 describe-instances --instance-ids "$id" \
      --query "Reservations[0].Instances[0].[State.Name,Tags[?Key=='Project'].Value|[0],Tags[?Key=='Lane'].Value|[0]]" \
      --output text | tr '\t' ' ')
    read -r st proj lane <<< "$out"
    if [ "$st" = GONE ]; then
      log "$label: $id is gone"
    elif [ "$proj" != "$PROJECT" ] || [ "$lane" != "$want" ]; then
      log "$label: $id is tagged Project=$proj Lane=$lane, not Project=$PROJECT Lane=$want: not touching it"
    elif [ "$st" = running ] || [ "$st" = pending ]; then
      log "$label: deadline $(date -d "@$deadline" -Is) passed and $id is $st: stopping it (the volume stays)"
      aws_ ec2 stop-instances --instance-ids "$id" --query 'StoppingInstances[0].CurrentState.Name' --output text
    else
      log "$label: deadline passed, $id is $st: nothing to do"
    fi
    HANDLED[$k]=$deadline
  done
}

while true; do
  one_pass
  [ "$ONCE" = 0 ] || exit 0
  if [ "$LIVE" = 0 ]; then log "backstop: no lane has a state file: exiting"; exit 0; fi
  wait_s=60
  if [ "$NEXT" != 0 ]; then
    left=$(( NEXT - $(date +%s) ))
    [ "$left" -ge "$wait_s" ] || wait_s=$(( left > 1 ? left : 1 ))
  fi
  sleep "$wait_s"
done
