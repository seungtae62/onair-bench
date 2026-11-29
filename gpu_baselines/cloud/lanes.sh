#!/usr/bin/env bash
# One identifier cloud step for every lane in turn (LANE=1..LANES, LANES default 2), through the same scripts as a
# single lane: each lane has its own state dir (state/laneK), instance, SG, key, max-hours guard and Lane=K tag, and
# its share of the races (identifier_manifest.py split). With DRY_RUN=1 (or --dry-run) every lane's calls are printed
# and none is executed. Steps that create or start something stop at the first failing lane; status, fetch and
# teardown go through every lane and exit 1 if one failed.
#   network                      network.sh, once (shared by the lanes)
#   launch [ARGS]                launch.sh --model identifier ARGS (e.g. --max-hours 3), per lane
#   sync | setup                 per lane (the last lane's setup turns the VPC DNS off)
#   dns-off                      run.sh dns-off on the last lane (when the setups ended at the same moment)
#   smoke [RACE]                 lane 1 only
#   plan [RUN_ID] [FLAGS]        per lane, after lane 1's smoke gate passed (run.sh plan; --skip-gate, --force)
#   status | start [MIN] | ingress   per lane
#   fetch                        per lane; the fetch that completes the set merges the lanes' out/ (exit 1 when a
#                                race is missing or duplicated)
#   teardown [--discard-results] per lane, then the shared network (teardown.sh without LANE)
# Usage: [DRY_RUN=1] [LANES=N] gpu_baselines/cloud/lanes.sh [--dry-run] STEP [ARGS...]
set -Eeuo pipefail
C=$(cd "$(dirname "$0")" && pwd)
export LANES=${LANES:-2} MODEL=identifier  # MODEL: the dry-run placeholder of a lane without a state file
[[ $LANES =~ ^[2-9]$ ]] || { echo "ERROR: lanes.sh needs LANES=2..9 (one lane: call the scripts directly)" >&2; exit 1; }
if [ "${1:-}" = --dry-run ]; then export DRY_RUN=1; shift; fi
step=${1:-}
[ $# -eq 0 ] || shift
each() {  # each CMD...: every lane in turn; stop at the first failure
  local k
  for k in $(seq 1 "$LANES"); do
    echo "### lane $k/$LANES" >&2
    LANE=$k "$@"
  done
}
each_all() {  # each_all CMD...: every lane even after a failure; 1 if any failed
  local k rc=0
  for k in $(seq 1 "$LANES"); do
    echo "### lane $k/$LANES" >&2
    LANE=$k "$@" || { rc=1; echo "### lane $k FAILED" >&2; }
  done
  return $rc
}
case $step in
  network) LANE="" bash "$C/network.sh" "$@" ;;
  launch) each bash "$C/launch.sh" --model identifier "$@" ;;
  sync) each bash "$C/sync.sh" "$@" ;;
  setup | plan) each bash "$C/run.sh" "$step" "$@" ;;
  smoke) echo "### lane 1/$LANES (smoke)" >&2; LANE=1 bash "$C/run.sh" smoke "$@" ;;
  dns-off) LANE=$LANES bash "$C/run.sh" dns-off "$@" ;;
  status | start) each_all bash "$C/run.sh" "$step" "$@" ;;
  ingress) each_all bash "$C/ingress.sh" "$@" ;;
  fetch) each_all bash "$C/fetch.sh" "$@" ;;
  teardown)
    rc=0
    each_all bash "$C/teardown.sh" "$@" || rc=1
    echo "### network (shared)" >&2
    LANE="" bash "$C/teardown.sh" "$@" || rc=1
    exit $rc ;;
  *) echo "usage: [DRY_RUN=1] [LANES=N] lanes.sh [--dry-run] network | launch [ARGS] | sync | setup | dns-off | smoke [RACE] |" \
       "plan [RUN_ID] [--skip-gate] [--force] | status | start [MIN] | ingress | fetch | teardown [--discard-results]" >&2
     exit 2 ;;
esac
