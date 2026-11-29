#!/usr/bin/env bash
# Copy results/RUN_ID/ from the instance into results/RUN_ID/ here (safe to repeat mid-run), add cloud_instance.txt,
# and once the plan has ended (PLAN_DONE / PLAN_FAILED) append one row to results/runs.md.
# Model identifier: copy ~/ident/ID/ (records and logs) into the recorded destination (full run: ONAIR_IDENT_DEST at
# plan start, default results/RUN_ID; smoke: results/SMOKE_ID), and for the full run ~/out into <dest>/out/; symlinks
# are not copied; no runs.md row. ID default: the full run if started, else the smoke.
# Usage: gpu_baselines/cloud/fetch.sh [--dry-run] [RUN_ID]
set -Eeuo pipefail
. "$(dirname "$0")/common.sh"
ARG=""
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    *) ARG=$1 ;;
  esac
  shift
done
banner
load_state
ssh_setup
if [ "$MODEL" = identifier ]; then
  id=${ARG:-${RUN_ID:-${SMOKE_ID:-}}}
  [[ $id =~ ^[0-9]{8}-[0-9]{4}-[a-z0-9-]+$ ]] || die "no or bad id ($id): pass it or start a smoke / run"
  if [ "$id" = "${RUN_ID:-}" ]; then dest=${RUN_DEST:-$RESULTS_DIR/$id}; elif [ "$id" = "${SMOKE_ID:-}" ]; then dest=${SMOKE_DEST:-$RESULTS_DIR/$id}
  else dest=$RESULTS_DIR/$id; fi
  RS=(rsync -a --no-links --info=stats1 -e "$(rsh)")
  run mkdir -p "$dest"
  run "${RS[@]}" "$REMOTE_USER@$PUBLIC_IP:$REMOTE_HOME/ident/$id/" "$dest/"
  if [ "$id" = "${RUN_ID:-}" ]; then run mkdir -p "$dest/out"; run "${RS[@]}" "$REMOTE_USER@$PUBLIC_IP:$REMOTE_HOME/out/" "$dest/out/"; fi
  info="instance: $INSTANCE_TYPE $INSTANCE_ID, $AMI_ID, $REGION, launched $(date -d "@$LAUNCH_EPOCH" -Is), fetched $(date -Is); $(cost_so_far)"
  if [ "$DRY_RUN" = 1 ]; then note "# $dest/cloud_instance.txt: $info"; else printf '%s\n' "$info" > "$dest/cloud_instance.txt"; fi
  if [ -e "$dest/PLAN_DONE" ]; then note "$id done: $(grep -m1 '^races:' "$dest/logs/plan.log" || true)"
  elif [ -e "$dest/PLAN_FAILED" ]; then note "$id FAILED: $(grep -m1 'PLAN FAILED' "$dest/logs/plan.log" || true)"
  else note "$id still running: $(tail -n 1 "$dest/logs/plan.log" 2> /dev/null || true)"; fi
  n=1
  [ "$id" != "${RUN_ID:-}" ] || n=$(grep -c . "$IDENT_DIR/races.txt" 2> /dev/null || echo 52)
  out=$dest/out
  note "fetched into $dest; gate: python3 -I gpu_baselines/cloud/identifier_gate.py $out --expect $n --require-finish --json $dest/gate.json"
  note "$(cost_so_far)"
  exit 0
fi
RUN_ID=${ARG:-${RUN_ID:-}}
[[ ${RUN_ID:-} =~ ^[0-9]{8}-[0-9]{4}-[a-z0-9-]+$ ]] || die "no or bad RUN_ID (${RUN_ID:-}): pass it or start a plan"
dest=$RESULTS_DIR/$RUN_ID  # includes logs/nohup.log (the detached plan's stdout/stderr)
run mkdir -p "$dest"
run rsync -a --info=stats1 -e "$(rsh)" "$REMOTE_USER@$PUBLIC_IP:$REMOTE_ROOT/results/$RUN_ID/" "$dest/"
info="instance: $INSTANCE_TYPE $INSTANCE_ID, $AMI_ID, $REGION, launched $(date -d "@$LAUNCH_EPOCH" -Is), fetched $(date -Is); $(cost_so_far)"
if [ "$DRY_RUN" = 1 ]; then note "# $dest/cloud_instance.txt: $info"; else printf '%s\n' "$info" > "$dest/cloud_instance.txt"; fi
runs=$RESULTS_DIR/runs.md
if [ "$DRY_RUN" = 1 ]; then
  note "# if PLAN_DONE: append $dest/runs_row.md to $runs; if PLAN_FAILED: append a failed row"
elif grep -q "^| $RUN_ID |" "$runs"; then
  note "runs.md already has $RUN_ID"
elif [ -f "$dest/PLAN_DONE" ] && [ -f "$dest/runs_row.md" ]; then
  cat "$dest/runs_row.md" >> "$runs"
  note "plan done; row appended to $runs"
elif [ -f "$dest/PLAN_FAILED" ]; then
  printf '| %s | GPU baseline %s (%s) | %s; see logs/plan.log | failed |\n' "$RUN_ID" "$MODEL" "$INSTANCE_TYPE" \
    "$(grep -m1 'PLAN FAILED' "$dest/logs/plan.log" || echo 'plan failed')" >> "$runs"
  note "plan FAILED; row appended to $runs"
else
  note "plan still running: $(tail -n 1 "$dest/logs/plan.log" 2> /dev/null || true)"
fi
note "fetched into $dest; $(cost_so_far)"
