#!/usr/bin/env bash
# Copy results/RUN_ID/ from the instance into results/RUN_ID/ here (safe to repeat mid-run), add cloud_instance.txt,
# and once the plan has ended (PLAN_DONE / PLAN_FAILED) append one row to results/runs.md.
# Model identifier: copy ~/ident/ID/ (records and logs) into the recorded destination (full run: ONAIR_IDENT_DEST at
# plan start, default results/RUN_ID; smoke: results/SMOKE_ID), and for the full run ~/out into <dest>/out/; symlinks
# are not copied; no runs.md row. ID default: the full run if started, else the smoke. The instance has run untrusted
# code: rsync -rt (no owners, permissions, links, devices or special files; local modes 755 / 644; files over 500 MB
# skipped), and log lines shown here go through safe_text.
# Lanes (LANES=N LANE=K): lane K's full run goes to <group dir>/<group>-lK; once every lane's full run has ended and
# is fetched, the lanes' out/ are merged into <group dir>/out (identifier_manifest.py merge): exit 1 and no merged
# dir when a race is missing or duplicated.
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
need_lane
load_state
ssh_setup
if [ "$MODEL" = identifier ]; then
  id=${ARG:-${RUN_ID:-${SMOKE_ID:-}}}
  [[ $id =~ ^[0-9]{8}-[0-9]{4}-[a-z0-9-]+$ ]] || die "no or bad id ($id): pass it or start a smoke / run"
  if [ "$id" = "${RUN_ID:-}" ]; then dest=${RUN_DEST:-$RESULTS_DIR/$id}; elif [ "$id" = "${SMOKE_ID:-}" ]; then dest=${SMOKE_DEST:-$RESULTS_DIR/$id}
  else dest=$RESULTS_DIR/$id; fi
  # shellcheck disable=SC2054  # the commas are inside rsync's --chmod and --info values
  RS=(rsync -rt --no-links --no-specials --no-devices --chmod=Du=rwx,Dgo=rx,Fu=rw,Fgo=r --max-size=500M --info=stats1 -e "$(rsh)")
  run mkdir -p "$dest"
  run "${RS[@]}" "$REMOTE_USER@$PUBLIC_IP:$REMOTE_HOME/ident/$id/" "$dest/"
  if [ "$id" = "${RUN_ID:-}" ]; then run mkdir -p "$dest/out"; run "${RS[@]}" "$REMOTE_USER@$PUBLIC_IP:$REMOTE_HOME/out/" "$dest/out/"; fi
  info="instance: $INSTANCE_TYPE $INSTANCE_ID, $AMI_ID, $REGION, launched $(date -d "@$LAUNCH_EPOCH" -Is), fetched $(date -Is); $(cost_so_far)"
  if [ "$DRY_RUN" = 1 ]; then note "# $dest/cloud_instance.txt: $info"; else printf '%s\n' "$info" > "$dest/cloud_instance.txt"; fi
  if [ -e "$dest/PLAN_DONE" ]; then note "$id done: $(grep -m1 '^races:' "$dest/logs/plan.log" | safe_text || true)"
  elif [ -e "$dest/PLAN_FAILED" ]; then note "$id FAILED: $(grep -m1 'PLAN FAILED' "$dest/logs/plan.log" | safe_text || true)"
  else note "$id still running: $(tail -n 1 "$dest/logs/plan.log" 2> /dev/null | safe_text || true)"; fi
  if [ "$id" = "${RUN_ID:-}" ]; then
    n=$(( $(wc -l 2> /dev/null < "$IDENT_DIR/races.tsv" || echo 53) - 1 ))
    gate_args="--expect $n --require-finish"
  else
    gate_args="--expect 1 --require-finish --max-skip 0.30"  # one race: skipped <= 30% (pooled full run: 20%)
  fi
  note "fetched into $dest; gate: python3 -I gpu_baselines/cloud/identifier_gate.py $dest/out $gate_args --json $dest/gate.json"
  note "$(cost_so_far)"
  if [ -n "$LANE" ] && [ "$id" = "${RUN_ID:-}" ]; then  # merge the lanes once all have ended and are fetched
    if [ -f "$GROUP_STATE" ]; then load_file "$GROUP_STATE"; else
      [ "$DRY_RUN" = 1 ] || die "no $GROUP_STATE (written by run.sh plan)"
      IDENT_GROUP=GROUP-DRYRUN IDENT_GROUP_DEST=$RESULTS_DIR/GROUP-DRYRUN
    fi
    ljs=() outs=() ready=1
    for k in $(seq 1 "$LANES"); do
      f=$BASE_STATE_DIR/lane$k/instance.env
      rd=$(if [ -f "$f" ]; then load_file "$f"; printf '%s' "${RUN_DEST:-}"; fi)
      [ -n "$rd" ] || [ "$DRY_RUN" = 0 ] || rd=$IDENT_GROUP_DEST/$IDENT_GROUP-l$k
      if [ -z "$rd" ] || { [ ! -e "$rd/PLAN_DONE" ] && [ ! -e "$rd/PLAN_FAILED" ] && [ "$DRY_RUN" = 0 ]; }; then
        note "lane $k: full run not ended or not fetched yet (${rd:-no run}): the merge waits for LANE=$k fetch.sh"
        ready=0
      fi
      ljs+=("$BASE_STATE_DIR/lane$k/ident/lanes.json") outs+=("$rd/out")
    done
    [ "$ready" = 1 ] || exit 0
    run python3 -I "$LOCAL_ROOT/gpu_baselines/cloud/identifier_manifest.py" merge "$IDENT_GROUP_DEST/out" --lanes-json "${ljs[@]}" \
      --lane-out "${outs[@]}" || die "lane merge FAILED: a race is missing or duplicated (listed above); the lane dirs are kept"
    n_all=$(python3 -I -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["all"]))' "$IDENT_DIR/lanes.json" 2> /dev/null || echo 52)
    note "gate (all lanes): python3 -I gpu_baselines/cloud/identifier_gate.py $IDENT_GROUP_DEST/out --expect $n_all --require-finish --json $IDENT_GROUP_DEST/gate.json"
  fi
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
