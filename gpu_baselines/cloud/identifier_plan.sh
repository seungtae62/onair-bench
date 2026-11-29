#!/usr/bin/env bash
# On the instance (started detached by gpu_baselines/cloud/run.sh smoke | plan, model identifier): the team identifier
# (team_model/identifier/run_races.py) in real time, one race per call and one call at a time (the model waits while
# any other GPU process exists), masked condition. Each call gets a one-row races.tsv (run_races.py's --races-file
# format, rows from ~/races.tsv or ~/smoke.tsv); run_races.py writes OUT/<race>/ with live.json and DONE, and its
# own OUT/status.tsv, env.txt, run_manifest.json. Writes ~/ident/RUN_ID/: pid, command.txt, env.txt, config.json,
# code.sha256 + runtime.SHA256SUMS (both re-checked here), races/ (the one-row files), calls.tsv (call, rc, start,
# end, seconds), logs/ (plan.log, one log per call, nvidia_smi.csv), PLAN_DONE or PLAN_FAILED.
#   smoke RUN_ID RACE   run_races.py --mask-check RACE (masked vs ticker, both --no-wait; out ~/ident/RUN_ID/mask_check,
#                       exit 0 only when identical), then RACE in real time (out ~/ident/RUN_ID/out); a mask check
#                       that differs fails the smoke after the race has run; no post-run power-off
#   full RUN_ID         every race of ~/races.tsv in real time, out ~/out; a race with ~/out/<race>/DONE (an earlier
#                       run) is skipped; power-off POST_PLAN_SHUTDOWN_MIN after the end
# Stops with PLAN_FAILED: a race that would end within PLAN_MARGIN_MIN of the scheduled power-off (exit 4; nothing
# is killed mid-race), run_races.py refusing its inputs (exit 2), 3 failed races in a row, a failed smoke step, the
# GPU busy before a race, a sha256 mismatch. A single failed full-run race (exit 1; run_races.py --timeout-s is
# 2 x (duration + 60 s), the outer timeout 300 s more) goes to failed.txt and the run goes on; run_races.py reruns a
# failed race on the next run and keeps the earlier attempt's files (run.<n>.log, live.<n>.json, ...).
# The team code runs as the unprivileged user IDENT_USER (default ident, identifier_setup.sh): `sudo -n -u ident --`,
# so it cannot cancel the power-off, touch ~ubuntu's keys or shell files, or replace rsync. Before the calls the
# inputs (~/rt, ~/videos, ~/cards, the races files, the repository) are made read-only for it and checked; it owns and
# writes only the out dirs; its leftover processes are killed after every call.
# Usage: identifier_plan.sh smoke RUN_ID RACE | full RUN_ID
#   env: POST_PLAN_SHUTDOWN_MIN (default 30, "off"), IDENT_CONDITION (default masked)
#   tests only: IDENT_HOME, IDENT_PY, IDENT_RUNNER, IDENT_CODE_SUMS, SHUTDOWN_FILE
set -Eeuo pipefail
usage() { echo "usage: identifier_plan.sh smoke RUN_ID RACE | full RUN_ID (RUN_ID = YYYYMMDD-HHMM-name), got '$*'" >&2; exit 2; }
MODE=${1:-} RUN_ID=${2:-} SMOKE_RACE=${3:-}
[[ $RUN_ID =~ ^[0-9]{8}-[0-9]{4}-[a-z0-9-]+$ ]] || usage "$@"
case $MODE in
  smoke) [[ $SMOKE_RACE =~ ^[0-9]-[0-9]{8}-[0-9]{2}$ ]] || usage "$@" ;;
  full) [ -z "$SMOKE_RACE" ] || usage "$@" ;;
  *) usage "$@" ;;
esac
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
G=$ROOT/gpu_baselines
H=${IDENT_HOME:-$HOME}
RUN=$H/ident/$RUN_ID
COND=${IDENT_CONDITION:-masked}
POST_PLAN_SHUTDOWN_MIN=${POST_PLAN_SHUTDOWN_MIN:-30}
SHUTDOWN_FILE=${SHUTDOWN_FILE:-/run/systemd/shutdown/scheduled}
RUNNER=${IDENT_RUNNER:-$ROOT/team_model/identifier/run_races.py}
CODE_SUMS=${IDENT_CODE_SUMS:-$ROOT/.ident-code.sha256}
if [ -f "$ROOT/.ident-git-commit" ]; then ONAIR_GIT_COMMIT=$(cat "$ROOT/.ident-git-commit"); export ONAIR_GIT_COMMIT; fi  # run_races.py
PLAN_MARGIN_MIN=10
MAX_FAILS_IN_A_ROW=3
case $COND in masked | ticker) ;; *) echo "bad IDENT_CONDITION '$COND' (masked | ticker)" >&2; exit 2 ;; esac
[[ $POST_PLAN_SHUTDOWN_MIN =~ ^([0-9]+|off)$ ]] || { echo "bad POST_PLAN_SHUTDOWN_MIN '$POST_PLAN_SHUTDOWN_MIN'" >&2; exit 2; }
if [ -n "${IDENT_PY:-}" ]; then PY=$IDENT_PY; else
  # shellcheck disable=SC1091
  . "$H/identifier.env"  # written by identifier_setup.sh: VENV, PY, IDENT_USER
fi
IDENT_USER=${IDENT_USER:-ident}
[[ $IDENT_USER =~ ^[a-z][a-z0-9_-]*$ ]] || { echo "bad IDENT_USER '$IDENT_USER'" >&2; exit 2; }
AS_IDENT=(sudo -n -u "$IDENT_USER" -- env HOME="/home/$IDENT_USER" ONAIR_GIT_COMMIT="${ONAIR_GIT_COMMIT:-}")
kill_ident() { sudo -n pkill -KILL -u "$IDENT_USER" > /dev/null 2>&1 || true; }  # a call's leftovers (sudo use_pty)
mkdir -p "$H/ident"
exec 9> "$H/ident/.lock"
flock -n 9 || { echo "another identifier run holds $H/ident/.lock (one GPU run at a time)" >&2; exit 3; }
[ ! -e "$RUN/PLAN_DONE" ] && [ ! -e "$RUN/PLAN_FAILED" ] || { echo "$RUN already ran" >&2; exit 2; }
mkdir -p "$RUN/logs" "$RUN/races"
echo $$ > "$RUN/pid"
exec > >(tee -a "$RUN/logs/plan.log") 2>&1
SMI_PID=""
power_off_after_plan() {  # the billing stop POST_PLAN_SHUTDOWN_MIN after the end, never later than one already scheduled
  local cur target
  [ "$MODE" = full ] || { echo "smoke: no post-run power-off (the max-hours guard stays)"; return 0; }
  [ "$POST_PLAN_SHUTDOWN_MIN" != off ] || { echo "post-plan shutdown off: only the max-hours guard stops billing"; return 0; }
  cur=$(sed -n 's/^USEC=//p' "$SHUTDOWN_FILE" 2> /dev/null || true)
  target=$(( $(date +%s) + POST_PLAN_SHUTDOWN_MIN * 60 ))
  if [ -n "$cur" ] && [ $(( cur / 1000000 )) -le "$target" ]; then
    echo "max-hours shutdown at $(date -d "@$(( cur / 1000000 ))" -Is) comes first (stop; volume kept): fetch before then"
  elif sudo -n shutdown -h "+$POST_PLAN_SHUTDOWN_MIN" "onair: identifier run ended, powering off" 2>&1; then
    echo "instance powers off (stops; volume kept) at $(date -d "@$target" -Is): fetch before then, or run.sh start later"
  else
    echo "WARNING: could not schedule the post-plan shutdown; the max-hours guard still applies"
  fi
}
fail() {  # fail CODE MESSAGE
  local code=$1
  shift
  trap - ERR
  echo "PLAN FAILED: $* $(date -Is)"
  touch "$RUN/PLAN_FAILED"
  [ -z "$SMI_PID" ] || kill "$SMI_PID" 2> /dev/null || true
  kill_ident
  power_off_after_plan || true
  exit "$code"
}
trap 'fail 1 "at line $LINENO"' ERR

usec=$(sed -n 's/^USEC=//p' "$SHUTDOWN_FILE" 2> /dev/null || true)
[ -n "$usec" ] || fail 1 "no scheduled shutdown (max-hours guard not armed)"
DEADLINE=$(( usec / 1000000 - PLAN_MARGIN_MIN * 60 ))
echo "identifier $MODE $RUN_ID ($COND); power-off at $(date -d "@$(( usec / 1000000 ))" -Is), last race must end by $(date -d "@$DEADLINE" -Is)"

# inputs: code as synced (sha256), runtime by its release SHA256SUMS, the runner present
[ -f "$CODE_SUMS" ] || fail 1 "no $CODE_SUMS (run gpu_baselines/cloud/sync.sh)"
(cd "$ROOT" && sha256sum --quiet -c "$CODE_SUMS") || fail 1 "code differs from the synced sha256 list"
(cd "$H/rt" && sha256sum --quiet -c SHA256SUMS) || fail 1 "runtime fails its SHA256SUMS"
cp "$CODE_SUMS" "$RUN/code.sha256"
cp "$H/rt/SHA256SUMS" "$RUN/runtime.SHA256SUMS"
[ -f "$RUNNER" ] || fail 1 "no runner $RUNNER"
for d in rt videos cards; do [ -d "$H/$d" ] || fail 1 "no $H/$d"; done
TSV_HEADER=$'race_key\tmp4\tmp4_sha256'
if [ "$MODE" = smoke ]; then RACES=("$SMOKE_RACE") OUT=$RUN/out ROWS=$H/smoke.tsv; else
  ROWS=$H/races.tsv OUT=$H/out
  mapfile -t RACES < <(tail -n +2 "$ROWS" 2> /dev/null | cut -f1 | sed '/^[[:space:]]*$/d')
fi
[ "$(head -n 1 "$ROWS" 2> /dev/null)" = "$TSV_HEADER" ] || fail 1 "$ROWS is not a races.tsv (run gpu_baselines/cloud/sync.sh)"
[ ${#RACES[@]} -ge 1 ] || fail 1 "no races in $ROWS"
for r in "${RACES[@]}"; do [[ $r =~ ^[0-9]-[0-9]{8}-[0-9]{2}$ ]] || fail 1 "bad race key '$r'"; done
# the inputs read-only for the team code; it owns only the out dirs
chmod -R a+rX,go-w "$H/rt" "$H/videos" "$H/cards" "$ROOT"
chmod a+r,go-w "$ROWS"
for d in "$H/rt" "$H/videos" "$H/cards" "$ROOT" "$ROWS"; do
  ! sudo -n -u "$IDENT_USER" -- test -w "$d" || fail 1 "$IDENT_USER can write $d"
done
out_dir() { mkdir -p "$1" && sudo -n chown "$IDENT_USER:$IDENT_USER" "$1" || fail 1 "cannot give $1 to $IDENT_USER"; }
out_dir "$OUT"
[ "$MODE" = full ] || out_dir "$RUN/mask_check"
kill_ident
one_row() {  # one_row RACE NAME: races/NAME.tsv = the header + RACE's row of $ROWS
  { printf '%s\n' "$TSV_HEADER"; awk -F '\t' -v k="$1" 'NR > 1 && $1 == k' "$ROWS"; } > "$RUN/races/$2.tsv"
  [ "$(wc -l < "$RUN/races/$2.tsv")" = 2 ] || fail 1 "$1 is not in $ROWS"
}
{ cat "$H/ident/env.txt" 2> /dev/null || echo "no $H/ident/env.txt (identifier_setup.sh)"
  echo "--- run $RUN_ID: $(date -Is); max-hours guard: $(tr '\n' ' ' < "$SHUTDOWN_FILE")"; } > "$RUN/env.txt"
cat > "$RUN/config.json" << EOF
{"run_id": "$RUN_ID", "mode": "$MODE", "condition": "$COND", "runner": "$RUNNER", "races_file": "$ROWS", "runtime": "$H/rt",
 "videos": "$H/videos", "cards": "$H/cards", "out": "$OUT", "races": $(printf '%s\n' "${RACES[@]}" | sed 's/.*/"&"/' | paste -sd, | sed 's/^/[/; s/$/]/'),
 "one_race_per_call": true, "deadline": "$(date -d "@$DEADLINE" -Is)", "plan_margin_min": $PLAN_MARGIN_MIN,
 "max_fails_in_a_row": $MAX_FAILS_IN_A_ROW, "time_limit_per_race": "run_races.py --timeout-s 2 x (duration + 60 s); outer timeout + 300 s"}
EOF

nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw --format=csv -l 5 > "$RUN/logs/nvidia_smi.csv" 2>&1 &
SMI_PID=$!

need_s() { "$PY" -I "$G/cloud/identifier_manifest.py" estimate --race "$1"; }  # duration + 60 s (release manifest)
gpu_free() {  # no compute process on the GPU (the team model would wait for it); up to 60 s
  local i apps
  for i in $(seq 1 12); do
    apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2> /dev/null || echo "nvidia-smi failed")
    [ -n "$apps" ] || return 0
    [ "$i" = 1 ] && echo "GPU busy, waiting: $apps"
    sleep 5
  done
  return 1
}
call() {  # call NAME LIMIT_S OUT [EXTRA...]: one run_races.py call on races/NAME.tsv; sets RC
  local name=$1 limit=$2 out=$3 t0 t1
  shift 3
  local cmd=("${AS_IDENT[@]}" "$PY" -I -B "$RUNNER" --runtime "$H/rt" --videos "$H/videos" --cards "$H/cards"
             --races-file "$RUN/races/$name.tsv" --out "$out" --condition "$COND" "$@")
  printf 'cd %s && timeout --kill-after=30 %s %s> %s 2>&1\n' "$ROOT" "$limit" "$(printf '%q ' "${cmd[@]}")" "$RUN/logs/$name.log" >> "$RUN/command.txt"
  gpu_free || fail 1 "GPU busy before $name: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>&1 | tr '\n' ' ')"
  t0=$(date +%s)
  echo "=== $name start $(date -Is) (limit ${limit}s)"
  RC=0
  (cd "$ROOT" && timeout --kill-after=30 "$limit" "${cmd[@]}") > "$RUN/logs/$name.log" 2>&1 < /dev/null || RC=$?
  kill_ident
  t1=$(date +%s)
  printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$RC" "$(date -d "@$t0" -Is)" "$(date -d "@$t1" -Is)" "$((t1 - t0))" >> "$RUN/calls.tsv"
  [ "$RC" != 2 ] || fail 1 "run_races.py refused its inputs (exit 2, nothing run): logs/$name.log: $(tail -n 4 "$RUN/logs/$name.log" | tr '\n' ' ')"
  echo "=== $name rc $RC after $((t1 - t0)) s"
  tail -n 3 "$RUN/logs/$name.log"
}
fits() {  # fits NEED_S: the call ends before the deadline
  local now
  now=$(date +%s)
  [ $(( now + $1 )) -le "$DEADLINE" ] || fail 4 "stopped before the deadline: $2 needs ~$1 s, would end $(date -d "@$(( now + $1 ))" -Is) > $(date -d "@$DEADLINE" -Is)"
}

if [ "$MODE" = smoke ]; then
  r=$SMOKE_RACE need=$(need_s "$SMOKE_RACE")
  one_row "$r" mask_check
  fits 900 "mask check"
  call mask_check 900 "$RUN/mask_check" --mask-check "$r" --timeout-s 420  # two --no-wait runs
  mask_rc=$RC
  one_row "$r" "$r"
  fits "$need" "$r"
  call "$r" $(( 2 * need + 300 )) "$OUT" --timeout-s $(( 2 * need ))
  [ "$RC" = 0 ] || fail 1 "smoke race $r exited $RC (logs/$r.log)"
  echo "$r" >> "$RUN/done.txt"
  [ "$mask_rc" = 0 ] || fail 1 "mask check $r: exit $mask_rc, masked and ticker runs differ (mask_check/mask_check.json); the real-time race ran (out/)"
else
  fails_in_a_row=0
  for r in "${RACES[@]}"; do
    if [ -e "$OUT/$r/DONE" ]; then echo "=== $r skipped: $OUT/$r/DONE (an earlier run)"; echo "$r" >> "$RUN/skipped.txt"; continue; fi
    need=$(need_s "$r")
    fits "$need" "$r"
    one_row "$r" "$r"
    call "$r" $(( 2 * need + 300 )) "$OUT" --timeout-s $(( 2 * need ))
    if [ "$RC" = 0 ]; then
      echo "$r" >> "$RUN/done.txt"
      fails_in_a_row=0
    else
      echo "$r rc $RC" >> "$RUN/failed.txt"
      fails_in_a_row=$((fails_in_a_row + 1))
      [ "$fails_in_a_row" -lt "$MAX_FAILS_IN_A_ROW" ] || fail 1 "$fails_in_a_row races failed in a row (last $r rc $RC; logs/$r.log)"
    fi
  done
fi
kill "$SMI_PID" 2> /dev/null || true
SMI_PID=""
n_done=$(wc -l 2> /dev/null < "$RUN/done.txt" || echo 0)
n_failed=$(wc -l 2> /dev/null < "$RUN/failed.txt" || echo 0)
n_skipped=$(wc -l 2> /dev/null < "$RUN/skipped.txt" || echo 0)
echo "races: ${#RACES[@]}, done $n_done, failed $n_failed, skipped (done earlier) $n_skipped"
touch "$RUN/PLAN_DONE"
echo "PLAN DONE $(date -Is)"
trap - ERR
power_off_after_plan
