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
# Model identifier (team identifier v12; gpu_baselines/cloud/identifier_*.sh):
#   setup          identifier_setup.sh: Python 3.12 venv with the team's exact pins, no-credentials check, GPU checks
#                  (torch.cuda, device name L4 / L40S by instance type, nvidia-smi), ~/ident/env.txt; then the SG's
#                  egress rule is revoked (SSH in stays; SGs are stateful), checked empty, and the instance is checked
#                  to reach no internet host (EGRESS=off recorded); the instance metadata endpoint is disabled
#                  (IMDS=off); once every lane is set up, the project VPC's DNS is turned off (hostnames, then DNS
#                  support; NET_DNS=off in network.env). smoke and plan refuse while egress is open. After a smoke or
#                  run (untrusted code has run) setup refuses unless --reopen-egress-after-untrusted: it then turns
#                  DNS and egress back on for the downloads and off again at the end.
#   smoke [RACE]   identifier_plan.sh smoke: run_races.py --mask-check RACE, then RACE in real time (default
#                  1-20261101-01); follows the log until it ends; SMOKE_ID YYYYMMDD-HHMM-team-v12-gpu-smoke
#   plan [RUN_ID]  identifier_plan.sh full, detached: every race of the synced races file in real time, out ~/out;
#                  RUN_ID default YYYYMMDD-HHMM-team-v12-gpu-ops; fetched into ONAIR_IDENT_DEST (default
#                  results/RUN_ID); PLAN_ENV takes POST_PLAN_SHUTDOWN_MIN (default 30) and IDENT_CONDITION; again
#                  after the last run is fetched = resume (races done earlier are skipped, ~/out keeps them)
#   smoke and plan first read the instance's scheduled power-off and refuse when the estimated time (race durations
#   from the release manifest + 60 s per race, + 10 min margin) does not fit, unless --force (identifier_plan.sh then
#   stops cleanly before the first race that does not fit)
#   Lanes (LANES=N LANE=K): smoke on lane 1 only; plan on every lane only after lane 1's smoke gate passed
#   (identifier_gate.py <smoke dest>/out --expect 1 --require-finish --max-skip 0.30 --json <smoke dest>/gate.json: "pass" true, thresholds as strict:
#   finish required, skipped <= 30%, p50 <= 0.5 s, max <= 2 s, 1 file; --skip-gate overrides); the lanes share one
#   run group (state/ident-group.env: id from the first plan or its RUN_ID argument, results dir ONAIR_IDENT_DEST or
#   results/<group>); lane K's run is <group>-lK, fetched into <group dir>/<group>-lK
# Remote text shown on the terminal (setup, smoke, plan, status, start) goes through safe_text (control characters
# removed): the instance has run untrusted code.
# Usage: [LANES=N LANE=K] gpu_baselines/cloud/run.sh [--dry-run] [--force] [--skip-gate] [--reopen-egress-after-untrusted]
#   hf-login | setup [--fallback] | dns-off | smoke [RACE] | plan [RUN_ID] | status | start [MIN]
#   dns-off        identifier: turn the project VPC's DNS off once every lane is set up (setup does it on the last lane;
#                  this is for lanes whose setups ended at the same moment)
set -Eeuo pipefail
. "$(dirname "$0")/common.sh"
ARGS=() FORCE=0 SKIP_GATE=0 REOPEN=0
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
    --skip-gate) SKIP_GATE=1 ;;
    --reopen-egress-after-untrusted) REOPEN=1 ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done
[ ${#ARGS[@]} -ge 1 ] || die "usage: gpu_baselines/cloud/run.sh [--dry-run] hf-login | setup [--fallback] | plan [RUN_ID] | status | start [MIN]"
banner
need_lane
load_state
ssh_setup
G=$REMOTE_ROOT/gpu_baselines
IM=("$LOCAL_ROOT/gpu_baselines/cloud/identifier_manifest.py")
deadline_check() {  # deadline_check NEED_S WHAT: the instance's scheduled power-off, minus 10 min, leaves NEED_S
  local usec left
  usec=$(capture "$(( ($(date +%s) + SHUTDOWN_MIN * 60) * 1000000 ))" ssh "${SSH_OPTS[@]}" "$REMOTE_USER@$PUBLIC_IP" \
    "sed -n 's/^USEC=//p' /run/systemd/shutdown/scheduled")
  [[ $usec =~ ^[0-9]+$ ]] || die "no power-off scheduled on the instance (max-hours guard): run.sh setup re-arms it"
  left=$(( usec / 1000000 - $(date +%s) - 600 ))
  note "power-off at $(date -d "@$(( usec / 1000000 ))" -Is): ~$(( left / 60 )) min usable; $2 needs ~$(( $1 / 60 )) min"
  [ "$1" -le "$left" ] || [ "$FORCE" = 1 ] || die "$2 needs ~$(( $1 / 60 )) min, only ~$(( left / 60 )) min left before the" \
    "power-off margin: relaunch with a larger --max-hours, or pass --force (the run stops cleanly before a race that does not fit)"
}
smoke_gate_ok() {  # lanes: lane 1's smoke ended (PLAN_DONE, no PLAN_FAILED), is fetched, its mask check was identical
  # and identifier_gate.py wrote a passing gate.json next to it with the smoke thresholds or stricter
  local f=$BASE_STATE_DIR/lane1/instance.env sd
  [ -f "$f" ] || return 1
  sd=$(load_file "$f"; printf '%s' "${SMOKE_DEST:-}")
  [ -n "$sd" ] && [ -f "$sd/PLAN_DONE" ] && [ ! -e "$sd/PLAN_FAILED" ] && [ -f "$sd/gate.json" ] &&
    [ -f "$sd/mask_check/mask_check.json" ] && python3 -I -c '
import json, sys
g, m = (json.load(open(f)) for f in sys.argv[1:3])
t = g.get("thresholds", {})
ok = (g.get("pass") is True and t.get("require_finish") is True and t.get("expect") == 1 and t.get("skip_max", 1) <= 0.3
      and t.get("p50_max", 9) <= 0.5 and t.get("max_max", 9) <= 2.0 and m.get("identical") is True)
sys.exit(0 if ok else 1)' "$sd/gate.json" "$sd/mask_check/mask_check.json"
}
# DNS-off check: flush the instance's resolver cache and allow ~1 min for the VPC change to apply
dns_gone='for i in $(seq 1 12); do sudo -n resolvectl flush-caches 2> /dev/null || true; getent hosts pypi.org > /dev/null || exit 0; sleep 5; done; exit 1'
vpc_dns() {  # vpc_dns on|off: DNS support (and hostnames) of the project VPC; off once every lane is set up
  local v=true
  [ "$1" = on ] || v=false
  owned vpc "${NET_VPC_ID:-}" || die "project VPC ${NET_VPC_ID:-?} is gone"
  if [ "$1" = off ]; then aws_ ec2 modify-vpc-attribute --vpc-id "$NET_VPC_ID" --enable-dns-hostnames "{\"Value\":$v}"; fi
  aws_ ec2 modify-vpc-attribute --vpc-id "$NET_VPC_ID" --enable-dns-support "{\"Value\":$v}"
  if [ "$1" = on ]; then aws_ ec2 modify-vpc-attribute --vpc-id "$NET_VPC_ID" --enable-dns-hostnames "{\"Value\":$v}"; fi
  RECORD_TO=$NET_STATE
  record NET_DNS "$1"
  unset RECORD_TO
}
lanes_set_up() {  # every lane (this one included) has egress and IMDS off; dry run: this is the last lane
  local k f
  [ "$DRY_RUN" = 0 ] || { [ -z "$LANE" ] || [ "$LANE" = "$LANES" ]; return; }
  [ -n "$LANE" ] || return 0
  for k in $(seq 1 "$LANES"); do
    [ "$k" != "$LANE" ] || continue
    f=$BASE_STATE_DIR/lane$k/instance.env
    [ -f "$f" ] && [ "$(unset EGRESS IMDS; load_file "$f"; printf '%s %s' "${EGRESS:-on}" "${IMDS:-on}")" = "off off" ] || return 1
  done
}
egress() {  # egress authorize|revoke: the SG's allow-all IPv4 egress rule (a missing or duplicate rule counts as done)
  local out
  if out=$(try_aws OK ec2 "$1-security-group-egress" --group-id "$SG_ID" \
    --ip-permissions 'IpProtocol=-1,IpRanges=[{CidrIp=0.0.0.0/0}]' --query Return --output text 2>&1); then
    note "$out"
    note "egress $1: done"
  else
    case $out in *InvalidPermission.Duplicate*) note "egress already open" ;; *) note "$out"; die "failed: $1-security-group-egress" ;; esac
  fi
}
egress_off() {  # smoke / plan: the untrusted code runs without internet
  [ "${EGRESS:-on}" = off ] || [ "$DRY_RUN" = 1 ] || die "egress of $SG_ID is open: run.sh setup revokes it after the setup"
}
plan_env_ok() { [[ ${PLAN_ENV:-} =~ ^([A-Z_]+=[A-Za-z0-9.,_-]*( |$))*$ ]] || die "bad PLAN_ENV '${PLAN_ENV:-}'"; }
detach() {  # detach MODE ID [RACE]: start identifier_plan.sh on the instance, detached (survives SSH drops)
  local d=$REMOTE_HOME/ident/$2
  remote "[ ! -e $d ] || { echo 'exists: $d' >&2; exit 1; }; mkdir -p $d/logs; ${PLAN_ENV:+env $PLAN_ENV }nohup setsid bash $G/cloud/identifier_plan.sh $1 $2${3:+ $3} > $d/logs/nohup.log 2>&1 < /dev/null &"
}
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
    if [ "$MODEL" = identifier ]; then
      if [ -n "${SMOKE_ID:-}${RUN_ID:-}" ] && [ "$REOPEN" = 0 ]; then
        die "untrusted code has run on this instance (${SMOKE_ID:-}${RUN_ID:+ $RUN_ID}): setup would give it DNS and" \
          "internet again; pass --reopen-egress-after-untrusted to do that anyway"
      fi
      case $INSTANCE_TYPE in g6e.*) gpu=L40S ;; g6.*) gpu=L4 ;; *) gpu="" ;; esac
      if [ -f "$NET_STATE" ]; then load_file "$NET_STATE"; else [ "$DRY_RUN" = 1 ] || die "no $NET_STATE"; net_placeholders; fi
      check_account
      owned sg "${SG_ID:-}" || die "security group ${SG_ID:-?} is gone"
      if [ "${NET_DNS:-on}" = off ]; then vpc_dns on; fi  # setup downloads from PyPI, apt, uv
      if [ "${EGRESS:-on}" = off ]; then egress authorize; record EGRESS on; fi
      remote_shown "bash $G/cloud/identifier_setup.sh $SHUTDOWN_MIN $gpu"
      egress revoke
      left=$(awsq "[]" ec2 describe-security-groups --group-ids "$SG_ID" --query 'SecurityGroups[0].IpPermissionsEgress' --output json)
      [ "$(tr -d '[:space:]' <<< "$left")" = "[]" ] || die "$SG_ID still has egress rules: $left"
      aws_ ec2 modify-instance-metadata-options --instance-id "$INSTANCE_ID" --http-endpoint disabled \
        --query 'InstanceMetadataOptions.HttpEndpoint' --output text
      for i in $(seq 1 30); do  # the change is applied asynchronously
        st=$(awsq "applied disabled" ec2 describe-instances --instance-ids "$INSTANCE_ID" \
          --query 'Reservations[0].Instances[0].MetadataOptions.[State,HttpEndpoint]' --output text | tr '\t' ' ')
        [ "$st" != "applied disabled" ] || break
        [ "$i" != 30 ] || die "instance metadata options of $INSTANCE_ID: $st (not applied disabled)"
        sleep 2
      done
      remote_shown "fails=0; if curl -fs -m 3 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' > /dev/null; then echo 'IMDS reachable' >&2; fails=1; fi; for u in http://1.1.1.1/ https://pypi.org/simple/; do if curl -s -m 6 -o /dev/null \$u; then echo \"reachable: \$u\" >&2; fails=1; fi; done; [ \$fails = 0 ] && echo 'offline: no instance metadata, no internet by address or by name (SSH in stays)'"
      record EGRESS off
      record IMDS off
      if [ "${NET_DNS:-on}" = on ] && lanes_set_up; then
        vpc_dns off
        remote_shown "if ( $dns_gone ); then echo 'no DNS in the VPC (sudo resolves the host name from /etc/hosts)'; else echo 'DNS still resolves' >&2; exit 1; fi; sudo -n true"
      else
        note "VPC DNS stays on until every lane is set up (the last lane's setup turns it off)"
      fi
      note "next: gpu_baselines/cloud/run.sh smoke [RACE]"
      exit 0
    fi
    fb=""
    [ "${ARGS[1]:-}" = --fallback ] && fb=--fallback
    remote "bash $G/env/remote_setup.sh $MODEL $SHUTDOWN_MIN $fb"
    note "next: gpu_baselines/cloud/run.sh plan"
    ;;
  dns-off)
    [ "$MODEL" = identifier ] || die "dns-off is for the identifier model"
    if [ -f "$NET_STATE" ]; then load_file "$NET_STATE"; else [ "$DRY_RUN" = 1 ] || die "no $NET_STATE"; net_placeholders; fi
    [ "${EGRESS:-on} ${IMDS:-on}" = "off off" ] || [ "$DRY_RUN" = 1 ] || die "this lane is not set up (egress / IMDS still on)"
    lanes_set_up || die "not every lane is set up yet"
    if [ "${NET_DNS:-on}" = off ]; then note "VPC DNS already off"; exit 0; fi
    check_account
    vpc_dns off
    remote_shown "if ( $dns_gone ); then echo 'no DNS in the VPC'; else echo 'DNS still resolves' >&2; exit 1; fi"
    ;;
  smoke)
    [ "$MODEL" = identifier ] || die "smoke is for the identifier model (the baselines' smoke test runs in setup)"
    [ "${LANE:-1}" = 1 ] || die "only lane 1 runs the smoke (LANE=1); lane $LANE starts its full run after the smoke gate"
    plan_env_ok
    egress_off
    race=${ARGS[1]:-1-20261101-01}
    [[ $race =~ ^[0-9]-[0-9]{8}-[0-9]{2}$ ]] || die "bad race key '$race'"
    need=$(( $(python3 -I "${IM[@]}" estimate --race "$race") + 900 ))  # + the mask check's limit (identifier_plan.sh)
    deadline_check "$need" "smoke $race"
    SMOKE_ID=$(date +%Y%m%d-%H%M)-team-v12-gpu-smoke
    record SMOKE_ID
    record SMOKE_DEST "$RESULTS_DIR/$SMOKE_ID"
    detach smoke "$SMOKE_ID" "$race"
    d=$REMOTE_HOME/ident/$SMOKE_ID
    remote_shown "sleep 3; pid=\$(cat $d/pid 2> /dev/null || echo 0); if kill -0 \$pid 2> /dev/null; then timeout $((need + 900)) tail -n +1 --pid=\$pid -f $d/logs/plan.log; else tail -n 30 $d/logs/nohup.log $d/logs/plan.log 2> /dev/null; fi; ls $d | tr '\n' ' '; echo; [ -e $d/PLAN_DONE ]"
    note "smoke $SMOKE_ID done; next: gpu_baselines/cloud/fetch.sh $SMOKE_ID && python3 -I gpu_baselines/cloud/identifier_gate.py $SMOKE_DEST/out --expect 1 --require-finish --max-skip 0.30 --json $SMOKE_DEST/gate.json"
    ;;
  plan)
    if [ "$MODEL" = identifier ]; then
      prev=${RUN_DEST:-$RESULTS_DIR/${RUN_ID:-}}  # a new full run (resume: done races are skipped) once the last one is fetched
      [ -z "${RUN_ID:-}" ] || [ "$DRY_RUN" = 1 ] || [ -e "$prev/PLAN_DONE" ] || [ -e "$prev/PLAN_FAILED" ] ||
        die "run $RUN_ID has not ended or is not fetched (no PLAN_DONE / PLAN_FAILED in $prev): status / fetch.sh first"
      plan_env_ok
      egress_off
      prev_id=${RUN_ID:-}
      if [ -n "$LANE" ]; then  # the lanes share one run group and results dir
        if [ "$DRY_RUN" = 1 ]; then note "# dry run: a real run needs lane 1's smoke gate.json with \"pass\": true (or --skip-gate)"
        elif [ "$SKIP_GATE" = 1 ]; then note "WARNING: --skip-gate: starting lane $LANE without a passing smoke gate"
        else smoke_gate_ok || die "LANES=$LANES: the full runs start after the smoke gate passes (LANE=1 run.sh smoke, fetch.sh, identifier_gate.py <smoke dest>/out --expect 1 --require-finish --max-skip 0.30 --json <smoke dest>/gate.json), or pass --skip-gate"; fi
        new_group=0
        if [ -f "$GROUP_STATE" ]; then
          load_file "$GROUP_STATE"
          [ -z "${ARGS[1]:-}" ] || [ "${ARGS[1]}" = "$IDENT_GROUP" ] || die "the run group is $IDENT_GROUP ($GROUP_STATE), not ${ARGS[1]}"
        else  # recorded below, right before the start
          new_group=1 IDENT_GROUP=${ARGS[1]:-$(date +%Y%m%d-%H%M)-team-v12-gpu-ops}
          [[ $IDENT_GROUP =~ ^[0-9]{8}-[0-9]{4}-[a-z0-9-]+$ ]] || die "bad RUN_ID $IDENT_GROUP"
          IDENT_GROUP_DEST=${ONAIR_IDENT_DEST:-$RESULTS_DIR/$IDENT_GROUP}
        fi
        RUN_ID=$IDENT_GROUP-l$LANE
        [ -z "$prev_id" ] || RUN_ID=$RUN_ID-r$(date +%H%M)  # this lane's resume
        dest=$IDENT_GROUP_DEST/$RUN_ID
      else
        RUN_ID=${ARGS[1]:-$(date +%Y%m%d-%H%M)-team-v12-gpu-ops}
        dest=${ONAIR_IDENT_DEST:-$RESULTS_DIR/$RUN_ID}
      fi
      [[ $RUN_ID =~ ^[0-9]{8}-[0-9]{4}-[a-z0-9-]+$ ]] || die "bad RUN_ID $RUN_ID"
      races=$IDENT_DIR/races.tsv
      [ -f "$races" ] || [ "$DRY_RUN" = 1 ] || die "no $races: run gpu_baselines/cloud/sync.sh first"
      done_keys=$(capture "" ssh "${SSH_OPTS[@]}" "$REMOTE_USER@$PUBLIC_IP" \
        "cd $REMOTE_HOME/out 2> /dev/null && ls -d -- */DONE 2> /dev/null | cut -d/ -f1 || true" |
        { grep -E '^[0-9]-[0-9]{8}-[0-9]{2}$' || true; } | tr '\n' ' ')  # race keys only
      if [ -f "$races" ]; then src=(--races-file "$races"); n=$(( $(wc -l < "$races") - 1 ))
      else src=(--all-eval --lanes "$LANES" --lane "${LANE:-1}") n=$(python3 -I "${IM[@]}" estimate --all-eval --lanes "$LANES" --lane "${LANE:-1}" --count)
        note "# no $races: estimate for the 52 eval races${LANE:+ (lane $LANE share)}"; fi
      need=$(python3 -I "${IM[@]}" estimate "${src[@]}" --skip "$done_keys")
      n_done=$(wc -w <<< "$done_keys")
      deadline_check "$need" "the full run ($n races, $n_done done earlier)"
      if [ -n "$LANE" ] && [ "$new_group" = 1 ]; then
        # shellcheck disable=SC2034  # read by record() in common.sh
        RECORD_TO=$GROUP_STATE
        record IDENT_GROUP
        record IDENT_GROUP_DEST
        unset RECORD_TO
      fi
      record RUN_ID  # before the start: teardown then refuses until this run's results are fetched
      record RUN_DEST "$dest"
      detach full "$RUN_ID"
      d=$REMOTE_HOME/ident/$RUN_ID
      remote_shown "sleep 5; kill -0 \$(cat $d/pid 2> /dev/null || echo 0) 2> /dev/null && echo 'identifier run running' || { tail -n 20 $d/logs/nohup.log $d/logs/plan.log 2> /dev/null; exit 1; }"
      note "started $RUN_ID ($n races, ~$(( need / 60 )) min); watch: gpu_baselines/cloud/run.sh status; fetch (safe mid-run): gpu_baselines/cloud/fetch.sh"
      note "the instance powers itself off 30 min after the run ends (PLAN_ENV POST_PLAN_SHUTDOWN_MIN): fetch before then"
      exit 0
    fi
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
    if [ "$MODEL" = identifier ]; then
      id=${RUN_ID:-${SMOKE_ID:-}}
      [ -n "$id" ] || die "no plan started (no smoke or full run)"
      d=$REMOTE_HOME/ident/$id
      remote_shown "tail -n 15 $d/logs/plan.log; echo \"done \$(cat $d/done.txt 2> /dev/null | wc -l), failed \$(cat $d/failed.txt 2> /dev/null | wc -l)\"; ls $d | tr '\n' ' '; echo; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; tr '\n' ' ' < /run/systemd/shutdown/scheduled; echo"
      note "$(cost_so_far)"
      exit 0
    fi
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
      stopped) record GUARD_EPOCH "$(( $(date +%s) + mins * 60 ))"  # backstop.sh: the new deadline, before the start
        aws_ ec2 start-instances --instance-ids "$INSTANCE_ID" --query 'StartingInstances[0].CurrentState.Name' --output text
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
    remote_shown "$(rearm_cmd "$mins")"  # an already-running instance keeps an earlier scheduled power-off
    note "running at $PUBLIC_IP, powers off (stops) in at most $mins min; next: gpu_baselines/cloud/fetch.sh && gpu_baselines/cloud/teardown.sh"
    note "$(cost_so_far)"
    ;;
  *) die "unknown command: ${ARGS[0]}" ;;
esac
