# Shared settings and helpers for gpu_baselines/cloud/*.sh (sourced). One on-demand GPU instance at a time, for one model:
#   livecc    B2 LiveCC-7B-Instruct  g6.xlarge  (L4 24 GB, 4 vCPU, 16 GiB)   default max 5 h
#   proactvl  B6 Proact-VL           g6e.xlarge (L40S 48 GB, 4 vCPU, 32 GiB) default max 14 h
#   identifier  team identifier v12  g6.xlarge  (L4 24 GB)                    default max 3 h (identifier_*.sh; untrusted
#             team code and pickles run on the instance: no instance role, no AWS credentials, SSH from one IP)
# Every AWS / ssh / rsync call goes through run, capture or try_aws: with --dry-run (or DRY_RUN=1) they are printed
# ("+ ...") and not executed. network.sh records its ids in $NET_STATE, launch.sh in $STATE; teardown.sh deletes exactly those.
# Hard guards: resources listed in ONAIR_PROTECTED_IDS are never named; the instance powers itself off MAX_HOURS
# after boot (user data shutdown -h) and POST_PLAN_SHUTDOWN_MIN after its plan ends; instance-initiated shutdown = STOP,
# so the EBS volume and the results on it survive (only the volume bills, ~$0.025/h for 200 GB) until teardown.sh
# terminates the instance; remote_plan.sh stops before a race that would end within PLAN_MARGIN_MIN of the shutdown.

PROJECT=${ONAIR_PROJECT_TAG:-onair-bench}  # Project tag on every resource; teardown deletes only what carries it
ACCOUNT_ID=${ONAIR_AWS_ACCOUNT_ID:-}  # required for real runs: the AWS account the profile must resolve to
LOCAL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)  # repository root on this machine
REMOTE_ROOT=${ONAIR_REMOTE_ROOT:-/home/ubuntu/onair-bench}  # repository root on the instance
REMOTE_USER=ubuntu
REMOTE_HOME=/home/$REMOTE_USER  # identifier: ~/rt, ~/videos, ~/cards, ~/races.tsv, ~/out, ~/ident on the instance
REGION=${ONAIR_REGION:-ap-northeast-2}
PROFILE=${AWS_PROFILE:-default}
AMI_ID=${ONAIR_AMI:-ami-0cb31aeb768e84e2f}  # DLAMI OSS Nvidia Driver GPU PyTorch 2.11 (Ubuntu 24.04) 20261114, ap-northeast-2
NET_VPC_CIDR=${ONAIR_VPC_CIDR:-10.251.0.0/16}  # temporary project network (network.sh)
NET_SUBNET_CIDR=${ONAIR_SUBNET_CIDR:-10.251.1.0/24}
NET_AZ=${ONAIR_AZ:-ap-northeast-2a}
NAME_TAG=onair-gpu-baselines
# ids of your own resources (VPC, subnets, route tables, IGW, NACL, SG) that no call may ever name (space separated);
# required for real runs (banner refuses without it), "none" when the account has no resources to protect
PROTECTED_IDS=${ONAIR_PROTECTED_IDS:-}
[ "$PROTECTED_IDS" != none ] || PROTECTED_IDS=""
VOLUME_GB=200  # weights (LiveCC 17 GB; Proact-VL 18 + base 18 GB), venvs, swap, clips
MAX_HOURS_CAP=24
PLAN_MARGIN_MIN=20
# identifier lanes: LANES=N (default 1) parallel instances, each run with LANE=1..N: own state dir (state/laneK), key,
# SG, instance and max-hours guard, a Lane=K tag on all of them; the network (state/network.env) is shared
LANES=${LANES:-1} LANE=${LANE:-}
[[ $LANES =~ ^[1-9]$ && $LANE =~ ^[1-9]?$ ]] || { printf 'ERROR: bad LANES=%s / LANE=%s (1-9)\n' "$LANES" "$LANE" >&2; exit 1; }
[ "$LANES" -gt 1 ] || LANE=""  # one lane = no lane (B2 layout, no Lane tag)
[ -z "$LANE" ] || [ "$LANE" -le "$LANES" ] || { printf 'ERROR: LANE=%s > LANES=%s\n' "$LANE" "$LANES" >&2; exit 1; }
BASE_STATE_DIR=${ONAIR_STATE_DIR:-$LOCAL_ROOT/gpu_baselines/cloud/state}
STATE_DIR=$BASE_STATE_DIR${LANE:+/lane$LANE}
STATE=$STATE_DIR/instance.env
NET_STATE=$BASE_STATE_DIR/network.env
GROUP_STATE=$BASE_STATE_DIR/ident-group.env  # lanes: the shared run group (id, results dir) of the full runs
IDENT_DIR=$STATE_DIR/ident  # identifier: sync lists and sha256 files (identifier_manifest.py build)
KNOWN_HOSTS=$STATE_DIR/known_hosts
KEY_PATH=${ONAIR_KEY_PATH:-$STATE_DIR/onair-gpu.pem}  # inside the repository (git-ignored state dir)
RESULTS_DIR=${ONAIR_RESULTS_DIR:-$LOCAL_ROOT/results}
AWS_BIN=${AWS_BIN:-$(command -v aws || echo "$HOME/.local/bin/aws")}
CREATED_BY=${ONAIR_CREATED_BY:-onair-bench}  # dry-run default; real runs need it set (banner)
TAGS="{Key=CreatedBy,Value=$CREATED_BY},{Key=Project,Value=$PROJECT}${LANE:+,{Key=Lane,Value=$LANE\}}"
LANE_FILTER=()
[ -z "$LANE" ] || LANE_FILTER=("Name=tag:Lane,Values=$LANE")
DRY_RUN=${DRY_RUN:-0}  # DRY_RUN=1 in the environment = --dry-run

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
note() { printf '%s\n' "$*" >&2; }
[[ $DRY_RUN =~ ^[01]$ ]] || die "DRY_RUN must be 0 or 1, got '$DRY_RUN'"
need_lane() {  # lane-specific scripts: with LANES > 1 a LANE is required
  [ "$LANES" = 1 ] || [ -n "$LANE" ] || die "LANES=$LANES: set LANE=1..$LANES (or use gpu_baselines/cloud/lanes.sh)"
}

model_defaults() {  # model_defaults MODEL: sets MODEL, INSTANCE_TYPE, MAX_HOURS, CLIP_PROFILE (overridable later)
  case $1 in
    livecc) MODEL=livecc; INSTANCE_TYPE=${INSTANCE_TYPE:-g6.xlarge}; MAX_HOURS=${MAX_HOURS:-5}; CLIP_PROFILE=livecc ;;
    proactvl) MODEL=proactvl; INSTANCE_TYPE=${INSTANCE_TYPE:-g6e.xlarge}; MAX_HOURS=${MAX_HOURS:-14}
      CLIP_PROFILE=${CLIP_PROFILE:-proactvl-qwen3vl} ;;
    identifier) MODEL=identifier; INSTANCE_TYPE=${INSTANCE_TYPE:-g6.xlarge}; MAX_HOURS=${MAX_HOURS:-3}; CLIP_PROFILE=none ;;
    *) die "unknown model '$1' (livecc | proactvl | identifier)" ;;
  esac
}

price_of() {  # Seoul (ap-northeast-2) Linux on-demand list price per hour, as of 2026-11-23 (estimates; check before use)
  case $1 in
    g6.xlarge) echo 0.990 ;;
    g6e.xlarge) echo 2.288 ;;
    *) echo "${ONAIR_PRICE_PER_H:-?}" ;;
  esac
}

q() {  # one argument, shell-quoted only when needed
  case $1 in
    '' | *[!A-Za-z0-9_./:=,@%+-]*) printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")" ;;
    *) printf '%s' "$1" ;;
  esac
}

protected() {  # protected STRING: 0 if it names a resource listed in PROTECTED_IDS
  local id
  for id in $PROTECTED_IDS; do [[ $1 == *"$id"* ]] && return 0; done
  return 1
}

show() {  # print a command; refuse it (exit 1) if any argument names a protected resource
  local out="+" a
  for a in "$@"; do
    protected "$a" && die "refusing a command that names a protected resource: $a"
    out+=" $(q "$a")"
  done
  printf '%s\n' "$out" >&2
}

run() { show "$@"; [ "$DRY_RUN" = 1 ] || "$@"; }

capture() {  # capture PLACEHOLDER CMD...: stdout of CMD, or PLACEHOLDER in dry-run
  local ph=$1; shift
  show "$@"
  if [ "$DRY_RUN" = 1 ]; then printf '%s\n' "$ph"; else "$@"; fi
}

aws_() { run "$AWS_BIN" --profile "$PROFILE" --region "$REGION" "$@"; }
awsq() { local ph=$1; shift; capture "$ph" "$AWS_BIN" --profile "$PROFILE" --region "$REGION" "$@"; }

try_aws() {  # like awsq, but a *NotFound* error means "already gone" and prints GONE
  local ph=$1 out; shift
  show "$AWS_BIN" --profile "$PROFILE" --region "$REGION" "$@"
  if [ "$DRY_RUN" = 1 ]; then printf '%s\n' "$ph"; return 0; fi
  if out=$("$AWS_BIN" --profile "$PROFILE" --region "$REGION" "$@" 2>&1); then printf '%s\n' "$out"; return 0; fi
  case $out in *NotFound* | *Gateway.NotAttached*) printf 'GONE\n'; return 0 ;; esac
  printf '%s\n' "$out" >&2
  return 1
}

record() {  # record KEY [VALUE]: append KEY=VALUE (default: the variable's value) to $RECORD_TO (default $STATE)
  local v=${2-${!1}} f=${RECORD_TO:-$STATE}
  printf -v "$1" '%s' "$v"
  protected "$v" && die "refusing to record a protected resource: $1=$v"
  if [ "$DRY_RUN" = 1 ]; then note "# $(basename "$f"): $1=$v"; else printf '%s=%q\n' "$1" "$v" >> "$f"; fi
}

banner() {
  if [ "$DRY_RUN" = 1 ]; then note "DRY RUN: commands are printed, none is executed (no AWS, ssh or rsync calls)"; fi
  [ "$DRY_RUN" = 1 ] || [ -n "${ONAIR_PROTECTED_IDS:-}" ] || die "set ONAIR_PROTECTED_IDS to the ids of your own" \
    "network resources that no call may name (space separated), or to 'none'; nothing done"
  [ "$DRY_RUN" = 1 ] || { [ -n "${ONAIR_CREATED_BY:-}" ] && [ -n "${ONAIR_PROJECT_TAG:-}" ]; } || die "set ONAIR_CREATED_BY" \
    "and ONAIR_PROJECT_TAG explicitly (the CreatedBy / Project tags; teardown deletes only what carries them); nothing done"
}

load_file() {  # load_file FILE: source a state file after checking it (KEY=VALUE lines only, no protected id)
  local line n=0
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    [ -z "$line" ] && continue
    [[ $line =~ ^[A-Z][A-Z0-9_]*= ]] || die "$1:$n is not a KEY=VALUE line: $line"
    protected "$line" && die "$1:$n names a protected resource, refusing to use it: $line"
  done < "$1"
  # shellcheck disable=SC1090
  . "$1"
  # the tags a state file was created with (network.sh / launch.sh record them) must be the ones in use now
  [ -z "${STATE_PROJECT:-}" ] || [ "$STATE_PROJECT" = "$PROJECT" ] ||
    die "$1 was created with Project=$STATE_PROJECT, but ONAIR_PROJECT_TAG gives $PROJECT: refusing"
  [ -z "${STATE_CREATED_BY:-}" ] || [ "$STATE_CREATED_BY" = "$CREATED_BY" ] ||
    die "$1 was created with CreatedBy=$STATE_CREATED_BY, but ONAIR_CREATED_BY gives $CREATED_BY: refusing"
}

load_state() {
  if [ -f "$STATE" ]; then
    load_file "$STATE"
  elif [ "$DRY_RUN" = 1 ]; then
    note "# no $STATE: placeholder ids"
    STAMP=DRYRUN INSTANCE_ID=i-DRYRUN SG_ID=sg-DRYRUN KEY_NAME=onair-gpu-DRYRUN KEY_PAIR_ID=key-DRYRUN
    CLIENT_TOKEN=onair-gpu-DRYRUN SUBNET_ID=subnet-DRYRUN PUBLIC_IP=203.0.113.10 LAUNCH_EPOCH=$(date +%s) MY_IP=198.51.100.7
    [ "$LANES" = 1 ] || MODEL=identifier  # lanes exist for the identifier only
    MODEL=${MODEL:-livecc} SHUTDOWN_MIN=300
    model_defaults "$MODEL"
  else
    die "no $STATE: nothing launched (run gpu_baselines/cloud/launch.sh)"
  fi
  PRICE_PER_H=$(price_of "$INSTANCE_TYPE")
}

net_placeholders() {
  NET_STAMP=DRYRUN NET_VPC_ID=vpc-DRYRUN NET_IGW_ID=igw-DRYRUN NET_SUBNET_ID=subnet-DRYRUN NET_RTB_ID=rtb-DRYRUN
  NET_RTB_ASSOC_ID=rtbassoc-DRYRUN
}

lane_kind() { [ -n "$LANE" ] && case $1 in instance | sg | key) true ;; *) false ;; esac; }  # lane-owned in lane mode

project_tag() {  # project_tag KIND ID: that id's Project tag (lane-owned kinds in lane mode: "Project Lane"), or GONE
  local q="Tags[?Key=='Project'].Value|[0]" ph=$PROJECT
  if lane_kind "$1"; then q="[Tags[?Key=='Project'].Value|[0],Tags[?Key=='Lane'].Value|[0]]" ph="$PROJECT $LANE"; fi
  case $1 in
    instance) try_aws "$ph" ec2 describe-instances --instance-ids "$2" --query "Reservations[0].Instances[0].$q" --output text ;;
    sg) try_aws "$ph" ec2 describe-security-groups --group-ids "$2" --query "SecurityGroups[0].$q" --output text ;;
    key) try_aws "$ph" ec2 describe-key-pairs --key-pair-ids "$2" --query "KeyPairs[0].$q" --output text ;;
    rtb) try_aws "$ph" ec2 describe-route-tables --route-table-ids "$2" --query "RouteTables[0].$q" --output text ;;
    igw) try_aws "$ph" ec2 describe-internet-gateways --internet-gateway-ids "$2" --query "InternetGateways[0].$q" --output text ;;
    subnet) try_aws "$ph" ec2 describe-subnets --subnet-ids "$2" --query "Subnets[0].$q" --output text ;;
    vpc) try_aws "$ph" ec2 describe-vpcs --vpc-ids "$2" --query "Vpcs[0].$q" --output text ;;
    *) die "unknown kind $1" ;;
  esac
}

owned() {  # owned KIND ID: true if tagged Project=$PROJECT (and Lane=$LANE for lane-owned kinds), false if empty or
  # already gone; refuses anything else
  [ -n "${2:-}" ] && [ "$2" != None ] || return 1
  protected "$2" && die "refusing the protected resource $2"
  local t want=$PROJECT
  lane_kind "$1" && want="$PROJECT $LANE"
  t=$(project_tag "$1" "$2" | tr '\t' ' ') || die "could not read the tags of $1 $2"
  if [ "$t" = GONE ]; then note "$1 $2 already gone"; return 1; fi
  [ "$t" = "$want" ] || die "$1 $2 is not tagged Project / Lane = $want (got $t): not touching it"
}

retry() {  # retry CMD...: an AWS call, retried while AWS reports DependencyViolation (ENI / public IP still detaching)
  local i out
  for i in $(seq 1 18); do
    if out=$(try_aws OK "$@" 2>&1); then note "$out"; return 0; fi
    case $out in
      *DependencyViolation*) note "  dependency still attached, retry $i/18"; sleep 10 ;;
      *) note "$out"; die "failed: ${*:1:2}" ;;
    esac
  done
  die "gave up after 18 tries: ${*:1:2}"
}

SSH_OPTS=()
ssh_setup() {
  SSH_OPTS=(-i "$KEY_PATH" -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new
            -o UserKnownHostsFile="$KNOWN_HOSTS" -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=6)
}
remote() { run ssh "${SSH_OPTS[@]}" "$REMOTE_USER@$PUBLIC_IP" "$@"; }
safe_text() {  # remote text for the terminal: C0 / C1 control characters (escape sequences) become "?", UTF-8 stays
  LC_ALL=C sed -e 's/[\x00-\x08\x0b-\x1f\x7f]/?/g' -e 's/\xc2[\x80-\x9f]/?/g'
}
remote_shown() { remote "$@" | safe_text; }  # output written by an instance that ran untrusted code
rsh() { printf 'ssh %s' "${SSH_OPTS[*]}"; }  # rsync -e value (no spaces in these paths)

check_account() {
  local acct
  [ -n "$ACCOUNT_ID" ] || [ "$DRY_RUN" = 1 ] || die "set ONAIR_AWS_ACCOUNT_ID to the AWS account id of profile $PROFILE"
  [ -n "$ACCOUNT_ID" ] || ACCOUNT_ID=000000000000
  acct=$(capture "$ACCOUNT_ID" "$AWS_BIN" --profile "$PROFILE" sts get-caller-identity --query Account --output text)
  [ "$acct" = "$ACCOUNT_ID" ] || die "AWS profile $PROFILE is account $acct, expected $ACCOUNT_ID"
}

my_ip() {  # this machine's public IPv4 (placeholder in dry-run)
  local ip
  ip=$(capture "${1:-198.51.100.7}" curl -fsS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]')
  [[ $ip =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || die "could not read this machine's public IPv4 ($ip)"
  printf '%s\n' "$ip"
}

rearm_cmd() {  # rearm_cmd MIN [FILE]: remote shell text that schedules a power-off MIN minutes from now unless one is
  # already scheduled at or before that time (never postpones the max-hours guard or the post-plan power-off)
  local f=${2:-/run/systemd/shutdown/scheduled}
  printf '%s' "cur=\$(sed -n 's/^USEC=//p' $f 2> /dev/null); t=\$(( \$(date +%s) + $1 * 60 )); "
  printf '%s' "if [ -n \"\$cur\" ] && [ \$(( cur / 1000000 )) -le \$t ]; then echo \"earlier power-off kept: \$(date -d @\$(( cur / 1000000 )) -Is)\"; "
  printf '%s' "else sudo shutdown -h +$1 'onair: restarted for fetch' && echo \"power-off in $1 min\"; fi"
}

cost_so_far() {  # elapsed hours and list-price cost since launch (upper bound: counts stopped time as running)
  local now; now=$(date +%s)
  awk -v s="${LAUNCH_EPOCH:-$now}" -v n="$now" -v p="${PRICE_PER_H:-0}" -v gb="$VOLUME_GB" \
    'BEGIN { h = (n - s) / 3600; printf "%.2f h since launch, <= ~$%.2f at $%s/h if it never stopped (EBS %d GB ~$%.3f/h and IPv4 ~$0.005/h extra)", h, h * p, p, gb, gb * 0.0912 / 730 }'
}
