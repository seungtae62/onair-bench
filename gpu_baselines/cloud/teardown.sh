#!/usr/bin/env bash
# Delete exactly what gpu_baselines/cloud/launch.sh (state/instance.env) and network.sh (state/network.env) recorded,
# by id, in dependency order: instance (root volume and ENI go with it; found by the recorded client token if its id
# was never recorded) -> security group -> key pair (found by the recorded name if its id was never recorded) -> route
# table association + route table -> detach + delete internet gateway -> subnet -> VPC. Each id is deleted only if it
# is tagged Project=$PROJECT; a stopped instance (max-hours guard or post-plan power-off: shutdown behaviour stop)
# is terminated like a running one, its volume going with it; already-deleted ids count as done; state files naming a
# protected resource are refused on load. Results of a stopped instance: gpu_baselines/cloud/run.sh start, fetch.sh.
# Refuses while a started plan's results are not fetched (results/RUN_ID/PLAN_DONE or PLAN_FAILED missing here),
# unless --discard-results. Then verifies that nothing tagged Project=$PROJECT remains (instances, volumes, SGs,
# key pairs, ENIs, subnets, route tables, IGWs, VPCs) and archives the state files and the key (mv, no rm).
# Lanes (LANES=N): LANE=K deletes that lane's instance, SG and key only (each tagged Lane=K) and checks that nothing
# tagged Lane=K remains; the shared network stays. Without LANE, the network step: refuses while a lane state
# (state/laneK/instance.env) remains, deletes the network and checks that nothing tagged Project remains at all.
# Usage: [LANES=N [LANE=K]] gpu_baselines/cloud/teardown.sh [--dry-run] [--discard-results]
set -Eeuo pipefail
. "$(dirname "$0")/common.sh"
DISCARD=0
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    --discard-results) DISCARD=1 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done
banner
NET_ONLY=0
[ "$LANES" = 1 ] || [ -n "$LANE" ] || NET_ONLY=1  # lanes: the network step
have_inst=0 have_net=0
if [ "$NET_ONLY" = 0 ] && [ -f "$STATE" ]; then load_file "$STATE"; have_inst=1; fi
if [ -z "$LANE" ] && [ -f "$NET_STATE" ]; then load_file "$NET_STATE"; have_net=1; fi  # a lane keeps the shared network
if [ "$NET_ONLY" = 1 ]; then
  lanes_left=$(cd "$BASE_STATE_DIR" 2> /dev/null && ls -d lane*/instance.env 2> /dev/null | tr '\n' ' ' || true)
  if [ -n "$lanes_left" ]; then
    [ "$DRY_RUN" = 1 ] || die "lane states remain in $BASE_STATE_DIR ($lanes_left): LANE=K teardown.sh for each lane first"
    note "# a real run refuses here while lane states remain: $lanes_left"
  fi
fi
if [ "$have_inst$have_net" = 00 ]; then
  [ "$DRY_RUN" = 1 ] || die "nothing recorded in $STATE_DIR"
  note "# no state files: placeholder ids"
  if [ "$NET_ONLY" = 0 ]; then load_state; have_inst=1; fi
  if [ -z "$LANE" ]; then net_placeholders; have_net=1; fi
  RUN_ID="" SMOKE_ID=""
fi
for pair in "${RUN_ID:-}|${RUN_DEST:-}" "${SMOKE_ID:-}|${SMOKE_DEST:-}"; do  # identifier: full run and smoke
  id=${pair%%|*} dest=${pair#*|}
  [ -n "$id" ] || continue
  dest=${dest:-$RESULTS_DIR/$id}
  [ ! -e "$dest/PLAN_DONE" ] && [ ! -e "$dest/PLAN_FAILED" ] || continue
  if [ "$DISCARD" = 1 ]; then
    note "WARNING: results of $id were not fetched; deleting anyway (--discard-results)"
  else
    die "plan $id: no PLAN_DONE / PLAN_FAILED in $dest (run gpu_baselines/cloud/fetch.sh $id, or pass --discard-results)"
  fi
done
check_account

if [ "$have_inst" = 1 ]; then
  ids=${INSTANCE_ID:-}
  if [ -z "$ids" ] && [ -n "${CLIENT_TOKEN:-}" ]; then  # launch died between run-instances and recording the id
    ids=$(awsq i-DRYRUN-BYTOKEN ec2 describe-instances --filters "Name=client-token,Values=$CLIENT_TOKEN" \
      --query 'Reservations[].Instances[].InstanceId' --output text)
    note "instances with client token $CLIENT_TOKEN: ${ids:-none}"
  fi
  for id in $ids; do
    if owned instance "$id"; then
      aws_ ec2 terminate-instances --instance-ids "$id" --query 'TerminatingInstances[0].CurrentState.Name' --output text
      aws_ ec2 wait instance-terminated --instance-ids "$id"
    fi
  done
  if owned sg "${SG_ID:-}"; then retry ec2 delete-security-group --group-id "$SG_ID"; fi
  if [ -z "${KEY_PAIR_ID:-}" ] && [ -n "${KEY_NAME:-}" ]; then  # launch died between create-key-pair and recording its id
    KEY_PAIR_ID=$(try_aws key-DRYRUN-BYNAME ec2 describe-key-pairs --key-names "$KEY_NAME" --query 'KeyPairs[0].KeyPairId' --output text)
    [ "$KEY_PAIR_ID" != GONE ] || KEY_PAIR_ID=""
    note "key pair named $KEY_NAME: ${KEY_PAIR_ID:-none}"
  fi
  if owned key "${KEY_PAIR_ID:-}"; then try_aws OK ec2 delete-key-pair --key-pair-id "$KEY_PAIR_ID" > /dev/null; fi
fi
if [ "$have_net" = 1 ]; then
  if owned rtb "${NET_RTB_ID:-}"; then
    [ -z "${NET_RTB_ASSOC_ID:-}" ] || try_aws OK ec2 disassociate-route-table --association-id "$NET_RTB_ASSOC_ID" > /dev/null
    retry ec2 delete-route-table --route-table-id "$NET_RTB_ID"
  fi
  if owned igw "${NET_IGW_ID:-}"; then
    retry ec2 detach-internet-gateway --internet-gateway-id "$NET_IGW_ID" --vpc-id "$NET_VPC_ID"
    retry ec2 delete-internet-gateway --internet-gateway-id "$NET_IGW_ID"
  fi
  if owned subnet "${NET_SUBNET_ID:-}"; then retry ec2 delete-subnet --subnet-id "$NET_SUBNET_ID"; fi
  if owned vpc "${NET_VPC_ID:-}"; then retry ec2 delete-vpc --vpc-id "$NET_VPC_ID"; fi
fi

# verification: nothing tagged Project=$PROJECT may remain (terminated instances are ignored)
left=0
check_none() {  # check_none WHAT CMD...: the query must print nothing
  local what=$1 out
  shift
  out=$(awsq "" "$@")
  if [ -n "$out" ] && [ "$out" != None ]; then note "REMAINING $what: $out"; left=1; else note "none left: $what"; fi
}
tag=("Name=tag:Project,Values=$PROJECT" "${LANE_FILTER[@]}")  # a lane checks its own resources only
for i in $(seq 1 12); do  # root volume deletion lags termination
  [ "$DRY_RUN" = 1 ] && break
  [ -z "$("$AWS_BIN" --profile "$PROFILE" --region "$REGION" ec2 describe-volumes --filters "${tag[@]}" --query 'Volumes[].VolumeId' --output text)" ] && break
  sleep 10
done
check_none instances ec2 describe-instances --filters "${tag[@]}" "Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped" \
  --query 'Reservations[].Instances[].InstanceId' --output text
check_none volumes ec2 describe-volumes --filters "${tag[@]}" --query 'Volumes[].VolumeId' --output text
check_none security-groups ec2 describe-security-groups --filters "${tag[@]}" --query 'SecurityGroups[].GroupId' --output text
check_none key-pairs ec2 describe-key-pairs --filters "${tag[@]}" --query 'KeyPairs[].KeyPairId' --output text
check_none network-interfaces ec2 describe-network-interfaces --filters "${tag[@]}" --query 'NetworkInterfaces[].NetworkInterfaceId' --output text
if [ -z "$LANE" ]; then
  check_none subnets ec2 describe-subnets --filters "${tag[@]}" --query 'Subnets[].SubnetId' --output text
  check_none route-tables ec2 describe-route-tables --filters "${tag[@]}" --query 'RouteTables[].RouteTableId' --output text
  check_none internet-gateways ec2 describe-internet-gateways --filters "${tag[@]}" --query 'InternetGateways[].InternetGatewayId' --output text
  check_none vpcs ec2 describe-vpcs --filters "${tag[@]}" --query 'Vpcs[].VpcId' --output text
fi
[ "$left" = 0 ] || die "resources tagged Project=$PROJECT${LANE:+ Lane=$LANE} remain (listed above); state files kept in $STATE_DIR"

if [ "$NET_ONLY" = 0 ] && { [ -f "$STATE" ] || [ "$DRY_RUN" = 1 ]; }; then run mv "$STATE" "$STATE_DIR/instance-${STAMP:-x}.torn-down.env"; fi
if [ -z "$LANE" ] && { [ -f "$NET_STATE" ] || [ "$DRY_RUN" = 1 ]; }; then run mv "$NET_STATE" "$BASE_STATE_DIR/network-${NET_STAMP:-x}.torn-down.env"; fi
if [ "$NET_ONLY" = 0 ] && { [ -e "$KEY_PATH" ] || [ "$DRY_RUN" = 1 ]; }; then run mv "$KEY_PATH" "$KEY_PATH.deleted-${STAMP:-x}"; fi
if [ -n "$LANE" ]; then
  note "teardown OK: nothing tagged Project=$PROJECT Lane=$LANE remains; the shared network stays (after all lanes: LANES=$LANES teardown.sh without LANE)"
else
  note "teardown OK: nothing tagged Project=$PROJECT remains"
fi
