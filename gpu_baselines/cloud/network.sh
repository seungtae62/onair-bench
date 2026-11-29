#!/usr/bin/env bash
# Temporary project network for the GPU baselines (for an account without a default VPC; resources listed in
# ONAIR_PROTECTED_IDS are never named): VPC 10.251.0.0/16 (DNS hostnames on), internet gateway attached, public subnet
# 10.251.1.0/24 in $ONAIR_AZ (default ap-northeast-2a; both g6.xlarge and g6e.xlarge must be offered there, checked
# first), own route table 0.0.0.0/0 -> that gateway. All tagged CreatedBy, Project (common.sh); every id
# recorded in gpu_baselines/cloud/state/network.env (teardown.sh deletes those). Refuses to start next to existing
# resources with the same Project tag.
# One network for all identifier lanes (LANE is ignored here).
# Usage: gpu_baselines/cloud/network.sh [--dry-run]
set -Eeuo pipefail
# shellcheck disable=SC2034  # read when common.sh is sourced
LANE=""
. "$(dirname "$0")/common.sh"
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done
banner
[ "$DRY_RUN" = 1 ] || [ ! -e "$NET_STATE" ] || die "$NET_STATE exists (a network is recorded): run gpu_baselines/cloud/teardown.sh first"
check_account
old=$(awsq "" ec2 describe-vpcs --filters "Name=tag:Project,Values=$PROJECT" --query 'Vpcs[].VpcId' --output text)
[ -z "$old" ] || die "VPCs tagged Project=$PROJECT already exist: $old"
for t in g6.xlarge g6e.xlarge; do
  azs=$(awsq "$NET_AZ" ec2 describe-instance-type-offerings --location-type availability-zone \
    --filters "Name=instance-type,Values=$t" --query 'InstanceTypeOfferings[].Location' --output text | tr '\t' ' ')
  [[ " $azs " == *" $NET_AZ "* ]] || die "$t is not offered in $NET_AZ (offered in: $azs); set ONAIR_AZ"
done

RECORD_TO=$NET_STATE
if [ "$DRY_RUN" = 0 ]; then
  mkdir -p "$STATE_DIR"
  chmod 700 "$STATE_DIR"
  (umask 077 && : > "$NET_STATE")
fi
trap 'note "network FAILED at line $LINENO; ids created so far are in $NET_STATE: run gpu_baselines/cloud/teardown.sh"' ERR
record NET_STAMP "$(date +%Y%m%d-%H%M%S)"
record NET_REGION "$REGION"
record NET_AZ
record STATE_PROJECT "$PROJECT"  # load_file refuses this file under other tags
record STATE_CREATED_BY "$CREATED_BY"

NET_VPC_ID=$(awsq vpc-DRYRUN ec2 create-vpc --cidr-block "$NET_VPC_CIDR" \
  --tag-specifications "ResourceType=vpc,Tags=[$TAGS,{Key=Name,Value=$NAME_TAG}]" --query Vpc.VpcId --output text)
record NET_VPC_ID
aws_ ec2 wait vpc-available --vpc-ids "$NET_VPC_ID"
aws_ ec2 modify-vpc-attribute --vpc-id "$NET_VPC_ID" --enable-dns-hostnames '{"Value":true}'

NET_IGW_ID=$(awsq igw-DRYRUN ec2 create-internet-gateway \
  --tag-specifications "ResourceType=internet-gateway,Tags=[$TAGS,{Key=Name,Value=$NAME_TAG}]" \
  --query InternetGateway.InternetGatewayId --output text)
record NET_IGW_ID
aws_ ec2 attach-internet-gateway --internet-gateway-id "$NET_IGW_ID" --vpc-id "$NET_VPC_ID"

NET_SUBNET_ID=$(awsq subnet-DRYRUN ec2 create-subnet --vpc-id "$NET_VPC_ID" --cidr-block "$NET_SUBNET_CIDR" \
  --availability-zone "$NET_AZ" --tag-specifications "ResourceType=subnet,Tags=[$TAGS,{Key=Name,Value=$NAME_TAG}]" \
  --query Subnet.SubnetId --output text)
record NET_SUBNET_ID
aws_ ec2 modify-subnet-attribute --subnet-id "$NET_SUBNET_ID" --map-public-ip-on-launch

NET_RTB_ID=$(awsq rtb-DRYRUN ec2 create-route-table --vpc-id "$NET_VPC_ID" \
  --tag-specifications "ResourceType=route-table,Tags=[$TAGS,{Key=Name,Value=$NAME_TAG}]" --query RouteTable.RouteTableId --output text)
record NET_RTB_ID
aws_ ec2 create-route --route-table-id "$NET_RTB_ID" --destination-cidr-block 0.0.0.0/0 --gateway-id "$NET_IGW_ID" > /dev/null
NET_RTB_ASSOC_ID=$(awsq rtbassoc-DRYRUN ec2 associate-route-table --route-table-id "$NET_RTB_ID" --subnet-id "$NET_SUBNET_ID" \
  --query AssociationId --output text)
record NET_RTB_ASSOC_ID

gw=$(awsq "$NET_IGW_ID" ec2 describe-route-tables --route-table-ids "$NET_RTB_ID" \
  --query "RouteTables[0].Routes[?DestinationCidrBlock=='0.0.0.0/0'].GatewayId|[0]" --output text)
[ "$gw" = "$NET_IGW_ID" ] || die "default route of $NET_RTB_ID is $gw, expected $NET_IGW_ID"
note "OK network $NET_VPC_ID / $NET_SUBNET_ID ($NET_AZ, public) via $NET_IGW_ID; next: gpu_baselines/cloud/launch.sh --model M"
