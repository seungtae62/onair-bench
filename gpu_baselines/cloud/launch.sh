#!/usr/bin/env bash
# Launch one on-demand GPU instance for one GPU baseline : --model livecc (default
# g6.xlarge, max 5 h) or --model proactvl (default g6e.xlarge, max 14 h), or for the team identifier v12: --model
# identifier (default g6.xlarge, max 3 h; checked to have no instance profile), in the public subnet that network.sh recorded.
# Creates, in order, and records each id in gpu_baselines/cloud/state/instance.env (teardown.sh deletes exactly those):
# key pair -> state/onair-gpu.pem (600), security group with SSH from this machine's public IP only, the instance
# (client token recorded first; 200 GB gp3 root, DeleteOnTermination, IMDSv2, instance-initiated shutdown = stop).
# Hard max-hours guard: user data `shutdown -h +<max-hours * 60>` powers the instance off max-hours after boot,
# whatever the plan is doing; --max-hours above 24 is refused. Power-off STOPS the instance (no compute or IPv4
# charge; the 200 GB volume keeps billing ~$0.025/h) so paid results survive until fetch; teardown.sh terminates it.
# Tags CreatedBy=$ONAIR_CREATED_BY, Project=$ONAIR_PROJECT_TAG (+ Name, Baseline=<model>) on the instance, volume, ENI, key and SG.
# Lanes (identifier; LANES=N, LANE=K): one instance per lane, state in state/laneK, key / SG / client token / Name
# carry the lane, every resource gets Lane=K, and the "already running" guard looks at that lane only.
# Usage: [LANES=N LANE=K] gpu_baselines/cloud/launch.sh [--dry-run] --model livecc|proactvl|identifier [--max-hours H] [--instance-type TYPE]
set -Eeuo pipefail
. "$(dirname "$0")/common.sh"
ARG_MODEL="" ARG_HOURS="" ARG_TYPE=""
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    --model) ARG_MODEL=$2; shift ;;
    --max-hours) ARG_HOURS=$2; shift ;;
    --instance-type) ARG_TYPE=$2; shift ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done
[ -n "$ARG_MODEL" ] || die "--model livecc|proactvl|identifier is required"
need_lane
INSTANCE_TYPE=$ARG_TYPE MAX_HOURS=$ARG_HOURS
model_defaults "$ARG_MODEL"
[[ $MAX_HOURS =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "bad --max-hours $MAX_HOURS"
awk -v h="$MAX_HOURS" -v c="$MAX_HOURS_CAP" 'BEGIN { exit !(h > 0 && h <= c) }' || die "--max-hours must be in (0, $MAX_HOURS_CAP]"
SHUTDOWN_MIN=$(awk -v h="$MAX_HOURS" 'BEGIN { printf "%d", h * 60 }')
PRICE_PER_H=$(price_of "$INSTANCE_TYPE")
banner
note "model $MODEL on $INSTANCE_TYPE (\$$PRICE_PER_H/h list), hard stop after $MAX_HOURS h (<= \$$(awk -v h="$MAX_HOURS" -v p="$PRICE_PER_H" 'BEGIN { printf "%.2f", h * p }') + EBS)"
if [ "$DRY_RUN" = 0 ]; then
  [ -e "$STATE" ] && die "$STATE exists (a launch is recorded): run gpu_baselines/cloud/teardown.sh first"
  [ -e "$KEY_PATH" ] && die "$KEY_PATH exists: move it away first"
  [ -f "$NET_STATE" ] || die "no $NET_STATE: run gpu_baselines/cloud/network.sh first"
fi
if [ -f "$NET_STATE" ]; then
  load_file "$NET_STATE"
else
  note "# no $NET_STATE: placeholder network ids"
  net_placeholders
fi
SUBNET_ID=$NET_SUBNET_ID

check_account
quota=$(awsq 8.0 service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --query Quota.Value --output text)
vcpu=$(awsq 4 ec2 describe-instance-types --instance-types "$INSTANCE_TYPE" --query 'InstanceTypes[0].VCpuInfo.DefaultVCpus' --output text)
used=$(awsq "" ec2 describe-instances --filters "Name=instance-state-name,Values=pending,running" \
  --query 'Reservations[].Instances[].[InstanceType,CpuOptions.CoreCount,CpuOptions.ThreadsPerCore]' --output text |
  awk '$1 ~ /^(g|vt)[0-9]/ { s += $2 * $3 } END { print s + 0 }')  # running G / VT vCPUs (the quota's family)
todo=1  # lanes: this one and every lane not launched yet must fit
if [ -n "$LANE" ]; then
  todo=$LANES
  for k in $(seq 1 "$LANES"); do [ "$k" = "$LANE" ] || [ ! -f "$BASE_STATE_DIR/lane$k/instance.env" ] || todo=$((todo - 1)); done
fi
awk -v q="$quota" -v u="$used" -v n="$((vcpu * todo))" 'BEGIN { exit !(q - u >= n) }' ||
  die "on-demand G/VT vCPU quota $quota, $used in use: $((vcpu * todo)) needed ($todo x $INSTANCE_TYPE, $vcpu vCPU)"
note "G/VT vCPU: quota $quota, in use $used, this launch and the lanes still to launch need $((vcpu * todo))"
live=$(awsq "" ec2 describe-instances --filters "Name=tag:Project,Values=$PROJECT" "${LANE_FILTER[@]}" \
  "Name=instance-state-name,Values=pending,running,stopping,stopped" --query 'Reservations[].Instances[].InstanceId' --output text)
[ -z "$live" ] || die "instances tagged Project=$PROJECT${LANE:+ Lane=$LANE} already exist: $live"
root_dev=$(awsq /dev/sda1 ec2 describe-images --image-ids "$AMI_ID" --query 'Images[0].RootDeviceName' --output text)
[ "$root_dev" != None ] || die "AMI $AMI_ID not found in $REGION"
sub=$(awsq "$NET_VPC_ID $NET_AZ" ec2 describe-subnets --subnet-ids "$SUBNET_ID" --query 'Subnets[0].[VpcId,AvailabilityZone]' --output text)
read -r vpc az <<< "$sub"
protected "$vpc" && die "refusing a subnet of a protected VPC $vpc"
[ "$vpc" = "$NET_VPC_ID" ] || die "subnet $SUBNET_ID is in $vpc, expected $NET_VPC_ID"
offered=$(awsq "$INSTANCE_TYPE" ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters "Name=instance-type,Values=$INSTANCE_TYPE" "Name=location,Values=$az" --query 'InstanceTypeOfferings[].InstanceType' --output text)
[ "$offered" = "$INSTANCE_TYPE" ] || die "$INSTANCE_TYPE is not offered in $az"
MY_IP=$(my_ip)

STAMP=$(date +%Y%m%d-%H%M%S)
if [ "$DRY_RUN" = 0 ]; then
  mkdir -p "$STATE_DIR"
  chmod 700 "$STATE_DIR"
  (umask 077 && : > "$STATE")
fi
trap 'note "launch FAILED at line $LINENO; ids created so far are in $STATE: run gpu_baselines/cloud/teardown.sh"' ERR
record STAMP; record REGION; record PROFILE; record MODEL; record INSTANCE_TYPE; record MAX_HOURS; record SHUTDOWN_MIN
record CLIP_PROFILE; record AMI_ID; record MY_IP
record STATE_PROJECT "$PROJECT"  # load_file refuses this file under other tags
record STATE_CREATED_BY "$CREATED_BY"
record SUBNET_ID
record SUBNET_VPC_ID "$vpc"
GTAGS="$TAGS,{Key=Name,Value=$NAME_TAG-$MODEL${LANE:+-lane$LANE}},{Key=Baseline,Value=$MODEL}"
LT=${LANE:+l$LANE-}  # lane in the key, SG and client-token names

# key pair: private key only in $KEY_PATH (600), never printed
KEY_NAME=onair-gpu-$LT$STAMP
record KEY_NAME  # before the call: teardown finds the key pair by name if KEY_PAIR_ID never got recorded
key_cmd=("$AWS_BIN" --profile "$PROFILE" --region "$REGION" ec2 create-key-pair --key-name "$KEY_NAME" --key-type ed25519
         --key-format pem --tag-specifications "ResourceType=key-pair,Tags=[$GTAGS]" --query KeyMaterial --output text)
show "${key_cmd[@]}"
note "  (stdout -> $KEY_PATH, mode 600)"
if [ "$DRY_RUN" = 0 ]; then
  mkdir -p "$(dirname "$KEY_PATH")"
  (umask 077 && "${key_cmd[@]}" > "$KEY_PATH")
  chmod 600 "$KEY_PATH"
fi
KEY_PAIR_ID=$(awsq key-DRYRUN ec2 describe-key-pairs --key-names "$KEY_NAME" --query 'KeyPairs[0].KeyPairId' --output text)
record KEY_PAIR_ID

# security group: SSH from this machine only (default egress: all, needed for PyPI / GitHub / Hugging Face downloads)
SG_ID=$(awsq sg-DRYRUN ec2 create-security-group --group-name "onair-gpu-ssh-$LT$STAMP" \
  --description "SSH from one IP for the onair GPU baselines" --vpc-id "$vpc" \
  --tag-specifications "ResourceType=security-group,Tags=[$GTAGS]" --query GroupId --output text)
record SG_ID
aws_ ec2 authorize-security-group-ingress --group-id "$SG_ID" \
  --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$MY_IP/32,Description=onair-ssh}]" > /dev/null

# instance
user_data=$STATE_DIR/user_data.sh
ud=$(printf '#!/bin/bash\n# hard max-hours guard: power off (instance-initiated shutdown behaviour = stop) after %s min\nshutdown -h +%s "onair max-hours guard"\n' \
  "$SHUTDOWN_MIN" "$SHUTDOWN_MIN")
if [ "$DRY_RUN" = 1 ]; then note "# user data ($user_data):"; note "$ud"; else printf '%s\n' "$ud" > "$user_data"; fi
CLIENT_TOKEN=onair-gpu-$LT$STAMP  # recorded before the call: teardown finds the instance by it if INSTANCE_ID never got recorded
record CLIENT_TOKEN
bdm="[{\"DeviceName\":\"$root_dev\",\"Ebs\":{\"VolumeSize\":$VOLUME_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]"
INSTANCE_ID=$(awsq i-DRYRUN ec2 run-instances --image-id "$AMI_ID" --instance-type "$INSTANCE_TYPE" --key-name "$KEY_NAME" \
  --network-interfaces "DeviceIndex=0,SubnetId=$SUBNET_ID,Groups=$SG_ID,AssociatePublicIpAddress=true,DeleteOnTermination=true" \
  --instance-initiated-shutdown-behavior stop --block-device-mappings "$bdm" \
  --metadata-options HttpTokens=required,HttpEndpoint=enabled --user-data "file://$user_data" \
  --tag-specifications "ResourceType=instance,Tags=[$GTAGS]" "ResourceType=volume,Tags=[$GTAGS]" \
  "ResourceType=network-interface,Tags=[$TAGS]" \
  --client-token "$CLIENT_TOKEN" --count 1 --query 'Instances[0].InstanceId' --output text)
record INSTANCE_ID
record LAUNCH_EPOCH "$(date +%s)"
aws_ ec2 wait instance-running --instance-ids "$INSTANCE_ID"
PUBLIC_IP=$(awsq 203.0.113.10 ec2 describe-instances --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
record PUBLIC_IP
if [ "$MODEL" = identifier ]; then  # the team pickles run code on load: the instance must not be able to reach AWS
  prof=$(awsq None ec2 describe-instances --instance-ids "$INSTANCE_ID" \
    --query 'Reservations[0].Instances[0].IamInstanceProfile.Arn' --output text)
  [ "$prof" = None ] || die "instance $INSTANCE_ID has an instance profile ($prof): run gpu_baselines/cloud/teardown.sh"
  note "no instance profile on $INSTANCE_ID"
fi
vols=$(awsq "vol-DRYRUN $VOLUME_GB gp3 $PROJECT" ec2 describe-volumes --filters "Name=attachment.instance-id,Values=$INSTANCE_ID" \
  --query "Volumes[].[VolumeId,Size,VolumeType,Tags[?Key=='Project'].Value|[0]]" --output text)
note "volumes: $vols"
awk -v p="$PROJECT" -v gb="$VOLUME_GB" 'NF && !($2 == gb && $3 == "gp3" && $4 == p) { bad = 1 } NF { n++ } END { exit bad || !n }' <<< "$vols" \
  || die "root volume is not $VOLUME_GB GB gp3 tagged Project=$PROJECT: $vols"
record VOLUME_IDS "$(awk '{ printf "%s ", $1 }' <<< "$vols")"

ssh_setup
note "waiting for SSH on $PUBLIC_IP"
if [ "$DRY_RUN" = 1 ]; then
  remote true
else
  for i in $(seq 1 60); do
    if ssh "${SSH_OPTS[@]}" "$REMOTE_USER@$PUBLIC_IP" true 2> /dev/null; then break; fi
    [ "$i" = 60 ] && die "no SSH after 5 min (instance $INSTANCE_ID is running and billing: teardown.sh)"
    sleep 5
  done
fi
remote "cat /run/systemd/shutdown/scheduled 2> /dev/null || echo 'max-hours guard not armed yet (cloud-init still running?)'"
note "OK $MODEL on $INSTANCE_TYPE $INSTANCE_ID at $PUBLIC_IP; \$$PRICE_PER_H/h; stops itself $SHUTDOWN_MIN min after boot (volume kept until teardown)"
if [ "$MODEL" = identifier ]; then
  note "next: gpu_baselines/cloud/sync.sh && gpu_baselines/cloud/run.sh setup && gpu_baselines/cloud/run.sh smoke"
else
  note "next: gpu_baselines/cloud/sync.sh && gpu_baselines/cloud/run.sh setup && gpu_baselines/cloud/run.sh plan"
fi
