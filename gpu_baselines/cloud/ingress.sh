#!/usr/bin/env bash
# Move SSH access of the recorded security group (SG_ID in gpu_baselines/cloud/state/instance.env, tag-checked) to this
# machine's current public IP: authorize NEW/32 first, then revoke the recorded OLD/32, then record MY_IP=NEW.
# Usage: gpu_baselines/cloud/ingress.sh [--dry-run]
set -Eeuo pipefail
. "$(dirname "$0")/common.sh"
while [ $# -gt 0 ]; do
  case $1 in
    --dry-run) DRY_RUN=1 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done
banner
need_lane
load_state
check_account
owned sg "${SG_ID:-}" || die "security group ${SG_ID:-?} is gone"
new=$(my_ip 198.51.100.8)
old=${MY_IP:-}
if [ "$new" = "$old" ]; then
  note "SSH ingress already allows $new/32"
  exit 0
fi
if out=$(try_aws OK ec2 authorize-security-group-ingress --group-id "$SG_ID" \
  --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$new/32,Description=onair-ssh}]" 2>&1); then
  note "$out"
else
  case $out in
    *InvalidPermission.Duplicate*) note "$out"; note "$new/32 already allowed (re-run of a half-done swap)" ;;
    *) note "$out"; die "failed: authorize-security-group-ingress" ;;
  esac
fi
if [ -n "$old" ]; then
  try_aws OK ec2 revoke-security-group-ingress --group-id "$SG_ID" \
    --ip-permissions "IpProtocol=tcp,FromPort=22,ToPort=22,IpRanges=[{CidrIp=$old/32}]" > /dev/null
fi
record MY_IP "$new"
note "OK SSH ingress of $SG_ID: ${old:-?}/32 -> $new/32"
