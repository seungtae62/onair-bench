#!/usr/bin/env bash
# Copy the gpu_baselines code, the commentary modules it imports, the processed race tables and the pre-encoded clips of
# the launched model's profile (gpu_baselines/cloud/manifest.py; no source MP4s) to the instance under $REMOTE_ROOT
# (ONAIR_REMOTE_ROOT), then verify every file by sha256 on the instance. No S3.
# Usage: gpu_baselines/cloud/sync.sh [--dry-run]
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
load_state
ssh_setup
manifest=$STATE_DIR/manifest.txt
sums=$STATE_DIR/manifest.sha256
MF=("$LOCAL_ROOT/gpu_baselines/cloud/manifest.py" --profile "$CLIP_PROFILE")
if [ "$DRY_RUN" = 1 ]; then python3 "${MF[@]}" --summary --allow-missing >&2; else python3 "${MF[@]}" --summary >&2; fi
if [ "$DRY_RUN" = 0 ]; then
  python3 "${MF[@]}" --list > "$manifest"
  python3 "${MF[@]}" --sha256 > "$sums"
fi
remote "sudo mkdir -p $REMOTE_ROOT && sudo chown $REMOTE_USER:$REMOTE_USER $REMOTE_ROOT"
run rsync -a --partial --info=stats1,progress2 --files-from="$manifest" -e "$(rsh)" "$LOCAL_ROOT/" "$REMOTE_USER@$PUBLIC_IP:$REMOTE_ROOT/"
run rsync -a -e "$(rsh)" "$sums" "$REMOTE_USER@$PUBLIC_IP:$REMOTE_ROOT/.sync.sha256"
remote "cd $REMOTE_ROOT && sha256sum --quiet -c .sync.sha256 && echo 'sha256 OK:' \$(wc -l < .sync.sha256) files"
note "next: gpu_baselines/cloud/run.sh setup"
