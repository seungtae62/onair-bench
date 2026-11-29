#!/usr/bin/env bash
# Copy the gpu_baselines code, the commentary modules it imports, the processed race tables and the pre-encoded clips of
# the launched model's profile (gpu_baselines/cloud/manifest.py; no source MP4s) to the instance under $REMOTE_ROOT
# (ONAIR_REMOTE_ROOT), then verify every file by sha256 on the instance. No S3.
# Model identifier instead (gpu_baselines/cloud/identifier_manifest.py, built and checked here first): the code subset
# -> $ONAIR_REMOTE_ROOT, the team runtime ONAIR_IDENT_RUNTIME -> ~/rt (+ its release SHA256SUMS checked there), the 52
# eval mp4s from ONAIR_IDENT_VIDEOS -> ~/videos (sha256 = the release manifest), the cards dir ONAIR_IDENT_CARDS ->
# ~/cards, the races file (ONAIR_IDENT_RACES, default <cards>/races.tsv) -> ~/races.tsv (+ ~/smoke.tsv on lane 1),
# this checkout's commit -> $ONAIR_REMOTE_ROOT/.ident-git-commit (run_races.py records it); ~/rt and ~/cards are made
# equal to the local dirs (--delete).
# Lanes (LANES=N LANE=K): only lane K's races and their videos (lane 1 also the smoke race's video); refuses when
# another lane was synced with a different split.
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
need_lane
load_state
ssh_setup
if [ "$MODEL" = identifier ]; then
  IM=("$LOCAL_ROOT/gpu_baselines/cloud/identifier_manifest.py")
  LA=(--lanes "$LANES" --lane "${LANE:-1}")
  others=()
  for f in "$BASE_STATE_DIR"/lane*/ident/lanes.json; do [ ! -f "$f" ] || [ "$f" = "$IDENT_DIR/lanes.json" ] || others+=("$f"); done
  if [ "$DRY_RUN" = 1 ]; then python3 -I "${IM[@]}" summary --allow-missing "${LA[@]}" >&2
  else python3 -I "${IM[@]}" build "$IDENT_DIR" "${LA[@]}" --check-lanes "${others[@]}"; fi
  commit="$(git -C "$LOCAL_ROOT" rev-parse HEAD 2> /dev/null || echo unknown)"
  [ -z "$(git -C "$LOCAL_ROOT" status --short -- team_model/identifier commentary/video.py gpu_baselines/cloud 2> /dev/null)" ] ||
    commit="$commit (uncommitted changes in team_model/identifier, commentary/video.py or gpu_baselines/cloud)"
  if [ "$DRY_RUN" = 1 ]; then note "# $IDENT_DIR/git-commit: $commit"; else printf '%s\n' "$commit" > "$IDENT_DIR/git-commit"; fi
  H=$REMOTE_HOME D=$REMOTE_USER@$PUBLIC_IP
  RT=${ONAIR_IDENT_RUNTIME:-ONAIR_IDENT_RUNTIME} VIDEOS=${ONAIR_IDENT_VIDEOS:-ONAIR_IDENT_VIDEOS} CARDS=${ONAIR_IDENT_CARDS:-ONAIR_IDENT_CARDS}
  # shellcheck disable=SC2054  # the comma is inside rsync's --info value
  RS=(rsync -a --partial --info=stats1,progress2 -e "$(rsh)")
  remote "sudo mkdir -p $REMOTE_ROOT && sudo chown $REMOTE_USER:$REMOTE_USER $REMOTE_ROOT && mkdir -p $H/rt $H/videos $H/cards $H/ident"
  run "${RS[@]}" --files-from="$IDENT_DIR/code.txt" "$LOCAL_ROOT/" "$D:$REMOTE_ROOT/"
  run "${RS[@]}" --delete "${RT%/}/" "$D:$H/rt/"
  run "${RS[@]}" --delete "${CARDS%/}/" "$D:$H/cards/"
  run "${RS[@]}" --files-from="$IDENT_DIR/videos.txt" "${VIDEOS%/}/" "$D:$H/videos/"
  run rsync -a -e "$(rsh)" "$IDENT_DIR/races.tsv" "$D:$H/races.tsv"
  [ "${LANE:-1}" != 1 ] || run rsync -a -e "$(rsh)" "$IDENT_DIR/smoke.tsv" "$D:$H/smoke.tsv"
  run rsync -a -e "$(rsh)" "$IDENT_DIR/code.sha256" "$D:$REMOTE_ROOT/.ident-code.sha256"
  run rsync -a -e "$(rsh)" "$IDENT_DIR/git-commit" "$D:$REMOTE_ROOT/.ident-git-commit"
  run rsync -a -e "$(rsh)" "$IDENT_DIR/runtime.sha256" "$IDENT_DIR/cards.sha256" "$IDENT_DIR/videos.sha256" "$D:$H/ident/"
  remote "set -e; cd $REMOTE_ROOT && sha256sum --quiet -c .ident-code.sha256; cd $H/rt && sha256sum --quiet -c $H/ident/runtime.sha256 && sha256sum --quiet -c SHA256SUMS; cd $H/cards && sha256sum --quiet -c $H/ident/cards.sha256; cd $H/videos && sha256sum --quiet -c $H/ident/videos.sha256; echo \"sha256 OK: code \$(wc -l < $REMOTE_ROOT/.ident-code.sha256), runtime \$(wc -l < $H/ident/runtime.sha256) (+ release SHA256SUMS), cards \$(wc -l < $H/ident/cards.sha256), videos \$(wc -l < $H/ident/videos.sha256), races \$(( \$(wc -l < $H/races.tsv) - 1 ))\""
  note "next: gpu_baselines/cloud/run.sh setup"
  exit 0
fi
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
