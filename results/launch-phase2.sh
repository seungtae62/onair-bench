#!/usr/bin/env bash
# Phase 2 of the terra run set: B3 and B4 on the shared order stream, 4 race shards each (the stream's shards), in
# parallel; each shard starts once its stream shard is finished and verified.
set -u
cd "$(dirname "$0")/../commentary"
export ONAIR_VIDEO_DIR=$HOME/work/00-personal/onair-bench/data/raw/video/mp4
export OPENROUTER_API_BASE=http://127.0.0.1:18787/v1 OPENROUTER_API_KEY=vercel-shim
TS=20261129-1825
B3_BUDGET=${B3_BUDGET:-2} B4_BUDGET=${B4_BUDGET:-5}
mkdir -p ../results/$TS-terra-b3 ../results/$TS-terra-b4
shard() {
  local k=$1 st=../results/$TS-terra-stream/s$1
  until [ -f "$st/manifest.json" ]; do sleep 10; done
  uv run python -I -B order_stream.py verify "$st" > "$st.verify.log" 2>&1 || { echo "stream s$k verify failed"; return 1; }
  races=$(paste -sd, ../results/$TS-terra-stream/s$k.races)
  uv run python -I realtime_matrix.py ../results/$TS-terra-b3/s$k --races "$races" \
    --variants ../results/variants-terra-b3-s$k.json --budget-total "$B3_BUDGET" --per-run-cap 0.5 --allow-custom-base \
    > ../results/$TS-terra-b3/s$k.driver.log 2>&1 &
  uv run python -I realtime_matrix.py ../results/$TS-terra-b4/s$k --races "$races" \
    --variants ../results/variants-terra-b4-s$k.json --budget-total "$B4_BUDGET" --per-run-cap 1 --allow-custom-base \
    > ../results/$TS-terra-b4/s$k.driver.log 2>&1 &
  wait
}
for k in 1 2 3 4; do shard $k & done
wait
echo "phase2 exit"
