#!/usr/bin/env bash
# Phase 1 of the terra run set: shared order stream and B5, 4 race shards each, all in parallel.
set -u
cd "$(dirname "$0")/../commentary"
export ONAIR_VIDEO_DIR=$HOME/work/00-personal/onair-bench/data/raw/video/mp4
export OPENROUTER_API_BASE=http://127.0.0.1:18787/v1 OPENROUTER_API_KEY=vercel-shim
TS=20261129-1825
mapfile -t EVAL < <(python3 -c "import json; print('\n'.join(json.load(open('../data/release/onair-v1/splits.json'))['splits']['eval']))")
mkdir -p ../results/$TS-terra-stream ../results/$TS-terra-b5
for k in 0 1 2 3; do
  shard=(); for ((i=k; i<${#EVAL[@]}; i+=4)); do shard+=("${EVAL[$i]}"); done
  printf '%s\n' "${shard[@]}" > ../results/$TS-terra-stream/s$((k+1)).races
  args=(); for r in "${shard[@]}"; do args+=(--race "$r"); done
  uv run python -I order_stream.py run ../results/$TS-terra-stream/s$((k+1)) "${args[@]}" --paid --budget-usd 6 \
    --model openai/gpt-6.1-terra --provider-only openai --reasoning-effort low --price-in 1.0 --price-out 5.0 \
    --allow-custom-base > ../results/$TS-terra-stream/s$((k+1)).log 2>&1 &
  uv run python -I realtime_matrix.py ../results/$TS-terra-b5/s$((k+1)) --races "$(IFS=,; echo "${shard[*]}")" \
    --variants ../results/variants-terra-b5.json --budget-total 10 --per-run-cap 3 --allow-custom-base \
    > ../results/$TS-terra-b5/s$((k+1)).driver.log 2>&1 &
done
wait
echo "phase1 exit"
