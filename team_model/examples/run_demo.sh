#!/usr/bin/env bash
# End-to-end team-model demo on one race, mock only: no API key, no video, no paid call.
#   A. harness plugin commentary/systems/team_template.py on the official-checkpoint oracle stub -> verify -> metrics_v1
#   B. adapter: dummy external live loop -> team_model/convert.py -> metrics_v1
# Usage: team_model/examples/run_demo.sh [OUT_DIR]   (default results/<YYYYMMDD-HHMM>-team-demo; env RACE)
set -euo pipefail
cd "$(dirname "$0")/../.."
RACE=${RACE:-1-20261107-04}
OUT=${1:-results/$(date +%Y%m%d-%H%M)-team-demo}
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 1; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
MOCK=(--mock --backend openrouter --model openai/gpt-6-luna --provider-only openai --price-in 0.1 --price-out 0.5
      --reasoning-effort low)
# the baseline scoring command, except --embed-fake (mock runs only; real rows use --embed) and one race;
# --no-text (group 4 off) when the team's Whisper transcripts are absent (docs/data.md section 5)
TEXT=(--embed-fake)
[ -d data/raw/krbc_whisper/out ] || TEXT=(--no-text)
SCORE=(--races "$RACE" --sheets data/interim/sheets "${TEXT[@]}" --boot-reps 200)

echo "== A. harness plugin sys:team_template"
(cd commentary && uv run python -I -B run.py run "$OUT/harness" --race "$RACE" "${MOCK[@]}" --oracle-stream \
  --jobs sys:team_template:masked)
(cd commentary && uv run python -I -B run.py verify "$OUT/harness" > "$OUT/harness.verify.json") \
  || { echo "verify failed: $OUT/harness.verify.json" >&2; exit 1; }
uv run python -I -B src/scoring/metrics_v1.py "$OUT/harness-score" --lines "$OUT/harness/$RACE.sys-team_template.masked.jsonl" \
  --gated sys:team_template "${SCORE[@]}"

echo "== B. adapter for a model outside the harness"
uv run python -I -B team_model/examples/dummy_live_loop.py "$OUT/external/dummy.jsonl" --races "$RACE"
uv run python -I -B team_model/convert.py convert "$OUT/external/dummy.jsonl" --out "$OUT/adapter" --name dummy \
  --model none --gated
uv run python -I -B src/scoring/metrics_v1.py "$OUT/adapter-score" --lines "$OUT"/adapter/*.jsonl --gated team:dummy \
  "${SCORE[@]}"
echo "done: $OUT (metrics in harness-score/ and adapter-score/)"
