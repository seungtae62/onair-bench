#!/usr/bin/env bash
# On the instance (gpu_baselines/cloud/run.sh setup): environment, upstream code and weights for one model, then CPU
# tests and a 1-race GPU smoke test. Idempotent. Writes ~/gpu-baselines-<model>.env (paths for remote_plan.sh).
#   1 max-hours guard check (re-armed if cloud-init has not)    2 data dir: instance-store NVMe if mounted, else EBS
#   3 swap (proactvl: the loader holds base + checkpoint LLM in CPU RAM before .to(cuda), ~35 GB > 32 GiB)
#   4 uv + Python 3.11 venv; torch from the PyTorch index; pinned requirements; flash-attn prebuilt wheel (ABI matched)
#   5 upstream checkout at the pinned commit   6 weights at the pinned revision (env/expected_weights.json) + hash check
#   7 gpu_baselines CPU tests (fakes)          8 GPU smoke: 1 race, ticker, sim clock, no RTF stop -> RTF printed
# Usage: remote_setup.sh livecc|proactvl [SHUTDOWN_MIN] [--fallback]
set -Eeuo pipefail
MODEL=${1:-}
SHUTDOWN_MIN=${2:-300}
FALLBACK=${3:-}
case $MODEL in livecc | proactvl) ;; *) echo "usage: remote_setup.sh livecc|proactvl [SHUTDOWN_MIN] [--fallback]" >&2; exit 2 ;; esac
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
G=$ROOT/gpu_baselines
UV_VERSION=0.13.5
SMOKE_RACE=1-20261101-01
export PATH=$HOME/.local/bin:$PATH

# 1 max-hours guard
if [ -f /run/systemd/shutdown/scheduled ]; then
  echo "max-hours guard: $(tr '\n' ' ' < /run/systemd/shutdown/scheduled)"
else
  left=$((SHUTDOWN_MIN - $(awk '{ print int($1 / 60) }' /proc/uptime)))
  [ "$left" -ge 1 ] || left=1
  echo "WARNING: max-hours guard not armed; arming shutdown in $left min ($SHUTDOWN_MIN min after boot)"
  sudo shutdown -h "+$left" "onair max-hours guard"
fi

# 2 data dir
if mountpoint -q /opt/dlami/nvme 2> /dev/null && [ -w /opt/dlami/nvme ]; then DATA=/opt/dlami/nvme/gpu-baselines; else DATA=$HOME/gpu-data; fi
mkdir -p "$DATA"
df -h "$DATA" | tail -n 1
export HF_HOME=$DATA/hf HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_ENABLE_HF_TRANSFER=0

# 3 swap
if [ "$MODEL" = proactvl ] && [ "$(free -g | awk '/^Swap/ { print $2 }')" -lt 40 ]; then
  sudo fallocate -l 48G "$DATA/swapfile" && sudo chmod 600 "$DATA/swapfile" && sudo mkswap "$DATA/swapfile" > /dev/null && sudo swapon "$DATA/swapfile"
fi
free -g | sed -n '1,3p'

# 4 environment
if ! uv --version 2> /dev/null | grep -q "^uv $UV_VERSION"; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | sh
fi
VENV=$DATA/venv-$MODEL
[ -x "$VENV/bin/python" ] || uv venv --python 3.11 "$VENV"
PY=$VENV/bin/python
if [ "$MODEL" = livecc ]; then
  TORCH_INDEX=https://download.pytorch.org/whl/cu124 TORCH_PKGS=(torch==2.6.0 torchvision==0.21.0)
  FA_TAG=v2.7.4.post1 FA_VER=2.7.4.post1 FA_TORCH=2.6
else
  TORCH_INDEX=https://download.pytorch.org/whl/cu128 TORCH_PKGS=(torch==2.8.0 torchvision==0.23.0 torchcodec==0.6.0)
  FA_TAG=v2.8.3 FA_VER=2.8.3 FA_TORCH=2.8
fi
uv pip install --python "$PY" --index-url "$TORCH_INDEX" "${TORCH_PKGS[@]}"
uv pip install --python "$PY" -r "$G/env/$MODEL.requirements.txt"
abi=$("$PY" -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
uv pip install --python "$PY" "https://github.com/Dao-AILab/flash-attention/releases/download/$FA_TAG/flash_attn-$FA_VER+cu12torch${FA_TORCH}cxx11abi$abi-cp311-cp311-linux_x86_64.whl"
"$PY" -I -c "import torch, flash_attn; assert torch.cuda.is_available(); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), 'flash_attn', flash_attn.__version__)"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv

# 5 upstream code at the pinned commit
mkdir -p "$DATA/src"
if [ "$MODEL" = livecc ]; then
  REPO_DIR=$DATA/src/livecc COMMIT=fdaa91e08861f72ece8166cb6571ed2f7fbac671
  [ -d "$REPO_DIR/.git" ] || git clone -q https://github.com/showlab/livecc.git "$REPO_DIR"
else
  REPO_DIR=$DATA/src/AnthropomorphicIntelligence COMMIT=ff6a7d8e7381f9a88f3ae2841848af52134b26da
  if [ ! -d "$REPO_DIR/.git" ]; then
    git clone -q --filter=blob:none --sparse https://github.com/microsoft/AnthropomorphicIntelligence.git "$REPO_DIR"
    git -C "$REPO_DIR" sparse-checkout set Proact-VL
  fi
fi
git -C "$REPO_DIR" -c advice.detachedHead=false checkout -q "$COMMIT"
[ "$(git -C "$REPO_DIR" rev-parse HEAD)" = "$COMMIT" ] && [ -z "$(git -C "$REPO_DIR" status --porcelain)" ]
echo "upstream $REPO_DIR @ $COMMIT (clean)"

# 6 weights at the pinned revisions, checked against env/expected_weights.json
fetch() {  # fetch REPO_ID local|cache: snapshot at the pinned revision; prints the snapshot dir
  "$PY" -I - "$1" "$2" "$G/env/expected_weights.json" "$DATA/models" << 'EOF'
import json, os, sys
from pathlib import Path
from huggingface_hub import snapshot_download
repo, mode, exp, models = sys.argv[1:]
rev = json.loads(Path(exp).read_text())[repo]["revision"]
if mode == "local":
    d = snapshot_download(repo, revision=rev, local_dir=str(Path(models) / repo.split("/")[-1]))
else:  # HF cache layout + refs/main -> rev, so the upstream loader resolves the Hub id offline at this revision
    d = snapshot_download(repo, revision=rev)
    ref = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(rev)
print(d)
EOF
}
check() {  # check REPO_ID DIR
  "$PY" -I -c "import json, sys; sys.path.insert(0, '$G'); import core
r = core.weights_record('$2', '$1'); print('$1', r['revision'], 'all files match' if r['all_match'] else r['problems'][:5])
sys.exit(0 if r['all_match'] else 1)"
}
ENVF=$HOME/gpu-baselines-$MODEL.env
if [ "$MODEL" = livecc ]; then
  MODEL_DIR=$(fetch chenjoya/LiveCC-7B-Instruct local | tail -n 1)
  check chenjoya/LiveCC-7B-Instruct "$MODEL_DIR"
  printf 'VENV=%q\nDATA=%q\nHF_HOME=%q\nHF_TOKEN_PATH=%q\nREPO_DIR=%q\nMODEL_DIR=%q\n' "$VENV" "$DATA" "$HF_HOME" "$HF_TOKEN_PATH" "$REPO_DIR" "$MODEL_DIR" > "$ENVF"
  SMOKE=("$PY" -I "$G/livecc/run_livecc.py" --model-dir "$MODEL_DIR" --repo-dir "$REPO_DIR")
else
  if [ "$FALLBACK" = --fallback ]; then CKPT=oaaoaa/proactvl_base_liveccbase BASE=chenjoya/LiveCC-7B-Base; else CKPT=oaaoaa/proactvl_base_qwen3vl BASE=Qwen/Qwen3-VL-8B-Instruct; fi
  [ -s "$HF_TOKEN_PATH" ] || { echo "no Hugging Face token on the instance: run gpu_baselines/cloud/run.sh hf-login (gated checkpoint)" >&2; exit 1; }
  CKPT_DIR=$(fetch "$CKPT" local | tail -n 1)
  BASE_DIR=$(fetch "$BASE" cache | tail -n 1)
  check "$CKPT" "$CKPT_DIR"
  check "$BASE" "$BASE_DIR"
  printf 'VENV=%q\nDATA=%q\nHF_HOME=%q\nHF_TOKEN_PATH=%q\nREPO_DIR=%q\nCKPT=%q\nCKPT_DIR=%q\nBASE_DIR=%q\n' "$VENV" "$DATA" "$HF_HOME" "$HF_TOKEN_PATH" "$REPO_DIR" "$CKPT" "$CKPT_DIR" "$BASE_DIR" > "$ENVF"
  SMOKE=("$PY" -I "$G/proactvl/run_proactvl.py" --checkpoint "$CKPT" --ckpt-dir "$CKPT_DIR" --base-dir "$BASE_DIR" --repo-dir "$REPO_DIR" --tau 0.3 --seed 0)
fi
echo "wrote $ENVF"

# 7 CPU tests (fakes; the clip-dependent ones skip when the profile's local test clip is absent)
(cd "$ROOT" && "$PY" -m pytest gpu_baselines/tests -q -p no:cacheprovider -k "not cloud")

# 8 GPU smoke test: real model, 1 race, ticker, sim clock (no idle waiting), RTF printed, no stop
rm -rf "$DATA/smoke"
(cd "$ROOT" && HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false "${SMOKE[@]}" "$DATA/smoke" --races "$SMOKE_RACE" --conditions ticker --clock sim --rtf-after 0)
"$PY" -I "$G/core.py" verify "$DATA/smoke"
"$PY" -I -c "import json; m = json.load(open('$DATA/smoke/metrics.json')); j = m['jobs'][0]
print('smoke', j['job'], 'RTF', j['rtf'], 'latency p50/p90', j['latency_s']['p50'], j['latency_s']['p90'], 'lines', j['n_lines'])"
head -n 3 "$DATA/smoke/$SMOKE_RACE".*.ticker.jsonl
echo "setup OK ($MODEL)"
