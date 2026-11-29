#!/usr/bin/env bash
# On the instance (gpu_baselines/cloud/run.sh setup, model identifier): the team identifier's Python 3.12 venv with its
# exact pins, GPU checks and env.txt. Never runs the team code (run.sh smoke does). Idempotent. Writes ~/identifier.env
# (paths for identifier_plan.sh) and ~/ident/env.txt.
#   1 max-hours guard (re-armed if cloud-init has not)
#   2 no AWS credentials on the instance: no AWS credential variables, no ~/.aws or /root/.aws, no instance role via IMDS (the
#     team pickles run code on load)
#   3 ffmpeg (the team code reads frame times with ffprobe)
#   4 uv + venv on the system /usr/bin/python3.12; torch / torchvision from the cu132 index, the rest pinned from PyPI
#     (identifier.requirements.txt); every pinned version checked
#   5 torch.cuda.is_available(), device name (EXPECT_GPU substring if given), a CUDA matmul and a torchvision CUDA nms,
#     nvidia-smi
#   6 the user `ident` that runs the team code (identifier_plan.sh: sudo -n -u ident): no sudo, no login shell, no
#     privileged group; ~ubuntu traversable (o+x, no listing), the venv read-only for it; CUDA checked as ident; the
#     hostname in /etc/hosts (sudo stays fast once run.sh turns the VPC DNS off)
#   7 ~/ident/env.txt: instance, GPU, driver, python, pins, pip freeze, ffmpeg, power-off schedule
# Usage: identifier_setup.sh [SHUTDOWN_MIN] [EXPECT_GPU]
set -Eeuo pipefail
SHUTDOWN_MIN=${1:-180}
EXPECT_GPU=${2:-}
[[ $SHUTDOWN_MIN =~ ^[0-9]+$ && $EXPECT_GPU =~ ^[A-Za-z0-9]*$ ]] || { echo "usage: identifier_setup.sh [SHUTDOWN_MIN] [EXPECT_GPU]" >&2; exit 2; }
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
REQ=$ROOT/gpu_baselines/cloud/identifier.requirements.txt
UV_VERSION=0.13.5
SYS_PY=/usr/bin/python3.12
TORCH_INDEX=https://download.pytorch.org/whl/cu132
TORCH_PKGS=(torch==2.12.1+cu132 torchvision==0.27.1+cu132)
VENV=$HOME/venv-identifier
PY=$VENV/bin/python
export PATH=$HOME/.local/bin:$PATH
die() { echo "SETUP FAILED: $*" >&2; exit 1; }

# 1 max-hours guard
if [ -f /run/systemd/shutdown/scheduled ]; then
  echo "max-hours guard: $(tr '\n' ' ' < /run/systemd/shutdown/scheduled)"
else
  left=$((SHUTDOWN_MIN - $(awk '{ print int($1 / 60) }' /proc/uptime)))
  [ "$left" -ge 1 ] || left=1
  echo "WARNING: max-hours guard not armed; arming shutdown in $left min ($SHUTDOWN_MIN min after boot)"
  sudo shutdown -h "+$left" "onair max-hours guard"
fi

# 2 no AWS credentials
cred_vars='^AWS_(ACCESS_KEY_ID|SECRET_ACCESS_KEY|SESSION_TOKEN|SECURITY_TOKEN|PROFILE|SHARED_CREDENTIALS_FILE|CONFIG_FILE|WEB_IDENTITY_TOKEN_FILE|CONTAINER_[A-Z_]*)='
if env | grep -qE "$cred_vars"; then die "AWS credential variables in the environment: $(env | grep -oE "$cred_vars" | tr '\n' ' ')"; fi
# A credential or config file in ~/.aws or /root/.aws fails the setup. The DLAMI ships /root/.aws/cli/cache/session.db
# (the CLI's telemetry session cache, no credentials), so only that one file is tolerated, and it is removed.
aws_dir_ok() {  # $1 = dir, $2 = "sudo -n" or ""
  local d="$1" s="$2" bad
  $s test -e "$d" || return 0
  bad=$($s find "$d" -mindepth 1 ! -type d ! -path "$d/cli/cache/session.db" -print 2> /dev/null | head -5)
  [ -z "$bad" ] || die "$d holds files other than cli/cache/session.db: $bad"
  $s rm -rf "$d"
  echo "removed $d (CLI cache only, no credentials)"
}
aws_dir_ok "$HOME/.aws" ""
aws_dir_ok /root/.aws "sudo -n"
tok=$(curl -fsS --max-time 3 -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60" 2> /dev/null || true)
if [ -n "$tok" ]; then
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 -H "X-aws-ec2-metadata-token: $tok" \
    http://169.254.169.254/latest/meta-data/iam/security-credentials/ || true)
  [ "$code" = 404 ] || die "IMDS iam/security-credentials/ answered $code (expected 404: no instance role)"
  echo "no AWS credentials: no credential variables, no ~/.aws, IMDS has no instance role (404)"
else
  echo "no AWS credentials: no credential variables, no ~/.aws, IMDS not reachable"
fi

# 3 ffmpeg / ffprobe
if ! command -v ffprobe > /dev/null; then
  sudo apt-get -o DPkg::Lock::Timeout=600 update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=600 install -y -qq ffmpeg > /dev/null
fi
ffprobe -version | head -n 1

# 4 venv with the exact pins
[ -x "$SYS_PY" ] || die "no $SYS_PY on this AMI"
if ! uv --version 2> /dev/null | grep -q "^uv $UV_VERSION"; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | sh
fi
[ -x "$PY" ] || uv venv --python "$SYS_PY" "$VENV"
uv pip install --python "$PY" --index-url "$TORCH_INDEX" "${TORCH_PKGS[@]}"
uv pip install --python "$PY" -r "$REQ"
"$PY" -I - "$REQ" "${TORCH_PKGS[@]}" << 'EOF'
import sys
from importlib.metadata import version
want = {}
for ln in open(sys.argv[1]).read().splitlines() + sys.argv[2:]:
    ln = ln.split("#")[0].strip()
    if ln:
        name, v = ln.split("==")
        want[name] = v
bad = {n: (v, version(n)) for n, v in want.items() if version(n) != v}
print(f"python {sys.version.split()[0]}; pins: {'all ' + str(len(want)) + ' match' if not bad else bad}")
if sys.version_info[:2] != (3, 12):
    sys.exit("python is not 3.12")
if sys.version.split()[0] != "3.12.3":
    print("WARNING: python is not 3.12.3 (the team release's version)")
sys.exit(1 if bad else 0)
EOF

# 5 GPU
"$PY" -I - "$EXPECT_GPU" << 'EOF'
import sys
import torch, torchvision, cv2, numpy, scipy, sklearn, joblib, PIL
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
name = torch.cuda.get_device_name(0)
assert sys.argv[1] in name, f"GPU {name!r} does not contain {sys.argv[1]!r}"
x = torch.randn(512, 512, device="cuda")
assert torch.isfinite(x @ x).all().item()
b = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float, device="cuda")
keep = torchvision.ops.nms(b, torch.tensor([0.9, 0.8, 0.7], device="cuda"), 0.5).tolist()
assert keep == [0, 2], keep
print(f"torch {torch.__version__} cuda {torch.version.cuda} available on {name}; torchvision {torchvision.__version__} "
      f"cuda nms ok; numpy {numpy.__version__} cv2 {cv2.__version__} scipy {scipy.__version__} sklearn {sklearn.__version__}")
EOF
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv

# 6 the unprivileged user for the team code
IDENT_USER=ident
id "$IDENT_USER" > /dev/null 2>&1 || sudo useradd --create-home --shell /usr/sbin/nologin "$IDENT_USER"
sudo chmod 700 "/home/$IDENT_USER"
if id -nG "$IDENT_USER" | grep -qwE 'sudo|admin|wheel|adm|docker|lxd|root'; then die "$IDENT_USER is in a privileged group: $(id -nG "$IDENT_USER")"; fi
sudo -n -l -U "$IDENT_USER" 2>&1 | grep -q 'is not allowed to run sudo' || die "$IDENT_USER may run sudo: $(sudo -n -l -U "$IDENT_USER" 2>&1)"
sudo chmod o+x "$HOME"  # traverse only, to the read-only inputs and the out dirs below it
chmod -R a+rX,go-w "$VENV"
if sudo -n -u "$IDENT_USER" -- test -w "$VENV/bin"; then die "$IDENT_USER can write the venv"; fi
sudo -n -u "$IDENT_USER" -- env HOME="/home/$IDENT_USER" "$PY" -I -B -c \
  "import torch; assert torch.cuda.is_available(); print('as $IDENT_USER: cuda on', torch.cuda.get_device_name(0))"
host=$(hostname)
grep -qw "$host" /etc/hosts || echo "127.0.1.1 $host" | sudo tee -a /etc/hosts > /dev/null
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
[ -z "$apps" ] || echo "WARNING: GPU compute processes still present (the team model waits for a free GPU): $apps"

# 7 env.txt
imds() {
  [ -n "$tok" ] && curl -fsS --max-time 3 -H "X-aws-ec2-metadata-token: $tok" "http://169.254.169.254/latest/meta-data/$1" 2> /dev/null || echo unknown
}
mkdir -p "$HOME/ident"
{
  set +e
  echo "date: $(date -Is)"
  echo "instance: $(imds instance-type) $(imds instance-id) ami $(imds ami-id) az $(imds placement/availability-zone)"
  echo "cpu: $(nproc) vCPU, $(lscpu | sed -n 's/^Model name: *//p'); ram: $(free -g | awk '/^Mem/ { print $2 }') GiB"
  echo "kernel: $(uname -r); os: $(. /etc/os-release && echo "$PRETTY_NAME"); uv: $(uv --version)"
  echo "max-hours guard: $(tr '\n' ' ' < /run/systemd/shutdown/scheduled 2> /dev/null)"
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  nvidia-smi | sed -n 's/.*\(CUDA Version: [0-9.]*\).*/\1/p'
  "$PY" -I -c "import sys, torch; print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
  ffprobe -version | head -n 1
  echo "--- pip freeze ($VENV)"
  uv pip freeze --python "$PY"
} > "$HOME/ident/env.txt" 2>&1
grep -q '^torch==2.12.1+cu132$' "$HOME/ident/env.txt" || die "env.txt has no pip freeze ($HOME/ident/env.txt)"
printf 'VENV=%q\nPY=%q\nIDENT_USER=%q\n' "$VENV" "$PY" "$IDENT_USER" > "$HOME/identifier.env"
echo "wrote $HOME/ident/env.txt and $HOME/identifier.env"
echo "setup OK (identifier)"
