#!/usr/bin/env bash
# From-scratch environment bootstrap for ReHAM_Robolab.
#
# Usage:
#   ./scripts/setup_env.sh                    # Full GPU setup: RoboLab (isaac60 / Py3.12) + SAM 3.1 + weights
#   ./scripts/setup_env.sh --stack isaac51    # Use RoboLab Isaac Sim 5.1 (Python 3.11) instead of isaac60
#   ./scripts/setup_env.sh --stack isaac50    # Use RoboLab Isaac Sim 5.0 (Python 3.11)
#   ./scripts/setup_env.sh --skip-sam3-weights # Full setup without downloading the 3.3 GB SAM 3.1 checkpoint yet
#   ./scripts/setup_env.sh --weights-only     # Only download artifacts/models/sam3.1_multiplex.pt into an existing env
#   ./scripts/setup_env.sh --cpu-only         # Lightweight CPU-only venv for offline unit tests (no Isaac Sim / GPU)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ROBOLAB_REPO="https://github.com/NVlabs/RoboLab.git"
ROBOLAB_COMMIT="dc3383888b7279b4256312268a35a5f9046c44d3"
SAM3_REPO="https://github.com/facebookresearch/sam3.git"
SAM3_COMMIT="f1647e8d0c1d280991f4d1b7d974c2704537fe66"
SAM3_HF_REPO="facebook/sam3.1"
SAM3_HF_FILE="sam3.1_multiplex.pt"

STACK="isaac60"
CPU_ONLY=0
WEIGHTS_ONLY=0
SKIP_WEIGHTS=0

usage() {
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stack)
      STACK="${2:?--stack requires one of: isaac60, isaac51, isaac50}"
      shift 2
      ;;
    --cpu-only)
      CPU_ONLY=1
      shift
      ;;
    --weights-only)
      WEIGHTS_ONLY=1
      shift
      ;;
    --skip-sam3-weights)
      SKIP_WEIGHTS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$STACK" in
  isaac60) PY_VER="3.12" ;;
  isaac51|isaac50) PY_VER="3.11" ;;
  *)
    echo "Unsupported --stack '$STACK'. Expected one of: isaac60, isaac51, isaac50." >&2
    exit 2
    ;;
esac

log() {
  printf '\n[setup] %s\n' "$*"
}

require_cmd() {
  local cmd="$1"
  local hint="$2"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: '$cmd' is required. $hint" >&2
    exit 1
  fi
}

download_sam3_weights() {
  local venv_py="$1"
  local ckpt_path="${REHAM_SAM3_CHECKPOINT:-$ROOT/artifacts/models/$SAM3_HF_FILE}"
  local ckpt_dir
  ckpt_dir="$(dirname "$ckpt_path")"
  mkdir -p "$ckpt_dir"

  if [[ -f "$ckpt_path" ]] && [[ "$(stat -c%s "$ckpt_path" 2>/dev/null || stat -f%z "$ckpt_path")" -gt 1000000000 ]]; then
    log "SAM 3.1 checkpoint already present: $ckpt_path"
    return 0
  fi

  log "Downloading $SAM3_HF_FILE from Hugging Face ($SAM3_HF_REPO) -> $ckpt_path"
  if "$venv_py" - "$SAM3_HF_REPO" "$SAM3_HF_FILE" "$ckpt_path" <<'PY'
import os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo_id, filename, dst = sys.argv[1], sys.argv[2], Path(sys.argv[3])
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
try:
    cached = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
except Exception as exc:
    print(f"Download failed: {exc}", file=sys.stderr)
    sys.exit(42)
dst.parent.mkdir(parents=True, exist_ok=True)
if Path(cached).resolve() != dst.resolve():
    shutil.copy2(cached, dst)
print(f"Saved checkpoint to {dst} ({dst.stat().st_size / 1e9:.2f} GB)")
PY
  then
    return 0
  else
    cat >&2 <<EOF

[setup] Could not download $SAM3_HF_REPO/$SAM3_HF_FILE automatically (Hugging Face repo may require gated access).
To finish downloading the SAM 3.1 checkpoint:
  1. Request access at: https://huggingface.co/$SAM3_HF_REPO
  2. Log in or export a token:
       export HF_TOKEN="hf_..."
     (or: $ROOT/.venv/bin/hf auth login)
  3. Re-run:
       ./scripts/setup_env.sh --weights-only

EOF
    return 1
  fi
}

# ------------------------------------------------------------------ weights-only
if [[ "$WEIGHTS_ONLY" -eq 1 ]]; then
  VENV_PY="$ROOT/.venv/bin/python"
  if [[ ! -x "$VENV_PY" ]]; then
    echo "ERROR: $VENV_PY not found. Run ./scripts/setup_env.sh first." >&2
    exit 1
  fi
  download_sam3_weights "$VENV_PY"
  "$VENV_PY" "$ROOT/scripts/check_setup.py" --skip-auth
  exit 0
fi

# ---------------------------------------------------------------------- cpu-only
if [[ "$CPU_ONLY" -eq 1 ]]; then
  log "Setting up lightweight CPU-only environment for offline unit tests"
  VENV_DIR="$ROOT/.venv"
  if [[ -L "$VENV_DIR" ]]; then
    echo "ERROR: $VENV_DIR is currently a symlink -> $(readlink "$VENV_DIR"). Remove it before creating a standalone CPU venv." >&2
    exit 1
  fi
  if command -v uv >/dev/null 2>&1; then
    uv venv --python ">=3.10" "$VENV_DIR"
    if [[ "$(uname -s)" == "Linux" ]]; then
      uv pip install --python "$VENV_DIR/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
    fi
    uv pip install --python "$VENV_DIR/bin/python" -e "$ROOT[dev]"
  else
    require_cmd python3 "Install Python 3.10+ or uv (https://docs.astral.sh/uv/getting-started/installation/)."
    python3 -m venv "$VENV_DIR"
    "$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel
    if [[ "$(uname -s)" == "Linux" ]]; then
      "$VENV_DIR/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    fi
    "$VENV_DIR/bin/python" -m pip install -e "$ROOT[dev]"
  fi
  log "Verifying CPU-only installation"
  CUDA_VISIBLE_DEVICES='' "$VENV_DIR/bin/python" "$ROOT/scripts/check_setup.py" --cpu-only
  echo
  echo "CPU-only setup complete. Run offline tests with:"
  echo "  CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q"
  exit 0
fi

# ------------------------------------------------------------ full GPU / RoboLab
log "Checking system prerequisites for full RoboLab ($STACK, Python $PY_VER) + SAM 3.1 setup"
require_cmd git "Install git via your OS package manager."
require_cmd git-lfs "Install git-lfs (e.g. 'sudo apt install git-lfs') — RoboLab USD/scene assets are stored in Git LFS."
require_cmd uv "Install uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "WARNING: 'ffmpeg' not found on PATH. RoboLab needs ffmpeg for episode video recording (e.g. 'sudo apt install ffmpeg')." >&2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: 'nvidia-smi' not found. Live Isaac Sim / RoboLab evaluation requires an NVIDIA GPU and driver." >&2
fi

git lfs install >/dev/null

mkdir -p "$ROOT/third_party" "$ROOT/artifacts/models"

ROBOLAB_DIR="$ROOT/third_party/RoboLab"
if [[ -L "$ROBOLAB_DIR" ]]; then
  echo "ERROR: $ROBOLAB_DIR is a symlink -> $(readlink "$ROBOLAB_DIR"). Remove it first for a clean from-scratch checkout." >&2
  exit 1
fi
if [[ ! -d "$ROBOLAB_DIR/.git" ]]; then
  log "Cloning NVlabs/RoboLab into third_party/RoboLab (this pulls Git LFS robot/scene assets)"
  git clone "$ROBOLAB_REPO" "$ROBOLAB_DIR"
else
  log "Found existing checkout at third_party/RoboLab; ensuring pinned commit $ROBOLAB_COMMIT"
fi
git -C "$ROBOLAB_DIR" fetch --tags origin >/dev/null 2>&1 || true
git -C "$ROBOLAB_DIR" checkout "$ROBOLAB_COMMIT"
git -C "$ROBOLAB_DIR" lfs pull

USD_PROBE="$ROBOLAB_DIR/assets/robots/franka_robotiq_2f_85_flattened.usd"
if [[ ! -f "$USD_PROBE" ]] || [[ "$(stat -c%s "$USD_PROBE" 2>/dev/null || stat -f%z "$USD_PROBE")" -lt 1000000 ]]; then
  echo "ERROR: RoboLab Git LFS asset $USD_PROBE looks incomplete (LFS pointer?). Run 'git -C third_party/RoboLab lfs pull'." >&2
  exit 1
fi

log "Installing RoboLab + Isaac Sim / Isaac Lab environment ($STACK, Python $PY_VER)"
(
  cd "$ROBOLAB_DIR"
  uv sync --python "$PY_VER" --extra "$STACK"
)

if [[ -L "$ROOT/.venv" || ! -e "$ROOT/.venv" ]]; then
  ln -sfn "third_party/RoboLab/.venv" "$ROOT/.venv"
else
  echo "ERROR: $ROOT/.venv already exists as a directory (not a symlink to third_party/RoboLab/.venv). Remove or rename it and re-run." >&2
  exit 1
fi
VENV_PY="$ROOT/.venv/bin/python"

SAM3_DIR="$ROOT/third_party/sam3"
if [[ ! -d "$SAM3_DIR/.git" ]]; then
  log "Cloning facebookresearch/sam3 into third_party/sam3"
  git clone "$SAM3_REPO" "$SAM3_DIR"
else
  log "Found existing checkout at third_party/sam3; ensuring pinned commit $SAM3_COMMIT"
fi
git -C "$SAM3_DIR" fetch --tags origin >/dev/null 2>&1 || true
git -C "$SAM3_DIR" checkout "$SAM3_COMMIT"

log "Installing ReHAM_Robolab and SAM 3.1 dependencies while preserving RoboLab's pinned torch/numpy/setuptools"
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
"$VENV_PY" - >"$CONSTRAINTS" <<'PY'
import importlib.metadata as m
for pkg in ("torch", "torchvision", "numpy", "setuptools"):
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
PY

uv pip install --python "$VENV_PY" -c "$CONSTRAINTS" \
  "timm>=1.0.17" "ftfy==6.1.1" "regex" "iopath>=0.1.10" \
  "einops" "pycocotools" "psutil" "huggingface-hub" \
  "trimesh" "rtree" "PyJWT[crypto]" "pytest"

# Install sam3 and reham-robolab with --no-deps so sam3's legacy `numpy<2`
# pin cannot downgrade Isaac Sim's numpy or torch stack.
uv pip install --python "$VENV_PY" --no-deps -e "$SAM3_DIR" -e "$ROOT"

WEIGHTS_OK=1
if [[ "$SKIP_WEIGHTS" -eq 0 ]]; then
  if ! download_sam3_weights "$VENV_PY"; then
    WEIGHTS_OK=0
  fi
fi

log "Running environment verification"
"$VENV_PY" "$ROOT/scripts/check_setup.py" --skip-auth || true

cat <<'EOF'

Next steps:
  1. Configure OpenAI Responses API authentication:
       export OPENAI_API_KEY="sk-..."
     (Or authorize via ChatGPT subscription: .venv/bin/python scripts/chatgpt_login.py login)
  2. Re-run full verification (including auth):
       .venv/bin/python scripts/check_setup.py
  3. Run offline CPU unit tests:
       CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q
  4. Run a 1-task live smoke evaluation (pass --model <id> if gpt-6.2-astra is unavailable on your account):
       .venv/bin/python scripts/launch_robolab_eval.py \
         --mode full --gpus 0 --num-runs 1 --seed 0 --task BananaInBowlTask \
         --output-folder-name "$PWD/runs/smoke_banana"
EOF

if [[ "$WEIGHTS_OK" -eq 0 ]]; then
  exit 1
fi
