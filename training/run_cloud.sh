#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Prefer persistent container venv if present, else active python3
if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif [[ -x "/home/spark/.venv/bin/python" ]]; then
  PY="/home/spark/.venv/bin/python"
else
  PY="$(command -v python3)"
fi

# Include persisted Rust toolchain if present
if [[ -d "$HOME/.cargo/bin" ]]; then
  export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
  export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
  export PATH="$CARGO_HOME/bin:$PATH"
fi

# Build fliptoons_py wheel via maturin if not yet importable
if ! "$PY" -c "import fliptoons_py" >/dev/null 2>&1; then
  echo "[run_cloud] fliptoons_py not found; building release wheel via maturin..."
  if ! "$PY" -m pip show maturin >/dev/null 2>&1; then
    "$PY" -m pip install -q maturin numpy
  fi
  (
    cd "$REPO_ROOT/crates/fliptoons-py"
    PYO3_PYTHON="$PY" "$PY" -m maturin develop --release
  )
fi

# Auto-detect hardware profile (CUDA GPU vs CPU)
HW_INFO="$("$PY" - << 'EOF'
import os, torch
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    print(f"cuda|{name}|{os.cpu_count() or 4}")
else:
    print(f"cpu|cpu|{os.cpu_count() or 4}")
EOF
)"
IFS='|' read -r DEVICE GPU_NAME CPU_CORES <<< "$HW_INFO"

if [[ "$DEVICE" == "cuda" ]]; then
  if [[ "$GPU_NAME" == *"L4"* || "$GPU_NAME" == *"A100"* ]]; then
    DEFAULT_ENVS=512
    DEFAULT_STEPS=128
    DEFAULT_MB=4096
    DEFAULT_TOTAL=50000000
  else
    # Kaggle T4 / mid-tier GPU
    DEFAULT_ENVS=256
    DEFAULT_STEPS=128
    DEFAULT_MB=2048
    DEFAULT_TOTAL=20000000
  fi
else
  # Local CPU (e.g., i5-12600K or container)
  DEFAULT_ENVS=128
  DEFAULT_STEPS=64
  DEFAULT_MB=1024
  DEFAULT_TOTAL=5000000
fi

SAVE_DIR="${SAVE_DIR:-.scratch/runs/v2_ppo}"
echo "[run_cloud] device=$DEVICE ($GPU_NAME, ${CPU_CORES} CPUs) envs=$DEFAULT_ENVS steps=$DEFAULT_STEPS mb=$DEFAULT_MB save_dir=$SAVE_DIR"

exec env PYTHONPATH="$REPO_ROOT" "$PY" -m training.train_ppo \
  --device "$DEVICE" \
  --num-envs "$DEFAULT_ENVS" \
  --num-steps "$DEFAULT_STEPS" \
  --minibatch-size "$DEFAULT_MB" \
  --total-steps "$DEFAULT_TOTAL" \
  --save-dir "$SAVE_DIR" \
  --resume auto \
  "$@"
