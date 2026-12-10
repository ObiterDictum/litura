#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_ROOT="${OBITER_TRAIN_WORK_ROOT:-/ephemeral/obiter-redact-train}"
if [[ ! -d "/ephemeral" ]]; then
  WORK_ROOT="${OBITER_TRAIN_WORK_ROOT:-/tmp/obiter-redact-train}"
fi
VENV_DIR="${WORK_ROOT}/.venv"

mkdir -p "${WORK_ROOT}/cache/hf" "${WORK_ROOT}/cache/torch" "${WORK_ROOT}/runs"

export HF_HOME="${WORK_ROOT}/cache/hf"
export TORCH_HOME="${WORK_ROOT}/cache/torch"

echo "==> Checking GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "WARNING: nvidia-smi not found (CPU-only host)."
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
  echo "==> Creating Python virtualenv at ${VENV_DIR}"
  uv venv --python 3.11 "${VENV_DIR}" 2>/dev/null || uv venv "${VENV_DIR}"
else
  echo "==> Reusing existing Python virtualenv at ${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "==> Installing pinned training & ONNX export dependencies"
uv pip install --upgrade pip
uv pip install -r "${SCRIPT_DIR}/requirements.txt"

echo "==> Verifying environment"
python - <<'PY'
import onnx
import onnxruntime as ort
import torch
import transformers

print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} devices={torch.cuda.device_count()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)} bf16={torch.cuda.is_bf16_supported()}")
print(f"transformers={transformers.__version__} onnx={onnx.__version__} ort={ort.__version__}")
print(f"ort_providers={ort.get_available_providers()}")
PY

echo "==> Bootstrap complete. Activate with:"
echo "    source ${VENV_DIR}/bin/activate"
echo "    export HF_HOME=${HF_HOME} TORCH_HOME=${TORCH_HOME}"
