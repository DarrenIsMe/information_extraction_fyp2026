#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p outputs/logs
mkdir -p outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_smoke

echo "Date: $(date)"
echo "Working directory: $(pwd)"

# Activate the research environment before launching.


echo "which python: $(which python)"
python - <<'PY'
import importlib.metadata as metadata
import sys

print("Python executable:", sys.executable)
print("Python version:", sys.version.replace("\n", " "))

for package in ["torch", "transformers", "trl", "peft", "bitsandbytes", "tokenizers"]:
    try:
        print(f"{package} version:", metadata.version(package))
    except metadata.PackageNotFoundError:
        print(f"{package} version: NOT INSTALLED")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARNING: nvidia-smi not found on PATH."
fi

python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available inside this job. Refusing to run Mistral LoRA smoke training on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python scripts/train_lora_sft.py \
  --config configs/mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_smoke.yaml

echo "Mistral-7B-Instruct-v0.3 LoRA-SFT smoke training job completed at $(date)"
