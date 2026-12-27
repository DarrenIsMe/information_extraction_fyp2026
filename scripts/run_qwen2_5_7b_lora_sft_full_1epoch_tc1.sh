#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p outputs/logs

echo "Date: $(date)"
echo "Working directory: $(pwd)"

# Activate the research environment before launching.


echo "which python: $(which python)"
python -c "import sys; print('Python executable:', sys.executable)"
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARNING: nvidia-smi not found on PATH."
fi

python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available inside this job. Refusing to run Qwen LoRA full training on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python scripts/train_lora_sft.py \
  --config configs/qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml

echo "Qwen2.5-7B LoRA-SFT full 1-epoch training job completed at $(date)"
