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
    print("ERROR: CUDA is not available inside this job. Refusing to run HF prompt inference on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
PY

python scripts/predict_hf_prompt.py \
  --model_name Qwen/Qwen2.5-7B-Instruct \
  --output_dir outputs/qwen2_5_7b_prompt_baseline/full_validation_hf \
  --run_name qwen2_5_7b_instruct_hf_prompt_v5_validation_full \
  --max_samples 357 \
  --max_new_tokens 256 \
  --max_input_tokens 3072

echo "Qwen2.5-7B HF prompt full validation job completed at $(date)"
