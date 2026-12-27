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
    print("ERROR: CUDA is not available inside this job. Refusing to run Llama LoRA-SFT inference on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
PY

python scripts/predict_lora_sft.py \
  --base_model meta-llama/Llama-3.1-8B-Instruct \
  --adapter_path outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter \
  --output_dir outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_smoke1 \
  --run_name llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_smoke1 \
  --split validation \
  --max_samples 1 \
  --max_new_tokens 256 \
  --max_input_tokens 3072 \
  --debug \
  --no-resume

echo "Llama 3.1 8B LoRA-SFT smoke1 inference job completed at $(date)"
