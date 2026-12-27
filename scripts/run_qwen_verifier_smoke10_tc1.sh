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
python -c "import torch; print('torch cuda available:', torch.cuda.is_available()); print('torch cuda device count:', torch.cuda.device_count()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi
else
    echo "WARNING: nvidia-smi not found on PATH."
fi

python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available inside this job. Refusing to run verifier on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
PY

if [[ -e "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/qwen_verifier_v1_smoke10" ]]; then echo "Choose a fresh output directory." >&2; exit 1; fi
python scripts/run_qwen_verifier_disagreements.py \
  --limit 10 \
  --no-resume \
  --decision_mode score_labels \
  --output-dir outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/qwen_verifier_v1_smoke10 \
  --max_article_tokens 2500 \
  --max_input_tokens 4096

echo "Qwen verifier smoke10 job completed at $(date)"
