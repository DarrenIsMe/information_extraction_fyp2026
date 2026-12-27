#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p outputs/logs

echo "Date: $(date)"
echo "Working directory: $(pwd)"

# Activate the research environment before launching.


python -c "import sys; print('Python executable:', sys.executable)"
python -c "import torch; print('torch cuda available:', torch.cuda.is_available()); print('torch cuda device count:', torch.cuda.device_count()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available inside this job. Refusing to run verifier on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
PY

if [[ -e "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/qwen_verifier_v2_field_rubric/smoke10" ]]; then echo "Choose a fresh output directory." >&2; exit 1; fi
python scripts/run_qwen_verifier_v2_disagreements.py \
  --limit 10 \
  --no-resume \
  --output-dir outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/qwen_verifier_v2_field_rubric/smoke10 \
  --max_article_tokens 2500 \
  --max_input_tokens 4096

echo "Qwen verifier V2 smoke10 job completed at $(date)"
