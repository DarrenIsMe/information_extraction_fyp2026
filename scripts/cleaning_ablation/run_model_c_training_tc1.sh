#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/cleaning_ablation_v1/llama3_1_8b_lora_sft_direct_json_clean_v1_response_only_full_1epoch.yaml"
RUNTIME_OUTPUT="outputs/cleaning_ablation_v1/models/model_c/runtime_environment.json"
cd "$PROJECT_DIR"
mkdir -p outputs/cleaning_ablation_v1/logs

export HF_HUB_OFFLINE=1

# Activate the research environment before launching.

python - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    print("ERROR: CUDA is unavailable; refusing to train on CPU.", file=sys.stderr)
    sys.exit(1)
print("CUDA device:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python scripts/data_cleaning/build_force_cleaning_ablation.py
python scripts/data_cleaning/build_force_membership_clean_ablation.py
python scripts/data_cleaning/build_force_text_clean_ablation.py
python scripts/cleaning_ablation/preflight_cleaning_ablation.py
python scripts/cleaning_ablation/frozen/train_lora_sft_ablation.py --verify-only
python scripts/cleaning_ablation/frozen/record_runtime_ablation.py --output "$RUNTIME_OUTPUT"
python scripts/cleaning_ablation/frozen/train_lora_sft_ablation.py --config "$CONFIG_PATH"

echo "MODEL C training completed at $(date)"
