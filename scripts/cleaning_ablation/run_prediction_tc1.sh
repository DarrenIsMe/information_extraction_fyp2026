#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
cd "$PROJECT_DIR"
mkdir -p outputs/cleaning_ablation_v1/logs

CONDITION="${CONDITION:?Set CONDITION to C0, C1, C2, C3, M0, M2, T0, or T2}"
MODEL_O_NEW_ADAPTER="outputs/cleaning_ablation_v1/models/model_o_new/final_adapter"
MODEL_C_ADAPTER="outputs/cleaning_ablation_v1/models/model_c/final_adapter"
MODEL_M_ADAPTER="outputs/cleaning_ablation_v1/models/model_m/final_adapter"
MODEL_T_ADAPTER="outputs/cleaning_ablation_v1/models/model_t/final_adapter"

case "$CONDITION" in
  C0) ADAPTER="$MODEL_O_NEW_ADAPTER"; PROCESSED_DIR="data/processed/force_2025" ;;
  C1) ADAPTER="$MODEL_C_ADAPTER"; PROCESSED_DIR="data/processed/force_2025" ;;
  C2) ADAPTER="$MODEL_O_NEW_ADAPTER"; PROCESSED_DIR="data/processed_clean/force_v1" ;;
  C3) ADAPTER="$MODEL_C_ADAPTER"; PROCESSED_DIR="data/processed_clean/force_v1" ;;
  M0) ADAPTER="$MODEL_M_ADAPTER"; PROCESSED_DIR="data/processed/force_2025" ;;
  M2) ADAPTER="$MODEL_M_ADAPTER"; PROCESSED_DIR="data/processed_clean/force_v1" ;;
  T0) ADAPTER="$MODEL_T_ADAPTER"; PROCESSED_DIR="data/processed/force_2025" ;;
  T2) ADAPTER="$MODEL_T_ADAPTER"; PROCESSED_DIR="data/processed_clean/force_v1" ;;
  *) echo "ERROR: CONDITION must be C0, C1, C2, C3, M0, M2, T0, or T2." >&2; exit 2 ;;
esac

if [ ! -f "$ADAPTER/adapter_config.json" ]; then
  echo "ERROR: Required adapter is missing: $ADAPTER" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1

# Activate the research environment before launching.

python - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    print("ERROR: CUDA is unavailable; refusing to run Llama inference on CPU.", file=sys.stderr)
    sys.exit(1)
PY

python scripts/cleaning_ablation/frozen/predict_lora_sft_ablation.py --verify-only
python scripts/cleaning_ablation/frozen/record_runtime_ablation.py \
  --output "outputs/cleaning_ablation_v1/predictions/$CONDITION/runtime_environment.json"
python scripts/cleaning_ablation/frozen/predict_lora_sft_ablation.py \
  --base_model meta-llama/Llama-3.1-8B-Instruct \
  --adapter_path "$ADAPTER" \
  --output_dir "outputs/cleaning_ablation_v1/predictions/$CONDITION" \
  --run_name "cleaning_ablation_v1_$CONDITION" \
  --split validation \
  --processed_dir "$PROCESSED_DIR" \
  --max_new_tokens 256 \
  --max_input_tokens 3072

echo "$CONDITION prediction and fixed evaluation completed at $(date)"
