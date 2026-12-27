#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_2epoch/final_adapter"
OUTPUT_DIR="outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_2epoch_maxnew256"
RUN_NAME="llama3_1_8b_lora_sft_direct_json_v2_response_only_full_2epoch_validation_full"
OFFICIAL_VALIDATION="data/processed/force_2025/validation.csv"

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

export ADAPTER_PATH OUTPUT_DIR RUN_NAME OFFICIAL_VALIDATION

python - <<'PY'
import os
import sys
from pathlib import Path

import pandas as pd
import torch

adapter_path = Path(os.environ["ADAPTER_PATH"])
output_dir = Path(os.environ["OUTPUT_DIR"])
validation_path = Path(os.environ["OFFICIAL_VALIDATION"])

if not torch.cuda.is_available():
    print(
        "ERROR: CUDA is not available inside this job. "
        "Refusing to run Llama LoRA-SFT inference on CPU.",
        file=sys.stderr,
    )
    sys.exit(1)

required_adapter_files = [adapter_path / "adapter_config.json"]
missing_adapter_files = [str(path) for path in required_adapter_files if not path.is_file()]
if not any(
    (adapter_path / name).is_file()
    for name in ("adapter_model.safetensors", "adapter_model.bin")
):
    missing_adapter_files.append(
        str(adapter_path / "adapter_model.safetensors|adapter_model.bin")
    )
if missing_adapter_files:
    raise SystemExit(
        "ERROR: two-epoch final adapter is incomplete: " + ", ".join(missing_adapter_files)
    )

if not validation_path.is_file():
    raise SystemExit(f"ERROR: official validation file is missing: {validation_path}")

validation = pd.read_csv(validation_path, dtype=str, keep_default_na=False)
expected_columns = [
    "docid",
    "text",
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
missing_columns = [column for column in expected_columns if column not in validation.columns]
if missing_columns:
    raise SystemExit(
        f"ERROR: official validation is missing columns: {missing_columns}"
    )
if len(validation) != 357 or validation["docid"].nunique() != 357:
    raise SystemExit(
        "ERROR: expected 357 official validation rows and unique docids; "
        f"found rows={len(validation)}, unique_docids={validation['docid'].nunique()}."
    )

baseline_output = Path(
    "outputs/llama3_1_8b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_maxnew256"
)
if output_dir == baseline_output or baseline_output in output_dir.parents:
    raise SystemExit("ERROR: two-epoch output overlaps the one-epoch result directory.")

print("Preflight passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
print("Adapter:", adapter_path)
print("Official validation rows: 357")
print("Output directory:", output_dir)
PY

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --max_new_tokens 256 \
  --max_input_tokens 3072

PREDICTION_FILE="$OUTPUT_DIR/${RUN_NAME}_predictions.csv"
TWO_EPOCH_EVALUATION="$OUTPUT_DIR/${RUN_NAME}_evaluation.csv"
TWO_EPOCH_SUMMARY="$OUTPUT_DIR/${RUN_NAME}_evaluation_summary.csv"

export PREDICTION_FILE TWO_EPOCH_EVALUATION TWO_EPOCH_SUMMARY
python - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

prediction_path = Path(os.environ["PREDICTION_FILE"])
summary_path = Path(os.environ["TWO_EPOCH_SUMMARY"])
run_summary_path = Path(os.environ["OUTPUT_DIR"]) / "run_summary.json"

predictions = pd.read_csv(prediction_path, dtype=str, keep_default_na=False)
if len(predictions) != 357 or predictions["docid"].nunique() != 357:
    raise SystemExit(
        "ERROR: prediction output is not the complete official validation set: "
        f"rows={len(predictions)}, unique_docids={predictions['docid'].nunique()}."
    )

summary = pd.read_csv(summary_path, keep_default_na=False).iloc[0]
if int(summary["n_gold_examples"]) != 357 or int(summary["n_evaluated_examples"]) != 357:
    raise SystemExit("ERROR: evaluator did not score all 357 official validation rows.")

with run_summary_path.open("r", encoding="utf-8") as handle:
    run_summary = json.load(handle)
if run_summary["adapter_path"] != os.environ["ADAPTER_PATH"]:
    raise SystemExit("ERROR: run summary adapter path differs from the two-epoch adapter.")
if run_summary["split"] != "validation" or run_summary["max_samples"] is not None:
    raise SystemExit("ERROR: run summary does not describe the full validation split.")

print("Verified complete 357-example official validation prediction and evaluation.")
PY

BASELINE_EVALUATION=""
BASELINE_SUMMARY=""

LEGACY_BASELINE_DIR="outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256"
LEGACY_BASELINE_RUN="lora_sft_direct_json_v2_response_only_full_1epoch_validation"
CANONICAL_BASELINE_DIR="outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256"
CANONICAL_BASELINE_RUN="llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full"

if [ -f "$LEGACY_BASELINE_DIR/${LEGACY_BASELINE_RUN}_evaluation.csv" ] && \
   [ -f "$LEGACY_BASELINE_DIR/${LEGACY_BASELINE_RUN}_evaluation_summary.csv" ]; then
  BASELINE_EVALUATION="$LEGACY_BASELINE_DIR/${LEGACY_BASELINE_RUN}_evaluation.csv"
  BASELINE_SUMMARY="$LEGACY_BASELINE_DIR/${LEGACY_BASELINE_RUN}_evaluation_summary.csv"
elif [ -f "$CANONICAL_BASELINE_DIR/${CANONICAL_BASELINE_RUN}_evaluation.csv" ] && \
     [ -f "$CANONICAL_BASELINE_DIR/${CANONICAL_BASELINE_RUN}_evaluation_summary.csv" ]; then
  BASELINE_EVALUATION="$CANONICAL_BASELINE_DIR/${CANONICAL_BASELINE_RUN}_evaluation.csv"
  BASELINE_SUMMARY="$CANONICAL_BASELINE_DIR/${CANONICAL_BASELINE_RUN}_evaluation_summary.csv"
fi

SUMMARY_COMMAND=(
  python scripts/summarize_llama_epoch_validation_comparison.py
  --two_epoch_evaluation "$TWO_EPOCH_EVALUATION"
  --two_epoch_summary "$TWO_EPOCH_SUMMARY"
  --output_dir "$OUTPUT_DIR"
)

if [ -n "$BASELINE_EVALUATION" ]; then
  echo "One-epoch comparison baseline: $BASELINE_EVALUATION"
  SUMMARY_COMMAND+=(
    --one_epoch_evaluation "$BASELINE_EVALUATION"
    --one_epoch_summary "$BASELINE_SUMMARY"
  )
else
  echo "WARNING: approved one-epoch metrics files were not found on this TC1 checkout." >&2
  echo "The two-epoch Task 1 and Task 2 summaries will still be saved." >&2
fi

"${SUMMARY_COMMAND[@]}"

echo "Llama 3.1 8B two-epoch LoRA-SFT full validation inference job completed at $(date)"
