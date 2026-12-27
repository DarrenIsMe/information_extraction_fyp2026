#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="google/gemma-2-9b-it"
ADAPTER_PATH="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter"
TRAINING_SUMMARY="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_full_1epoch/run_summary.json"
PROCESSED_DEV_DIR="outputs/gemma2_9b_it_lora_sft_eval/sft_dev_inference_inputs"
OUTPUT_DIR="outputs/gemma2_9b_it_lora_sft_eval/direct_json_v2_response_only_full_1epoch_sft_dev"
RUN_NAME="gemma2_9b_it_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$PROCESSED_DEV_DIR" "$OUTPUT_DIR"

# Activate the research environment before launching.

export BASE_MODEL ADAPTER_PATH TRAINING_SUMMARY PROCESSED_DEV_DIR OUTPUT_DIR RUN_NAME

python - <<'PY'
import importlib.metadata
import json
import os
from pathlib import Path

import torch

adapter = Path(os.environ["ADAPTER_PATH"])
summary_path = Path(os.environ["TRAINING_SUMMARY"])
if not (adapter / "adapter_config.json").is_file() or not summary_path.is_file():
    raise SystemExit("ERROR: completed full Gemma adapter/run summary is required")
summary = json.loads(summary_path.read_text(encoding="utf-8"))
if not (
    summary.get("model_name") == "google/gemma-2-9b-it"
    and summary.get("actual_train_rows_used") == 2855
    and summary.get("actual_dev_rows_used") == 317
    and summary.get("seed") == 42
    and summary.get("completion_collator_loss_used") is True
    and summary.get("full_conversation_loss_used") is False
):
    raise SystemExit(f"ERROR: full Gemma training summary failed validation: {summary}")
versions = {name: importlib.metadata.version(name) for name in ("transformers", "peft", "torch")}
if versions["transformers"] != "4.46.3" or versions["peft"] != "0.13.2" or not versions["torch"].startswith("2.4.1"):
    raise SystemExit(f"ERROR: unexpected inference environment: {versions}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing Gemma inference on CPU")
properties = torch.cuda.get_device_properties(0)
if "V100" not in properties.name or properties.total_memory / 1024**3 < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name}")
print(f"Gemma SFT-dev inference preflight passed: {versions}, GPU={properties.name}")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/prepare_sft_dev_inference_data.py \
  --source data/sft/direct_json_v2/dev_chat.jsonl \
  --output_dir "$PROCESSED_DEV_DIR"

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --processed_dir "$PROCESSED_DEV_DIR" \
  --max_new_tokens 256 \
  --max_input_tokens 3072 \
  --missing_value N/A

python scripts/summarize_joint_7field_metrics.py \
  --evaluation_csv "$OUTPUT_DIR/${RUN_NAME}_evaluation.csv" \
  --output_json "$OUTPUT_DIR/task1_task2_metric_summary.json" \
  --output_csv "$OUTPUT_DIR/task1_task2_metric_summary.csv"

python - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

from src.evaluate import EVAL_FIELDS

output = Path(os.environ["OUTPUT_DIR"])
run_name = os.environ["RUN_NAME"]
paths = {
    "predictions": output / f"{run_name}_predictions.csv",
    "per_field_evaluation": output / f"{run_name}_evaluation.csv",
    "per_sample_evaluation": output / f"{run_name}_per_sample_evaluation.csv",
    "evaluation_summary": output / f"{run_name}_evaluation_summary.csv",
    "run_summary": output / "run_summary.json",
    "task_summary": output / "task1_task2_metric_summary.json",
}
missing = [str(path) for path in paths.values() if not path.is_file()]
if missing:
    raise SystemExit("ERROR: missing Gemma SFT-dev artifacts: " + ", ".join(missing))
predictions = pd.read_csv(paths["predictions"], dtype=str, keep_default_na=False)
if len(predictions) != 317 or predictions["docid"].nunique() != 317:
    raise SystemExit("ERROR: Gemma SFT-dev predictions do not cover 317 unique examples")
evaluation = pd.read_csv(paths["per_field_evaluation"])
if evaluation["field"].tolist() != EVAL_FIELDS:
    raise SystemExit("ERROR: Gemma SFT-dev evaluation does not contain the seven ordered fields")
summary = json.loads(paths["run_summary"].read_text(encoding="utf-8"))
if not (
    summary.get("base_model") == "google/gemma-2-9b-it"
    and summary.get("n_selected_rows") == 317
    and summary.get("processed_dir") == os.environ["PROCESSED_DEV_DIR"]
    and summary.get("do_sample") is False
    and summary.get("max_new_tokens") == 256
    and summary.get("max_input_tokens") == 3072
    and summary.get("output_schema") == "joint_7field"
    and summary.get("fewshot_example_count") == 0
):
    raise SystemExit(f"ERROR: Gemma SFT-dev run controls differ from the approved setup: {summary}")
result = {
    "status": "PASS",
    "dataset": "data/sft/direct_json_v2/dev_chat.jsonl",
    "official_validation_used": False,
    "n_examples": 317,
    "parse_success_count": summary.get("parse_success_count"),
    "schema_success_count": summary.get("schema_success_count"),
    "do_sample": False,
    "max_new_tokens": 256,
    "max_input_tokens": 3072,
    "output_schema": "joint_7field",
    "artifacts": {name: str(path) for name, path in paths.items()},
}
(output / "sft_dev_completion_validation.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(result, indent=2, ensure_ascii=False))
print("SUCCESS: Gemma predictions/evaluation cover all 317 fixed SFT-dev examples.")
PY
