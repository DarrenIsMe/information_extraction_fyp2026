#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="google/gemma-2-9b-it"
ADAPTER_PATH="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter"
TRAINING_SUMMARY="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_full_1epoch/run_summary.json"
OUTPUT_DIR="outputs/gemma2_9b_it_lora_sft_eval/direct_json_v2_response_only_full_1epoch_official_validation"
RUN_NAME="gemma2_9b_it_lora_sft_direct_json_v2_response_only_full_1epoch_official_validation"

cd "$PROJECT_DIR"
mkdir -p outputs/logs

if [[ -e "$OUTPUT_DIR" || -L "$OUTPUT_DIR" ]]; then
  echo "ERROR: refusing to overwrite existing output path: $OUTPUT_DIR" >&2
  exit 1
fi

# Activate the research environment before launching.

export ADAPTER_PATH BASE_MODEL OUTPUT_DIR RUN_NAME TRAINING_SUMMARY

python - <<'PY'
import importlib.metadata
import json
import os
from pathlib import Path

import torch

from src.data_loader import load_processed_data


base_model = os.environ["BASE_MODEL"]
adapter = Path(os.environ["ADAPTER_PATH"])
training_summary_path = Path(os.environ["TRAINING_SUMMARY"])
output_dir = Path(os.environ["OUTPUT_DIR"])

if output_dir.exists() or output_dir.is_symlink():
    raise SystemExit(f"ERROR: refusing to overwrite existing output path: {output_dir}")
if not adapter.is_dir():
    raise SystemExit(f"ERROR: Gemma final adapter directory is missing: {adapter}")
required_adapter_files = [adapter / "adapter_config.json"]
if not any(
    (adapter / filename).is_file()
    for filename in ("adapter_model.safetensors", "adapter_model.bin")
):
    required_adapter_files.append(adapter / "adapter_model.safetensors|adapter_model.bin")
missing_adapter_files = [str(path) for path in required_adapter_files if not path.is_file()]
if missing_adapter_files:
    raise SystemExit(
        "ERROR: Gemma final adapter is incomplete: " + ", ".join(missing_adapter_files)
    )
if not training_summary_path.is_file():
    raise SystemExit(f"ERROR: Gemma training summary is missing: {training_summary_path}")

training_summary = json.loads(training_summary_path.read_text(encoding="utf-8"))
expected_training_controls = {
    "model_name": base_model,
    "actual_train_rows_used": 2855,
    "actual_dev_rows_used": 317,
    "seed": 42,
    "completion_collator_loss_used": True,
    "full_conversation_loss_used": False,
}
training_mismatches = {
    key: {"actual": training_summary.get(key), "expected": expected}
    for key, expected in expected_training_controls.items()
    if training_summary.get(key) != expected
}
if training_mismatches:
    raise SystemExit(
        "ERROR: Gemma training summary failed validation: "
        + json.dumps(training_mismatches, ensure_ascii=False)
    )

versions = {
    package: importlib.metadata.version(package)
    for package in ("transformers", "peft", "torch")
}
if versions["transformers"] != "4.46.3":
    raise SystemExit(
        f"ERROR: expected transformers==4.46.3, found {versions['transformers']}"
    )
if versions["peft"] != "0.13.2":
    raise SystemExit(f"ERROR: expected peft==0.13.2, found {versions['peft']}")
if not versions["torch"].startswith("2.4.1"):
    raise SystemExit(f"ERROR: expected torch 2.4.1.x, found {versions['torch']}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing Gemma inference on CPU")
properties = torch.cuda.get_device_properties(0)
gpu_memory_gib = properties.total_memory / 1024**3
if "V100" not in properties.name or gpu_memory_gib < 30:
    raise SystemExit(
        f"ERROR: expected a roughly 32 GB V100, found "
        f"{properties.name} with {gpu_memory_gib:.2f} GiB"
    )

_, validation, _ = load_processed_data(None)
validation_docids = validation["docid"].astype(str)
if len(validation) != 357 or validation_docids.nunique() != 357:
    raise SystemExit(
        "ERROR: load_processed_data(None) did not return 357 unique validation rows: "
        f"rows={len(validation)}, unique_docids={validation_docids.nunique()}"
    )
if validation_docids.duplicated().any():
    duplicates = validation_docids[validation_docids.duplicated(keep=False)].tolist()
    raise SystemExit(f"ERROR: duplicate official-validation docids: {duplicates[:20]}")

print("Gemma official-validation preflight passed.")
print("Environment versions:", versions)
print(f"GPU: {properties.name} ({gpu_memory_gib:.2f} GiB)")
print("Base model:", base_model)
print("Adapter:", adapter)
print("Official validation rows: 357")
print("processed_dir: None")
print("Output directory:", output_dir)
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --max_new_tokens 256 \
  --max_input_tokens 3072 \
  --output_schema joint_7field \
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


output_dir = Path(os.environ["OUTPUT_DIR"])
run_name = os.environ["RUN_NAME"]
paths = {
    "predictions": output_dir / f"{run_name}_predictions.csv",
    "evaluation": output_dir / f"{run_name}_evaluation.csv",
    "per_sample_evaluation": output_dir / f"{run_name}_per_sample_evaluation.csv",
    "evaluation_summary": output_dir / f"{run_name}_evaluation_summary.csv",
    "run_summary": output_dir / "run_summary.json",
    "task_summary_json": output_dir / "task1_task2_metric_summary.json",
    "task_summary_csv": output_dir / "task1_task2_metric_summary.csv",
}
missing = [str(path) for path in paths.values() if not path.is_file()]
if missing:
    raise SystemExit("ERROR: missing Gemma official-validation artifacts: " + ", ".join(missing))

predictions = pd.read_csv(paths["predictions"], dtype=str, keep_default_na=False)
if "docid" not in predictions.columns:
    raise SystemExit("ERROR: Gemma prediction CSV has no docid column")
prediction_docids = predictions["docid"].astype(str)
if len(predictions) != 357 or prediction_docids.nunique() != 357:
    raise SystemExit(
        "ERROR: prediction output does not cover 357 unique official-validation rows: "
        f"rows={len(predictions)}, unique_docids={prediction_docids.nunique()}"
    )

evaluation = pd.read_csv(paths["evaluation"], keep_default_na=False)
if evaluation["field"].tolist() != EVAL_FIELDS:
    raise SystemExit(
        "ERROR: evaluation does not contain the seven ordered FORCE fields: "
        f"{evaluation['field'].tolist()}"
    )
evaluation_summary = pd.read_csv(paths["evaluation_summary"], keep_default_na=False)
if len(evaluation_summary) != 1:
    raise SystemExit("ERROR: evaluation summary must contain exactly one row")

run_summary = json.loads(paths["run_summary"].read_text(encoding="utf-8"))
expected_run_controls = {
    "run_name": os.environ["RUN_NAME"],
    "base_model": "google/gemma-2-9b-it",
    "adapter_path": os.environ["ADAPTER_PATH"],
    "split": "validation",
    "processed_dir": None,
    "n_selected_rows": 357,
    "do_sample": False,
    "max_new_tokens": 256,
    "max_input_tokens": 3072,
    "output_schema": "joint_7field",
    "fewshot_example_count": 0,
}
run_mismatches = {
    key: {"actual": run_summary.get(key), "expected": expected}
    for key, expected in expected_run_controls.items()
    if run_summary.get(key) != expected
}
if run_mismatches:
    raise SystemExit(
        "ERROR: Gemma official-validation controls differ from the approved setup: "
        + json.dumps(run_mismatches, ensure_ascii=False)
    )
if run_summary.get("max_samples") is not None:
    raise SystemExit("ERROR: run_summary max_samples must be null for the full validation run")
if run_summary.get("prompt_mode") != "zero_shot":
    raise SystemExit("ERROR: official validation inference was not zero-shot")
if run_summary.get("output_fields") != EVAL_FIELDS:
    raise SystemExit("ERROR: run_summary output_fields differ from the seven FORCE fields")
if run_summary.get("missing_value") != "N/A":
    raise SystemExit("ERROR: run_summary missing_value is not N/A")

task_summary = json.loads(paths["task_summary_json"].read_text(encoding="utf-8"))
if "seven_field_average_exact_f1" not in task_summary:
    raise SystemExit("ERROR: Task 1/Task 2 summary lacks seven_field_average_exact_f1")

print("Gemma official-validation post-run validation passed.")
print("parse_success_count:", run_summary.get("parse_success_count"))
print("schema_success_count:", run_summary.get("schema_success_count"))
print("seven-field average exact F1:", task_summary["seven_field_average_exact_f1"])
print("Full Task 1 / Task 2 metric summary:")
print(json.dumps(task_summary, indent=2, ensure_ascii=False))
PY

echo "Gemma 2 9B LoRA-SFT official 357-validation inference completed at $(date)"
