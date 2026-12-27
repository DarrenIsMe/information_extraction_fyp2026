#!/usr/bin/env bash

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 SEED" >&2
  exit 2
fi

SEED="$1"
case "$SEED" in
  42|123|456|789|2026) ;;
  *) echo "ERROR: unsupported controlled-experiment seed: $SEED" >&2; exit 2 ;;
esac

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
TRAINING_OUTPUT="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch_multiseed/seed${SEED}"
ADAPTER_PATH="$TRAINING_OUTPUT/final_adapter"
OUTPUT_DIR="outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_multiseed/seed${SEED}"
RUN_NAME="llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_multiseed_seed${SEED}_validation"
PROCESSED_DIR="data/processed/force_2025"
OFFICIAL_VALIDATION="$PROCESSED_DIR/validation.csv"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.


echo "============================================================"
echo "Official FORCE validation: fresh multi-seed model seed $SEED"
echo "Started: $(date --iso-8601=seconds)"
echo "Adapter: $ADAPTER_PATH"
echo "Output: $OUTPUT_DIR"
echo "Prompt mode: zero-shot"
echo "============================================================"

export SEED BASE_MODEL TRAINING_OUTPUT ADAPTER_PATH OUTPUT_DIR RUN_NAME PROCESSED_DIR OFFICIAL_VALIDATION

python - <<'PY'
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

seed = int(os.environ["SEED"])
training_output = Path(os.environ["TRAINING_OUTPUT"])
adapter_path = Path(os.environ["ADAPTER_PATH"])
output_dir = Path(os.environ["OUTPUT_DIR"])
validation_path = Path(os.environ["OFFICIAL_VALIDATION"])

required_training_files = (
    training_output / "run_summary.json",
    training_output / "training_config_resolved.json",
    training_output / "runtime_environment_preflight.json",
    adapter_path / "adapter_config.json",
)
missing = [str(path) for path in required_training_files if not path.is_file()]
if not any((adapter_path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
    missing.append(str(adapter_path / "adapter_model.safetensors|adapter_model.bin"))
if missing:
    raise SystemExit("ERROR: seed-specific training artifacts are incomplete: " + ", ".join(missing))

with (training_output / "run_summary.json").open("r", encoding="utf-8") as handle:
    training_summary = json.load(handle)
with (training_output / "training_config_resolved.json").open("r", encoding="utf-8") as handle:
    resolved_config = json.load(handle)
if int(training_summary.get("seed", -1)) != seed or int(resolved_config.get("seed", -1)) != seed:
    raise SystemExit("ERROR: training artifacts do not belong to the requested seed.")
if not training_summary.get("seed_initialized_before_model_loading"):
    raise SystemExit("ERROR: training summary does not confirm pre-model seed initialization.")
if training_summary.get("initial_adapter_loaded"):
    raise SystemExit("ERROR: training summary says an initial adapter was loaded; expected a fresh run.")
if resolved_config.get("initial_adapter_path") not in (None, ""):
    raise SystemExit("ERROR: resolved training config contains an initial adapter path.")

if not validation_path.is_file():
    raise SystemExit(f"ERROR: official validation file is missing: {validation_path}")
digest = hashlib.sha256(validation_path.read_bytes()).hexdigest()
expected_digest = "c2782aa261d525e2e6b773762e4774b085c80cc321923418a8c2d3c786528189"
if digest != expected_digest:
    raise SystemExit(f"ERROR: official validation SHA256 mismatch: {digest} != {expected_digest}")

validation = pd.read_csv(validation_path, dtype=str, keep_default_na=False)
required_columns = [
    "docid", "text", "food_safety_event", "organization", "product", "cause",
    "disease", "number_of_people_affected", "location",
]
missing_columns = [column for column in required_columns if column not in validation.columns]
if missing_columns:
    raise SystemExit(f"ERROR: official validation is missing columns: {missing_columns}")
if len(validation) != 357 or validation["docid"].nunique() != 357:
    raise SystemExit(
        "ERROR: expected 357 official validation rows and unique docids; "
        f"found rows={len(validation)}, unique_docids={validation['docid'].nunique()}."
    )
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is not available in this Slurm job.")

def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

runtime = {
    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    "seed": seed,
    "base_model": os.environ["BASE_MODEL"],
    "adapter_path": str(adapter_path),
    "output_dir": str(output_dir),
    "python_executable": sys.executable,
    "python_version": platform.python_version(),
    "packages": {
        name: package_version(name)
        for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "pandas")
    },
    "cuda_device_0": torch.cuda.get_device_name(0),
    "cuda_version": torch.version.cuda,
    "local_run_id": os.environ.get("FORCE_RUN_ID"),
    "official_validation_rows": len(validation),
    "official_validation_sha256": digest,
    "controls": {
        "split": "validation",
        "processed_dir": os.environ["PROCESSED_DIR"],
        "prompt_mode": "zero_shot",
        "fewshot_example_count": 0,
        "do_sample": False,
        "max_new_tokens": 256,
        "max_input_tokens": 3072,
        "missing_value": None,
    },
}
with (output_dir / "runtime_environment_preflight.json").open("w", encoding="utf-8") as handle:
    json.dump(runtime, handle, indent=2, ensure_ascii=False)

print("Preflight passed.")
print(f"Seed: {seed}")
print("Official validation rows: 357")
print(f"Official validation SHA256: {digest}")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
PY

PREDICTION_FILE="$OUTPUT_DIR/${RUN_NAME}_predictions.csv"
EVALUATION_FILE="$OUTPUT_DIR/${RUN_NAME}_evaluation.csv"
EVALUATION_SUMMARY="$OUTPUT_DIR/${RUN_NAME}_evaluation_summary.csv"

export PREDICTION_FILE EVALUATION_FILE EVALUATION_SUMMARY

if [[ -f "$OUTPUT_DIR/run_summary.json" && -f "$PREDICTION_FILE" && -f "$EVALUATION_FILE" && -f "$EVALUATION_SUMMARY" ]]; then
  if python - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

with (Path(os.environ["OUTPUT_DIR"]) / "run_summary.json").open("r", encoding="utf-8") as handle:
    summary = json.load(handle)
predictions = pd.read_csv(os.environ["PREDICTION_FILE"], dtype=str, keep_default_na=False)
expected = {
    "base_model": os.environ["BASE_MODEL"],
    "adapter_path": os.environ["ADAPTER_PATH"],
    "split": "validation",
    "processed_dir": os.environ["PROCESSED_DIR"],
    "n_selected_rows": 357,
    "do_sample": False,
    "max_new_tokens": 256,
    "max_input_tokens": 3072,
    "prompt_mode": "zero_shot",
    "fewshot_example_count": 0,
    "missing_value": None,
}
if any(summary.get(key) != value for key, value in expected.items()):
    raise SystemExit(1)
if summary.get("max_samples") is not None:
    raise SystemExit(1)
if len(predictions) != 357 or predictions["docid"].nunique() != 357:
    raise SystemExit(1)
PY
  then
    echo "RUN MODE: ALREADY COMPLETE"
    echo "Seed-$SEED official validation outputs already pass all control checks."
    echo "No inference command will be run."
    exit 0
  else
    echo "ERROR: completed-looking evaluation artifacts conflict with the controlled setup." >&2
    exit 1
  fi
fi

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --processed_dir "$PROCESSED_DIR" \
  --max_new_tokens 256 \
  --max_input_tokens 3072

python - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

output_dir = Path(os.environ["OUTPUT_DIR"])
with (output_dir / "run_summary.json").open("r", encoding="utf-8") as handle:
    summary = json.load(handle)
predictions = pd.read_csv(os.environ["PREDICTION_FILE"], dtype=str, keep_default_na=False)
evaluation = pd.read_csv(os.environ["EVALUATION_FILE"], keep_default_na=False)
evaluation_summary = pd.read_csv(os.environ["EVALUATION_SUMMARY"], keep_default_na=False).iloc[0]

expected = {
    "base_model": os.environ["BASE_MODEL"],
    "adapter_path": os.environ["ADAPTER_PATH"],
    "split": "validation",
    "processed_dir": os.environ["PROCESSED_DIR"],
    "n_selected_rows": 357,
    "do_sample": False,
    "max_new_tokens": 256,
    "max_input_tokens": 3072,
    "prompt_mode": "zero_shot",
    "fewshot_example_count": 0,
    "missing_value": None,
}
wrong = {key: (summary.get(key), value) for key, value in expected.items() if summary.get(key) != value}
if wrong:
    raise SystemExit(f"ERROR: run summary control mismatch: {wrong}")
if summary.get("max_samples") is not None or summary.get("fewshot_examples_json") is not None:
    raise SystemExit("ERROR: evaluation was not full zero-shot validation.")
if len(predictions) != 357 or predictions["docid"].nunique() != 357:
    raise SystemExit("ERROR: prediction file does not contain exactly 357 unique official validation examples.")
if set(evaluation["field"]) != {
    "food_safety_event", "organization", "product", "cause", "disease",
    "number_of_people_affected", "location",
}:
    raise SystemExit("ERROR: per-field evaluation does not contain exactly the seven FORCE fields.")
if int(evaluation_summary["n_gold_examples"]) != 357 or int(evaluation_summary["n_evaluated_examples"]) != 357:
    raise SystemExit("ERROR: evaluator did not score all 357 official validation rows.")
print(f"SUCCESS: seed {os.environ['SEED']} evaluated on all 357 official validation examples.")
print(f"average_exact_f1={float(evaluation_summary['average_exact_f1']):.12f}")
PY

echo "Completed: $(date --iso-8601=seconds)"
