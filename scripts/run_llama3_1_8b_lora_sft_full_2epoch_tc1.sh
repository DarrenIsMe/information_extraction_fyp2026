#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_CONFIG="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
CONFIG_PATH="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_2epoch.yaml"
TRAIN_FILE="data/sft/direct_json_v2/train_chat.jsonl"
DEV_FILE="data/sft/direct_json_v2/dev_chat.jsonl"
BASELINE_OUTPUT_DIR="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch"
OUTPUT_DIR="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_2epoch"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.


echo "============================================================"
echo "Controlled Llama 3.1 8B LoRA-SFT: two epochs"
echo "Started: $(date --iso-8601=seconds)"
echo "Project: $PROJECT_DIR"
echo "Config: $CONFIG_PATH"
echo "Output: $OUTPUT_DIR"
echo "============================================================"

python - <<'PY'
import importlib

for package in ("torch", "transformers", "trl", "peft", "bitsandbytes", "yaml"):
    module = importlib.import_module(package)
    print(f"{package}: {getattr(module, '__version__', 'version unavailable')}")
PY

nvidia-smi

export BASE_CONFIG CONFIG_PATH TRAIN_FILE DEV_FILE BASELINE_OUTPUT_DIR OUTPUT_DIR

python - <<'PY'
import json
import os
from pathlib import Path

import torch
import yaml

base_config_path = Path(os.environ["BASE_CONFIG"])
new_config_path = Path(os.environ["CONFIG_PATH"])
train_path = Path(os.environ["TRAIN_FILE"])
dev_path = Path(os.environ["DEV_FILE"])

for required_path in (base_config_path, new_config_path, train_path, dev_path):
    if not required_path.is_file():
        raise SystemExit(f"ERROR: required file is missing: {required_path}")

with base_config_path.open("r", encoding="utf-8") as handle:
    base_config = yaml.safe_load(handle)
with new_config_path.open("r", encoding="utf-8") as handle:
    new_config = yaml.safe_load(handle)

allowed_differences = {
    "num_train_epochs",
    "output_dir",
    "save_steps",
    "save_total_limit",
}
all_keys = set(base_config) | set(new_config)
actual_differences = {
    key for key in all_keys if base_config.get(key) != new_config.get(key)
}

if actual_differences != allowed_differences:
    unexpected = sorted(actual_differences - allowed_differences)
    missing = sorted(allowed_differences - actual_differences)
    raise SystemExit(
        "ERROR: controlled-config check failed. "
        f"Unexpected differences={unexpected}; missing expected differences={missing}"
    )

expected_values = {
    "num_train_epochs": 2,
    "output_dir": os.environ["OUTPUT_DIR"],
    "save_strategy": "steps",
    "save_steps": 50,
    "save_total_limit": 3,
}
for key, expected in expected_values.items():
    if new_config.get(key) != expected:
        raise SystemExit(
            f"ERROR: {key} must be {expected!r}, got {new_config.get(key)!r}"
        )

if new_config.get("train_file") != os.environ["TRAIN_FILE"]:
    raise SystemExit("ERROR: the two-epoch config does not use the original train file.")
if new_config.get("dev_file") != os.environ["DEV_FILE"]:
    raise SystemExit("ERROR: the two-epoch config does not use the original dev file.")
if new_config.get("initial_adapter_path") not in (None, ""):
    raise SystemExit("ERROR: initial_adapter_path must be unset for a fresh base-model run.")

new_output = Path(new_config["output_dir"])
baseline_output = Path(os.environ["BASELINE_OUTPUT_DIR"])
if new_output == baseline_output or baseline_output in new_output.parents:
    raise SystemExit("ERROR: two-epoch output overlaps the one-epoch baseline output.")

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise SystemExit(
                        f"ERROR: invalid JSON in {path} at line {line_number}: {error}"
                    ) from error
    return rows

train_rows = read_jsonl(train_path)
dev_rows = read_jsonl(dev_path)
if len(train_rows) != 2855 or len(dev_rows) != 317:
    raise SystemExit(
        "ERROR: unexpected direct_json_v2 dataset size: "
        f"train={len(train_rows)}, dev={len(dev_rows)}; expected train=2855, dev=317."
    )

if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is not available in this Slurm job.")

print("Preflight passed.")
print(f"Dataset rows: train={len(train_rows)}, dev={len(dev_rows)}")
print("Controlled config differences:")
for key in sorted(actual_differences):
    print(f"  {key}: {base_config.get(key)!r} -> {new_config.get(key)!r}")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
PY

# A fully completed run is not resumed. If finalization was only partial, the
# latest valid training checkpoint is used below to safely reproduce it.
if [[ -d "$OUTPUT_DIR/final_adapter" || -f "$OUTPUT_DIR/run_summary.json" || -f "$OUTPUT_DIR/eval_metrics.json" ]]; then
    if python - <<'PY'
import json
import os
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
required = (
    output_dir / "run_summary.json",
    output_dir / "training_metrics.json",
    output_dir / "eval_metrics.json",
    output_dir / "final_adapter" / "adapter_config.json",
)
weight_candidates = (
    output_dir / "final_adapter" / "adapter_model.safetensors",
    output_dir / "final_adapter" / "adapter_model.bin",
)
if not all(path.is_file() for path in required) or not any(
    path.is_file() for path in weight_candidates
):
    raise SystemExit(1)

with (output_dir / "training_metrics.json").open("r", encoding="utf-8") as handle:
    metrics = json.load(handle)
if float(metrics.get("epoch", -1)) < 1.999:
    raise SystemExit(1)
PY
    then
        echo "RUN MODE: ALREADY COMPLETE"
        echo "The final adapter and metrics show that two epochs completed successfully."
        echo "No training command will be run."
        exit 0
    else
        echo "WARNING: partial final artifacts were found; a valid checkpoint is required to continue."
    fi
fi

# Inspect only the new two-epoch output directory. Python integer sorting avoids
# lexicographic mistakes such as choosing checkpoint-950 over checkpoint-1000.
set +e
LATEST_CHECKPOINT=$(python - <<'PY'
import json
import os
import re
import sys
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
checkpoint_pattern = re.compile(r"checkpoint-(\d+)")
required_files = (
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
    "rng_state.pth",
)

checkpoint_directories = [
    path for path in output_dir.glob("checkpoint-*") if path.is_dir()
]
valid_checkpoints = []

for checkpoint in checkpoint_directories:
    match = checkpoint_pattern.fullmatch(checkpoint.name)
    if match is None:
        print(f"WARNING: ignoring malformed checkpoint directory: {checkpoint}", file=sys.stderr)
        continue

    step = int(match.group(1))
    missing = [name for name in required_files if not (checkpoint / name).is_file()]
    has_adapter_weights = any(
        (checkpoint / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    )
    if not has_adapter_weights:
        missing.append("adapter_model.safetensors|adapter_model.bin")
    if missing:
        print(
            f"WARNING: ignoring incomplete {checkpoint}: missing {', '.join(missing)}",
            file=sys.stderr,
        )
        continue

    try:
        with (checkpoint / "trainer_state.json").open("r", encoding="utf-8") as handle:
            trainer_state = json.load(handle)
        saved_global_step = int(trainer_state["global_step"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(
            f"WARNING: ignoring {checkpoint}: invalid trainer_state.json ({error})",
            file=sys.stderr,
        )
        continue

    if saved_global_step != step:
        print(
            f"WARNING: ignoring {checkpoint}: directory step {step} does not match "
            f"trainer_state global_step {saved_global_step}",
            file=sys.stderr,
        )
        continue

    valid_checkpoints.append((step, checkpoint))

if checkpoint_directories and not valid_checkpoints:
    print(
        "ERROR: checkpoint directories exist in the two-epoch output, but none is complete and valid. "
        "Refusing to restart from scratch and overwrite the interrupted run.",
        file=sys.stderr,
    )
    raise SystemExit(2)

if valid_checkpoints:
    _, latest = max(valid_checkpoints, key=lambda item: item[0])
    print(latest)
PY
)
CHECKPOINT_SCAN_STATUS=$?
set -e

if [[ $CHECKPOINT_SCAN_STATUS -ne 0 ]]; then
    echo "ERROR: checkpoint discovery failed; training was not started." >&2
    exit "$CHECKPOINT_SCAN_STATUS"
fi

TRAIN_COMMAND=(python scripts/train_lora_sft.py --config "$CONFIG_PATH")

if [[ -n "$LATEST_CHECKPOINT" ]]; then
    case "$LATEST_CHECKPOINT" in
        "$OUTPUT_DIR"/checkpoint-[0-9]*) ;;
        *)
            echo "ERROR: refusing checkpoint outside the new two-epoch output: $LATEST_CHECKPOINT" >&2
            exit 1
            ;;
    esac
    echo "RUN MODE: RESUME"
    echo "Resuming from: $LATEST_CHECKPOINT"
    TRAIN_COMMAND+=(--resume_from_checkpoint "$LATEST_CHECKPOINT")
else
    echo "RUN MODE: FRESH"
    echo "No checkpoint exists in the new two-epoch output directory."
    echo "Training will start from the configured base model, not the one-epoch adapter."
fi

printf 'Training command:'
printf ' %q' "${TRAIN_COMMAND[@]}"
printf '\n'

"${TRAIN_COMMAND[@]}"

python - <<'PY'
import json
import os
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
required = (
    output_dir / "run_summary.json",
    output_dir / "training_metrics.json",
    output_dir / "eval_metrics.json",
    output_dir / "final_adapter" / "adapter_config.json",
)
missing = [str(path) for path in required if not path.is_file()]
if not any(
    (output_dir / "final_adapter" / name).is_file()
    for name in ("adapter_model.safetensors", "adapter_model.bin")
):
    missing.append(str(output_dir / "final_adapter" / "adapter_model.safetensors|adapter_model.bin"))
if missing:
    raise SystemExit("ERROR: training returned without complete final artifacts: " + ", ".join(missing))

with (output_dir / "training_metrics.json").open("r", encoding="utf-8") as handle:
    metrics = json.load(handle)
epoch = float(metrics.get("epoch", -1))
if epoch < 1.999:
    raise SystemExit(f"ERROR: final training metric reports epoch={epoch}, expected 2 epochs.")

print(f"SUCCESS: final artifacts exist and training_metrics.json reports epoch={epoch}.")
PY

echo "Completed: $(date --iso-8601=seconds)"
echo "Final adapter: $OUTPUT_DIR/final_adapter"
