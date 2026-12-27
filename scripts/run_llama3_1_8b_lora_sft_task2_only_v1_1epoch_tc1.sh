#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_CONFIG="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
CONFIG_PATH="configs/llama3_1_8b_lora_sft_task2_only_v1_1epoch.yaml"
OUTPUT_DIR="outputs/task2_only_v1/llama_1epoch"
AUDIT_DIR="data/sft/task2_only_v1/training_time_truncation_audit"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

export BASE_CONFIG CONFIG_PATH OUTPUT_DIR AUDIT_DIR

python - <<'PY'
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

base_path = Path(os.environ["BASE_CONFIG"])
config_path = Path(os.environ["CONFIG_PATH"])
with base_path.open("r", encoding="utf-8") as handle:
    baseline = yaml.safe_load(handle)
with config_path.open("r", encoding="utf-8") as handle:
    task2 = yaml.safe_load(handle)

allowed_differences = {"train_file", "dev_file", "output_dir", "required_fields"}
differences = {
    key for key in set(baseline) | set(task2) if baseline.get(key) != task2.get(key)
}
if differences != allowed_differences:
    raise SystemExit(
        f"ERROR: controlled config differs in {sorted(differences)}; "
        f"expected only {sorted(allowed_differences)}"
    )
expected_fields = [
    "organization", "product", "cause", "disease",
    "number_of_people_affected", "location",
]
if task2.get("required_fields") != expected_fields:
    raise SystemExit("ERROR: Task-2 config does not contain the exact six ordered fields.")
if task2.get("seed") != 42 or task2.get("num_train_epochs") != 1:
    raise SystemExit("ERROR: Task-2 config must use seed 42 and one epoch.")
if task2.get("initial_adapter_path") not in (None, ""):
    raise SystemExit("ERROR: Task-2 training must start from the base model.")

expected = {
    Path(task2["train_file"]): (2855, "46d5d0460c7969d5ae13aa945492d27890ee0656ad3e8fa43e257d33bbc3d6f2"),
    Path(task2["dev_file"]): (317, "85a6139bd8c6de054339bf606797a1a89c684e586beabce4df32ae32823bdca1"),
}
docids = {}
for path, (expected_count, expected_hash) in expected.items():
    if not path.is_file():
        raise SystemExit(f"ERROR: missing Task-2 dataset file: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_hash:
        raise SystemExit(f"ERROR: hash mismatch for {path}: {digest} != {expected_hash}")
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if len(rows) != expected_count:
        raise SystemExit(f"ERROR: {path} has {len(rows)} rows; expected {expected_count}.")
    docids[path.name] = {str(row["docid"]) for row in rows}
if docids["train_chat.jsonl"] & docids["dev_chat.jsonl"]:
    raise SystemExit("ERROR: Task-2 train/dev overlap detected.")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing GPU training.")
runtime = {
    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    "seed": task2["seed"],
    "base_model": task2["model_name"],
    "config": str(config_path),
    "python_executable": sys.executable,
    "python_version": platform.python_version(),
    "packages": {},
    "cuda_device": torch.cuda.get_device_name(0),
    "cuda_version": torch.version.cuda,
    "local_run_id": os.environ.get("FORCE_RUN_ID"),
}
for package in ("torch", "transformers", "datasets", "peft", "trl", "accelerate", "bitsandbytes"):
    try:
        runtime["packages"][package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        runtime["packages"][package] = None
with (Path(os.environ["OUTPUT_DIR"]) / "runtime_environment_preflight.json").open("w", encoding="utf-8") as handle:
    json.dump(runtime, handle, indent=2, ensure_ascii=False)
print("Controlled config/data/CUDA preflight passed.")
print("Config differences:", sorted(differences))
print("CUDA device:", torch.cuda.get_device_name(0))
PY

echo "Running mandatory full tokenizer/truncation audit before training."
python scripts/audit_task2_only_sft_tokenization.py \
  --config "$CONFIG_PATH" \
  --joint_config "$BASE_CONFIG" \
  --output_dir "$AUDIT_DIR" \
  --report_only

python - <<'PY'
import csv
import json
import os
from pathlib import Path

audit_dir = Path(os.environ["AUDIT_DIR"])
summary_path = audit_dir / "summary.json"
with summary_path.open("r", encoding="utf-8") as handle:
    summary = json.load(handle)

expected_over_length = {__import__("os").environ["FORCE_CASE_001"], __import__("os").environ["FORCE_CASE_002"], __import__("os").environ["FORCE_CASE_003"], __import__("os").environ["FORCE_CASE_004"], __import__("os").environ["FORCE_CASE_005"]}
expected_partial = {__import__("os").environ["FORCE_CASE_001"]}
expected_zero = {__import__("os").environ["FORCE_CASE_002"], __import__("os").environ["FORCE_CASE_003"], __import__("os").environ["FORCE_CASE_004"], __import__("os").environ["FORCE_CASE_005"]}

def require(condition, message):
    if not condition:
        raise SystemExit(f"ERROR: controlled truncation audit failed: {message}")

def docid_set(section, key):
    return {str(docid) for docid in section.get(key, [])}

require(
    summary.get("runtime_versions") == {"transformers": "4.46.3", "trl": "0.12.2"},
    f"unexpected runtime versions: {summary.get('runtime_versions')}",
)
require(
    summary.get("response_only_mechanism") == "DataCollatorForCompletionOnlyLM",
    f"unexpected response-only mechanism: {summary.get('response_only_mechanism')}",
)
require(
    summary.get("assistant_only_loss_used") is False
    and summary.get("completion_collator_loss_used") is True,
    "audit did not confirm completion-collator response-only masking",
)
require(
    summary.get("same_train_docids_and_order") is True,
    "Task-2 and joint train docid membership/order differ",
)

task2_train = summary.get("task2_train", {})
joint_train = summary.get("joint_train", {})
task2_dev = summary.get("task2_dev", {})
for name, section in (("Task-2 train", task2_train), ("joint train", joint_train)):
    require(
        docid_set(section, "over_max_length_docids") == expected_over_length,
        f"{name} over-length docids were {section.get('over_max_length_docids')}",
    )
    require(
        docid_set(section, "partial_assistant_supervision_docids") == expected_partial,
        f"{name} partial-supervision docids were "
        f"{section.get('partial_assistant_supervision_docids')}",
    )
    require(
        docid_set(section, "zero_assistant_supervision_docids") == expected_zero,
        f"{name} zero-supervision docids were "
        f"{section.get('zero_assistant_supervision_docids')}",
    )

require(task2_dev.get("over_max_length_count") == 0, "Task-2 dev contains an over-length row")
require(
    task2_dev.get("partial_assistant_supervision_count") == 0,
    "Task-2 dev contains a partially supervised row",
)
require(
    task2_dev.get("zero_assistant_supervision_count") == 0,
    "Task-2 dev contains a zero-supervision row",
)

focused_rows = summary.get("focused_comparison", {}).get("rows", [])
focused_ref_001 = next((row for row in focused_rows if str(row.get("docid")) == __import__("os").environ["FORCE_CASE_001"]), None)
require(focused_ref_001 is not None, "focused comparison is missing docid ref_001")
require(
    focused_ref_001.get("joint_supervision_status") == "partial"
    and focused_ref_001.get("task2_supervision_status") == "partial",
    f"docid ref_001 is not partial in both schemas: {focused_ref_001}",
)

def load_statuses(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    statuses = {str(row["docid"]): row["supervision_status"] for row in rows}
    require(len(rows) == 2855, f"{path} contains {len(rows)} rows instead of 2855")
    require(len(statuses) == 2855, f"{path} contains duplicate docids")
    return statuses

task2_statuses = load_statuses(audit_dir / "task2_train_all_examples.csv")
joint_statuses = load_statuses(audit_dir / "joint_train_all_examples.csv")
require(
    task2_statuses.keys() == joint_statuses.keys(),
    "Task-2 and joint audit CSV docid sets differ",
)
changed_status_docids = sorted(
    docid
    for docid in task2_statuses
    if task2_statuses[docid] != joint_statuses[docid]
)
require(
    not changed_status_docids,
    f"schema changed supervision status for docids: {changed_status_docids}",
)

print("CONTROLLED TRUNCATION AUDIT PASSED:")
print("Task-2 preserves the historical joint 4096-token truncation pattern.")
print("Proceeding with Task-2-only training.")
PY

if [[ -f "$OUTPUT_DIR/run_summary.json" && -d "$OUTPUT_DIR/final_adapter" ]]; then
  echo "Task-2 training output is already complete-looking. Refusing to retrain or overwrite it."
  exit 0
fi

LATEST_CHECKPOINT=$(python - <<'PY'
import json
import os
import re
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
pattern = re.compile(r"checkpoint-(\d+)")
valid = []
for path in output_dir.glob("checkpoint-*"):
    match = pattern.fullmatch(path.name)
    if not path.is_dir() or match is None:
        continue
    required = ["adapter_config.json", "optimizer.pt", "scheduler.pt", "trainer_state.json"]
    if any(not (path / name).is_file() for name in required):
        continue
    if not any((path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        continue
    with (path / "trainer_state.json").open("r", encoding="utf-8") as handle:
        state = json.load(handle)
    step = int(match.group(1))
    if int(state.get("global_step", -1)) == step:
        valid.append((step, path))
if valid:
    print(max(valid, key=lambda item: item[0])[1])
PY
)

COMMAND=(python scripts/train_lora_sft.py --config "$CONFIG_PATH")
if [[ -n "$LATEST_CHECKPOINT" ]]; then
  case "$LATEST_CHECKPOINT" in
    "$OUTPUT_DIR"/checkpoint-[0-9]*) ;;
    *) echo "ERROR: refusing checkpoint outside Task-2 output: $LATEST_CHECKPOINT" >&2; exit 1 ;;
  esac
  echo "RUN MODE: RESUME FROM $LATEST_CHECKPOINT"
  COMMAND+=(--resume_from_checkpoint "$LATEST_CHECKPOINT")
else
  echo "RUN MODE: FRESH TASK-2-ONLY TRAINING"
fi
"${COMMAND[@]}"

python - <<'PY'
import json
import os
from pathlib import Path

output = Path(os.environ["OUTPUT_DIR"])
required = [
    output / "run_summary.json",
    output / "training_metrics.json",
    output / "eval_metrics.json",
    output / "training_config_resolved.json",
    output / "final_adapter" / "adapter_config.json",
]
missing = [str(path) for path in required if not path.is_file()]
if not any((output / "final_adapter" / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
    missing.append(str(output / "final_adapter/adapter_model.safetensors|adapter_model.bin"))
if missing:
    raise SystemExit("ERROR: incomplete final Task-2 artifacts: " + ", ".join(missing))
with (output / "run_summary.json").open("r", encoding="utf-8") as handle:
    summary = json.load(handle)
if summary.get("required_fields") != [
    "organization", "product", "cause", "disease",
    "number_of_people_affected", "location",
]:
    raise SystemExit("ERROR: final run summary does not confirm the Task-2 schema.")
if int(summary.get("seed", -1)) != 42 or not summary.get("seed_initialized_before_model_loading"):
    raise SystemExit("ERROR: final run summary does not confirm seed 42 initialization.")
print("SUCCESS: Task-2-only one-epoch training completed.")
PY
