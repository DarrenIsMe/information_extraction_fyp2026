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
BASE_CONFIG="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
CONFIG_PATH="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_multiseed_seed${SEED}.yaml"
TRAIN_FILE="data/sft/direct_json_v2/train_chat.jsonl"
DEV_FILE="data/sft/direct_json_v2/dev_chat.jsonl"
OUTPUT_DIR="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch_multiseed/seed${SEED}"
HISTORICAL_OUTPUT_DIR="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.


echo "============================================================"
echo "Fresh Llama 3.1 8B one-epoch multi-seed training: seed $SEED"
echo "Started: $(date --iso-8601=seconds)"
echo "Project: $PROJECT_DIR"
echo "Config: $CONFIG_PATH"
echo "Output: $OUTPUT_DIR"
echo "============================================================"

export SEED BASE_CONFIG CONFIG_PATH TRAIN_FILE DEV_FILE OUTPUT_DIR HISTORICAL_OUTPUT_DIR

python - <<'PY'
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

seed = int(os.environ["SEED"])
base_config_path = Path(os.environ["BASE_CONFIG"])
config_path = Path(os.environ["CONFIG_PATH"])
train_path = Path(os.environ["TRAIN_FILE"])
dev_path = Path(os.environ["DEV_FILE"])
output_dir = Path(os.environ["OUTPUT_DIR"])
historical_output = Path(os.environ["HISTORICAL_OUTPUT_DIR"])

for required_path in (base_config_path, config_path, train_path, dev_path):
    if not required_path.is_file():
        raise SystemExit(f"ERROR: required file is missing: {required_path}")

with base_config_path.open("r", encoding="utf-8") as handle:
    baseline = yaml.safe_load(handle)
with config_path.open("r", encoding="utf-8") as handle:
    experiment = yaml.safe_load(handle)

expected_output = f"outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch_multiseed/seed{seed}"
expected_differences = {"output_dir"} if seed == 42 else {"output_dir", "seed"}
all_keys = set(baseline) | set(experiment)
actual_differences = {
    key for key in all_keys if baseline.get(key) != experiment.get(key)
}
if actual_differences != expected_differences:
    raise SystemExit(
        "ERROR: controlled-config check failed: "
        f"expected differences={sorted(expected_differences)}, "
        f"actual differences={sorted(actual_differences)}"
    )
if experiment.get("seed") != seed:
    raise SystemExit(f"ERROR: config seed is {experiment.get('seed')!r}, expected {seed}.")
if experiment.get("output_dir") != expected_output or output_dir.as_posix() != expected_output:
    raise SystemExit("ERROR: config/launcher output directory does not match the seed-specific output.")
if experiment.get("train_file") != os.environ["TRAIN_FILE"]:
    raise SystemExit("ERROR: config does not use the original direct_json_v2 train file.")
if experiment.get("dev_file") != os.environ["DEV_FILE"]:
    raise SystemExit("ERROR: config does not use the original direct_json_v2 dev file.")
if experiment.get("initial_adapter_path") not in (None, ""):
    raise SystemExit("ERROR: initial_adapter_path must be unset for a fresh base-model run.")
if experiment.get("resume_from_checkpoint") not in (None, ""):
    raise SystemExit("ERROR: resume_from_checkpoint must not be fixed in the YAML.")
if output_dir == historical_output or historical_output in output_dir.parents:
    raise SystemExit("ERROR: multi-seed output overlaps the historical baseline output.")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def count_jsonl(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"ERROR: invalid JSON in {path} line {line_number}: {error}") from error
            count += 1
    return count

expected_hashes = {
    train_path: "527da5d857b18f5a1d5f8c4414e3dcea86fc8b8e4b0957fb3a4e83585ddd0f6c",
    dev_path: "1b1a12db35e4e22f36e50e4a92ba8895ac28325093a073401131a99c9c50c7cf",
}
actual_hashes = {str(path): sha256(path) for path in expected_hashes}
for path, expected_hash in expected_hashes.items():
    if actual_hashes[str(path)] != expected_hash:
        raise SystemExit(
            f"ERROR: dataset hash mismatch for {path}: "
            f"{actual_hashes[str(path)]} != {expected_hash}"
        )

train_count = count_jsonl(train_path)
dev_count = count_jsonl(dev_path)
if (train_count, dev_count) != (2855, 317):
    raise SystemExit(
        f"ERROR: expected train/dev counts 2855/317, found {train_count}/{dev_count}."
    )
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is not available in this Slurm job.")

def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

def git_value(*args: str) -> str | None:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None

runtime = {
    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    "seed": seed,
    "config": str(config_path),
    "output_dir": str(output_dir),
    "python_executable": sys.executable,
    "python_version": platform.python_version(),
    "platform": platform.platform(),
    "packages": {
        name: package_version(name)
        for name in ("torch", "transformers", "datasets", "peft", "trl", "accelerate", "bitsandbytes", "PyYAML")
    },
    "cuda_available": torch.cuda.is_available(),
    "cuda_device_count": torch.cuda.device_count(),
    "cuda_device_0": torch.cuda.get_device_name(0),
    "cuda_version": torch.version.cuda,
    "local_run_id": os.environ.get("FORCE_RUN_ID"),
    "git_commit": git_value("rev-parse", "HEAD"),
    "git_status_short": git_value("status", "--short"),
    "dataset_counts": {"train": train_count, "dev": dev_count},
    "dataset_sha256": actual_hashes,
    "controlled_config_differences": sorted(actual_differences),
}
with (output_dir / "runtime_environment_preflight.json").open("w", encoding="utf-8") as handle:
    json.dump(runtime, handle, indent=2, ensure_ascii=False)

print("Preflight passed.")
print(f"Dataset rows: train={train_count}, dev={dev_count}")
print(f"Controlled config differences: {sorted(actual_differences)}")
print(f"CUDA device: {torch.cuda.get_device_name(0)}")
print(f"Saved runtime environment: {output_dir / 'runtime_environment_preflight.json'}")
PY

if [[ -f "$OUTPUT_DIR/run_summary.json" || -d "$OUTPUT_DIR/final_adapter" ]]; then
  if python - <<'PY'
import json
import os
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
required = (
    output_dir / "run_summary.json",
    output_dir / "training_metrics.json",
    output_dir / "eval_metrics.json",
    output_dir / "training_config_resolved.json",
    output_dir / "runtime_environment_preflight.json",
    output_dir / "final_adapter" / "adapter_config.json",
)
if not all(path.is_file() for path in required):
    raise SystemExit(1)
if not any((output_dir / "final_adapter" / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
    raise SystemExit(1)
with (output_dir / "training_metrics.json").open("r", encoding="utf-8") as handle:
    metrics = json.load(handle)
with (output_dir / "run_summary.json").open("r", encoding="utf-8") as handle:
    summary = json.load(handle)
with (output_dir / "training_config_resolved.json").open("r", encoding="utf-8") as handle:
    resolved_config = json.load(handle)
epoch = float(metrics.get("epoch", -1))
train_rows = int(summary.get("actual_train_rows_used", -1))
effective_batch_size = (
    int(resolved_config.get("per_device_train_batch_size", 0))
    * int(resolved_config.get("gradient_accumulation_steps", 0))
)
if train_rows <= 0 or effective_batch_size <= 0:
    raise SystemExit(1)
expected_steps = train_rows // effective_batch_size
completed_steps = round(epoch * train_rows / effective_batch_size)
if epoch < 0.99 or completed_steps != expected_steps:
    raise SystemExit(1)
if int(summary.get("seed", -1)) != int(os.environ["SEED"]):
    raise SystemExit(1)
if not summary.get("seed_initialized_before_model_loading"):
    raise SystemExit(1)
PY
  then
    echo "RUN MODE: ALREADY COMPLETE"
    echo "The seed-$SEED final adapter and metrics show that one epoch completed."
    echo "No training command will be run."
    exit 0
  else
    echo "WARNING: partial final artifacts were found; a valid seed-local checkpoint is required to continue."
  fi
fi

set +e
LATEST_CHECKPOINT=$(python - <<'PY'
import json
import os
import re
import sys
from pathlib import Path

output_dir = Path(os.environ["OUTPUT_DIR"])
pattern = re.compile(r"checkpoint-(\d+)")
required = (
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
    "rng_state.pth",
)
checkpoint_dirs = [path for path in output_dir.glob("checkpoint-*") if path.is_dir()]
valid = []
for checkpoint in checkpoint_dirs:
    match = pattern.fullmatch(checkpoint.name)
    if match is None:
        print(f"WARNING: ignoring malformed checkpoint directory: {checkpoint}", file=sys.stderr)
        continue
    step = int(match.group(1))
    missing = [name for name in required if not (checkpoint / name).is_file()]
    if not any((checkpoint / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        missing.append("adapter_model.safetensors|adapter_model.bin")
    if missing:
        print(f"WARNING: ignoring incomplete {checkpoint}: missing {', '.join(missing)}", file=sys.stderr)
        continue
    try:
        with (checkpoint / "trainer_state.json").open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        if int(state["global_step"]) != step:
            raise ValueError("global_step does not match directory name")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"WARNING: ignoring {checkpoint}: invalid trainer state ({error})", file=sys.stderr)
        continue
    valid.append((step, checkpoint))

if checkpoint_dirs and not valid:
    print("ERROR: seed-local checkpoints exist, but none is complete and valid.", file=sys.stderr)
    raise SystemExit(2)
if valid:
    print(max(valid, key=lambda item: item[0])[1])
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
    *) echo "ERROR: refusing checkpoint outside seed-$SEED output: $LATEST_CHECKPOINT" >&2; exit 1 ;;
  esac
  echo "RUN MODE: RESUME SEED $SEED"
  echo "Resuming only from seed-local checkpoint: $LATEST_CHECKPOINT"
  TRAIN_COMMAND+=(--resume_from_checkpoint "$LATEST_CHECKPOINT")
else
  echo "RUN MODE: FRESH SEED $SEED"
  echo "No checkpoint exists in this seed's output directory."
  echo "Training will start from meta-llama/Llama-3.1-8B-Instruct with a fresh LoRA adapter."
fi

printf 'Training command:'
printf ' %q' "${TRAIN_COMMAND[@]}"
printf '\n'
"${TRAIN_COMMAND[@]}"

python - <<'PY'
import json
import os
from pathlib import Path

seed = int(os.environ["SEED"])
output_dir = Path(os.environ["OUTPUT_DIR"])
required = (
    output_dir / "run_summary.json",
    output_dir / "training_metrics.json",
    output_dir / "eval_metrics.json",
    output_dir / "training_config_resolved.json",
    output_dir / "runtime_environment_preflight.json",
    output_dir / "final_adapter" / "adapter_config.json",
)
missing = [str(path) for path in required if not path.is_file()]
if not any((output_dir / "final_adapter" / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
    missing.append(str(output_dir / "final_adapter" / "adapter_model.safetensors|adapter_model.bin"))
if missing:
    raise SystemExit("ERROR: training returned without complete final artifacts: " + ", ".join(missing))
with (output_dir / "training_metrics.json").open("r", encoding="utf-8") as handle:
    metrics = json.load(handle)
with (output_dir / "run_summary.json").open("r", encoding="utf-8") as handle:
    summary = json.load(handle)
with (output_dir / "training_config_resolved.json").open("r", encoding="utf-8") as handle:
    resolved_config = json.load(handle)
epoch = float(metrics.get("epoch", -1))
train_rows = int(summary.get("actual_train_rows_used", -1))
effective_batch_size = (
    int(resolved_config.get("per_device_train_batch_size", 0))
    * int(resolved_config.get("gradient_accumulation_steps", 0))
)
if train_rows <= 0 or effective_batch_size <= 0:
    raise SystemExit("ERROR: cannot derive expected optimizer steps from the saved run artifacts.")
expected_steps = train_rows // effective_batch_size
completed_steps = round(epoch * train_rows / effective_batch_size)
if epoch < 0.99 or completed_steps != expected_steps:
    raise SystemExit(
        "ERROR: training did not complete all expected optimizer steps: "
        f"epoch={epoch}, completed_steps={completed_steps}, expected_steps={expected_steps}."
    )
if int(summary.get("seed", -1)) != seed or not summary.get("seed_initialized_before_model_loading"):
    raise SystemExit("ERROR: run summary does not confirm the expected pre-model seed initialization.")
print(f"SUCCESS: seed {seed} completed one epoch and saved a final adapter.")
PY

echo "Completed: $(date --iso-8601=seconds)"
echo "Final adapter: $OUTPUT_DIR/final_adapter"
