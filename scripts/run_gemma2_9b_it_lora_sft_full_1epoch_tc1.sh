#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/gemma2_9b_it_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
OUTPUT_DIR="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_full_1epoch"
SMOKE_TRAIN_REPORT="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_smoke/smoke_training_validation.json"
SMOKE_INFERENCE_REPORT="outputs/gemma2_9b_it_lora_sft_eval/direct_json_v2_response_only_smoke_sft_dev5/smoke_inference_validation.json"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

export CONFIG_PATH OUTPUT_DIR SMOKE_TRAIN_REPORT SMOKE_INFERENCE_REPORT

python - <<'PY'
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

for variable in ("SMOKE_TRAIN_REPORT", "SMOKE_INFERENCE_REPORT"):
    path = Path(os.environ[variable])
    if not path.is_file():
        raise SystemExit(f"ERROR: mandatory Gemma smoke gate is missing: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise SystemExit(f"ERROR: mandatory Gemma smoke gate did not pass: {path}")

config_path = Path(os.environ["CONFIG_PATH"])
output_dir = Path(os.environ["OUTPUT_DIR"])
config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
expected = {
    "model_name": "google/gemma-2-9b-it",
    "train_file": "data/sft/direct_json_v2/train_chat.jsonl",
    "dev_file": "data/sft/direct_json_v2/dev_chat.jsonl",
    "output_dir": str(output_dir),
    "max_seq_length": 4096,
    "num_train_epochs": 1,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 0.0002,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
    "packing": False,
    "gradient_checkpointing": True,
    "seed": 42,
    "report_to": "none",
    "use_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": "auto",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "response_only_loss": True,
    "response_only_loss_method": "assistant_only",
    "training_chat_template": "gemma",
    "response_template": "<start_of_turn>model\n",
    "save_strategy": "steps",
    "save_steps": 50,
    "save_total_limit": 3,
}
for key, value in expected.items():
    if config.get(key) != value:
        raise SystemExit(f"ERROR: full config {key}={config.get(key)!r}; expected {value!r}")
for key in ("max_train_samples", "max_eval_samples", "max_steps"):
    if config.get(key) is not None:
        raise SystemExit(f"ERROR: full config must not limit {key}")
expected_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
if config.get("target_modules") != expected_targets:
    raise SystemExit(f"ERROR: unexpected Gemma LoRA targets: {config.get('target_modules')}")

data = {}
for split, expected_count in (("train_file", 2855), ("dev_file", 317)):
    path = Path(config[split])
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != expected_count:
        raise SystemExit(f"ERROR: {path} has {len(rows)} rows; expected {expected_count}")
    data[split] = {"path": str(path), "rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

versions = {}
for package in ("torch", "transformers", "peft", "trl", "bitsandbytes", "datasets", "accelerate"):
    try:
        versions[package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        versions[package] = None
for package, version in {"transformers": "4.46.3", "peft": "0.13.2", "trl": "0.12.2"}.items():
    if versions.get(package) != version:
        raise SystemExit(f"ERROR: expected {package}=={version}, found {versions.get(package)}")
if not (versions.get("torch") or "").startswith("2.4.1") or torch.version.cuda != "12.1":
    raise SystemExit(f"ERROR: expected torch 2.4.1 + CUDA 12.1; found torch={versions.get('torch')} CUDA={torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing Gemma full training on CPU")
properties = torch.cuda.get_device_properties(0)
vram_gib = properties.total_memory / 1024**3
if "V100" not in properties.name or vram_gib < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name} ({vram_gib:.2f} GiB)")

runtime = {
    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
    "python_executable": sys.executable,
    "python_version": platform.python_version(),
    "packages": versions,
    "torch_version_runtime": torch.__version__,
    "cuda_version": torch.version.cuda,
    "cuda_device": properties.name,
    "cuda_vram_gib": vram_gib,
    "local_run_id": os.environ.get("FORCE_RUN_ID"),
    "config": str(config_path),
    "data": data,
    "expected_optimizer_steps": math.floor(2855 / 8),
}
(output_dir / "runtime_environment_preflight.json").write_text(
    json.dumps(runtime, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(runtime, indent=2, ensure_ascii=False))
print("Gemma full environment/config/data/smoke preflight passed.")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/check_gemma2_response_only_template.py \
  --model_name google/gemma-2-9b-it \
  --data_file data/sft/direct_json_v2/train_chat.jsonl \
  --sample_index 0 \
  --output_json "$OUTPUT_DIR/gemma_template_diagnostic.json"

if python - <<'PY'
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
complete = all(path.is_file() for path in required) and any(
    (output / "final_adapter" / name).is_file()
    for name in ("adapter_model.safetensors", "adapter_model.bin")
)
if complete:
    summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "training_metrics.json").read_text(encoding="utf-8"))
    gemma = summary.get("gemma_model_validation", {})
    complete = (
        summary.get("model_name") == "google/gemma-2-9b-it"
        and summary.get("actual_train_rows_used") == 2855
        and summary.get("actual_dev_rows_used") == 317
        and summary.get("seed") == 42
        and summary.get("completion_collator_loss_used") is True
        and summary.get("full_conversation_loss_used") is False
        and gemma.get("model_type") == "gemma2"
        and gemma.get("loaded_in_4bit") is True
        and gemma.get("cpu_or_disk_offload_detected") is False
        and float(metrics.get("epoch", 0)) >= 0.99
    )
raise SystemExit(0 if complete else 1)
PY
then
  echo "Gemma full 1-epoch run is already complete and validated; refusing to retrain or overwrite it."
  exit 0
fi

LATEST_CHECKPOINT=$(python - <<'PY'
import json
import os
import re
from pathlib import Path

output = Path(os.environ["OUTPUT_DIR"])
valid = []
for path in output.glob("checkpoint-*"):
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    if not path.is_dir() or match is None:
        continue
    required = ("adapter_config.json", "optimizer.pt", "scheduler.pt", "trainer_state.json")
    if any(not (path / name).is_file() for name in required):
        continue
    if not any((path / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
        continue
    state = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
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
    *) echo "ERROR: refusing checkpoint outside Gemma full output: $LATEST_CHECKPOINT" >&2; exit 1 ;;
  esac
  echo "RUN MODE: RESUME FROM $LATEST_CHECKPOINT"
  COMMAND+=(--resume_from_checkpoint "$LATEST_CHECKPOINT")
else
  echo "RUN MODE: FRESH GEMMA 2 9B QLORA-SFT"
fi
"${COMMAND[@]}"

python - <<'PY'
import json
import os
from pathlib import Path

output = Path(os.environ["OUTPUT_DIR"])
required = [
    output / "runtime_environment_preflight.json",
    output / "gemma_template_diagnostic.json",
    output / "training_config_resolved.json",
    output / "training_metrics.json",
    output / "eval_metrics.json",
    output / "run_summary.json",
    output / "final_adapter" / "adapter_config.json",
    output / "final_adapter" / "tokenizer_config.json",
]
missing = [str(path) for path in required if not path.is_file()]
if not any((output / "final_adapter" / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
    missing.append(str(output / "final_adapter/adapter_model.safetensors|adapter_model.bin"))
if missing:
    raise SystemExit("ERROR: incomplete final Gemma artifacts: " + ", ".join(missing))
summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
metrics = json.loads((output / "training_metrics.json").read_text(encoding="utf-8"))
if summary.get("model_name") != "google/gemma-2-9b-it":
    raise SystemExit("ERROR: final run summary has the wrong model")
if summary.get("actual_train_rows_used") != 2855 or summary.get("actual_dev_rows_used") != 317:
    raise SystemExit("ERROR: final run summary has the wrong dataset counts")
if summary.get("seed") != 42 or not summary.get("seed_initialized_before_model_loading"):
    raise SystemExit("ERROR: final run summary does not confirm seed 42")
if not summary.get("completion_collator_loss_used") or summary.get("full_conversation_loss_used"):
    raise SystemExit("ERROR: final run did not preserve response-only loss")
if float(metrics.get("epoch", 0)) < 0.99:
    raise SystemExit(f"ERROR: final training epoch is incomplete: {metrics.get('epoch')}")
gemma = summary.get("gemma_model_validation", {})
if (
    gemma.get("model_type") != "gemma2"
    or gemma.get("loaded_in_4bit") is not True
    or gemma.get("cpu_or_disk_offload_detected") is not False
):
    raise SystemExit(f"ERROR: final Gemma architecture/device validation failed: {gemma}")
print("SUCCESS: Gemma 2 9B joint seven-field one-epoch training completed.")
PY
