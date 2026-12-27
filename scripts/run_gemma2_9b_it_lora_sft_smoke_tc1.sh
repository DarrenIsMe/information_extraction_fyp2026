#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
CONFIG_PATH="configs/gemma2_9b_it_lora_sft_direct_json_v2_response_only_smoke.yaml"
OUTPUT_DIR="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_smoke"
TEMPLATE_REPORT="$OUTPUT_DIR/gemma_template_diagnostic.json"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$OUTPUT_DIR"

# Activate the research environment before launching.

export CONFIG_PATH OUTPUT_DIR TEMPLATE_REPORT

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
}
for key, value in expected.items():
    if config.get(key) != value:
        raise SystemExit(f"ERROR: smoke config {key}={config.get(key)!r}; expected {value!r}")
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
required = {"transformers": "4.46.3", "peft": "0.13.2", "trl": "0.12.2"}
for package, version in required.items():
    if versions.get(package) != version:
        raise SystemExit(f"ERROR: expected {package}=={version}, found {versions.get(package)}")
if not (versions.get("torch") or "").startswith("2.4.1"):
    raise SystemExit(f"ERROR: expected torch 2.4.1, found {versions.get('torch')}")
if torch.version.cuda != "12.1":
    raise SystemExit(f"ERROR: expected CUDA runtime 12.1, found {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing Gemma smoke training on CPU")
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
}
(output_dir / "runtime_environment_preflight.json").write_text(
    json.dumps(runtime, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(runtime, indent=2, ensure_ascii=False))
print("Gemma smoke environment/config/data preflight passed.")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
fi

python scripts/check_gemma2_response_only_template.py \
  --model_name google/gemma-2-9b-it \
  --data_file data/sft/direct_json_v2/train_chat.jsonl \
  --sample_index 0 \
  --output_json "$TEMPLATE_REPORT"

if [[ -f "$OUTPUT_DIR/run_summary.json" && -d "$OUTPUT_DIR/final_adapter" ]]; then
  echo "Gemma smoke output already appears complete; validating it without retraining."
else
  python scripts/train_lora_sft.py --config "$CONFIG_PATH"
fi

python - <<'PY'
import json
import os
import re
from pathlib import Path

output = Path(os.environ["OUTPUT_DIR"])
required_files = [
    output / "runtime_environment_preflight.json",
    output / "gemma_template_diagnostic.json",
    output / "training_config_resolved.json",
    output / "training_metrics.json",
    output / "eval_metrics.json",
    output / "run_summary.json",
    output / "final_adapter" / "adapter_config.json",
    output / "final_adapter" / "tokenizer_config.json",
]
missing = [str(path) for path in required_files if not path.is_file()]
if not any((output / "final_adapter" / name).is_file() for name in ("adapter_model.safetensors", "adapter_model.bin")):
    missing.append(str(output / "final_adapter/adapter_model.safetensors|adapter_model.bin"))
if missing:
    raise SystemExit("ERROR: incomplete Gemma smoke artifacts: " + ", ".join(missing))

checkpoints = []
for path in output.glob("checkpoint-*"):
    match = re.fullmatch(r"checkpoint-(\d+)", path.name)
    if match and path.is_dir() and (path / "trainer_state.json").is_file():
        checkpoints.append(int(match.group(1)))
if not checkpoints:
    raise SystemExit("ERROR: Gemma smoke run did not save a checkpoint")

template = json.loads((output / "gemma_template_diagnostic.json").read_text(encoding="utf-8"))
summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
if template.get("status") != "PASS" or template.get("actual_collator_supervised_label_count", 0) <= 0:
    raise SystemExit("ERROR: Gemma tokenizer/collator diagnostic did not pass")
if summary.get("model_name") != "google/gemma-2-9b-it":
    raise SystemExit("ERROR: smoke run summary has the wrong base model")
if summary.get("actual_train_rows_used") != 32 or summary.get("actual_dev_rows_used") != 16:
    raise SystemExit("ERROR: smoke run used unexpected train/dev counts")
if summary.get("seed") != 42 or not summary.get("seed_initialized_before_model_loading"):
    raise SystemExit("ERROR: smoke run did not confirm seed 42 initialization")
if not summary.get("completion_collator_loss_used") or summary.get("full_conversation_loss_used"):
    raise SystemExit("ERROR: smoke run did not use response-only completion-collator loss")
gemma = summary.get("gemma_model_validation", {})
if (
    gemma.get("model_type") != "gemma2"
    or gemma.get("loaded_in_4bit") is not True
    or gemma.get("cpu_or_disk_offload_detected") is not False
):
    raise SystemExit(f"ERROR: Gemma model validation failed: {gemma}")
if not gemma.get("target_module_counts") or any(count <= 0 for count in gemma["target_module_counts"].values()):
    raise SystemExit(f"ERROR: one or more Gemma LoRA targets were absent: {gemma}")
if summary.get("trainable_parameters", 0) <= 0:
    raise SystemExit("ERROR: smoke run reports zero trainable parameters")
if not 0 < summary.get("trainable_percentage", 0) < 5:
    raise SystemExit(
        f"ERROR: implausible Gemma LoRA trainable percentage: {summary.get('trainable_percentage')}"
    )

result = {
    "status": "PASS",
    "base_model": summary["model_name"],
    "train_rows": summary["actual_train_rows_used"],
    "dev_rows": summary["actual_dev_rows_used"],
    "checkpoint_steps": sorted(checkpoints),
    "trainable_parameters": summary["trainable_parameters"],
    "trainable_percentage": summary["trainable_percentage"],
    "eval_loss": summary.get("eval_loss"),
    "response_only_mechanism": summary.get("data_collator"),
    "loaded_in_4bit": True,
    "target_module_counts": gemma["target_module_counts"],
    "cpu_or_disk_offload_detected": False,
}
(output / "smoke_training_validation.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(result, indent=2, ensure_ascii=False))
print("GEMMA SMOKE TRAINING PASSED. Run the 5-example SFT-dev inference smoke next.")
PY
