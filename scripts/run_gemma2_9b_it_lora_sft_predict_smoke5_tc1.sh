#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="google/gemma-2-9b-it"
ADAPTER_PATH="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_smoke/final_adapter"
SMOKE_TRAIN_REPORT="outputs/gemma2_9b_it_lora_sft/direct_json_v2_response_only_smoke/smoke_training_validation.json"
PROCESSED_DEV_DIR="outputs/gemma2_9b_it_lora_sft_eval/sft_dev_inference_inputs"
OUTPUT_DIR="outputs/gemma2_9b_it_lora_sft_eval/direct_json_v2_response_only_smoke_sft_dev5"
RUN_NAME="gemma2_9b_it_lora_sft_direct_json_v2_response_only_smoke_sft_dev5"

cd "$PROJECT_DIR"
mkdir -p outputs/logs "$PROCESSED_DEV_DIR" "$OUTPUT_DIR"

# Activate the research environment before launching.

export BASE_MODEL ADAPTER_PATH SMOKE_TRAIN_REPORT PROCESSED_DEV_DIR OUTPUT_DIR RUN_NAME

python - <<'PY'
import json
import os
from pathlib import Path

import torch

report_path = Path(os.environ["SMOKE_TRAIN_REPORT"])
adapter_path = Path(os.environ["ADAPTER_PATH"])
if not report_path.is_file() or json.loads(report_path.read_text(encoding="utf-8")).get("status") != "PASS":
    raise SystemExit("ERROR: successful Gemma smoke training is required before smoke inference")
if not (adapter_path / "adapter_config.json").is_file():
    raise SystemExit(f"ERROR: Gemma smoke adapter is missing: {adapter_path}")
if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is unavailable; refusing Gemma inference on CPU")
properties = torch.cuda.get_device_properties(0)
if "V100" not in properties.name or properties.total_memory / 1024**3 < 30:
    raise SystemExit(f"ERROR: expected a 32 GB V100, found {properties.name}")
print(f"Gemma smoke-inference preflight passed on {properties.name}")
PY

python scripts/prepare_sft_dev_inference_data.py \
  --source data/sft/direct_json_v2/dev_chat.jsonl \
  --output_dir "$PROCESSED_DEV_DIR"

python - <<'PY'
import os
from pathlib import Path

from scripts.predict_lora_sft import (
    SYSTEM_PROMPT,
    build_messages,
    get_eos_token_ids,
    load_tokenizer,
)

base_model = os.environ["BASE_MODEL"]
adapter_path = Path(os.environ["ADAPTER_PATH"])
tokenizer = load_tokenizer(base_model, adapter_path, trust_remote_code=False)
messages = build_messages("Gemma template smoke article.")
rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
if SYSTEM_PROMPT + "\n\n" not in rendered:
    raise SystemExit("ERROR: Gemma inference template did not fold the system prompt into the user turn")
if "<start_of_turn>system" in rendered:
    raise SystemExit("ERROR: Gemma inference template rendered an unsupported system turn")
if not rendered.endswith("<start_of_turn>model\n"):
    raise SystemExit("ERROR: Gemma generation prompt does not end at the model response boundary")
if input_ids[0] != tokenizer.bos_token_id or input_ids.count(tokenizer.bos_token_id) != 1:
    raise SystemExit("ERROR: Gemma inference prompt does not contain exactly one leading BOS")
end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
stopping_ids = get_eos_token_ids(tokenizer)
if isinstance(stopping_ids, int):
    stopping_ids = [stopping_ids]
if end_of_turn_id not in (stopping_ids or []):
    raise SystemExit("ERROR: Gemma <end_of_turn> is not configured as a generation stop token")
print("Gemma inference template preflight passed.")
print("Rendered prompt repr:", repr(rendered))
PY

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --processed_dir "$PROCESSED_DEV_DIR" \
  --max_samples 5 \
  --max_new_tokens 256 \
  --max_input_tokens 3072 \
  --missing_value N/A \
  --debug \
  --no-resume

python - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

from src.evaluate import EVAL_FIELDS

output = Path(os.environ["OUTPUT_DIR"])
run_name = os.environ["RUN_NAME"]
prediction_path = output / f"{run_name}_predictions.csv"
run_summary_path = output / "run_summary.json"
predictions = pd.read_csv(prediction_path, dtype=str, keep_default_na=False)
if len(predictions) != 5 or predictions["docid"].nunique() != 5:
    raise SystemExit(f"ERROR: expected 5 unique smoke predictions, found {len(predictions)}")

failures = []
for _, row in predictions.iterrows():
    raw = row["raw_model_output"].strip()
    if "```" in raw:
        failures.append(f"docid={row['docid']}: markdown fence present")
        continue
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        failures.append(f"docid={row['docid']}: raw output is not pure JSON ({exc})")
        continue
    if list(parsed) != EVAL_FIELDS:
        failures.append(f"docid={row['docid']}: keys/order={list(parsed)}")
    if not all(isinstance(parsed.get(field), str) for field in EVAL_FIELDS):
        failures.append(f"docid={row['docid']}: one or more values are not strings")
    if any(not str(row[field]).strip() for field in EVAL_FIELDS):
        failures.append(f"docid={row['docid']}: blank normalized prediction value")
if failures:
    raise SystemExit("ERROR: Gemma smoke inference validation failed:\n" + "\n".join(failures))

summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
if summary.get("n_selected_rows") != 5:
    raise SystemExit("ERROR: smoke run summary does not report 5 selected SFT-dev rows")
if summary.get("parse_success_count") != 5 or summary.get("schema_success_count") != 5:
    raise SystemExit(f"ERROR: parse/schema smoke failures: {summary}")
if summary.get("missing_value") != "N/A":
    raise SystemExit("ERROR: smoke inference did not preserve the N/A missing-value convention")
result = {
    "status": "PASS",
    "dataset": "data/sft/direct_json_v2/dev_chat.jsonl",
    "official_validation_used": False,
    "n_examples": 5,
    "parse_success_count": 5,
    "schema_success_count": 5,
    "pure_json_count": 5,
    "exact_seven_string_field_count": 5,
    "markdown_or_explanation_count": 0,
    "max_new_tokens": 256,
    "max_input_tokens": 3072,
    "do_sample": False,
}
(output / "smoke_inference_validation.json").write_text(
    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(result, indent=2, ensure_ascii=False))
print("GEMMA 5-EXAMPLE SFT-DEV INFERENCE SMOKE PASSED.")
PY
