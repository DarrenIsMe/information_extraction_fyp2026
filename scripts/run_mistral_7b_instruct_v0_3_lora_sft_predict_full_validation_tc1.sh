#!/bin/bash

set -euo pipefail

PROJECT_DIR="${FORCE_PROJECT_ROOT:-$PWD}"
BASE_MODEL="mistralai/Mistral-7B-Instruct-v0.3"
ADAPTER_PATH="outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_full_1epoch/final_adapter"
OUTPUT_DIR="outputs/mistral_7b_instruct_v0_3_lora_sft_eval/direct_json_v2_response_only_truncation_fixed_full_1epoch"
RUN_NAME="mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch_validation_full"

cd "$PROJECT_DIR"
mkdir -p outputs/logs
mkdir -p "$OUTPUT_DIR"

echo "Date: $(date)"
echo "Working directory: $(pwd)"
echo "Base model: $BASE_MODEL"
echo "Adapter path: $ADAPTER_PATH"
echo "Output directory: $OUTPUT_DIR"
echo "Run name: $RUN_NAME"

# Activate the research environment before launching.


echo "which python: $(which python)"
python - <<'PY'
import importlib.metadata as metadata
import sys

print("Python executable:", sys.executable)
print("Python version:", sys.version.replace("\n", " "))

for package in ["torch", "transformers", "trl", "peft", "bitsandbytes", "tokenizers"]:
    try:
        print(f"{package} version:", metadata.version(package))
    except metadata.PackageNotFoundError:
        print(f"{package} version: NOT INSTALLED")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "WARNING: nvidia-smi not found on PATH."
fi

python - <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    print("ERROR: CUDA is not available inside this job. Refusing to run Mistral LoRA full validation inference on CPU.", file=sys.stderr)
    sys.exit(1)

print("CUDA check passed.")
print("CUDA device count:", torch.cuda.device_count())
print("CUDA device 0:", torch.cuda.get_device_name(0))
print("bf16 supported:", torch.cuda.is_bf16_supported())
PY

python - <<'PY'
import json
import sys
from pathlib import Path

from scripts.predict_lora_sft import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE, build_messages, load_split, load_tokenizer

base_model = "mistralai/Mistral-7B-Instruct-v0.3"
adapter_path = Path("outputs/mistral_7b_instruct_v0_3_lora_sft/direct_json_v2_response_only_truncation_fixed_full_1epoch/final_adapter")
output_dir = Path("outputs/mistral_7b_instruct_v0_3_lora_sft_eval/direct_json_v2_response_only_truncation_fixed_full_1epoch")

if not adapter_path.exists():
    print(f"ERROR: Adapter path not found: {adapter_path}", file=sys.stderr)
    sys.exit(1)

tokenizer_config_path = adapter_path / "tokenizer_config.json"
if not tokenizer_config_path.exists():
    print(f"ERROR: Adapter tokenizer_config.json not found: {tokenizer_config_path}", file=sys.stderr)
    sys.exit(1)

tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
saved_template = tokenizer_config.get("chat_template", "")
required_template_parts = ["[INST]", "[/INST]", "{% generation %}", "{% endgeneration %}", "eos_token"]
missing_template_parts = [part for part in required_template_parts if part not in saved_template]
if missing_template_parts:
    print(f"ERROR: Adapter tokenizer does not contain the saved Mistral training chat template parts: {missing_template_parts}", file=sys.stderr)
    sys.exit(1)

tokenizer = load_tokenizer(base_model, adapter_path, trust_remote_code=False)
print("Tokenizer source selected by predict_lora_sft.py: adapter tokenizer with Mistral inference template override")
print(f"Adapter tokenizer path: {adapter_path}")
print(f"Base model used for weights: {base_model}")
print("Saved adapter tokenizer contains Mistral training chat template: true")
print("Tokenizer bos_token:", repr(tokenizer.bos_token))
print("Tokenizer eos_token:", repr(tokenizer.eos_token))
print("Tokenizer eos_token_id:", tokenizer.eos_token_id)

data = load_split("validation", None).head(1).copy()
messages = build_messages(data.iloc[0]["text"])
rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
system_message = SYSTEM_PROMPT
user_message = USER_PROMPT_TEMPLATE.format(article_text=str(data.iloc[0]["text"]))
expected_prompt_body = system_message + "\n\n" + user_message
system_start = rendered.find(system_message)
user_start = rendered.find(user_message)
inst_start = rendered.find("[INST]")
inst_end = rendered.find("[/INST]")

if expected_prompt_body not in rendered:
    print('ERROR: Rendered Mistral generation prompt does not contain system + "\\n\\n" + user.', file=sys.stderr)
    sys.exit(1)
if inst_start < 0 or inst_start > system_start:
    print("ERROR: [INST] does not occur before system/user content.", file=sys.stderr)
    sys.exit(1)
if inst_end < 0 or inst_end < user_start + len(user_message):
    print("ERROR: [/INST] does not occur after the user content.", file=sys.stderr)
    sys.exit(1)
if rendered.find("[INST]", inst_end + len("[/INST]")) >= 0:
    print("ERROR: Rendered inference prompt contains an extra [INST] after [/INST].", file=sys.stderr)
    sys.exit(1)
if "{% generation %}" in rendered or "{% endgeneration %}" in rendered:
    print("ERROR: Rendered inference prompt contains raw TRL generation markers.", file=sys.stderr)
    sys.exit(1)
if '"food_safety_event"' in rendered[inst_end + len("[/INST]"):]:
    print("ERROR: Rendered inference prompt appears to include an assistant/gold JSON response.", file=sys.stderr)
    sys.exit(1)

preview_start = max(system_start - 20, 0)
preview_end = min(user_start + 120, len(rendered))
print("Rendered Mistral generation prompt format check: passed")
print("Rendered prompt separator preview repr:")
print(repr(rendered[preview_start:preview_end]))
print("Rendered prompt tail repr:")
print(repr(rendered[max(inst_end - 60, 0):inst_end + len("[/INST]") + 20]))
print("Decoded output handling: predict_lora_sft.py decodes output_ids after the prompt length only.")
print("EOS handling: predict_lora_sft.py uses tokenizer.eos_token_id plus any known Llama/Qwen stop tokens; for Mistral this resolves to the tokenizer EOS.")
print(f"Full validation outputs will be isolated under: {output_dir}")
PY

python scripts/predict_lora_sft.py \
  --base_model "$BASE_MODEL" \
  --adapter_path "$ADAPTER_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --run_name "$RUN_NAME" \
  --split validation \
  --max_new_tokens 256 \
  --max_input_tokens 3072 \
  --missing_value N/A \
  --resume

echo "Mistral-7B-Instruct-v0.3 LoRA-SFT full validation inference job completed at $(date)"
