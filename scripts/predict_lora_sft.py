"""
Run LoRA/SFT extraction inference and evaluate against the FORCE validation set.

This script loads a Llama 3.1 base model plus a PEFT LoRA adapter, generates
seven-field JSON predictions, and evaluates them with the existing project
metrics in src/evaluate.py.

Example smoke test:
    python scripts/predict_lora_sft.py \
      --base_model meta-llama/Llama-3.1-8B-Instruct \
      --adapter_path outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter \
      --output_dir outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_smoke5 \
      --run_name llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_smoke5 \
      --split validation \
      --max_samples 5

Example full validation run:
    python scripts/predict_lora_sft.py \
      --base_model meta-llama/Llama-3.1-8B-Instruct \
      --adapter_path outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter \
      --output_dir outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256 \
      --run_name llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full \
      --split validation \
      --max_new_tokens 256
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options
from src.document_ids import read_checkpoint, read_prediction_split, validate_docids
from src.evaluate import (
    EVAL_FIELDS,
    evaluate_predictions,
    exact_match,
    jaccard_similarity,
    json_to_prediction_row,
    parse_json_safely,
    token_f1,
    value_to_string,
)


SYSTEM_PROMPT = "You are an information extraction system for food safety news monitoring. Return only valid JSON."

USER_PROMPT_TEMPLATE = """Read the article and extract the required food safety information.

Return only a valid JSON object with exactly these seven keys and string values:
{{
  "food_safety_event": "",
  "organization": "",
  "product": "",
  "cause": "",
  "disease": "",
  "number_of_people_affected": "",
  "location": ""
}}

Rules:
- Do not include markdown, explanations, or reasoning.
- Use "N/A" when the dataset gold label indicates no available value for a field. Every value must be a string. Do not use null, arrays, lists, dictionaries, or nested JSON.
- Keep values concise and directly supported by the article.

Article:
\"\"\"{article_text}\"\"\""""

TASK2_FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]

TASK2_USER_PROMPT_TEMPLATE = """Read the article and extract the required food safety information.

Return only a valid JSON object with exactly these six keys and string values:
{{
  "organization": "",
  "product": "",
  "cause": "",
  "disease": "",
  "number_of_people_affected": "",
  "location": ""
}}

Rules:
- Do not include markdown, explanations, or reasoning.
- Use "N/A" when the dataset gold label indicates no available value for a field. Every value must be a string. Do not use null, arrays, lists, dictionaries, or nested JSON.
- Keep values concise and directly supported by the article.

Article:
\"\"\"{article_text}\"\"\""""


MISTRAL_INFERENCE_CHAT_TEMPLATE = """{{ bos_token }}{% set ns = namespace(system_message='', seen_user=false, rendered_first_user=false) %}
{%- for message in messages %}
{%- set role = message['role'] %}
{%- set content = message['content'] | trim %}
{%- if role == 'system' %}
{%- if ns.seen_user or ns.rendered_first_user %}
{{ raise_exception('Mistral inference chat template expects the system message before the first user message.') }}
{%- endif %}
{%- set ns.system_message = content %}
{%- elif role == 'user' %}
{%- set ns.seen_user = true %}
{%- if not ns.rendered_first_user %}
[INST] {% if ns.system_message %}{{ ns.system_message }}

{% endif %}{{ content }} [/INST]
{%- set ns.rendered_first_user = true %}
{%- else %}
[INST] {{ content }} [/INST]
{%- endif %}
{%- elif role == 'assistant' %}
 {{ content }}{{ eos_token }}
{%- else %}
{{ raise_exception('Unsupported role for Mistral inference chat template: ' ~ role) }}
{%- endif %}
{%- endfor %}"""


GEMMA_INFERENCE_CHAT_TEMPLATE = """{{- bos_token -}}{%- set ns = namespace(system_message='', seen_turn=false, first_user=true) -%}
{%- for message in messages -%}
{%- set role = message['role'] -%}
{%- set content = message['content'] | trim -%}
{%- if role == 'system' -%}
{%- if ns.seen_turn or ns.system_message -%}
{{ raise_exception('Gemma inference chat template expects exactly one optional system message before the first user turn.') }}
{%- endif -%}
{%- set ns.system_message = content -%}
{%- elif role == 'user' -%}
{{- '<start_of_turn>user\n' -}}
{%- if ns.first_user and ns.system_message -%}
{{- ns.system_message -}}{{- '\n\n' -}}
{%- endif -%}
{{- content -}}{{- '<end_of_turn>\n' -}}
{%- set ns.seen_turn = true -%}
{%- set ns.first_user = false -%}
{%- elif role == 'assistant' -%}
{{- '<start_of_turn>model\n' -}}{{- content -}}{{- '<end_of_turn>\n' -}}
{%- else -%}
{{ raise_exception('Unsupported role for Gemma inference chat template: ' ~ role) }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<start_of_turn>model\n' -}}
{%- endif -%}"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LoRA/SFT inference and evaluation for food safety IE.")
    parser.add_argument("--base_model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument(
        "--adapter_path",
        default="outputs/llama3_1_8b_lora_sft/direct_json_v2_response_only_full_1epoch/final_adapter",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch",
    )
    parser.add_argument("--split", choices=["train", "validation", "test"], default="validation")
    parser.add_argument("--processed_dir", default=None)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_input_tokens", type=int, default=3072)
    parser.add_argument(
        "--output_schema",
        choices=["joint_7field", "task2_only_v1"],
        default="joint_7field",
        help="Output schema. The existing seven-field behavior remains the default.",
    )
    parser.add_argument(
        "--fewshot_examples_json",
        default=None,
        help="Optional fixed train-only conversational demonstrations. Defaults to zero-shot.",
    )
    parser.add_argument("--missing_value", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    add_model_loading_args(parser)
    return parser.parse_args()


def resolve_output_schema(output_schema: str) -> tuple[list[str], str]:
    if output_schema == "joint_7field":
        return list(EVAL_FIELDS), USER_PROMPT_TEMPLATE
    if output_schema == "task2_only_v1":
        return list(TASK2_FIELDS), TASK2_USER_PROMPT_TEMPLATE
    raise ValueError(f"Unsupported output schema: {output_schema}")


def safe_name(value: str) -> str:
    return (
        value.replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace(" ", "_")
        .replace(".", "_")
    )


def default_run_name(adapter_path: str, split: str) -> str:
    adapter_parent = Path(adapter_path).parent.name
    normalized_adapter_path = adapter_path.replace("\\", "/").lower()
    if "llama3_1_8b_lora_sft" in normalized_adapter_path:
        return f"llama3_1_8b_lora_sft_{adapter_parent}_{split}"
    if "qwen2_5_7b_lora_sft" in normalized_adapter_path:
        return f"qwen2_5_7b_lora_sft_{adapter_parent}_{split}"
    if adapter_parent:
        return f"lora_sft_{adapter_parent}_{split}"
    return f"lora_sft_{safe_name(Path(adapter_path).name)}_{split}"


def load_split(split: str, processed_dir: str | None) -> pd.DataFrame:
    return read_prediction_split(split, processed_dir)


def load_fewshot_examples(path: str | None) -> list[dict[str, str]]:
    if path is None:
        return []

    fewshot_path = Path(path)
    if not fewshot_path.is_file():
        raise FileNotFoundError(f"Few-shot demonstration file not found: {fewshot_path}")
    with fewshot_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if payload.get("source_split") not in {"train", "SFT train only"}:
        raise ValueError("Few-shot demonstrations must explicitly declare source_split=train.")
    examples = payload.get("examples")
    if not isinstance(examples, list) or len(examples) != 3:
        raise ValueError("The controlled few-shot file must contain exactly three examples.")

    expected_event_order = ["Food Recall", "Foodborne Disease Outbreak", "Neither"]
    validated = []
    for index, example in enumerate(examples):
        if not isinstance(example, dict):
            raise ValueError(f"Few-shot example {index + 1} is not an object.")
        article = example.get("article")
        assistant_json = example.get("assistant_json")
        if not isinstance(article, str) or not article.strip():
            raise ValueError(f"Few-shot example {index + 1} has no article text.")
        if not isinstance(assistant_json, str):
            raise ValueError(f"Few-shot example {index + 1} has no assistant_json string.")
        parsed = parse_json_safely(assistant_json)
        if parsed is None or list(parsed.keys()) != EVAL_FIELDS:
            raise ValueError(
                f"Few-shot example {index + 1} does not contain the seven ordered fields."
            )
        if not all(isinstance(parsed[field], str) for field in EVAL_FIELDS):
            raise ValueError(f"Few-shot example {index + 1} fields must all be strings.")
        if parsed["food_safety_event"] != expected_event_order[index]:
            raise ValueError(
                "Few-shot examples must be ordered Food Recall, "
                "Foodborne Disease Outbreak, Neither."
            )
        validated.append(
            {
                "docid": value_to_string(example.get("docid", "")),
                "article": article,
                "assistant_json": assistant_json,
            }
        )
    return validated


def build_messages(
    article_text: Any,
    fewshot_examples: list[dict[str, str]] | None = None,
    user_prompt_template: str = USER_PROMPT_TEMPLATE,
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in fewshot_examples or []:
        messages.append(
            {
                "role": "user",
                "content": user_prompt_template.format(article_text=example["article"]),
            }
        )
        messages.append({"role": "assistant", "content": example["assistant_json"]})
    messages.append(
        {
            "role": "user",
            "content": user_prompt_template.format(
                article_text=value_to_string(article_text)
            ),
        }
    )
    return messages


def load_tokenizer(
    base_model: str, adapter_path: Path,
    trust_remote_code: bool = False, model_revision: str | None = None,
) -> Any:
    from transformers import AutoTokenizer

    tokenizer_source = adapter_path if (adapter_path / "tokenizer_config.json").exists() else base_model
    # A tokenizer saved in a local adapter is separate from the Hub base revision.
    revision = None if tokenizer_source == adapter_path else model_revision
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **pretrained_options(trust_remote_code, revision))
    if "gemma" in base_model.lower():
        tokenizer.chat_template = GEMMA_INFERENCE_CHAT_TEMPLATE
        print(
            "Applied Gemma inference chat template: the system instruction is folded into "
            "the first user turn and generation begins at <start_of_turn>model."
        )
    if "mistral" in base_model.lower() and tokenizer_source == adapter_path:
        saved_template = getattr(tokenizer, "chat_template", "") or ""
        if "[INST]" in saved_template and "{% generation %}" in saved_template:
            tokenizer.chat_template = MISTRAL_INFERENCE_CHAT_TEMPLATE
            print(
                "Loaded tokenizer from adapter path and applied Mistral inference chat template "
                "so add_generation_prompt renders '<s>[INST] system\\n\\nuser [/INST]' without a gold response."
            )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(
    base_model: str, adapter_path: Path,
    trust_remote_code: bool = False, model_revision: str | None = None,
) -> Any:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="auto",
        **pretrained_options(trust_remote_code, model_revision),
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model


def get_hf_device_map(model: Any) -> Any:
    device_map = getattr(model, "hf_device_map", None)
    if device_map is not None:
        return device_map
    base_model = getattr(model, "base_model", None)
    return getattr(base_model, "hf_device_map", None)


def print_model_device_report(model: Any) -> None:
    input_device = get_input_device(model)
    device_map = get_hf_device_map(model)
    print(f"Model input device: {input_device}")
    if device_map is None:
        print("model.hf_device_map: not available")
        return

    print(f"model.hf_device_map: {device_map}")
    mapped_devices = {str(device).lower() for device in device_map.values()}
    if any("cpu" in device or "disk" in device for device in mapped_devices):
        print(
            "WARNING: Some model modules are mapped to CPU or disk. "
            "Generation may be extremely slow or appear to hang."
        )


def get_input_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise RuntimeError("Model has no parameters; cannot choose input device.") from exc


def get_eos_token_ids(tokenizer: Any) -> int | list[int] | None:
    eos_ids = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_ids.extend(tokenizer.eos_token_id)
        else:
            eos_ids.append(tokenizer.eos_token_id)

    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    unk_id = tokenizer.unk_token_id
    if isinstance(eot_id, int) and eot_id >= 0 and eot_id != unk_id:
        eos_ids.append(eot_id)

    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != unk_id:
        eos_ids.append(im_end_id)

    end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if (
        isinstance(end_of_turn_id, int)
        and end_of_turn_id >= 0
        and end_of_turn_id != unk_id
        and end_of_turn_id in getattr(tokenizer, "all_special_ids", [])
    ):
        eos_ids.append(end_of_turn_id)

    unique_ids = []
    for token_id in eos_ids:
        if token_id not in unique_ids:
            unique_ids.append(token_id)

    if not unique_ids:
        return None
    if len(unique_ids) == 1:
        return unique_ids[0]
    return unique_ids


def count_generated_tokens(output_ids: Any, input_length: int) -> int:
    return int(output_ids.shape[-1] - input_length)


def build_prompt_diagnostics(
    tokenizer: Any,
    messages: list[dict[str, str]],
    target_article_text: str,
    max_input_tokens: int,
    fewshot_examples: list[dict[str, str]],
    user_prompt_template: str = USER_PROMPT_TEMPLATE,
) -> dict[str, Any]:
    """Measure target retention under the predictor's existing left truncation."""
    full_input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    if hasattr(full_input_ids, "tolist"):
        full_input_ids = full_input_ids.tolist()
    if full_input_ids and isinstance(full_input_ids[0], list):
        full_input_ids = full_input_ids[0]

    rendered_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    target_start = rendered_prompt.rfind(target_article_text)
    if target_start < 0:
        raise RuntimeError("Could not locate the target article in the rendered chat prompt.")
    target_end = target_start + len(target_article_text)

    try:
        offset_encoding = tokenizer(
            rendered_prompt,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
    except (NotImplementedError, ValueError) as error:
        raise RuntimeError(
            "Prompt diagnostics require the existing fast tokenizer with offset mappings."
        ) from error

    offset_ids = offset_encoding["input_ids"]
    offsets = offset_encoding["offset_mapping"]
    if offset_ids != full_input_ids:
        if len(full_input_ids) == len(offset_ids) + 1 and full_input_ids[1:] == offset_ids:
            offsets = [(0, 0), *offsets]
        elif len(offset_ids) == len(full_input_ids) + 1 and offset_ids[1:] == full_input_ids:
            offsets = offsets[1:]
        else:
            raise RuntimeError(
                "Rendered-prompt tokenization differs from apply_chat_template; "
                "refusing to report unreliable truncation diagnostics."
            )

    target_token_indices = [
        index
        for index, (start, end) in enumerate(offsets)
        if end > target_start and start < target_end and end > start
    ]
    truncation_start = max(0, len(full_input_ids) - max_input_tokens)
    retained_target_tokens = sum(
        token_index >= truncation_start for token_index in target_token_indices
    )
    target_token_count = len(target_token_indices)
    demonstration_token_indices: set[int] = set()
    fully_retained_fewshot_examples = 0
    search_start = 0
    for example in fewshot_examples:
        demo_user_content = user_prompt_template.format(article_text=example["article"])
        user_start = rendered_prompt.find(demo_user_content, search_start)
        if user_start < 0:
            raise RuntimeError("Could not locate a demonstration user message in the prompt.")
        assistant_start = rendered_prompt.find(
            example["assistant_json"], user_start + len(demo_user_content)
        )
        if assistant_start < 0:
            raise RuntimeError("Could not locate a demonstration assistant message in the prompt.")
        example_end = assistant_start + len(example["assistant_json"])
        example_token_indices = [
            index
            for index, (start, end) in enumerate(offsets)
            if end > user_start and start < example_end and end > start
        ]
        demonstration_token_indices.update(example_token_indices)
        if example_token_indices and all(
            token_index >= truncation_start for token_index in example_token_indices
        ):
            fully_retained_fewshot_examples += 1
        search_start = example_end

    demonstration_token_count = len(demonstration_token_indices)
    retained_demonstration_tokens = sum(
        token_index >= truncation_start
        for token_index in demonstration_token_indices
    )

    return {
        "prompt_token_count_before_truncation": len(full_input_ids),
        "input_token_count_after_truncation": min(
            len(full_input_ids), max_input_tokens
        ),
        "prompt_tokens_removed": max(0, len(full_input_ids) - max_input_tokens),
        "demonstration_token_count": demonstration_token_count,
        "demonstration_tokens_retained": retained_demonstration_tokens,
        "demonstration_tokens_removed": (
            demonstration_token_count - retained_demonstration_tokens
        ),
        "fewshot_examples_fully_retained": fully_retained_fewshot_examples,
        "demonstrations_truncated": (
            retained_demonstration_tokens < demonstration_token_count
        ),
        "target_article_token_count": target_token_count,
        "target_article_truncated": retained_target_tokens < target_token_count,
        "target_article_tokens_retained": retained_target_tokens,
        "target_article_tokens_removed": target_token_count - retained_target_tokens,
        "fewshot_example_count": len(fewshot_examples),
    }


def generate_response(
    model: Any,
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    max_input_tokens: int,
    sample_index: int,
    total_samples: int,
    docid: str,
    debug: bool,
    target_article_text: str | None = None,
    fewshot_examples: list[dict[str, str]] | None = None,
    user_prompt_template: str = USER_PROMPT_TEMPLATE,
    return_prompt_diagnostics: bool = False,
) -> str | tuple[str, dict[str, Any]]:
    import torch
    from transformers import GenerationConfig

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    prompt_diagnostics = None
    if return_prompt_diagnostics:
        if target_article_text is None:
            raise ValueError(
                "target_article_text is required when prompt diagnostics are requested."
            )
        prompt_diagnostics = build_prompt_diagnostics(
            tokenizer=tokenizer,
            messages=messages,
            target_article_text=target_article_text,
            max_input_tokens=max_input_tokens,
            fewshot_examples=fewshot_examples or [],
            user_prompt_template=user_prompt_template,
        )
    original_input_length = int(input_ids.shape[-1])
    if prompt_diagnostics is not None and original_input_length != prompt_diagnostics[
        "prompt_token_count_before_truncation"
    ]:
        raise RuntimeError("Prompt diagnostic token count does not match generation input.")
    if original_input_length > max_input_tokens:
        print(
            f"WARNING: sample {sample_index + 1}/{total_samples} docid={docid} "
            f"input length {original_input_length} exceeds max_input_tokens={max_input_tokens}. "
            "Keeping the most recent tokens."
        )
        input_ids = input_ids[:, -max_input_tokens:]

    input_length = int(input_ids.shape[-1])
    input_ids = input_ids.to(get_input_device(model))
    attention_mask = torch.ones_like(input_ids)
    eos_token_id = get_eos_token_ids(tokenizer)
    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_token_id,
    )

    print(
        f"Before generation [{sample_index + 1}/{total_samples}] docid={docid} "
        f"input_tokens={input_length} original_input_tokens={original_input_length} "
        f"max_new_tokens={max_new_tokens} model_device={get_input_device(model)} "
        f"eos_token_id={eos_token_id}"
    )
    device_map = get_hf_device_map(model)
    if device_map is not None:
        print(f"hf_device_map [{sample_index + 1}/{total_samples}] docid={docid}: {device_map}")
    if debug:
        print(f"Debug [{sample_index + 1}/{total_samples}] messages roles: {[msg['role'] for msg in messages]}")

    started_at = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
        )
    generation_seconds = time.perf_counter() - started_at

    generated_ids = output_ids[0, input_ids.shape[-1] :]
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    generated_token_count = count_generated_tokens(output_ids, input_length)
    print(
        f"After generation [{sample_index + 1}/{total_samples}] docid={docid} "
        f"generation_seconds={generation_seconds:.2f} generated_tokens={generated_token_count}"
    )
    print(f"Raw output preview [{sample_index + 1}/{total_samples}] docid={docid}: {raw_output[:300]}")
    if return_prompt_diagnostics:
        return raw_output, prompt_diagnostics
    return raw_output


def schema_success(parsed: dict[str, Any] | None, output_fields: list[str]) -> bool:
    if parsed is None:
        return False
    if set(parsed.keys()) != set(output_fields):
        return False
    return all(isinstance(parsed.get(field), str) for field in output_fields)


def build_prediction_record(
    sample_index: int,
    row: pd.Series,
    raw_output: str,
    missing_value: str | None = None,
    prompt_diagnostics: dict[str, Any] | None = None,
    output_fields: list[str] | None = None,
) -> dict[str, Any]:
    output_fields = output_fields or list(EVAL_FIELDS)
    docid = value_to_string(row.get("docid", sample_index))
    parsed = parse_json_safely(raw_output)
    prediction_fields = json_to_prediction_row(docid, raw_output, fields=output_fields)

    record = {
        "sample_index": sample_index,
        "docid": docid,
        "raw_model_output": raw_output,
        "parse_success": parsed is not None,
        "schema_success": schema_success(parsed, output_fields),
    }
    if prompt_diagnostics is not None:
        record.update(prompt_diagnostics)

    for article_col in ["title", "text"]:
        if article_col in row.index:
            record[article_col] = row[article_col]

    for field in output_fields:
        field_value = prediction_fields[field]
        if missing_value is not None and value_to_string(field_value).strip() == "":
            field_value = missing_value
        record[field] = field_value
        if field in row.index:
            record[f"gold_{field}"] = row[field]

    return record


PROMPT_DIAGNOSTIC_COLUMNS = [
    "prompt_token_count_before_truncation",
    "input_token_count_after_truncation",
    "prompt_tokens_removed",
    "demonstration_token_count",
    "demonstration_tokens_retained",
    "demonstration_tokens_removed",
    "fewshot_examples_fully_retained",
    "demonstrations_truncated",
    "target_article_token_count",
    "target_article_truncated",
    "target_article_tokens_retained",
    "target_article_tokens_removed",
    "fewshot_example_count",
]


def load_existing_predictions(
    path: Path, *, required_fields=EVAL_FIELDS, selected_docids=None,
) -> pd.DataFrame:
    return read_checkpoint(path, required_fields, selected_docids)


def save_predictions(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False, encoding="utf-8")


def build_per_sample_evaluation(
    predictions: pd.DataFrame,
    gold: pd.DataFrame,
    output_fields: list[str] | None = None,
) -> pd.DataFrame:
    output_fields = output_fields or list(EVAL_FIELDS)
    rows = []
    merged = gold[["docid"] + output_fields].merge(
        predictions[["docid"] + output_fields],
        on="docid",
        how="inner",
        suffixes=("_gold", "_pred"),
    )

    for _, row in merged.iterrows():
        sample_row = {"docid": row["docid"]}
        exact_scores = []
        token_scores = []
        jaccard_scores = []

        for field in output_fields:
            pred_value = row[f"{field}_pred"]
            gold_value = row[f"{field}_gold"]
            field_exact = exact_match(pred_value, gold_value)
            field_token_f1 = token_f1(pred_value, gold_value)
            field_jaccard = jaccard_similarity(pred_value, gold_value)

            sample_row[f"{field}_exact_match"] = field_exact
            sample_row[f"{field}_token_f1"] = field_token_f1
            sample_row[f"{field}_jaccard_similarity"] = field_jaccard
            exact_scores.append(field_exact)
            token_scores.append(field_token_f1)
            jaccard_scores.append(field_jaccard)

        sample_row["sample_average_exact_match"] = sum(exact_scores) / len(exact_scores)
        sample_row["sample_average_token_f1"] = sum(token_scores) / len(token_scores)
        sample_row["sample_average_jaccard_similarity"] = sum(jaccard_scores) / len(jaccard_scores)
        rows.append(sample_row)

    return pd.DataFrame(rows)


def append_experiment_log(
    log_path: Path,
    run_info: dict[str, Any],
    overall: dict[str, Any],
    per_field: pd.DataFrame,
    output_fields: list[str] | None = None,
) -> None:
    output_fields = output_fields or list(EVAL_FIELDS)
    per_field_by_name = per_field.set_index("field").to_dict(orient="index")
    log_row = {
        **run_info,
        **overall,
    }

    for field in output_fields:
        scores = per_field_by_name[field]
        log_row[f"{field}_exact_match"] = scores["exact_match"]
        log_row[f"{field}_exact_f1"] = scores["exact_f1"]
        log_row[f"{field}_token_f1"] = scores["token_f1"]
        log_row[f"{field}_jaccard_similarity"] = scores["jaccard_similarity"]

    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_log = pd.DataFrame([log_row])
    if log_path.exists():
        old_log = pd.read_csv(log_path, dtype=str, keep_default_na=False)
        if "run_name" in old_log.columns:
            old_log = old_log[old_log["run_name"] != value_to_string(run_info["run_name"])]
        log_df = pd.concat([old_log, new_log], ignore_index=True, sort=False)
    else:
        log_df = new_log
    log_df.to_csv(log_path, index=False, encoding="utf-8")


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def build_prompt_diagnostics_summary(predictions: pd.DataFrame) -> dict[str, Any]:
    required_columns = [
        "prompt_token_count_before_truncation",
        "demonstration_token_count",
        "target_article_token_count",
        "target_article_truncated",
        "target_article_tokens_retained",
        "demonstration_tokens_retained",
        "demonstrations_truncated",
        "fewshot_examples_fully_retained",
    ]
    missing = [column for column in required_columns if column not in predictions.columns]
    if missing:
        raise ValueError(f"Prediction records are missing prompt diagnostics: {missing}")

    truncated = (
        predictions["target_article_truncated"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    retained = pd.to_numeric(
        predictions["target_article_tokens_retained"], errors="raise"
    )
    prompt_tokens = pd.to_numeric(
        predictions["prompt_token_count_before_truncation"], errors="raise"
    )
    demonstration_tokens = pd.to_numeric(
        predictions["demonstration_token_count"], errors="raise"
    )
    retained_demonstration_tokens = pd.to_numeric(
        predictions["demonstration_tokens_retained"], errors="raise"
    )
    demonstrations_truncated = (
        predictions["demonstrations_truncated"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
    fully_retained_examples = pd.to_numeric(
        predictions["fewshot_examples_fully_retained"], errors="raise"
    )
    count = len(predictions)
    truncated_count = int(truncated.sum())
    return {
        "n_examples": count,
        "truncated_example_count": truncated_count,
        "truncated_example_percentage": (
            100.0 * truncated_count / count if count else 0.0
        ),
        "median_retained_target_tokens": float(retained.median()),
        "minimum_retained_target_tokens": int(retained.min()),
        "median_prompt_tokens_before_truncation": float(prompt_tokens.median()),
        "maximum_prompt_tokens_before_truncation": int(prompt_tokens.max()),
        "minimum_demonstration_tokens": int(demonstration_tokens.min()),
        "median_demonstration_tokens": float(demonstration_tokens.median()),
        "maximum_demonstration_tokens": int(demonstration_tokens.max()),
        "examples_with_truncated_demonstrations": int(
            demonstrations_truncated.sum()
        ),
        "median_retained_demonstration_tokens": float(
            retained_demonstration_tokens.median()
        ),
        "minimum_fully_retained_fewshot_examples": int(
            fully_retained_examples.min()
        ),
    }


def main() -> None:
    args = parse_args()
    output_fields, user_prompt_template = resolve_output_schema(args.output_schema)

    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")
    if args.max_input_tokens <= 0:
        raise ValueError("--max_input_tokens must be positive.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive.")

    adapter_path = Path(args.adapter_path)
    output_dir = Path(args.output_dir)
    run_name = args.run_name or default_run_name(args.adapter_path, args.split)

    prediction_path = output_dir / f"{run_name}_predictions.csv"
    evaluation_path = output_dir / f"{run_name}_evaluation.csv"
    per_sample_evaluation_path = output_dir / f"{run_name}_per_sample_evaluation.csv"
    evaluation_summary_path = output_dir / f"{run_name}_evaluation_summary.csv"
    prompt_diagnostics_path = output_dir / f"{run_name}_prompt_diagnostics.csv"
    prompt_diagnostics_summary_path = output_dir / "prompt_diagnostics_summary.json"
    run_summary_path = output_dir / "run_summary.json"
    experiment_log_path = output_dir / "experiment_log.csv"

    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter path not found: {adapter_path}")

    data = load_split(args.split, args.processed_dir)
    if args.max_samples is not None:
        data = data.head(args.max_samples).copy()
        print(f"SMOKE TEST: using first {len(data)} rows from split={args.split}.")

    if args.split == "test":
        missing_gold = True
    else:
        missing_gold = False

    print(f"Run name: {run_name}")
    print(f"Split: {args.split}")
    print(f"Rows selected: {len(data)}")
    print(f"Predictions will be saved incrementally to: {prediction_path}")

    existing_predictions = pd.DataFrame()
    if args.resume:
        existing_predictions = load_existing_predictions(
            prediction_path,
            required_fields=[*output_fields, "parse_success", "schema_success", *PROMPT_DIAGNOSTIC_COLUMNS],
            selected_docids=data["docid"],
        )
    completed_docids = set(existing_predictions["docid"].astype(str)) if "docid" in existing_predictions.columns else set()
    records = existing_predictions.to_dict("records") if not existing_predictions.empty else []

    tokenizer = load_tokenizer(args.base_model, adapter_path, args.trust_remote_code, args.model_revision)
    if args.output_schema != "joint_7field" and args.fewshot_examples_json is not None:
        raise ValueError("Few-shot demonstrations are not supported for task2_only_v1.")
    fewshot_examples = load_fewshot_examples(args.fewshot_examples_json)
    print(
        f"Prompt mode: {'fixed_3shot' if fewshot_examples else 'zero_shot'}; "
        f"demonstrations={len(fewshot_examples)}"
    )
    if fewshot_examples:
        print(
            "Few-shot train docids: "
            + ", ".join(example["docid"] for example in fewshot_examples)
        )
    model = load_model(args.base_model, adapter_path, args.trust_remote_code, args.model_revision)
    print_model_device_report(model)
    if "gemma" in args.base_model.lower():
        device_map = get_hf_device_map(model)
        if device_map is None:
            mapped_devices = {str(parameter.device).lower() for parameter in model.parameters()}
        else:
            mapped_devices = {str(device).lower() for device in device_map.values()}
        offloaded = sorted(
            device for device in mapped_devices if "cpu" in device or "disk" in device
        )
        if offloaded:
            raise RuntimeError(
                f"Gemma inference forbids CPU/disk offloading; detected devices: {offloaded}"
            )
        print(f"Gemma inference device-placement check passed: {sorted(mapped_devices)}")

    for sample_index, row in data.reset_index(drop=True).iterrows():
        docid = value_to_string(row.get("docid", sample_index))
        if docid in completed_docids:
            print(f"[{sample_index + 1}/{len(data)}] Skipping completed docid={docid}")
            continue

        target_article_text = value_to_string(row["text"])
        messages = build_messages(
            target_article_text,
            fewshot_examples=fewshot_examples,
            user_prompt_template=user_prompt_template,
        )
        raw_output, prompt_diagnostics = generate_response(
            model=model,
            tokenizer=tokenizer,
            messages=messages,
            max_new_tokens=args.max_new_tokens,
            max_input_tokens=args.max_input_tokens,
            sample_index=sample_index,
            total_samples=len(data),
            docid=docid,
            debug=args.debug,
            target_article_text=target_article_text,
            fewshot_examples=fewshot_examples,
            user_prompt_template=user_prompt_template,
            return_prompt_diagnostics=True,
        )
        record = build_prediction_record(
            sample_index=sample_index,
            row=row,
            raw_output=raw_output,
            missing_value=args.missing_value,
            prompt_diagnostics=prompt_diagnostics,
            output_fields=output_fields,
        )
        records.append(record)
        completed_docids.add(docid)
        save_predictions(records, prediction_path)
        print(
            f"[{sample_index + 1}/{len(data)}] docid={docid} "
            f"parse_success={record['parse_success']} schema_success={record['schema_success']}"
        )

    predictions = pd.DataFrame(records)
    selected_docids = data["docid"].astype(str).tolist()
    validate_docids(predictions["docid"], "generated predictions")
    predictions = predictions.set_index("docid").reindex(selected_docids).reset_index()

    if predictions[output_fields].isna().any().any():
        missing = predictions[predictions[output_fields].isna().any(axis=1)]["docid"].tolist()
        raise RuntimeError(f"Missing predictions for selected docids. Examples: {missing[:10]}")

    save_predictions(predictions.to_dict("records"), prediction_path)
    predictions[["docid", *PROMPT_DIAGNOSTIC_COLUMNS]].to_csv(
        prompt_diagnostics_path, index=False, encoding="utf-8"
    )
    prompt_diagnostics_summary = build_prompt_diagnostics_summary(predictions)
    save_json(prompt_diagnostics_summary_path, prompt_diagnostics_summary)

    run_summary = {
        "model_revision": args.model_revision,
        "trust_remote_code": args.trust_remote_code,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "base_model": args.base_model,
        "adapter_path": str(adapter_path),
        "output_dir": str(output_dir),
        "split": args.split,
        "processed_dir": args.processed_dir,
        "max_samples": args.max_samples,
        "n_selected_rows": len(data),
        "prediction_file": prediction_path.name,
        "evaluation_file": evaluation_path.name if not missing_gold else None,
        "per_sample_evaluation_file": per_sample_evaluation_path.name if not missing_gold else None,
        "evaluation_summary_file": evaluation_summary_path.name if not missing_gold else None,
        "do_sample": False,
        "torch_dtype": "float16",
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
        "output_schema": args.output_schema,
        "output_fields": output_fields,
        "prompt_mode": "fixed_3shot" if fewshot_examples else "zero_shot",
        "fewshot_examples_json": args.fewshot_examples_json,
        "fewshot_example_count": len(fewshot_examples),
        "fewshot_docids": [example["docid"] for example in fewshot_examples],
        "prompt_diagnostics_file": prompt_diagnostics_path.name,
        "prompt_diagnostics_summary_file": prompt_diagnostics_summary_path.name,
        "prompt_diagnostics_summary": prompt_diagnostics_summary,
        "missing_value": args.missing_value,
        "debug": args.debug,
        "parse_success_count": int(predictions["parse_success"].astype(str).str.lower().eq("true").sum()),
        "schema_success_count": int(predictions["schema_success"].astype(str).str.lower().eq("true").sum()),
    }

    if missing_gold:
        save_json(run_summary_path, run_summary)
        print("Split has no gold labels. Saved predictions only.")
        print(f"Saved run summary to: {run_summary_path}")
        return

    result = evaluate_predictions(
        predictions=predictions,
        gold=data,
        fields=output_fields,
        id_col="docid",
        require_all_gold=True,
    )
    per_field = result["per_field"]
    overall = result["overall"]
    per_sample = build_per_sample_evaluation(predictions, data, output_fields=output_fields)
    summary = pd.DataFrame([overall])

    per_field.to_csv(evaluation_path, index=False, encoding="utf-8")
    per_sample.to_csv(per_sample_evaluation_path, index=False, encoding="utf-8")
    summary.to_csv(evaluation_summary_path, index=False, encoding="utf-8")

    run_summary.update(overall)
    save_json(run_summary_path, run_summary)

    log_info = {
        "timestamp": run_summary["timestamp"],
        "run_name": run_name,
        "model": args.base_model,
        "method": "lora_sft",
        "adapter_path": str(adapter_path),
        "dataset_split": args.split,
        "run_mode": "sample" if args.max_samples is not None else "full",
        "run_size_label": f"sample_{args.max_samples}" if args.max_samples is not None else "full",
        "n_selected_rows": len(data),
        "prediction_file": prediction_path.name,
        "evaluation_file": evaluation_path.name,
        "per_sample_evaluation_file": per_sample_evaluation_path.name,
        "evaluation_summary_file": evaluation_summary_path.name,
        "max_new_tokens": args.max_new_tokens,
        "max_input_tokens": args.max_input_tokens,
        "output_schema": args.output_schema,
        "output_fields": json.dumps(output_fields),
        "prompt_mode": "fixed_3shot" if fewshot_examples else "zero_shot",
        "fewshot_examples_json": args.fewshot_examples_json,
        "fewshot_example_count": len(fewshot_examples),
        "missing_value": args.missing_value,
        "do_sample": False,
        "torch_dtype": "float16",
    }
    append_experiment_log(
        experiment_log_path,
        log_info,
        overall,
        per_field,
        output_fields=output_fields,
    )

    print(f"Saved predictions to: {prediction_path}")
    print(f"Saved per-field evaluation to: {evaluation_path}")
    print(f"Saved per-sample evaluation to: {per_sample_evaluation_path}")
    print(f"Saved evaluation summary to: {evaluation_summary_path}")
    print(f"Saved prompt diagnostics to: {prompt_diagnostics_path}")
    print(f"Saved prompt diagnostics summary to: {prompt_diagnostics_summary_path}")
    print(f"Saved run summary to: {run_summary_path}")
    print(f"Updated experiment log: {experiment_log_path}")
    print(f"average_exact_f1: {overall['average_exact_f1']}")
    print(f"average_jaccard_similarity: {overall['average_jaccard_similarity']}")


if __name__ == "__main__":
    main()
