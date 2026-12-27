"""
Train a LoRA/QLoRA adapter on the direct JSON SFT dataset.

This script is intended for Kaggle, Colab, or a machine with a stronger CUDA GPU.
Local training on a GTX 1660 SUPER is not recommended for Llama 3.1 8B.

Example setup on a fresh notebook/runtime:
    pip install -U transformers datasets peft trl accelerate bitsandbytes pyyaml
    huggingface-cli login  # may be needed for gated Llama models

Example run:
    python scripts/train_lora_sft.py --config configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml

This script trains on data/sft/direct_json_v2/train_chat.jsonl and monitors
data/sft/direct_json_v2/dev_chat.jsonl. It does not use official validation or
test data.
"""

from __future__ import annotations

import argparse
import sys
import copy
import json
import math
import shutil
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options, validate_revision


REQUIRED_FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]


LLAMA3_TRAINING_CHAT_TEMPLATE = """{{ bos_token }}
{% for message in messages %}
{% if message['role'] == 'assistant' %}
{% generation %}<|start_header_id|>{{ message['role'] }}<|end_header_id|>

{{ message['content'] | trim }}<|eot_id|>{% endgeneration %}
{% else %}
<|start_header_id|>{{ message['role'] }}<|end_header_id|>

{{ message['content'] | trim }}<|eot_id|>
{% endif %}
{% endfor %}
{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>

{% endif %}"""


QWEN_TRAINING_CHAT_TEMPLATE = """{% for message in messages %}
{% if message['role'] == 'assistant' %}
{% generation %}<|im_start|>assistant
{{ message['content'] | trim }}<|im_end|>
{% endgeneration %}
{% else %}
<|im_start|>{{ message['role'] }}
{{ message['content'] | trim }}<|im_end|>
{% endif %}
{% endfor %}
{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""


GEMMA_TRAINING_CHAT_TEMPLATE = """{%- set ns = namespace(system_message='', seen_turn=false, first_user=true) -%}
{%- for message in messages -%}
{%- set role = message['role'] -%}
{%- set content = message['content'] | trim -%}
{%- if role == 'system' -%}
{%- if ns.seen_turn or ns.system_message -%}
{{ raise_exception('Gemma training chat template expects exactly one optional system message before the first user turn.') }}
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
{%- if not ns.seen_turn -%}
{{ raise_exception('Gemma training chat template requires a user turn before an assistant turn.') }}
{%- endif -%}
{{- '<start_of_turn>model\n' -}}{% generation %}{{- content -}}{{- '<end_of_turn>' -}}{% endgeneration %}{{- '\n' -}}
{%- else -%}
{{ raise_exception('Unsupported role for Gemma training chat template: ' ~ role) }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<start_of_turn>model\n' -}}
{%- endif -%}"""


MISTRAL_ARTICLE_MARKER = 'Article:\n"""'
MISTRAL_TRUNCATION_MARKER = "\n\n[ARTICLE TRUNCATED TO FIT CONTEXT WINDOW]"


MISTRAL_TRAINING_CHAT_TEMPLATE = """{{ bos_token }}{% set ns = namespace(system_message='', seen_user=false, rendered_first_user=false) %}
{%- for message in messages %}
{%- set role = message['role'] %}
{%- set content = message['content'] | trim %}
{%- if role == 'system' %}
{%- if ns.seen_user or ns.rendered_first_user %}
{{ raise_exception('Mistral training chat template expects the system message before the first user message.') }}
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
{%- if not ns.seen_user %}
{{ raise_exception('Mistral training chat template requires a user message before each assistant message.') }}
{%- endif %}
{% generation %} {{ content }}{{ eos_token }}{% endgeneration %}
{%- else %}
{{ raise_exception('Unsupported role for Mistral training chat template: ' ~ role) }}
{%- endif %}
{%- endfor %}
{% if add_generation_prompt %}[INST] {% endif %}"""


@dataclass
class TrainConfig:
    model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    train_file: str = "data/sft/direct_json_v2/train_chat.jsonl"
    dev_file: str = "data/sft/direct_json_v2/dev_chat.jsonl"
    output_dir: str = "outputs/llama3_1_8b_lora_sft/direct_json_v2/"
    initial_adapter_path: str | None = None

    max_seq_length: int = 4096
    num_train_epochs: float = 1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_strategy: str = "steps"
    save_steps: int = 100
    eval_strategy: str = "steps"
    eval_steps: int = 100
    save_total_limit: int = 2
    packing: bool = False
    gradient_checkpointing: bool = True
    seed: int = 42
    report_to: str = "none"

    use_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "auto"

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    use_all_linear: bool = False
    target_modules: list[str] | str = None

    response_only_loss: bool = True
    response_only_loss_method: str = "assistant_only"
    response_template: str | None = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    training_chat_template: str = "auto"
    required_fields: list[str] | None = None

    max_train_samples: int | None = None
    max_eval_samples: int | None = None
    max_steps: int | None = None
    validate_only: bool = False

    resume_from_checkpoint: str | None = None
    model_revision: str | None = None

    def __post_init__(self) -> None:
        if self.model_revision is not None:
            validate_revision(self.model_revision)
        if self.required_fields is None:
            self.required_fields = list(REQUIRED_FIELDS)
        if not self.required_fields or len(set(self.required_fields)) != len(self.required_fields):
            raise ValueError("required_fields must be a non-empty list of unique field names")
        if not all(isinstance(field, str) and field.strip() for field in self.required_fields):
            raise ValueError("required_fields entries must be non-empty strings")
        if self.target_modules is None:
            self.target_modules = [
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        for name in ["max_train_samples", "max_eval_samples", "max_steps"]:
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be a positive integer when set")


def str_to_bool(value: str | bool | None) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to read YAML configs. Install with: pip install pyyaml") from exc

    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config must be a YAML mapping: {path}")
    if "trust_remote_code" in loaded or "trust-remote-code" in loaded:
        raise ValueError("trust_remote_code is CLI-only. Remove this key from the YAML file.")
    return loaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a LoRA/QLoRA adapter for direct JSON SFT.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml",
    )
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--train_file", type=str, default=None)
    parser.add_argument("--dev_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--initial_adapter_path", type=str, default=None)
    parser.add_argument("--max_seq_length", type=int, default=None)
    parser.add_argument("--num_train_epochs", type=float, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--use_4bit", type=str_to_bool, default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--validate_only", type=str_to_bool, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    add_model_loading_args(parser)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> tuple[TrainConfig, dict[str, Any]]:
    config_path = Path(args.config)
    raw_config = load_yaml_config(config_path)
    config_data = asdict(TrainConfig())
    config_data.update(raw_config)

    cli_overrides = {
        "model_name": args.model_name,
        "model_revision": args.model_revision,
        "train_file": args.train_file,
        "dev_file": args.dev_file,
        "output_dir": args.output_dir,
        "initial_adapter_path": args.initial_adapter_path,
        "max_seq_length": args.max_seq_length,
        "num_train_epochs": args.num_train_epochs,
        "learning_rate": args.learning_rate,
        "use_4bit": args.use_4bit,
        "max_train_samples": args.max_train_samples,
        "max_eval_samples": args.max_eval_samples,
        "max_steps": args.max_steps,
        "validate_only": args.validate_only,
        "resume_from_checkpoint": args.resume_from_checkpoint,
    }
    for key, value in cli_overrides.items():
        if value is not None:
            config_data[key] = value

    return TrainConfig(**config_data), raw_config


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL row in {path} at line {line_no}: {exc}") from exc
            rows.append(row)
    return rows


def get_assistant_content(messages: list[dict[str, Any]]) -> str:
    assistant_messages = [msg for msg in messages if msg.get("role") == "assistant"]
    if len(assistant_messages) != 1:
        raise ValueError(f"Expected exactly one assistant message, found {len(assistant_messages)}")
    content = assistant_messages[0].get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Assistant content must be a non-empty JSON string")
    return content.strip()


def validate_assistant_json(content: str, required_fields: list[str]) -> None:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Assistant content is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Assistant JSON must be an object")

    actual_keys = set(parsed.keys())
    expected_keys = set(required_fields)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        raise ValueError(f"Assistant JSON schema mismatch. Missing={missing}, extra={extra}")

    bad_types = {key: type(value).__name__ for key, value in parsed.items() if not isinstance(value, str)}
    if bad_types:
        raise ValueError(f"Assistant JSON values must all be strings. Bad types={bad_types}")


def validate_dataset_rows(
    rows: list[dict[str, Any]],
    split_name: str,
    required_fields: list[str],
) -> None:
    if not rows:
        raise ValueError(f"{split_name} dataset is empty")

    for idx, row in enumerate(rows):
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{split_name} row {idx} has missing/invalid messages")
        for msg in messages:
            if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                raise ValueError(f"{split_name} row {idx} has malformed message: {msg}")
            if not isinstance(msg["content"], str):
                raise ValueError(f"{split_name} row {idx} message content must be a string")
        validate_assistant_json(get_assistant_content(messages), required_fields)


def limit_rows(rows: list[dict[str, Any]], max_samples: int | None, split_name: str) -> list[dict[str, Any]]:
    if max_samples is None:
        return rows
    limited_rows = rows[:max_samples]
    print(
        f"SMOKE TEST: using first {len(limited_rows)} {split_name} rows "
        f"out of {len(rows)} validated rows."
    )
    return limited_rows


def format_messages(messages: list[dict[str, str]], tokenizer: Any) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    parts = []
    for msg in messages:
        role = msg.get("role", "unknown").strip().lower()
        content = msg.get("content", "")
        parts.append(f"<|{role}|>\n{content}")
    return "\n\n".join(parts).strip()


def get_single_message(messages: list[dict[str, str]], role: str) -> str:
    matching = [msg.get("content", "") for msg in messages if msg.get("role") == role]
    if len(matching) != 1:
        raise ValueError(f"Expected exactly one {role} message for Mistral formatting, found {len(matching)}")
    content = matching[0]
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"Mistral {role} message must be a non-empty string")
    return content.strip()


def split_mistral_user_article(user_message: str) -> tuple[str, str, str]:
    marker_start = user_message.find(MISTRAL_ARTICLE_MARKER)
    if marker_start < 0:
        raise ValueError("Mistral user message does not contain the expected article block marker.")
    article_start = marker_start + len(MISTRAL_ARTICLE_MARKER)
    article_end = user_message.rfind('"""')
    if article_end < article_start:
        raise ValueError("Mistral user message does not contain a closing article triple quote.")
    return user_message[:article_start], user_message[article_start:article_end], user_message[article_end:]


def build_mistral_collator_text(system_message: str, user_message: str, assistant_message: str, eos_token: str) -> str:
    # No literal BOS here: DataCollatorForCompletionOnlyLM tokenizes this text and
    # the Mistral tokenizer inserts the single BOS token.
    return f"[INST] {system_message}\n\n{user_message} [/INST] {assistant_message}{eos_token}"


def token_count_with_special_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=True)["input_ids"])


def find_subsequence(sequence: list[int], subsequence: list[int]) -> int:
    if not subsequence:
        return -1
    last_start = len(sequence) - len(subsequence)
    for start in range(last_start + 1):
        if sequence[start : start + len(subsequence)] == subsequence:
            return start
    return -1


def get_mistral_collator_supervised_token_count(tokenizer: Any, text: str, response_template: str) -> int:
    input_ids = tokenizer(text, add_special_tokens=True)["input_ids"]
    boundary_ids = tokenizer(response_template, add_special_tokens=False)["input_ids"]
    boundary_start = find_subsequence(input_ids, boundary_ids)
    if boundary_start < 0:
        return 0
    supervised_start = boundary_start + len(boundary_ids)
    return max(len(input_ids) - supervised_start, 0)


def format_mistral_completion_collator_text(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_length: int,
    response_template: str,
) -> dict[str, Any]:
    if not getattr(tokenizer, "eos_token", None):
        raise RuntimeError("Mistral tokenizer is missing eos_token; cannot preserve response EOS.")
    if response_template != "[/INST]":
        raise RuntimeError(f"Mistral response-preserving truncation requires response_template='[/INST]', got {response_template!r}.")

    system_message = get_single_message(messages, "system")
    user_message = get_single_message(messages, "user")
    assistant_message = get_single_message(messages, "assistant")
    user_prefix, article_text, user_suffix = split_mistral_user_article(user_message)

    original_text = build_mistral_collator_text(system_message, user_message, assistant_message, tokenizer.eos_token)
    original_length = token_count_with_special_tokens(tokenizer, original_text)
    final_text = original_text
    article_truncated = False

    if original_length > max_seq_length:
        article_truncated = True

        def build_with_article_prefix(prefix_chars: int) -> str:
            retained_article = article_text[:prefix_chars].rstrip()
            truncated_user = f"{user_prefix}{retained_article}{MISTRAL_TRUNCATION_MARKER}{user_suffix}"
            return build_mistral_collator_text(system_message, truncated_user, assistant_message, tokenizer.eos_token)

        if token_count_with_special_tokens(tokenizer, build_with_article_prefix(0)) > max_seq_length:
            raise RuntimeError(
                "Mistral response-preserving truncation cannot fit the prompt suffix, response boundary, "
                "complete assistant JSON, and EOS within max_seq_length."
            )

        low = 0
        high = len(article_text)
        best_text = build_with_article_prefix(0)
        while low <= high:
            mid = (low + high) // 2
            candidate = build_with_article_prefix(mid)
            if token_count_with_special_tokens(tokenizer, candidate) <= max_seq_length:
                best_text = candidate
                low = mid + 1
            else:
                high = mid - 1
        final_text = best_text

    final_length = token_count_with_special_tokens(tokenizer, final_text)
    if final_length > max_seq_length:
        raise RuntimeError(f"Mistral formatted text is still over max_seq_length: {final_length} > {max_seq_length}")
    if response_template not in final_text:
        raise RuntimeError("Mistral formatted text is missing the response boundary [/INST].")
    if assistant_message not in final_text:
        raise RuntimeError("Mistral formatted text is missing the complete assistant JSON.")
    if not final_text.endswith(tokenizer.eos_token):
        raise RuntimeError("Mistral formatted text is missing EOS after the assistant response.")

    input_ids = tokenizer(final_text, add_special_tokens=True)["input_ids"]
    bos_id = tokenizer.bos_token_id
    duplicated_bos = bos_id is not None and len(input_ids) >= 2 and input_ids[0] == bos_id and input_ids[1] == bos_id
    if duplicated_bos:
        raise RuntimeError("Mistral formatted text produced duplicated BOS tokens.")

    supervised_count = get_mistral_collator_supervised_token_count(tokenizer, final_text, response_template)
    if supervised_count <= 0:
        raise RuntimeError("Mistral formatted text produced zero supervised response tokens.")

    return {
        "text": final_text,
        "original_length": original_length,
        "final_length": final_length,
        "article_truncated": article_truncated,
        "supervised_token_count": supervised_count,
    }


def resolve_training_chat_template_style(config: TrainConfig) -> str:
    requested = str(config.training_chat_template or "auto").strip().lower()
    if requested != "auto":
        return requested

    model_name = config.model_name.lower()
    if "gemma" in model_name:
        return "gemma"
    if "mistral" in model_name:
        return "mistral"
    if "qwen" in model_name:
        return "qwen"
    if "llama" in model_name:
        return "llama3"
    return "native"


def flatten_tokenizer_output(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and value and isinstance(value[0], list):
        return value[0]
    return list(value)


def get_assistant_mask_from_chat_template(tokenizer: Any, messages: list[dict[str, str]]) -> dict[str, list[int]]:
    try:
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
    except TypeError as exc:
        raise RuntimeError(
            "Assistant-only masking validation requires a Transformers tokenizer that supports "
            "return_assistant_tokens_mask with chat templates containing generation markers."
        ) from exc

    if "assistant_masks" in encoded:
        mask_key = "assistant_masks"
    elif "assistant_mask" in encoded:
        mask_key = "assistant_mask"
    else:
        raise RuntimeError(
            "Assistant-only masking validation failed because tokenizer.apply_chat_template "
            "did not return assistant token masks."
        )

    input_ids = flatten_tokenizer_output(encoded["input_ids"])
    assistant_mask = flatten_tokenizer_output(encoded[mask_key])
    if len(input_ids) != len(assistant_mask):
        raise RuntimeError(
            "Assistant-only masking validation failed because input_ids and assistant mask lengths differ: "
            f"{len(input_ids)} vs {len(assistant_mask)}."
        )
    return {"input_ids": input_ids, "assistant_mask": assistant_mask}


def validate_assistant_supervision_mask(tokenizer: Any, messages: list[dict[str, str]], template_style: str) -> None:
    encoded = get_assistant_mask_from_chat_template(tokenizer, messages)
    supervised_count = sum(1 for value in encoded["assistant_mask"] if value)
    if supervised_count == 0:
        raise RuntimeError(
            "Assistant-only masking validation failed for "
            f"{template_style}: the rendered template produced zero assistant-supervised tokens."
        )


def apply_training_chat_template(tokenizer: Any, config: TrainConfig) -> str:
    if not hasattr(tokenizer, "chat_template"):
        raise RuntimeError(
            "Assistant-only loss was requested, but this tokenizer does not expose chat_template. "
            "Cannot apply a training-compatible chat template."
        )
    if not hasattr(tokenizer, "apply_chat_template"):
        raise RuntimeError(
            "Assistant-only loss was requested, but this tokenizer does not support apply_chat_template. "
            "Cannot apply a training-compatible chat template."
        )

    template_style = resolve_training_chat_template_style(config)
    if template_style in {"llama", "llama3", "llama_3"}:
        if not getattr(tokenizer, "bos_token", None):
            raise RuntimeError(
                "Assistant-only loss was requested, but tokenizer.bos_token is missing. "
                "Cannot apply the Llama 3 training-compatible chat template safely."
            )
        tokenizer.chat_template = LLAMA3_TRAINING_CHAT_TEMPLATE
        normalized_style = "llama3"
    elif template_style in {"qwen", "qwen2", "qwen2.5", "qwen2_5"}:
        tokenizer.chat_template = QWEN_TRAINING_CHAT_TEMPLATE
        normalized_style = "qwen"
    elif template_style in {"gemma", "gemma2", "gemma_2"}:
        for token in ("<start_of_turn>", "<end_of_turn>"):
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is None or token_id < 0 or token_id == tokenizer.unk_token_id:
                raise RuntimeError(
                    f"Gemma tokenizer does not expose the required special token {token!r}."
                )
        tokenizer.chat_template = GEMMA_TRAINING_CHAT_TEMPLATE
        normalized_style = "gemma"
    elif template_style == "mistral":
        if not getattr(tokenizer, "bos_token", None):
            raise RuntimeError(
                "Assistant-only loss was requested, but tokenizer.bos_token is missing. "
                "Cannot apply the Mistral training-compatible chat template safely."
            )
        if not getattr(tokenizer, "eos_token", None):
            raise RuntimeError(
                "Assistant-only loss was requested, but tokenizer.eos_token is missing. "
                "Cannot apply the Mistral training-compatible chat template safely."
            )
        tokenizer.chat_template = MISTRAL_TRAINING_CHAT_TEMPLATE
        normalized_style = "mistral"
    elif template_style == "native":
        if "{% generation %}" not in tokenizer.chat_template or "{% endgeneration %}" not in tokenizer.chat_template:
            raise RuntimeError(
                "Assistant-only loss was requested with training_chat_template=native, "
                "but the tokenizer's native chat template does not contain TRL generation markers."
            )
        normalized_style = "native"
    else:
        raise ValueError(
            "Unsupported training_chat_template value: "
            f"{config.training_chat_template!r}. Use auto, llama3, qwen, gemma, mistral, or native."
        )

    if "{% generation %}" not in tokenizer.chat_template or "{% endgeneration %}" not in tokenizer.chat_template:
        raise RuntimeError(
            "Assistant-only loss was requested, but the applied chat template is missing "
            "generation markers required by TRL."
        )

    try:
        compatibility_field = config.required_fields[0]
        compatibility_messages = []
        if normalized_style == "gemma":
            compatibility_messages.append(
                {
                    "role": "system",
                    "content": (
                        "You are an information extraction system for food safety news monitoring. "
                        "Return only valid JSON."
                    ),
                }
            )
        compatibility_messages.extend(
            [
                {"role": "user", "content": "Template compatibility check."},
                {
                    "role": "assistant",
                    "content": json.dumps({compatibility_field: "N/A"}, separators=(",", ":")),
                },
            ]
        )
        rendered_compatibility = tokenizer.apply_chat_template(
            compatibility_messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        if normalized_style == "gemma":
            expected_instruction = (
                compatibility_messages[0]["content"]
                + "\n\n"
                + compatibility_messages[1]["content"]
            )
            if expected_instruction not in rendered_compatibility:
                raise RuntimeError(
                    "Gemma training template did not fold the system instruction into the first user turn."
                )
            if "<start_of_turn>system" in rendered_compatibility:
                raise RuntimeError("Gemma training template rendered an unsupported system turn.")
        if normalized_style in {"gemma", "mistral"}:
            validate_assistant_supervision_mask(tokenizer, compatibility_messages, normalized_style)
    except Exception as exc:
        raise RuntimeError(
            "Assistant-only loss was requested, but the training-compatible chat "
            f"template could not be rendered by the tokenizer: {exc}"
        ) from exc

    print(
        "Applied training-compatible chat template with generation markers for "
        f"assistant-only loss: {normalized_style}"
    )
    return normalized_style


def preview_and_length_stats(rows: list[dict[str, Any]], tokenizer: Any, max_seq_length: int) -> dict[str, Any]:
    sample_rows = rows[:100]
    token_lengths = []
    formatted_preview = ""

    for idx, row in enumerate(sample_rows):
        formatted = format_messages(row["messages"], tokenizer)
        if idx == 0:
            formatted_preview = formatted
        token_lengths.append(len(tokenizer(formatted, add_special_tokens=False)["input_ids"]))

    exceed_count = sum(length > max_seq_length for length in token_lengths)
    stats = {
        "sample_size": len(token_lengths),
        "min_tokens": min(token_lengths),
        "median_tokens": statistics.median(token_lengths),
        "mean_tokens": statistics.mean(token_lengths),
        "max_tokens": max(token_lengths),
        "exceed_max_seq_length": exceed_count,
    }

    print("\nFormatted training example preview:")
    print("-" * 80)
    print(formatted_preview[:3000])
    if len(formatted_preview) > 3000:
        print("\n[preview truncated]")
    print("-" * 80)
    print(f"Token length stats from first {stats['sample_size']} training rows: {stats}")
    if exceed_count:
        print(f"WARNING: {exceed_count} sampled rows exceed max_seq_length={max_seq_length}.")
    return stats


def print_gpu_diagnostics(torch: Any) -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    diagnostics = {
        "cuda_available": bool(cuda_available),
        "gpu_name": None,
        "total_vram_gb": None,
        "bf16_supported": False,
    }

    print(f"torch.cuda.is_available(): {cuda_available}")
    if cuda_available:
        device_idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_idx)
        diagnostics["gpu_name"] = props.name
        diagnostics["total_vram_gb"] = round(props.total_memory / (1024**3), 2)
        diagnostics["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        print(f"GPU: {props.name}")
        print(f"Total VRAM: {diagnostics['total_vram_gb']} GB")
        print(f"bf16 supported: {diagnostics['bf16_supported']}")
        if diagnostics["total_vram_gb"] < 16:
            print("WARNING: VRAM is likely too small for comfortable Llama 3.1 8B QLoRA training.")
    else:
        print("WARNING: CUDA is not available. CPU training for this model is not recommended.")

    return diagnostics


def choose_compute_dtype(config: TrainConfig, torch: Any) -> Any:
    requested = str(config.bnb_4bit_compute_dtype).lower()
    if requested == "auto":
        return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if requested in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if requested in {"float16", "fp16"}:
        return torch.float16
    if requested in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported bnb_4bit_compute_dtype: {config.bnb_4bit_compute_dtype}")


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def count_model_parameters(model: Any) -> dict[str, float | int]:
    trainable_parameters = 0
    total_parameters = 0
    for parameter in model.parameters():
        parameter_count = parameter.numel()
        total_parameters += parameter_count
        if parameter.requires_grad:
            trainable_parameters += parameter_count
    return {
        "trainable_parameters": int(trainable_parameters),
        "total_parameters": int(total_parameters),
        "trainable_percentage": (100.0 * trainable_parameters / total_parameters) if total_parameters else 0.0,
    }


def verify_trainable_lora_parameters(model: Any, initial_adapter_path: Path) -> None:
    lora_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if "lora_" in name.lower()
    ]
    if not lora_parameters:
        raise RuntimeError(f"No LoRA parameters found after loading initial adapter: {initial_adapter_path}")

    trainable_lora_parameters = [
        name
        for name, parameter in lora_parameters
        if parameter.requires_grad
    ]
    if not trainable_lora_parameters:
        raise RuntimeError(
            f"Initial adapter was loaded but no LoRA parameters have requires_grad=True: {initial_adapter_path}"
        )

    frozen_lora_count = len(lora_parameters) - len(trainable_lora_parameters)
    print(
        "Initial adapter trainability check passed: "
        f"{len(trainable_lora_parameters)} trainable LoRA tensors, "
        f"{frozen_lora_count} frozen LoRA tensors."
    )


def validate_gemma_model_setup(model: Any, config: TrainConfig) -> dict[str, Any]:
    """Validate Gemma-specific architecture and device placement before training."""
    model_config = getattr(model, "config", None)
    model_type = getattr(model_config, "model_type", None)
    if model_type != "gemma2":
        raise RuntimeError(f"Expected Gemma 2 model_type='gemma2', found {model_type!r}.")
    loaded_in_4bit = bool(getattr(model, "is_loaded_in_4bit", False))
    if config.use_4bit and not loaded_in_4bit:
        raise RuntimeError("Gemma config requires 4-bit QLoRA, but the loaded model is not 4-bit.")
    if config.use_all_linear or not isinstance(config.target_modules, list):
        raise RuntimeError("Gemma controlled run requires an explicit list of LoRA target modules.")

    target_counts = {target: 0 for target in config.target_modules}
    for module_name, _ in model.named_modules():
        leaf_name = module_name.rsplit(".", 1)[-1]
        if leaf_name in target_counts:
            target_counts[leaf_name] += 1
    missing_targets = [target for target, count in target_counts.items() if count == 0]
    if missing_targets:
        raise RuntimeError(
            "Configured Gemma LoRA target modules do not exist in the loaded model: "
            f"{missing_targets}. Counts: {target_counts}"
        )

    device_map = getattr(model, "hf_device_map", None)
    if device_map is None:
        devices = {str(parameter.device).lower() for parameter in model.parameters()}
    else:
        devices = {str(device).lower() for device in device_map.values()}
    offloaded_devices = sorted(
        device for device in devices if "cpu" in device or "disk" in device
    )
    if offloaded_devices:
        raise RuntimeError(
            "Gemma controlled run forbids CPU/disk offloading, but the loaded model uses: "
            f"{offloaded_devices}"
        )

    validation = {
        "model_type": model_type,
        "loaded_in_4bit": loaded_in_4bit,
        "target_module_counts": target_counts,
        "device_map": device_map,
        "devices": sorted(devices),
        "cpu_or_disk_offload_detected": False,
    }
    print(f"Gemma architecture/device validation passed: {validation}")
    return validation


def import_training_dependencies() -> dict[str, Any]:
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments, set_seed
        from trl import SFTTrainer
    except ImportError as exc:
        raise ImportError(
            "Missing training dependency. Install with: "
            "pip install -U transformers datasets peft trl accelerate bitsandbytes pyyaml"
        ) from exc

    deps = {
        "torch": torch,
        "load_dataset": load_dataset,
        "LoraConfig": LoraConfig,
        "PeftModel": PeftModel,
        "prepare_model_for_kbit_training": prepare_model_for_kbit_training,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "TrainingArguments": TrainingArguments,
        "set_seed": set_seed,
        "SFTTrainer": SFTTrainer,
    }

    try:
        from trl import SFTConfig

        deps["SFTConfig"] = SFTConfig
    except ImportError:
        deps["SFTConfig"] = None

    try:
        from trl import DataCollatorForCompletionOnlyLM

        deps["DataCollatorForCompletionOnlyLM"] = DataCollatorForCompletionOnlyLM
    except ImportError:
        deps["DataCollatorForCompletionOnlyLM"] = None

    return deps


def get_sft_config_params(SFTConfig: Any) -> set[str]:
    import inspect

    if SFTConfig is None:
        return set()
    return set(inspect.signature(SFTConfig.__init__).parameters)


def resolve_response_loss_settings(config: TrainConfig, deps: dict[str, Any], dataset_columns: list[str]) -> dict[str, Any]:
    requested = bool(config.response_only_loss)
    method = str(config.response_only_loss_method or "assistant_only").strip().lower()
    sft_params = get_sft_config_params(deps.get("SFTConfig"))
    has_messages = "messages" in dataset_columns
    has_prompt_completion = "prompt" in dataset_columns and "completion" in dataset_columns

    settings = {
        "response_only_loss_requested": requested,
        "response_only_loss_method": "full_conversation",
        "assistant_only_loss_used": False,
        "completion_only_loss_used": False,
        "completion_collator_loss_used": False,
        "full_conversation_loss_used": True,
        "use_raw_chat_dataset": False,
        "use_completion_collator": False,
        "data_collator": None,
    }

    if not requested:
        return settings

    if method in {"auto", "assistant", "assistant_only"} and has_messages:
        if "assistant_only_loss" in sft_params:
            settings.update(
                {
                    "response_only_loss_method": "assistant_only",
                    "assistant_only_loss_used": True,
                    "full_conversation_loss_used": False,
                    "use_raw_chat_dataset": True,
                }
            )
            print("Using TRL SFTConfig assistant_only_loss=True for response-only loss masking.")
            return settings

        if deps.get("DataCollatorForCompletionOnlyLM") is not None:
            if not config.response_template:
                raise RuntimeError(
                    "response_only_loss was requested, assistant_only_loss is unavailable, "
                    "and no response_template was configured for DataCollatorForCompletionOnlyLM."
                )
            settings.update(
                {
                    "response_only_loss_method": "completion_collator",
                    "completion_collator_loss_used": True,
                    "full_conversation_loss_used": False,
                    "use_completion_collator": True,
                    "data_collator": "DataCollatorForCompletionOnlyLM",
                }
            )
            print(
                "Using TRL DataCollatorForCompletionOnlyLM for response-only loss masking "
                f"with response_template={config.response_template!r}."
            )
            return settings

        raise RuntimeError(
            "response_only_loss was requested with assistant_only mode, but this TRL SFTConfig "
            "does not support assistant_only_loss and DataCollatorForCompletionOnlyLM is unavailable. "
            "Refusing to fall back to full-conversation loss."
        )

    if method in {"auto", "completion", "completion_only"} and has_prompt_completion:
        if "completion_only_loss" in sft_params:
            settings.update(
                {
                    "response_only_loss_method": "completion_only",
                    "completion_only_loss_used": True,
                    "full_conversation_loss_used": False,
                }
            )
            print("Using TRL SFTConfig completion_only_loss=True for response-only loss masking.")
            return settings

        raise RuntimeError(
            "response_only_loss was requested with completion_only mode, but this TRL SFTConfig "
            "does not support completion_only_loss. Refusing to fall back to full-conversation loss."
        )

    if has_messages:
        raise RuntimeError(
            "response_only_loss_method is not compatible with a chat messages dataset. "
            "Refusing to fall back to full-conversation loss."
        )

    raise RuntimeError(
        "response_only_loss was requested, but the dataset is not a supported chat "
        "or prompt/completion format. Refusing to fall back to full-conversation loss."
    )


def build_training_arguments(config: TrainConfig, output_dir: Path, torch: Any, TrainingArguments: Any) -> Any:
    import inspect

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "warmup_ratio": config.warmup_ratio,
        "lr_scheduler_type": config.lr_scheduler_type,
        "logging_steps": config.logging_steps,
        "save_strategy": config.save_strategy,
        "save_steps": config.save_steps,
        "eval_steps": config.eval_steps,
        "save_total_limit": config.save_total_limit,
        "gradient_checkpointing": config.gradient_checkpointing,
        "seed": config.seed,
        "report_to": config.report_to,
        "max_steps": config.max_steps if config.max_steps is not None else -1,
        "bf16": use_bf16,
        "fp16": use_fp16,
    }

    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = config.eval_strategy
    else:
        kwargs["evaluation_strategy"] = config.eval_strategy

    return TrainingArguments(**kwargs)


def build_sft_config(
    config: TrainConfig,
    output_dir: Path,
    torch: Any,
    SFTConfig: Any,
    response_loss_settings: dict[str, Any],
    dataset_text_field: str | None,
) -> Any:
    import inspect

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "per_device_eval_batch_size": config.per_device_eval_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "warmup_ratio": config.warmup_ratio,
        "lr_scheduler_type": config.lr_scheduler_type,
        "logging_steps": config.logging_steps,
        "save_strategy": config.save_strategy,
        "save_steps": config.save_steps,
        "eval_steps": config.eval_steps,
        "save_total_limit": config.save_total_limit,
        "gradient_checkpointing": config.gradient_checkpointing,
        "seed": config.seed,
        "report_to": config.report_to,
        "max_steps": config.max_steps if config.max_steps is not None else -1,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "packing": config.packing,
    }

    params = inspect.signature(SFTConfig.__init__).parameters
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = config.eval_strategy
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = config.eval_strategy

    if dataset_text_field and "dataset_text_field" in params:
        kwargs["dataset_text_field"] = dataset_text_field
    if "max_seq_length" in params:
        kwargs["max_seq_length"] = config.max_seq_length
    elif "max_length" in params:
        kwargs["max_length"] = config.max_seq_length
    if response_loss_settings["assistant_only_loss_used"] and "assistant_only_loss" in params:
        kwargs["assistant_only_loss"] = True
    if response_loss_settings["completion_only_loss_used"] and "completion_only_loss" in params:
        kwargs["completion_only_loss"] = True

    filtered_kwargs = {key: value for key, value in kwargs.items() if key in params}
    return SFTConfig(**filtered_kwargs)


def make_sft_trainer(
    config: TrainConfig,
    deps: dict[str, Any],
    model: Any,
    tokenizer: Any,
    lora_config: Any,
    training_args: Any,
    train_dataset: Any,
    eval_dataset: Any,
    response_loss_settings: dict[str, Any],
    dataset_text_field: str | None,
    data_collator: Any = None,
) -> Any:
    SFTTrainer = deps["SFTTrainer"]
    SFTConfig = deps.get("SFTConfig")

    if SFTConfig is not None:
        sft_args = build_sft_config(
            config=config,
            output_dir=Path(training_args.output_dir),
            torch=deps["torch"],
            SFTConfig=SFTConfig,
            response_loss_settings=response_loss_settings,
            dataset_text_field=dataset_text_field,
        )
        new_style_kwargs = {
            "model": model,
            "args": sft_args,
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "peft_config": lora_config,
            "processing_class": tokenizer,
        }
        if data_collator is not None:
            new_style_kwargs["data_collator"] = data_collator
        try:
            return SFTTrainer(**new_style_kwargs)
        except TypeError:
            new_style_kwargs["tokenizer"] = new_style_kwargs.pop("processing_class")
            return SFTTrainer(**new_style_kwargs)

    common_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": lora_config,
        "max_seq_length": config.max_seq_length,
        "packing": config.packing,
    }
    if dataset_text_field:
        common_kwargs["dataset_text_field"] = dataset_text_field
    if data_collator is not None:
        common_kwargs["data_collator"] = data_collator

    try:
        return SFTTrainer(tokenizer=tokenizer, **common_kwargs)
    except TypeError as old_style_error:
        # Newer TRL versions renamed tokenizer to processing_class.
        try:
            return SFTTrainer(processing_class=tokenizer, **common_kwargs)
        except TypeError:
            raise old_style_error


def main() -> None:
    args = parse_args()
    config, raw_yaml_config = build_config(args)

    train_file = Path(config.train_file)
    dev_file = Path(config.dev_file)
    output_dir = Path(config.output_dir)
    initial_adapter_path = Path(config.initial_adapter_path) if config.initial_adapter_path else None
    config_path = Path(args.config)

    if not train_file.exists():
        raise FileNotFoundError(f"Train file not found: {train_file}")
    if not dev_file.exists():
        raise FileNotFoundError(f"Dev file not found: {dev_file}")
    if initial_adapter_path is not None and not initial_adapter_path.exists():
        raise FileNotFoundError(f"Initial adapter path not found: {initial_adapter_path}")

    train_rows = read_jsonl(train_file)
    dev_rows = read_jsonl(dev_file)
    validate_dataset_rows(train_rows, "train", config.required_fields)
    validate_dataset_rows(dev_rows, "dev", config.required_fields)
    print(f"Validated train rows: {len(train_rows)}")
    print(f"Validated dev rows: {len(dev_rows)}")

    train_rows_used = limit_rows(train_rows, config.max_train_samples, "training")
    dev_rows_used = limit_rows(dev_rows, config.max_eval_samples, "dev/eval")

    deps = import_training_dependencies()
    torch = deps["torch"]
    deps["set_seed"](config.seed)
    print(f"Initialized Python, NumPy, and PyTorch random seeds before model loading: {config.seed}")
    gpu_diagnostics = print_gpu_diagnostics(torch)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "training_config_resolved.json", asdict(config))
    if config_path.exists():
        shutil.copy2(config_path, output_dir / config_path.name)

    AutoTokenizer = deps["AutoTokenizer"]
    loading = pretrained_options(args.trust_remote_code, config.model_revision)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, **loading)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    pre_applied_training_chat_template = None
    if config.response_only_loss and resolve_training_chat_template_style(config) == "gemma":
        # Gemma's native template does not accept this dataset's separate system
        # message. Apply the Gemma-only template before the preview is rendered.
        pre_applied_training_chat_template = apply_training_chat_template(tokenizer, config)

    token_length_stats = preview_and_length_stats(train_rows_used, tokenizer, config.max_seq_length)

    if config.validate_only:
        validation_summary = {
            "mode": "validate_only",
            "model_name": config.model_name,
            "model_revision": config.model_revision,
            "trust_remote_code": args.trust_remote_code,
            "train_file": str(train_file),
            "dev_file": str(dev_file),
            "output_dir": str(output_dir),
            "initial_adapter_path": str(initial_adapter_path) if initial_adapter_path is not None else None,
            "initial_adapter_loaded": False,
            "kbit_training_prepared": False,
            "max_train_samples": config.max_train_samples,
            "max_eval_samples": config.max_eval_samples,
            "max_steps": config.max_steps,
            "validate_only": config.validate_only,
            "seed": config.seed,
            "seed_initialized_before_model_loading": True,
            "required_fields": config.required_fields,
            "total_train_rows": len(train_rows),
            "total_dev_rows": len(dev_rows),
            "actual_train_rows_used": len(train_rows_used),
            "actual_dev_rows_used": len(dev_rows_used),
            "gpu_diagnostics": gpu_diagnostics,
            "token_length_stats_first_100_train_rows": token_length_stats,
        }
        save_json(output_dir / "validation_summary.json", validation_summary)
        print("validate_only=true: dataset validation and formatting checks completed.")
        print(f"Saved validation summary to: {output_dir / 'validation_summary.json'}")
        return

    load_dataset = deps["load_dataset"]
    raw_dataset = load_dataset("json", data_files={"train": str(train_file), "validation": str(dev_file)})
    if config.max_train_samples is not None:
        raw_dataset["train"] = raw_dataset["train"].select(range(len(train_rows_used)))
    if config.max_eval_samples is not None:
        raw_dataset["validation"] = raw_dataset["validation"].select(range(len(dev_rows_used)))

    response_loss_settings = resolve_response_loss_settings(config, deps, raw_dataset["train"].column_names)
    dataset_text_field = None
    trainer_dataset = raw_dataset
    applied_training_chat_template = None
    if response_loss_settings["use_raw_chat_dataset"]:
        applied_training_chat_template = (
            pre_applied_training_chat_template
            or apply_training_chat_template(tokenizer, config)
        )
        print("Passing raw chat messages dataset to SFTTrainer so TRL can apply the tokenizer chat template.")
    else:
        dataset_text_field = "text"
        use_mistral_response_preserving_format = False
        if response_loss_settings["use_completion_collator"]:
            applied_training_chat_template = (
                pre_applied_training_chat_template
                or apply_training_chat_template(tokenizer, config)
            )
            use_mistral_response_preserving_format = applied_training_chat_template == "mistral"
            print(
                "Formatting chat messages to text and using DataCollatorForCompletionOnlyLM "
                "for response-only loss masking."
            )
            if use_mistral_response_preserving_format:
                print(
                    "Using Mistral response-preserving formatting for the completion collator: "
                    "article text may be truncated, but [/INST], assistant JSON, and EOS are preserved."
                )

        def format_batch(batch: dict[str, Any]) -> dict[str, Any]:
            if use_mistral_response_preserving_format:
                texts = [
                    format_mistral_completion_collator_text(
                        messages=messages,
                        tokenizer=tokenizer,
                        max_seq_length=config.max_seq_length,
                        response_template=config.response_template or "",
                    )["text"]
                    for messages in batch["messages"]
                ]
            else:
                texts = [format_messages(messages, tokenizer) for messages in batch["messages"]]
            return {"text": texts}

        trainer_dataset = raw_dataset.map(
            format_batch,
            batched=True,
            remove_columns=raw_dataset["train"].column_names,
            desc="Formatting chat messages",
        )

    data_collator = None
    if response_loss_settings["use_completion_collator"]:
        DataCollatorForCompletionOnlyLM = deps.get("DataCollatorForCompletionOnlyLM")
        if DataCollatorForCompletionOnlyLM is None:
            raise RuntimeError("DataCollatorForCompletionOnlyLM was selected but is unavailable.")
        data_collator = DataCollatorForCompletionOnlyLM(
            response_template=config.response_template,
            tokenizer=tokenizer,
        )

    BitsAndBytesConfig = deps["BitsAndBytesConfig"]
    AutoModelForCausalLM = deps["AutoModelForCausalLM"]
    compute_dtype = choose_compute_dtype(config, torch)

    quantization_config = None
    device_map = None
    if config.use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        device_map = "auto"

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        **loading,
        torch_dtype=compute_dtype if torch.cuda.is_available() else None,
        quantization_config=quantization_config,
        device_map=device_map,
    )
    if config.gradient_checkpointing:
        model.config.use_cache = False

    gemma_model_validation = None
    if applied_training_chat_template == "gemma":
        gemma_model_validation = validate_gemma_model_setup(model, config)

    initial_adapter_loaded = False
    kbit_training_prepared = False
    if initial_adapter_path is not None:
        PeftModel = deps["PeftModel"]
        prepare_model_for_kbit_training = deps["prepare_model_for_kbit_training"]
        model_loaded_in_kbit = bool(
            getattr(model, "is_loaded_in_4bit", False)
            or getattr(model, "is_loaded_in_8bit", False)
            or config.use_4bit
        )
        if model_loaded_in_kbit:
            print(
                "Preparing quantized base model for k-bit continued training "
                "before loading the initial PEFT adapter."
            )
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=config.gradient_checkpointing,
            )
            kbit_training_prepared = True
        print(f"Loading initial PEFT adapter for continued training: {initial_adapter_path}")
        model = PeftModel.from_pretrained(model, str(initial_adapter_path), is_trainable=True)
        initial_adapter_loaded = True
        lora_config = None
        verify_trainable_lora_parameters(model, initial_adapter_path)
        print("Loaded initial adapter with is_trainable=True; no new LoRA adapter will be created.")
    else:
        LoraConfig = deps["LoraConfig"]
        target_modules = "all-linear" if config.use_all_linear else config.target_modules
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        print("No initial_adapter_path supplied; creating a fresh LoRA adapter from LoraConfig.")

    TrainingArguments = deps["TrainingArguments"]
    training_args = build_training_arguments(config, output_dir, torch, TrainingArguments)

    trainer = make_sft_trainer(
        config=config,
        deps=deps,
        model=model,
        tokenizer=tokenizer,
        lora_config=lora_config,
        training_args=training_args,
        train_dataset=trainer_dataset["train"],
        eval_dataset=trainer_dataset["validation"],
        response_loss_settings=response_loss_settings,
        dataset_text_field=dataset_text_field,
        data_collator=data_collator,
    )
    parameter_counts = count_model_parameters(trainer.model)
    print(
        "Trainable parameter summary: "
        f"trainable={parameter_counts['trainable_parameters']} "
        f"total={parameter_counts['total_parameters']} "
        f"percentage={parameter_counts['trainable_percentage']:.6f}%"
    )

    train_result = trainer.train(resume_from_checkpoint=config.resume_from_checkpoint)
    train_metrics = copy.deepcopy(train_result.metrics)
    train_metrics["train_rows"] = len(train_rows_used)
    save_json(output_dir / "training_metrics.json", train_metrics)

    eval_metrics = trainer.evaluate()
    save_json(output_dir / "eval_metrics.json", eval_metrics)

    final_adapter_dir = output_dir / "final_adapter"
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    run_summary = {
        "model_name": config.model_name,
        "model_revision": config.model_revision,
        "trust_remote_code": args.trust_remote_code,
        "train_file": str(train_file),
        "dev_file": str(dev_file),
        "output_dir": str(output_dir),
        "initial_adapter_path": str(initial_adapter_path) if initial_adapter_path is not None else None,
        "initial_adapter_loaded": initial_adapter_loaded,
        "kbit_training_prepared": kbit_training_prepared,
        "final_adapter_dir": str(final_adapter_dir),
        "trainable_parameters": parameter_counts["trainable_parameters"],
        "total_parameters": parameter_counts["total_parameters"],
        "trainable_percentage": parameter_counts["trainable_percentage"],
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "max_train_samples": config.max_train_samples,
        "max_eval_samples": config.max_eval_samples,
        "max_steps": config.max_steps,
        "validate_only": config.validate_only,
        "seed": config.seed,
        "seed_initialized_before_model_loading": True,
        "required_fields": config.required_fields,
        "actual_train_rows_used": len(train_rows_used),
        "actual_dev_rows_used": len(dev_rows_used),
        "max_seq_length": config.max_seq_length,
        "use_4bit": config.use_4bit,
        "response_only_loss_requested": response_loss_settings["response_only_loss_requested"],
        "response_only_loss_method": response_loss_settings["response_only_loss_method"],
        "assistant_only_loss_used": response_loss_settings["assistant_only_loss_used"],
        "completion_only_loss_used": response_loss_settings["completion_only_loss_used"],
        "completion_collator_loss_used": response_loss_settings["completion_collator_loss_used"],
        "full_conversation_loss_used": response_loss_settings["full_conversation_loss_used"],
        "data_collator": response_loss_settings["data_collator"],
        "response_template": config.response_template,
        "dataset_text_field": dataset_text_field,
        "training_chat_template": config.training_chat_template,
        "applied_training_chat_template": applied_training_chat_template,
        "gpu_diagnostics": gpu_diagnostics,
        "token_length_stats_first_100_train_rows": token_length_stats,
        "train_loss": train_metrics.get("train_loss"),
        "eval_loss": eval_metrics.get("eval_loss"),
        "eval_perplexity": math.exp(eval_metrics["eval_loss"]) if "eval_loss" in eval_metrics else None,
    }
    if gemma_model_validation is not None:
        run_summary["gemma_model_validation"] = gemma_model_validation
    save_json(output_dir / "run_summary.json", run_summary)
    print(f"Saved final adapter and run artifacts to: {output_dir}")


if __name__ == "__main__":
    main()
