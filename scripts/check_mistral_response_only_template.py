"""
Diagnose the Mistral response-only LoRA-SFT chat template.

This script renders one real SFT example and verifies that TRL assistant-only
masking supervises only the assistant response tokens. It does not train or
load the model weights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options
from scripts.train_lora_sft import (  # noqa: E402
    TrainConfig,
    apply_training_chat_template,
    get_assistant_mask_from_chat_template,
    read_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Mistral response-only chat-template masking.")
    parser.add_argument("--model_name", default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--data_file", default="data/sft/direct_json_v2/train_chat.jsonl")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument(
        "--allow_download",
        action="store_true",
        help="Allow tokenizer download. By default, only locally cached tokenizer files are used.",
    )
    add_model_loading_args(parser)
    return parser.parse_args()


def flatten(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and value and isinstance(value[0], list):
        return value[0]
    return list(value)


def flatten_offsets(value: Any) -> list[tuple[int, int]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if (
        isinstance(value, list)
        and value
        and isinstance(value[0], list)
        and value[0]
        and isinstance(value[0][0], (list, tuple))
    ):
        value = value[0]
    return [tuple(item) for item in value]


def find_span(text: str, needle: str, label: str) -> tuple[int, int]:
    start = text.find(needle)
    if start < 0:
        raise ValueError(f"Could not locate {label} text in rendered Mistral chat.")
    return start, start + len(needle)


def token_indices_for_span(offsets: list[tuple[int, int]], span: tuple[int, int]) -> list[int]:
    start, end = span
    return [idx for idx, (token_start, token_end) in enumerate(offsets) if token_end > start and token_start < end]


def any_supervised(indices: list[int], assistant_mask: list[int]) -> bool:
    return any(assistant_mask[idx] for idx in indices)


def all_supervised(indices: list[int], assistant_mask: list[int]) -> bool:
    return bool(indices) and all(assistant_mask[idx] for idx in indices)


def main() -> None:
    args = parse_args()
    data_path = Path(args.data_file)
    rows = read_jsonl(data_path)
    if args.sample_index < 0 or args.sample_index >= len(rows):
        raise IndexError(f"sample_index must be between 0 and {len(rows) - 1}")

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("transformers is required to run this diagnostic script.") from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name,
            **pretrained_options(args.trust_remote_code, args.model_revision),
            local_files_only=not args.allow_download,
        )
    except OSError as exc:
        raise RuntimeError(
            "Could not load the Mistral tokenizer from the local cache. "
            "Re-run on TC1 after the tokenizer is available, or pass --allow_download if downloads are approved."
        ) from exc

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    config = TrainConfig(
        model_name=args.model_name,
        training_chat_template="mistral",
        response_template="[/INST]",
    )
    applied_style = apply_training_chat_template(tokenizer, config)

    row = rows[args.sample_index]
    messages = row["messages"]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    encoded = get_assistant_mask_from_chat_template(tokenizer, messages)
    input_ids = encoded["input_ids"]
    assistant_mask = encoded["assistant_mask"]

    offset_encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    offset_input_ids = flatten(offset_encoded["input_ids"])
    offsets = flatten_offsets(offset_encoded["offset_mapping"])
    if input_ids != offset_input_ids:
        raise RuntimeError("Token IDs from apply_chat_template and direct rendered-text tokenization do not match.")

    system_message = next((msg["content"].strip() for msg in messages if msg["role"] == "system"), "")
    user_message = next((msg["content"].strip() for msg in messages if msg["role"] == "user"), "")
    assistant_message = next((msg["content"].strip() for msg in messages if msg["role"] == "assistant"), "")
    if not user_message or not assistant_message:
        raise RuntimeError("Diagnostic sample must contain at least one user and one assistant message.")

    system_indices: list[int] = []
    system_span: tuple[int, int] | None = None
    if system_message:
        system_span = find_span(rendered, system_message, "system")
        system_indices = token_indices_for_span(offsets, system_span)
    user_span = find_span(rendered, user_message, "user")
    user_indices = token_indices_for_span(offsets, user_span)
    assistant_span = find_span(rendered, assistant_message, "assistant")
    assistant_indices = token_indices_for_span(offsets, assistant_span)

    supervised_indices = [idx for idx, value in enumerate(assistant_mask) if value]
    supervised_count = len(supervised_indices)
    masked_count = len(assistant_mask) - supervised_count
    instruction_start = rendered.find("[INST]")
    assistant_boundary = rendered.find("[/INST]")
    eos_after_assistant = rendered.find(tokenizer.eos_token, assistant_span[1]) >= 0
    eos_span: tuple[int, int] | None = None
    eos_indices: list[int] = []
    if eos_after_assistant:
        eos_start = rendered.find(tokenizer.eos_token, assistant_span[1])
        eos_span = (eos_start, eos_start + len(tokenizer.eos_token))
        eos_indices = token_indices_for_span(offsets, eos_span)
    separator_sequence_present = True
    separator_preview = ""
    if system_message:
        expected_system_user_sequence = system_message + "\n\n" + user_message
        separator_sequence_present = expected_system_user_sequence in rendered
        preview_start = max(system_span[1] - 40, 0)
        preview_end = min(user_span[0] + 80, len(rendered))
        separator_preview = rendered[preview_start:preview_end]

    system_tokens_masked = not any_supervised(system_indices, assistant_mask)
    user_tokens_masked = not any_supervised(user_indices, assistant_mask)
    assistant_tokens_supervised = any_supervised(assistant_indices, assistant_mask)
    eos_tokens_supervised = all_supervised(eos_indices, assistant_mask)
    supervision_after_instruction = bool(supervised_indices) and all(idx > max(user_indices) for idx in supervised_indices)

    print("Original messages:")
    print(json.dumps(messages, indent=2, ensure_ascii=False))
    print("\nRendered Mistral training chat:")
    print(rendered)
    if separator_preview:
        print("\nSystem/user separator preview repr:")
        print(repr(separator_preview))
    print("\nToken count:", len(input_ids))
    print("Supervised assistant tokens:", supervised_count)
    print("Masked tokens:", masked_count)
    print("Supervision begins:", supervised_indices[0] if supervised_indices else None)
    print("Supervision ends:", supervised_indices[-1] if supervised_indices else None)
    print("System tokens masked:", system_tokens_masked)
    print("User tokens masked:", user_tokens_masked)
    print("Assistant tokens supervised:", assistant_tokens_supervised)
    print("EOS tokens supervised:", eos_tokens_supervised)
    print("System/user separated by exactly two newlines:", separator_sequence_present)
    print("Assistant supervision begins after [/INST]:", supervision_after_instruction)
    print("EOS included after assistant response:", eos_after_assistant)
    print("Applied training chat template:", applied_style)

    print("\nDecoded token sequence:")
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    for idx, token_id in enumerate(input_ids):
        decoded = tokenizer.decode([token_id])
        marker = "SUP" if assistant_mask[idx] else "MASK"
        print(f"{idx:04d}\t{marker}\t{token_id}\t{tokens[idx]!r}\t{decoded!r}")

    errors = []
    if supervised_count == 0:
        errors.append("supervised token count is zero")
    if any_supervised(system_indices, assistant_mask):
        errors.append("one or more system tokens are supervised")
    if any_supervised(user_indices, assistant_mask):
        errors.append("one or more user tokens are supervised")
    if not assistant_tokens_supervised:
        errors.append("all assistant tokens are masked")
    if system_message and not separator_sequence_present:
        errors.append('rendered text does not contain system_message + "\\n\\n" + user_message')
    if system_message and system_span and user_span[0] <= system_span[1]:
        errors.append("system and user content appear concatenated or out of order")
    if "[INST]" not in rendered or "[/INST]" not in rendered:
        errors.append("rendered Mistral text is malformed")
    if instruction_start < 0 or instruction_start > (system_span[0] if system_span else user_span[0]):
        errors.append("[INST] does not occur before the system/user content")
    if assistant_boundary < 0 or assistant_boundary < user_span[1] or assistant_boundary > assistant_span[0]:
        errors.append("assistant boundary cannot be located before the assistant response")
    if supervised_indices and assistant_boundary >= 0:
        first_supervised_start = offsets[supervised_indices[0]][0]
        if first_supervised_start < assistant_boundary + len("[/INST]"):
            errors.append("assistant supervision begins before or inside [/INST]")
    if not eos_after_assistant:
        errors.append("EOS is not included after the assistant response")
    elif not eos_tokens_supervised:
        errors.append("EOS after the assistant response is not supervised")

    if errors:
        print("\nFAILED:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("\nMistral response-only template diagnostic passed.")


if __name__ == "__main__":
    main()
