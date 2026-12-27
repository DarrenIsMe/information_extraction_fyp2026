"""Validate Gemma 2 chat rendering and actual TRL response-only labels.

This is a tokenizer/collator preflight. It uses one real direct_json_v2 training
row and does not load model weights or start training.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import warnings
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options
from scripts.train_lora_sft import (  # noqa: E402
    REQUIRED_FIELDS,
    TrainConfig,
    apply_training_chat_template,
    format_messages,
    get_assistant_content,
    import_training_dependencies,
    read_jsonl,
    resolve_response_loss_settings,
)


SYSTEM_INSTRUCTION = (
    "You are an information extraction system for food safety news monitoring. "
    "Return only valid JSON."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", default="google/gemma-2-9b-it")
    parser.add_argument("--data_file", default="data/sft/direct_json_v2/train_chat.jsonl")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--output_json", default=None)
    add_model_loading_args(parser)
    return parser.parse_args()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def find_all(sequence: list[int], subsequence: list[int]) -> list[int]:
    if not subsequence:
        return []
    return [
        index
        for index in range(len(sequence) - len(subsequence) + 1)
        if sequence[index : index + len(subsequence)] == subsequence
    ]


def token_indices_for_span(
    offsets: list[tuple[int, int]],
    start: int,
    end: int,
) -> list[int]:
    return [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if token_end > start and token_start < end and token_end > token_start
    ]


def locate(text: str, value: str, label: str, start: int = 0) -> tuple[int, int]:
    position = text.find(value, start)
    if position < 0:
        raise RuntimeError(f"Could not locate {label} in rendered Gemma text.")
    return position, position + len(value)


def main() -> None:
    args = parse_args()
    versions = {
        name: package_version(name)
        for name in ("transformers", "peft", "trl", "torch", "bitsandbytes")
    }
    expected_exact = {
        "transformers": "4.46.3",
        "peft": "0.13.2",
        "trl": "0.12.2",
    }
    for name, expected in expected_exact.items():
        if versions[name] != expected:
            raise RuntimeError(f"Expected {name}=={expected}, found {versions[name]}")
    if not versions["torch"].startswith("2.4.1"):
        raise RuntimeError(f"Expected torch 2.4.1, found {versions['torch']}")
    if versions["bitsandbytes"] == "NOT INSTALLED":
        raise RuntimeError("bitsandbytes is not installed in the active environment")

    rows = read_jsonl(Path(args.data_file))
    if args.sample_index < 0 or args.sample_index >= len(rows):
        raise IndexError(f"sample_index must be in [0, {len(rows) - 1}]")
    row = rows[args.sample_index]
    messages = row["messages"]
    if [message["role"] for message in messages] != ["system", "user", "assistant"]:
        raise RuntimeError("Gemma diagnostic expects exactly system/user/assistant messages")
    if messages[0]["content"].strip() != SYSTEM_INSTRUCTION:
        raise RuntimeError("The real SFT row does not contain the expected system instruction")
    parsed_target = json.loads(get_assistant_content(messages))
    if list(parsed_target) != REQUIRED_FIELDS or not all(
        isinstance(parsed_target[field], str) for field in REQUIRED_FIELDS
    ):
        raise RuntimeError("Real SFT assistant target is not the exact seven-string-field JSON schema")

    deps = import_training_dependencies()
    tokenizer = deps["AutoTokenizer"].from_pretrained(
        args.model_name,
        **pretrained_options(args.trust_remote_code, args.model_revision),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    native_template = tokenizer.chat_template
    native_system_supported = True
    native_system_error = None
    try:
        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    except Exception as exc:  # The exact gated tokenizer revision decides this.
        native_system_supported = False
        native_system_error = f"{type(exc).__name__}: {exc}"
    finally:
        tokenizer.chat_template = native_template

    config = TrainConfig(
        model_name=args.model_name,
        training_chat_template="gemma",
        response_template="<start_of_turn>model\n",
    )
    applied_style = apply_training_chat_template(tokenizer, config)
    settings = resolve_response_loss_settings(config, deps, ["docid", "messages"])
    if settings["response_only_loss_method"] != "completion_collator":
        raise RuntimeError(f"Expected completion_collator masking, resolved {settings}")

    rendered = format_messages(messages, tokenizer)
    system = messages[0]["content"].strip()
    user = messages[1]["content"].strip()
    assistant = messages[2]["content"].strip()
    if system + "\n\n" + user not in rendered:
        raise RuntimeError("System instruction was not folded into the first Gemma user turn")
    if "<start_of_turn>system" in rendered:
        raise RuntimeError("Rendered Gemma text contains an unsupported system turn")
    if rendered.count("<start_of_turn>user\n") != 1:
        raise RuntimeError("Rendered Gemma text does not contain exactly one user turn")
    if rendered.count("<start_of_turn>model\n") != 1:
        raise RuntimeError("Rendered Gemma text does not contain exactly one model turn")

    encoded = tokenizer(
        rendered,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_offsets_mapping=True,
    )
    input_ids = list(encoded["input_ids"])
    offsets = [tuple(offset) for offset in encoded["offset_mapping"]]
    if input_ids[0] != tokenizer.bos_token_id or input_ids.count(tokenizer.bos_token_id) != 1:
        raise RuntimeError("Gemma training preprocessing did not produce exactly one leading BOS token")

    collator_class = deps["DataCollatorForCompletionOnlyLM"]
    collator = collator_class(
        response_template=config.response_template,
        tokenizer=tokenizer,
    )
    feature = {
        "input_ids": input_ids,
        "attention_mask": list(encoded["attention_mask"]),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = collator([feature])
    labels = batch["labels"][0].tolist()
    supervised_indices = [index for index, label in enumerate(labels) if label != -100]

    response_ids = list(collator.response_token_ids)
    response_matches = find_all(input_ids, response_ids)
    if not response_matches:
        raise RuntimeError("Actual collator response-template token IDs are absent from the real example")
    response_start = response_matches[-1]
    response_end = response_start + len(response_ids)

    system_span = locate(rendered, system, "system instruction")
    user_span = locate(rendered, user, "user content", system_span[1])
    assistant_span = locate(rendered, assistant, "assistant JSON", user_span[1])
    system_indices = token_indices_for_span(offsets, *system_span)
    user_indices = token_indices_for_span(offsets, *user_span)
    assistant_indices = token_indices_for_span(offsets, *assistant_span)

    errors = []
    if not supervised_indices:
        errors.append("actual collator produced zero supervised tokens")
    if any(labels[index] != -100 for index in system_indices):
        errors.append("one or more system-instruction tokens are supervised")
    if any(labels[index] != -100 for index in user_indices):
        errors.append("one or more user tokens are supervised")
    if not assistant_indices or not all(labels[index] != -100 for index in assistant_indices):
        errors.append("one or more assistant JSON tokens are not supervised")
    if supervised_indices and min(supervised_indices) < response_end:
        errors.append("supervision starts before the end of the model response header")
    if caught:
        errors.append(f"actual collator emitted {len(caught)} warning(s)")
    if errors:
        raise RuntimeError("Gemma response-only diagnostic failed: " + "; ".join(errors))

    summary: dict[str, Any] = {
        "status": "PASS",
        "versions": versions,
        "model_name": args.model_name,
        "docid": str(row["docid"]),
        "source_row_index": args.sample_index,
        "native_template_system_message_supported": native_system_supported,
        "native_template_system_error": native_system_error,
        "applied_training_chat_template": applied_style,
        "response_only_mechanism": settings["data_collator"],
        "response_template": config.response_template,
        "system_instruction_folded_into_first_user_turn": True,
        "unsupported_system_turn_rendered": False,
        "single_leading_bos": True,
        "token_count": len(input_ids),
        "response_header_start_token_index": response_start,
        "response_header_end_token_index_exclusive": response_end,
        "assistant_target_start_token_index": min(assistant_indices),
        "assistant_target_end_token_index_exclusive": max(assistant_indices) + 1,
        "actual_collator_supervised_label_count": len(supervised_indices),
        "system_tokens_all_masked": True,
        "user_tokens_all_masked": True,
        "assistant_json_tokens_all_supervised": True,
        "assistant_target_has_exact_seven_string_fields": True,
        "rendered_prefix": rendered[:1200],
        "rendered_suffix": rendered[-1200:],
    }
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Gemma 2 response-only tokenizer/collator diagnostic passed.")


if __name__ == "__main__":
    main()
