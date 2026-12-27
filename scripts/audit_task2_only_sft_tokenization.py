"""Audit Task-2 and joint SFT truncation through the actual TRL 0.12.2 collator path.

This script deliberately does not regenerate an assistant mask after truncation.
It formats each chat exactly as train_lora_sft.py does, reproduces SFTTrainer's
non-packed tokenizer call, and passes the resulting feature through
DataCollatorForCompletionOnlyLM. No model weights are loaded.
"""

from __future__ import annotations

import os
import argparse
import csv
import importlib.metadata
import json
import sys
import warnings
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.model_loading import pretrained_options
from scripts.train_lora_sft import (
    REQUIRED_FIELDS,
    TrainConfig,
    apply_training_chat_template,
    format_messages,
    get_sft_config_params,
    import_training_dependencies,
    load_yaml_config,
    read_jsonl,
    resolve_response_loss_settings,
    validate_dataset_rows,
)


TASK2_FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
FOCUSED_DOCIDS = [os.environ["FORCE_CASE_001"], os.environ["FORCE_CASE_002"], os.environ["FORCE_CASE_003"], os.environ["FORCE_CASE_004"], os.environ["FORCE_CASE_005"]]
DEFAULT_TASK2_CONFIG = PROJECT_ROOT / "configs/llama3_1_8b_lora_sft_task2_only_v1_1epoch.yaml"
DEFAULT_JOINT_CONFIG = (
    PROJECT_ROOT / "configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/sft/task2_only_v1/training_time_truncation_audit"


DETAIL_FIELDS = [
    "schema",
    "split",
    "row_index",
    "docid",
    "full_token_length",
    "truncated_token_length",
    "max_seq_length",
    "sequence_over_max_length",
    "response_header_start_token_index",
    "response_header_end_token_index_exclusive",
    "response_header_match_count_full",
    "response_header_found_after_truncation",
    "response_header_start_after_truncation",
    "response_header_end_after_truncation_exclusive",
    "assistant_target_start_token_index",
    "assistant_target_end_token_index_exclusive",
    "assistant_target_token_count",
    "assistant_target_tokens_physically_retained",
    "assistant_target_tokens_physically_lost",
    "full_sequence_supervised_label_count",
    "actual_collator_supervised_label_count",
    "actual_collator_target_tokens_lost",
    "supervision_status",
    "contributes_training_loss",
    "truncated_ids_equal_full_prefix",
    "tokenizer_truncation_side",
    "collator_warning_count",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        "--task2_config",
        dest="task2_config",
        type=Path,
        default=DEFAULT_TASK2_CONFIG,
    )
    parser.add_argument("--joint_config", type=Path, default=DEFAULT_JOINT_CONFIG)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--report_only",
        action="store_true",
        help="Write the comparison report and return zero even when supervision is incomplete.",
    )
    return parser.parse_args()


def load_config(path: Path) -> TrainConfig:
    return TrainConfig(**load_yaml_config(path))


def find_all_subsequences(sequence: list[int], subsequence: list[int]) -> list[int]:
    if not subsequence or len(subsequence) > len(sequence):
        return []
    return [
        start
        for start in range(len(sequence) - len(subsequence) + 1)
        if sequence[start : start + len(subsequence)] == subsequence
    ]


def tokenize_like_sft_trainer(
    tokenizer: Any,
    text: str,
    max_length: int | None,
) -> dict[str, list[int]]:
    """Mirror TRL 0.12.2 SFTTrainer._prepare_non_packed_dataloader."""
    kwargs: dict[str, Any] = {
        "add_special_tokens": True,
        "padding": False,
        "return_overflowing_tokens": False,
        "return_length": False,
    }
    if max_length is None:
        kwargs["truncation"] = False
    else:
        kwargs.update({"truncation": True, "max_length": max_length})
    encoded = tokenizer(text, **kwargs)
    return {
        "input_ids": list(encoded["input_ids"]),
        "attention_mask": list(encoded["attention_mask"]),
    }


def collate_one(collator: Any, feature: dict[str, list[int]]) -> tuple[int, int]:
    """Return supervised-label and warning counts from the real collator."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = collator([feature])
    labels = batch["labels"][0].tolist()
    return sum(label != -100 for label in labels), len(caught)


def audit_row(
    schema: str,
    split: str,
    row_index: int,
    row: dict[str, Any],
    tokenizer: Any,
    collator: Any,
    max_length: int,
) -> dict[str, Any]:
    text = format_messages(row["messages"], tokenizer)
    full = tokenize_like_sft_trainer(tokenizer, text, max_length=None)
    truncated = tokenize_like_sft_trainer(tokenizer, text, max_length=max_length)
    full_ids = full["input_ids"]
    truncated_ids = truncated["input_ids"]

    if tokenizer.truncation_side != "right":
        raise RuntimeError(
            f"Expected right truncation, found {tokenizer.truncation_side!r}; "
            "the physical-retention calculation would not match training."
        )
    prefix_matches = truncated_ids == full_ids[: len(truncated_ids)]
    if not prefix_matches:
        raise RuntimeError(
            f"{schema} {split} docid={row['docid']}: truncated IDs are not the full-token prefix"
        )

    response_ids = list(collator.response_token_ids)
    full_header_matches = find_all_subsequences(full_ids, response_ids)
    if not full_header_matches:
        raise RuntimeError(
            f"{schema} {split} docid={row['docid']}: response template missing in full sequence"
        )
    # TRL 0.12.2 uses the last response-template match when no instruction
    # template is supplied.
    header_start = full_header_matches[-1]
    header_end = header_start + len(response_ids)
    target_start = header_end
    target_end = len(full_ids)
    target_count = target_end - target_start

    truncated_header_matches = find_all_subsequences(truncated_ids, response_ids)
    truncated_header_start = truncated_header_matches[-1] if truncated_header_matches else None
    truncated_header_end = (
        truncated_header_start + len(response_ids)
        if truncated_header_start is not None
        else None
    )

    # Build the collator target mask once on the untruncated sequence, then slice
    # it. No assistant mask is regenerated after truncation.
    untruncated_target_mask = [index >= target_start for index in range(len(full_ids))]
    physical_retained = sum(untruncated_target_mask[:max_length])
    physical_lost = target_count - physical_retained

    full_supervised, _ = collate_one(collator, full)
    supervised, warning_count = collate_one(collator, truncated)
    actual_lost = full_supervised - supervised
    if supervised == 0:
        supervision_status = "zero"
    elif supervised < full_supervised:
        supervision_status = "partial"
    else:
        supervision_status = "full"

    return {
        "schema": schema,
        "split": split,
        "row_index": row_index,
        "docid": str(row["docid"]),
        "full_token_length": len(full_ids),
        "truncated_token_length": len(truncated_ids),
        "max_seq_length": max_length,
        "sequence_over_max_length": len(full_ids) > max_length,
        "response_header_start_token_index": header_start,
        "response_header_end_token_index_exclusive": header_end,
        "response_header_match_count_full": len(full_header_matches),
        "response_header_found_after_truncation": bool(truncated_header_matches),
        "response_header_start_after_truncation": truncated_header_start,
        "response_header_end_after_truncation_exclusive": truncated_header_end,
        "assistant_target_start_token_index": target_start,
        "assistant_target_end_token_index_exclusive": target_end,
        "assistant_target_token_count": target_count,
        "assistant_target_tokens_physically_retained": physical_retained,
        "assistant_target_tokens_physically_lost": physical_lost,
        "full_sequence_supervised_label_count": full_supervised,
        "actual_collator_supervised_label_count": supervised,
        "actual_collator_target_tokens_lost": actual_lost,
        "supervision_status": supervision_status,
        "contributes_training_loss": supervised > 0,
        "truncated_ids_equal_full_prefix": prefix_matches,
        "tokenizer_truncation_side": tokenizer.truncation_side,
        "collator_warning_count": warning_count,
    }


def audit_rows(
    schema: str,
    split: str,
    rows: list[dict[str, Any]],
    tokenizer: Any,
    collator: Any,
    max_length: int,
) -> list[dict[str, Any]]:
    return [
        audit_row(schema, split, index, row, tokenizer, collator, max_length)
        for index, row in enumerate(rows)
    ]


def summarize(details: list[dict[str, Any]]) -> dict[str, Any]:
    over = [row for row in details if row["sequence_over_max_length"]]
    partial = [row for row in details if row["supervision_status"] == "partial"]
    zero = [row for row in details if row["supervision_status"] == "zero"]
    return {
        "example_count": len(details),
        "over_max_length_count": len(over),
        "over_max_length_docids": [row["docid"] for row in over],
        "partial_assistant_supervision_count": len(partial),
        "partial_assistant_supervision_docids": [row["docid"] for row in partial],
        "zero_assistant_supervision_count": len(zero),
        "zero_assistant_supervision_docids": [row["docid"] for row in zero],
        "contributes_training_loss_count": sum(
            row["contributes_training_loss"] for row in details
        ),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
) -> list[str]:
    lines = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in rows:
        lines.append(
            "| " + " | ".join(str(row.get(key, "")) for key, _ in columns) + " |"
        )
    return lines


def build_report(summary: dict[str, Any], focused_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Training-time response-only truncation audit",
        "",
        "This audit uses the same rendered-text tokenization and the actual "
        "`DataCollatorForCompletionOnlyLM` selected by `train_lora_sft.py`. It does not "
        "regenerate an assistant mask after truncation.",
        "",
        "## Runtime mechanism",
        "",
        f"- Transformers: `{summary['runtime_versions']['transformers']}`",
        f"- TRL: `{summary['runtime_versions']['trl']}`",
        f"- Resolved response-only mechanism: `{summary['response_only_mechanism']}`",
        f"- Maximum sequence length: `{summary['max_seq_length']}`",
        f"- Truncation side: `{summary['tokenizer_truncation_side']}`",
        "",
        "## Focused five-docid comparison",
        "",
    ]
    columns = [
        ("docid", "docid"),
        ("schema", "schema"),
        ("full_token_length", "full tokens"),
        ("truncated_token_length", "truncated tokens"),
        ("response_header_start_token_index", "header start"),
        ("response_header_end_token_index_exclusive", "header end"),
        ("assistant_target_start_token_index", "target start"),
        ("assistant_target_end_token_index_exclusive", "target end"),
        ("assistant_target_token_count", "target tokens"),
        ("assistant_target_tokens_physically_retained", "physically retained"),
        ("actual_collator_supervised_label_count", "collator labels"),
        ("supervision_status", "status"),
        ("contributes_training_loss", "has loss"),
    ]
    lines.extend(markdown_table(focused_rows, columns))
    lines.extend(["", "## Dataset summaries", ""])
    for name in ("task2_train", "task2_dev", "joint_train"):
        item = summary[name]
        lines.extend(
            [
                f"### {name}",
                "",
                f"- Examples: {item['example_count']}",
                f"- Over 4096: {item['over_max_length_count']} "
                f"({', '.join(item['over_max_length_docids']) or 'none'})",
                f"- Partial supervision: {item['partial_assistant_supervision_count']} "
                f"({', '.join(item['partial_assistant_supervision_docids']) or 'none'})",
                f"- Zero supervision: {item['zero_assistant_supervision_count']} "
                f"({', '.join(item['zero_assistant_supervision_docids']) or 'none'})",
                "",
            ]
        )
    changed = summary["focused_comparison"]["docids_with_changed_supervision"]
    lines.extend(
        [
            "## Controlled-comparison conclusion",
            "",
            "Focused docids whose Task-2 schema changes the actual collator supervision "
            "count or status: " + (", ".join(changed) if changed else "none"),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    task2_config = load_config(args.task2_config)
    joint_config = load_config(args.joint_config)
    if task2_config.required_fields != TASK2_FIELDS:
        raise ValueError(
            f"Task-2 required_fields differ from the exact six fields: {task2_config.required_fields}"
        )
    if joint_config.required_fields != REQUIRED_FIELDS:
        raise ValueError(
            f"Joint required_fields differ from the canonical seven fields: {joint_config.required_fields}"
        )
    for name, config in (("Task-2", task2_config), ("joint", joint_config)):
        if config.model_name != "meta-llama/Llama-3.1-8B-Instruct":
            raise ValueError(f"{name} uses unexpected base model: {config.model_name}")
        if config.max_seq_length != 4096 or config.packing:
            raise ValueError(f"{name} audit requires max_seq_length=4096 and packing=false")

    runtime_versions = {
        "transformers": importlib.metadata.version("transformers"),
        "trl": importlib.metadata.version("trl"),
    }
    expected_versions = {"transformers": "4.46.3", "trl": "0.12.2"}
    if runtime_versions != expected_versions:
        raise RuntimeError(
            f"Exact runtime audit requires {expected_versions}, found {runtime_versions}. "
            "Run this in the existing research environment."
        )

    deps = import_training_dependencies()
    sft_config_params = get_sft_config_params(deps["SFTConfig"])
    AutoTokenizer = deps["AutoTokenizer"]
    if task2_config.model_revision != joint_config.model_revision:
        raise ValueError("Tokenisation comparison requires the same base model revision.")
    tokenizer = AutoTokenizer.from_pretrained(
        task2_config.model_name, **pretrained_options(model_revision=task2_config.model_revision),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    task2_template = apply_training_chat_template(tokenizer, task2_config)

    task2_train = read_jsonl(PROJECT_ROOT / task2_config.train_file)
    task2_dev = read_jsonl(PROJECT_ROOT / task2_config.dev_file)
    joint_train = read_jsonl(PROJECT_ROOT / joint_config.train_file)
    validate_dataset_rows(task2_train, "task2_train", TASK2_FIELDS)
    validate_dataset_rows(task2_dev, "task2_dev", TASK2_FIELDS)
    validate_dataset_rows(joint_train, "joint_train", REQUIRED_FIELDS)
    if (len(task2_train), len(task2_dev), len(joint_train)) != (2855, 317, 2855):
        raise ValueError(
            "Expected Task-2 train/dev and joint train counts 2855/317/2855; found "
            f"{len(task2_train)}/{len(task2_dev)}/{len(joint_train)}"
        )

    task2_ids = [str(row["docid"]) for row in task2_train]
    joint_ids = [str(row["docid"]) for row in joint_train]
    if task2_ids != joint_ids:
        raise ValueError("Task-2 and joint train docid membership/order differ")
    missing_focused = sorted(set(FOCUSED_DOCIDS) - set(task2_ids))
    if missing_focused:
        raise ValueError(f"Focused docids missing from train data: {missing_focused}")

    task2_settings = resolve_response_loss_settings(
        task2_config, deps, ["docid", "messages"]
    )
    joint_settings = resolve_response_loss_settings(
        joint_config, deps, ["docid", "messages"]
    )
    for name, settings in (("Task-2", task2_settings), ("joint", joint_settings)):
        if settings["response_only_loss_method"] != "completion_collator":
            raise RuntimeError(
                f"{name} resolved to unexpected response-only path: {settings}"
            )
    DataCollatorForCompletionOnlyLM = deps["DataCollatorForCompletionOnlyLM"]
    task2_collator = DataCollatorForCompletionOnlyLM(
        response_template=task2_config.response_template,
        tokenizer=tokenizer,
    )
    joint_collator = DataCollatorForCompletionOnlyLM(
        response_template=joint_config.response_template,
        tokenizer=tokenizer,
    )

    task2_train_details = audit_rows(
        "task2_6field",
        "train",
        task2_train,
        tokenizer,
        task2_collator,
        task2_config.max_seq_length,
    )
    task2_dev_details = audit_rows(
        "task2_6field",
        "dev",
        task2_dev,
        tokenizer,
        task2_collator,
        task2_config.max_seq_length,
    )
    joint_train_details = audit_rows(
        "joint_7field",
        "train",
        joint_train,
        tokenizer,
        joint_collator,
        joint_config.max_seq_length,
    )

    by_schema_docid = {
        (row["schema"], row["docid"]): row
        for row in [*task2_train_details, *joint_train_details]
    }
    focused_rows = []
    changed_docids = []
    comparison_rows = []
    for docid in FOCUSED_DOCIDS:
        task2_row = by_schema_docid[("task2_6field", docid)]
        joint_row = by_schema_docid[("joint_7field", docid)]
        focused_rows.extend([task2_row, joint_row])
        changed = (
            task2_row["actual_collator_supervised_label_count"]
            != joint_row["actual_collator_supervised_label_count"]
            or task2_row["supervision_status"] != joint_row["supervision_status"]
        )
        if changed:
            changed_docids.append(docid)
        comparison_rows.append(
            {
                "docid": docid,
                "joint_full_token_length": joint_row["full_token_length"],
                "task2_full_token_length": task2_row["full_token_length"],
                "joint_target_token_count": joint_row["assistant_target_token_count"],
                "task2_target_token_count": task2_row["assistant_target_token_count"],
                "joint_physically_retained": joint_row[
                    "assistant_target_tokens_physically_retained"
                ],
                "task2_physically_retained": task2_row[
                    "assistant_target_tokens_physically_retained"
                ],
                "joint_actual_supervised_labels": joint_row[
                    "actual_collator_supervised_label_count"
                ],
                "task2_actual_supervised_labels": task2_row[
                    "actual_collator_supervised_label_count"
                ],
                "joint_supervision_status": joint_row["supervision_status"],
                "task2_supervision_status": task2_row["supervision_status"],
                "schema_change_changes_supervision": changed,
            }
        )

    summary = {
        "status": "REVIEW_REQUIRED",
        "runtime_versions": runtime_versions,
        "response_only_mechanism": "DataCollatorForCompletionOnlyLM",
        "assistant_only_loss_used": False,
        "sft_config_assistant_only_loss_parameter_present": (
            "assistant_only_loss" in sft_config_params
        ),
        "completion_collator_loss_used": True,
        "training_preprocessing": {
            "format": "format_messages(..., apply_chat_template tokenize=False)",
            "tokenizer": {
                "add_special_tokens": True,
                "truncation": True,
                "padding": False,
                "max_length": task2_config.max_seq_length,
                "return_overflowing_tokens": False,
                "return_length": False,
            },
            "collator": "DataCollatorForCompletionOnlyLM(response_template, tokenizer)",
        },
        "max_seq_length": task2_config.max_seq_length,
        "tokenizer_truncation_side": tokenizer.truncation_side,
        "applied_training_chat_template": task2_template,
        "same_train_docids_and_order": True,
        "task2_train": summarize(task2_train_details),
        "task2_dev": summarize(task2_dev_details),
        "joint_train": summarize(joint_train_details),
        "focused_comparison": {
            "requested_docids": FOCUSED_DOCIDS,
            "docids_with_changed_supervision": changed_docids,
            "rows": comparison_rows,
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "task2_train_all_examples.csv",
        task2_train_details,
        DETAIL_FIELDS,
    )
    write_csv(
        args.output_dir / "task2_dev_all_examples.csv",
        task2_dev_details,
        DETAIL_FIELDS,
    )
    write_csv(
        args.output_dir / "joint_train_all_examples.csv",
        joint_train_details,
        DETAIL_FIELDS,
    )
    write_csv(
        args.output_dir / "focused_five_long.csv",
        focused_rows,
        DETAIL_FIELDS,
    )
    write_csv(
        args.output_dir / "focused_five_comparison.csv",
        comparison_rows,
        list(comparison_rows[0]),
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.output_dir / "report.md").write_text(
        build_report(summary, focused_rows), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved exact training-time audit to: {args.output_dir}")

    incomplete = (
        summary["task2_train"]["partial_assistant_supervision_count"]
        + summary["task2_train"]["zero_assistant_supervision_count"]
        + summary["task2_dev"]["partial_assistant_supervision_count"]
        + summary["task2_dev"]["zero_assistant_supervision_count"]
    )
    if incomplete and not args.report_only:
        raise SystemExit(
            "REVIEW REQUIRED: actual collator supervision is incomplete for one or more "
            "Task-2 examples. Training remains blocked; inspect report.md before deciding policy."
        )


if __name__ == "__main__":
    main()
