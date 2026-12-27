"""
Audit Mistral response-preserving formatting across the full direct_json_v2 SFT dataset.

This script does not train. It verifies that Mistral completion-collator text fits
within max_seq_length while preserving [/INST], the complete assistant JSON, and EOS.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.model_loading import add_model_loading_args, pretrained_options
from scripts.train_lora_sft import (  # noqa: E402
    format_mistral_completion_collator_text,
    get_single_message,
    read_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit full Mistral response-preserving SFT formatting.")
    parser.add_argument("--model_name", default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--train_file", default="data/sft/direct_json_v2/train_chat.jsonl")
    parser.add_argument("--dev_file", default="data/sft/direct_json_v2/dev_chat.jsonl")
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--response_template", default="[/INST]")
    parser.add_argument(
        "--allow_download",
        action="store_true",
        help="Allow tokenizer download. By default, only locally cached tokenizer files are used.",
    )
    add_model_loading_args(parser)
    return parser.parse_args()


def supervised_summary(values: list[int]) -> dict[str, int | float | None]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def audit_split(
    split_name: str,
    path: Path,
    tokenizer: Any,
    max_seq_length: int,
    response_template: str,
) -> dict[str, Any]:
    rows = read_jsonl(path)
    stats: dict[str, Any] = {
        "total_rows": len(rows),
        "rows_originally_exceeding": 0,
        "rows_article_truncated": 0,
        "maximum_final_token_length": 0,
        "rows_missing_response_boundary": 0,
        "rows_missing_full_assistant_json": 0,
        "rows_missing_eos": 0,
        "rows_zero_supervised_tokens": 0,
        "rows_duplicated_bos": 0,
        "rows_final_length_over_max": 0,
        "supervised_token_counts": [],
        "affected_rows": [],
    }

    for line_number, row in enumerate(rows, start=1):
        messages = row["messages"]
        assistant_json = get_single_message(messages, "assistant")
        formatted = format_mistral_completion_collator_text(
            messages=messages,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            response_template=response_template,
        )
        text = formatted["text"]
        input_ids = tokenizer(text, add_special_tokens=True)["input_ids"]
        bos_id = tokenizer.bos_token_id
        duplicated_bos = bos_id is not None and len(input_ids) >= 2 and input_ids[0] == bos_id and input_ids[1] == bos_id

        originally_exceeding = formatted["original_length"] > max_seq_length
        if originally_exceeding:
            stats["rows_originally_exceeding"] += 1
        if formatted["article_truncated"]:
            stats["rows_article_truncated"] += 1
        if response_template not in text:
            stats["rows_missing_response_boundary"] += 1
        if assistant_json not in text:
            stats["rows_missing_full_assistant_json"] += 1
        if not text.endswith(tokenizer.eos_token):
            stats["rows_missing_eos"] += 1
        if formatted["supervised_token_count"] <= 0:
            stats["rows_zero_supervised_tokens"] += 1
        if duplicated_bos:
            stats["rows_duplicated_bos"] += 1
        if formatted["final_length"] > max_seq_length:
            stats["rows_final_length_over_max"] += 1

        stats["maximum_final_token_length"] = max(stats["maximum_final_token_length"], formatted["final_length"])
        stats["supervised_token_counts"].append(formatted["supervised_token_count"])
        if originally_exceeding or formatted["article_truncated"]:
            stats["affected_rows"].append(
                {
                    "line_number": line_number,
                    "docid": row.get("docid"),
                    "before_tokens": formatted["original_length"],
                    "after_tokens": formatted["final_length"],
                    "article_truncated": formatted["article_truncated"],
                }
            )

    stats["supervised_token_summary"] = supervised_summary(stats["supervised_token_counts"])
    return stats


def print_split_report(split_name: str, stats: dict[str, Any]) -> None:
    print(f"\n{split_name} report")
    print("-" * 80)
    print("total_rows:", stats["total_rows"])
    print("rows_originally_exceeding_4096:", stats["rows_originally_exceeding"])
    print("rows_article_truncated:", stats["rows_article_truncated"])
    print("maximum_final_token_length:", stats["maximum_final_token_length"])
    print("rows_missing_response_boundary:", stats["rows_missing_response_boundary"])
    print("rows_missing_full_assistant_json:", stats["rows_missing_full_assistant_json"])
    print("rows_missing_eos:", stats["rows_missing_eos"])
    print("rows_zero_supervised_tokens:", stats["rows_zero_supervised_tokens"])
    print("rows_duplicated_bos:", stats["rows_duplicated_bos"])
    print("rows_final_length_over_max:", stats["rows_final_length_over_max"])
    print("supervised_token_count_min:", stats["supervised_token_summary"]["min"])
    print("supervised_token_count_median:", stats["supervised_token_summary"]["median"])
    print("supervised_token_count_max:", stats["supervised_token_summary"]["max"])
    print("affected line numbers with before/after lengths:")
    for item in stats["affected_rows"]:
        print(
            f"  line={item['line_number']} docid={item['docid']} "
            f"before={item['before_tokens']} after={item['after_tokens']} "
            f"article_truncated={item['article_truncated']}"
        )


def main() -> None:
    args = parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("transformers is required to run this diagnostic script.") from exc

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        **pretrained_options(args.trust_remote_code, args.model_revision),
        local_files_only=not args.allow_download,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_stats = audit_split("train", Path(args.train_file), tokenizer, args.max_seq_length, args.response_template)
    dev_stats = audit_split("dev", Path(args.dev_file), tokenizer, args.max_seq_length, args.response_template)
    print_split_report("train", train_stats)
    print_split_report("dev", dev_stats)

    failures = []
    for split_name, stats in [("train", train_stats), ("dev", dev_stats)]:
        for key in [
            "rows_missing_response_boundary",
            "rows_missing_full_assistant_json",
            "rows_missing_eos",
            "rows_zero_supervised_tokens",
            "rows_duplicated_bos",
            "rows_final_length_over_max",
        ]:
            if stats[key] != 0:
                failures.append(f"{split_name}.{key}={stats[key]}")

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print("-", failure)
        raise SystemExit(1)

    print("\nMistral full-dataset response-preservation diagnostic passed.")


if __name__ == "__main__":
    main()
