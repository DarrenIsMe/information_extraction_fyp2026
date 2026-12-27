"""Tokenize all SFT DEV prompts without loading a model or generating text."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from predict_lora_sft import (
    build_messages,
    build_prompt_diagnostics,
    load_fewshot_examples,
    load_tokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit exact zero-shot and fixed three-shot SFT DEV prompt lengths."
    )
    parser.add_argument(
        "--base_model", default="meta-llama/Llama-3.1-8B-Instruct"
    )
    parser.add_argument(
        "--adapter_path",
        type=Path,
        default=PROJECT_ROOT
        / "outputs/llama3_1_8b_lora_sft/"
        "direct_json_v2_response_only_full_1epoch/final_adapter",
    )
    parser.add_argument(
        "--dev_jsonl",
        type=Path,
        default=PROJECT_ROOT / "data/sft/direct_json_v2/dev_chat.jsonl",
    )
    parser.add_argument(
        "--fewshot_examples_json",
        type=Path,
        default=PROJECT_ROOT
        / "configs/fewshot/llama3_1_8b_lora_sft_fixed_3shot_v1.json",
    )
    parser.add_argument("--max_input_tokens", type=int, default=3072)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT
        / "outputs/llama3_1_8b_lora_sft_eval/"
        "fewshot_3shot_dev_v1/prompt_length_audit",
    )
    parser.add_argument(
        "--require_all_three_demonstrations_retained",
        action="store_true",
        help=(
            "Exit nonzero after saving/printing diagnostics unless every DEV prompt "
            "retains all three demonstrations without demonstration truncation."
        ),
    )
    parser.add_argument(
        "--require_no_target_truncation",
        action="store_true",
        help=(
            "Exit nonzero after saving/printing diagnostics if any zero-shot or "
            "three-shot DEV target article is truncated."
        ),
    )
    return parser.parse_args()


def extract_article(messages: list[dict[str, Any]]) -> str:
    users = [message for message in messages if message.get("role") == "user"]
    if len(users) != 1:
        raise ValueError("Expected exactly one user message in SFT DEV.")
    content = str(users[0].get("content", ""))
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start < 0 or end <= start:
        raise ValueError("Could not locate the SFT DEV article markers.")
    return content[start + len(marker) : end]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    target_truncated = [row["target_article_truncated"] for row in rows]
    demonstrations_truncated = [row["demonstrations_truncated"] for row in rows]
    retained_target = [row["target_article_tokens_retained"] for row in rows]
    prompt_tokens = [row["prompt_token_count_before_truncation"] for row in rows]
    fully_retained_demos = [row["fewshot_examples_fully_retained"] for row in rows]
    return {
        "n_examples": len(rows),
        "target_truncated_count": sum(target_truncated),
        "target_truncated_percentage": 100.0 * sum(target_truncated) / len(rows),
        "demonstrations_truncated_count": sum(demonstrations_truncated),
        "demonstrations_truncated_percentage": (
            100.0 * sum(demonstrations_truncated) / len(rows)
        ),
        "median_retained_target_tokens": statistics.median(retained_target),
        "minimum_retained_target_tokens": min(retained_target),
        "median_prompt_tokens_before_truncation": statistics.median(prompt_tokens),
        "maximum_prompt_tokens_before_truncation": max(prompt_tokens),
        "minimum_fully_retained_fewshot_examples": min(fully_retained_demos),
    }


def main() -> None:
    args = parse_args()
    if args.max_input_tokens <= 0:
        raise ValueError("--max_input_tokens must be positive.")

    fewshot_examples = load_fewshot_examples(str(args.fewshot_examples_json))
    tokenizer = load_tokenizer(args.base_model, args.adapter_path, trust_remote_code=False)

    articles = []
    with args.dev_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            articles.append(
                (str(record["docid"]), extract_article(record["messages"]))
            )
    if len(articles) != 317 or len({docid for docid, _ in articles}) != 317:
        raise ValueError("Expected 317 unique SFT DEV examples.")

    rows_by_arm: dict[str, list[dict[str, Any]]] = {
        "zero_shot": [],
        "three_shot": [],
    }
    for arm, examples in (
        ("zero_shot", []),
        ("three_shot", fewshot_examples),
    ):
        for docid, article in articles:
            messages = build_messages(article, fewshot_examples=examples)
            diagnostics = build_prompt_diagnostics(
                tokenizer=tokenizer,
                messages=messages,
                target_article_text=article,
                max_input_tokens=args.max_input_tokens,
                fewshot_examples=examples,
            )
            rows_by_arm[arm].append({"docid": docid, "arm": arm, **diagnostics})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = list(rows_by_arm["zero_shot"][0].keys())
    for arm, rows in rows_by_arm.items():
        with (args.output_dir / f"{arm}_prompt_diagnostics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "dev_jsonl": str(args.dev_jsonl),
        "fewshot_examples_json": str(args.fewshot_examples_json),
        "max_input_tokens": args.max_input_tokens,
        "official_validation_used": False,
        "zero_shot": summarize(rows_by_arm["zero_shot"]),
        "three_shot": summarize(rows_by_arm["three_shot"]),
    }
    with (args.output_dir / "prompt_length_audit_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved prompt-length audit to: {args.output_dir}")
    for arm in ("zero_shot", "three_shot"):
        arm_summary = summary[arm]
        print(f"{arm} hard-preflight statistics:")
        print(
            "  target article truncation count: "
            f"{arm_summary['target_truncated_count']}"
        )
        print(
            "  demonstration truncation count: "
            f"{arm_summary['demonstrations_truncated_count']}"
        )
        print(
            "  maximum prompt tokens before truncation: "
            f"{arm_summary['maximum_prompt_tokens_before_truncation']}"
        )
        print(
            "  median prompt tokens before truncation: "
            f"{arm_summary['median_prompt_tokens_before_truncation']}"
        )
        print(
            "  minimum retained target tokens: "
            f"{arm_summary['minimum_retained_target_tokens']}"
        )
        print(
            "  minimum fully retained few-shot examples: "
            f"{arm_summary['minimum_fully_retained_fewshot_examples']}"
        )

    three_shot = summary["three_shot"]
    demonstrations_safe = (
        three_shot["demonstrations_truncated_count"] == 0
        and three_shot["minimum_fully_retained_fewshot_examples"] == 3
    )
    targets_safe = all(
        summary[arm]["target_truncated_count"] == 0
        for arm in ("zero_shot", "three_shot")
    )
    failures = []
    if args.require_all_three_demonstrations_retained and not demonstrations_safe:
        failures.append("not every three-shot prompt retains all three demonstrations")
    if args.require_no_target_truncation and not targets_safe:
        failures.append("at least one zero-shot or three-shot target article is truncated")
    if failures:
        raise SystemExit(
            "HARD PREFLIGHT FAILED at max_input_tokens="
            f"{args.max_input_tokens}: " + "; ".join(failures) + "."
        )
    if args.require_all_three_demonstrations_retained:
        print(
            "HARD PREFLIGHT PASSED: all three demonstrations are fully retained for "
            "all 317 SFT DEV prompts."
        )
    elif not demonstrations_safe:
        print(
            "WARNING: at least one three-shot prompt does not retain all demonstrations "
            "within max_input_tokens. Review the audit before starting inference."
        )
    if args.require_no_target_truncation:
        print(
            "HARD PREFLIGHT PASSED: no zero-shot or three-shot target article is "
            "truncated across the 317 SFT DEV prompts."
        )


if __name__ == "__main__":
    main()
