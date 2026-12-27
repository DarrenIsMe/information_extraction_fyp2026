"""Compare zero-shot and fixed three-shot Llama inference on SFT DEV only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import EVAL_FIELDS, evaluate_predictions, parse_json_safely


EXPECTED_DEV_ROWS = 317
TASK_2_FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
DEFAULT_ROOT = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_eval/fewshot_3shot_dev_v1"
)
DEFAULT_ZERO_RUN = (
    "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_"
    "sft_dev_zero_shot"
)
DEFAULT_THREE_RUN = (
    "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_"
    "sft_dev_3shot"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare controlled zero-shot and three-shot SFT DEV predictions."
    )
    parser.add_argument(
        "--dev_jsonl",
        type=Path,
        default=PROJECT_ROOT / "data/sft/direct_json_v2/dev_chat.jsonl",
    )
    parser.add_argument(
        "--train_jsonl",
        type=Path,
        default=PROJECT_ROOT / "data/sft/direct_json_v2/train_chat.jsonl",
    )
    parser.add_argument(
        "--fewshot_examples_json",
        type=Path,
        default=PROJECT_ROOT
        / "configs/fewshot/llama3_1_8b_lora_sft_fixed_3shot_v1.json",
    )
    parser.add_argument(
        "--zero_predictions",
        type=Path,
        default=DEFAULT_ROOT / "zero_shot" / f"{DEFAULT_ZERO_RUN}_predictions.csv",
    )
    parser.add_argument(
        "--three_predictions",
        type=Path,
        default=DEFAULT_ROOT / "three_shot" / f"{DEFAULT_THREE_RUN}_predictions.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_ROOT / "comparison",
    )
    parser.add_argument(
        "--expected_max_input_tokens",
        type=int,
        default=None,
        help=(
            "Optionally require both run summaries to use this exact input-token "
            "limit in addition to requiring that both arms match."
        ),
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_dev_gold(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            assistants = [
                message
                for message in record.get("messages", [])
                if message.get("role") == "assistant"
            ]
            if len(assistants) != 1:
                raise ValueError(f"{path}:{line_number} must have one assistant message.")
            labels = parse_json_safely(assistants[0].get("content", ""))
            if labels is None or list(labels.keys()) != EVAL_FIELDS:
                raise ValueError(f"{path}:{line_number} has invalid seven-field JSON.")
            row = {"docid": str(record.get("docid", ""))}
            row.update({field: str(labels[field]) for field in EVAL_FIELDS})
            rows.append(row)
    gold = pd.DataFrame(rows)
    validate_docids(gold, "SFT DEV gold")
    return gold


def validate_docids(frame: pd.DataFrame, label: str) -> None:
    if "docid" not in frame.columns:
        raise ValueError(f"{label} has no docid column.")
    frame["docid"] = frame["docid"].astype(str)
    if len(frame) != EXPECTED_DEV_ROWS or frame["docid"].nunique() != EXPECTED_DEV_ROWS:
        raise ValueError(
            f"{label} must contain {EXPECTED_DEV_ROWS} rows and unique docids; "
            f"found rows={len(frame)}, unique={frame['docid'].nunique()}."
        )


def load_predictions(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    predictions = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [field for field in ["docid", *EVAL_FIELDS] if field not in predictions]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")
    validate_docids(predictions, label)
    return predictions


def validate_fixed_demonstrations(
    fewshot_path: Path,
    train_jsonl: Path,
    dev_docids: set[str],
) -> list[str]:
    payload = read_json(fewshot_path)
    if payload.get("source_split") not in {"train", "SFT train only"}:
        raise ValueError("Few-shot file does not declare the SFT train split.")
    examples = payload.get("examples", [])
    if len(examples) != 3:
        raise ValueError("Few-shot file must contain exactly three examples.")
    demo_docids = [str(example.get("docid", "")) for example in examples]
    if len(set(demo_docids)) != 3 or "" in demo_docids:
        raise ValueError("Few-shot docids must be three distinct non-empty values.")

    train_docids = set()
    with train_jsonl.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                train_docids.add(str(json.loads(line).get("docid", "")))
    missing_from_train = sorted(set(demo_docids) - train_docids)
    if missing_from_train:
        raise ValueError(f"Demonstrations not found in SFT train: {missing_from_train}")
    overlap = sorted(set(demo_docids) & dev_docids)
    if overlap:
        raise ValueError(f"Demonstration docids overlap SFT DEV: {overlap}")
    return demo_docids


def validate_run_controls(
    zero_summary_path: Path,
    three_summary_path: Path,
    expected_max_input_tokens: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    zero = read_json(zero_summary_path)
    three = read_json(three_summary_path)
    controlled_keys = [
        "base_model",
        "adapter_path",
        "split",
        "max_samples",
        "n_selected_rows",
        "do_sample",
        "torch_dtype",
        "max_new_tokens",
        "max_input_tokens",
        "missing_value",
    ]
    differences = {
        key: (zero.get(key), three.get(key))
        for key in controlled_keys
        if zero.get(key) != three.get(key)
    }
    if differences:
        raise ValueError(f"Zero-shot and three-shot controls differ: {differences}")
    if (
        expected_max_input_tokens is not None
        and zero.get("max_input_tokens") != expected_max_input_tokens
    ):
        raise ValueError(
            "Controlled runs do not use the required max_input_tokens="
            f"{expected_max_input_tokens}; both report {zero.get('max_input_tokens')}."
        )
    if zero.get("prompt_mode") != "zero_shot" or zero.get("fewshot_example_count") != 0:
        raise ValueError("Zero-shot run summary does not describe zero-shot prompting.")
    if three.get("prompt_mode") != "fixed_3shot" or three.get("fewshot_example_count") != 3:
        raise ValueError("Three-shot run summary does not describe fixed three-shot prompting.")
    return zero, three


def summarize_metrics(result: dict[str, Any]) -> dict[str, Any]:
    per_field = result["per_field"].set_index("field")
    task_1 = float(per_field.loc["food_safety_event", "exact_f1"])
    task_2 = float(per_field.loc[TASK_2_FIELDS, "exact_f1"].mean())
    return {
        "task_1_food_safety_event_exact_f1": task_1,
        "task_2_six_field_average_exact_f1": task_2,
        "seven_field_average_exact_f1": float(result["overall"]["average_exact_f1"]),
        "average_token_f1": float(result["overall"]["average_token_f1"]),
        "average_jaccard_similarity": float(
            result["overall"]["average_jaccard_similarity"]
        ),
    }


def prompt_summary(predictions: pd.DataFrame, label: str) -> dict[str, Any]:
    required = [
        "target_article_truncated",
        "target_article_tokens_retained",
        "prompt_token_count_before_truncation",
        "demonstration_token_count",
        "demonstrations_truncated",
        "fewshot_examples_fully_retained",
    ]
    missing = [column for column in required if column not in predictions]
    if missing:
        raise ValueError(f"{label} lacks prompt diagnostics: {missing}")
    truncated = predictions["target_article_truncated"].str.lower().eq("true")
    retained = pd.to_numeric(predictions["target_article_tokens_retained"], errors="raise")
    prompt_tokens = pd.to_numeric(
        predictions["prompt_token_count_before_truncation"], errors="raise"
    )
    demonstration_tokens = pd.to_numeric(
        predictions["demonstration_token_count"], errors="raise"
    )
    demonstrations_truncated = predictions["demonstrations_truncated"].str.lower().eq(
        "true"
    )
    fully_retained_examples = pd.to_numeric(
        predictions["fewshot_examples_fully_retained"], errors="raise"
    )
    return {
        "n_examples": len(predictions),
        "truncated_count": int(truncated.sum()),
        "truncated_percentage": float(100.0 * truncated.mean()),
        "median_retained_target_tokens": float(retained.median()),
        "minimum_retained_target_tokens": int(retained.min()),
        "median_prompt_tokens_before_truncation": float(prompt_tokens.median()),
        "maximum_prompt_tokens_before_truncation": int(prompt_tokens.max()),
        "median_demonstration_tokens": float(demonstration_tokens.median()),
        "examples_with_truncated_demonstrations": int(
            demonstrations_truncated.sum()
        ),
        "minimum_fully_retained_fewshot_examples": int(
            fully_retained_examples.min()
        ),
    }


def save_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    gold = load_dev_gold(args.dev_jsonl)
    zero = load_predictions(args.zero_predictions, "zero-shot predictions")
    three = load_predictions(args.three_predictions, "three-shot predictions")

    gold_docids = set(gold["docid"])
    for label, frame in (("zero-shot", zero), ("three-shot", three)):
        if set(frame["docid"]) != gold_docids:
            raise ValueError(f"{label} prediction docids differ from SFT DEV gold.")

    demo_docids = validate_fixed_demonstrations(
        args.fewshot_examples_json,
        args.train_jsonl,
        gold_docids,
    )
    zero_run_summary_path = args.zero_predictions.parent / "run_summary.json"
    three_run_summary_path = args.three_predictions.parent / "run_summary.json"
    validate_run_controls(
        zero_run_summary_path,
        three_run_summary_path,
        expected_max_input_tokens=args.expected_max_input_tokens,
    )

    zero_eval = evaluate_predictions(zero, gold, fields=EVAL_FIELDS, require_all_gold=True)
    three_eval = evaluate_predictions(three, gold, fields=EVAL_FIELDS, require_all_gold=True)
    zero_metrics = summarize_metrics(zero_eval)
    three_metrics = summarize_metrics(three_eval)

    overall_rows = []
    for metric in zero_metrics:
        difference = three_metrics[metric] - zero_metrics[metric]
        overall_rows.append(
            {
                "metric": metric,
                "zero_shot": zero_metrics[metric],
                "three_shot": three_metrics[metric],
                "signed_change_three_minus_zero": difference,
            }
        )

    zero_field = zero_eval["per_field"].set_index("field")
    three_field = three_eval["per_field"].set_index("field")
    field_rows = []
    for field in EVAL_FIELDS:
        row = {"field": field}
        for metric in (
            "exact_precision",
            "exact_recall",
            "exact_f1",
            "token_f1",
            "jaccard_similarity",
        ):
            zero_value = float(zero_field.loc[field, metric])
            three_value = float(three_field.loc[field, metric])
            row[f"zero_shot_{metric}"] = zero_value
            row[f"three_shot_{metric}"] = three_value
            row[f"signed_change_{metric}"] = three_value - zero_value
        field_rows.append(row)

    zero_prompt = prompt_summary(zero, "zero-shot predictions")
    three_prompt = prompt_summary(three, "three-shot predictions")
    prompt_rows = []
    for metric in zero_prompt:
        prompt_rows.append(
            {
                "metric": metric,
                "zero_shot": zero_prompt[metric],
                "three_shot": three_prompt[metric],
                "signed_change_three_minus_zero": (
                    three_prompt[metric] - zero_prompt[metric]
                ),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(overall_rows).to_csv(
        args.output_dir / "overall_metric_comparison.csv",
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame(field_rows).to_csv(
        args.output_dir / "per_field_metric_comparison.csv",
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame(prompt_rows).to_csv(
        args.output_dir / "prompt_truncation_comparison.csv",
        index=False,
        encoding="utf-8",
    )
    save_json(
        args.output_dir / "run_summary.json",
        {
            "experiment": "1-epoch Llama LoRA-SFT zero-shot vs fixed 3-shot on SFT DEV",
            "n_examples": EXPECTED_DEV_ROWS,
            "dev_gold": str(args.dev_jsonl),
            "fewshot_examples_json": str(args.fewshot_examples_json),
            "fewshot_train_docids": demo_docids,
            "official_validation_used": False,
            "zero_shot": {"metrics": zero_metrics, "prompt_diagnostics": zero_prompt},
            "three_shot": {
                "metrics": three_metrics,
                "prompt_diagnostics": three_prompt,
            },
            "signed_changes": {
                row["metric"]: row["signed_change_three_minus_zero"]
                for row in overall_rows
            },
        },
    )

    print("Controlled SFT DEV zero-shot versus fixed three-shot comparison completed.")
    print(f"Outputs: {args.output_dir}")
    print("Official validation used: False")


if __name__ == "__main__":
    main()
