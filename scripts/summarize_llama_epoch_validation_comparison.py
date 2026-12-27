"""Summarize and compare the official FORCE Llama 1-epoch and 2-epoch runs.

This script consumes the CSV files already produced by predict_lora_sft.py.
It does not recalculate or change any underlying evaluation metric.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


EVAL_FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]

TASK_2_FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]

EXPECTED_VALIDATION_ROWS = 357
EXPECTED_ONE_EPOCH_AVERAGE_EXACT_F1 = 0.7678148308124447


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create controlled one-epoch versus two-epoch validation summaries."
    )
    parser.add_argument("--two_epoch_evaluation", required=True)
    parser.add_argument("--two_epoch_summary", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--one_epoch_evaluation", default=None)
    parser.add_argument("--one_epoch_summary", default=None)
    return parser.parse_args()


def load_evaluation(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} per-field evaluation: {path}")

    evaluation = pd.read_csv(path, dtype={"field": str}, keep_default_na=False)
    required_columns = {
        "field",
        "exact_precision",
        "exact_recall",
        "exact_f1",
        "token_f1",
        "jaccard_similarity",
        "n_examples",
    }
    missing_columns = sorted(required_columns - set(evaluation.columns))
    if missing_columns:
        raise ValueError(f"{label} evaluation is missing columns: {missing_columns}")

    fields = evaluation["field"].tolist()
    if fields != EVAL_FIELDS:
        raise ValueError(
            f"{label} field order/content differs from the official seven fields: {fields}"
        )
    if evaluation["field"].duplicated().any():
        raise ValueError(f"{label} evaluation contains duplicate fields.")

    numeric_columns = [
        "exact_precision",
        "exact_recall",
        "exact_f1",
        "token_f1",
        "jaccard_similarity",
        "n_examples",
    ]
    for column in numeric_columns:
        evaluation[column] = pd.to_numeric(evaluation[column], errors="raise")

    example_counts = set(evaluation["n_examples"].astype(int).tolist())
    if example_counts != {EXPECTED_VALIDATION_ROWS}:
        raise ValueError(
            f"{label} evaluation must contain {EXPECTED_VALIDATION_ROWS} examples per field; "
            f"found {sorted(example_counts)}."
        )
    return evaluation


def load_summary(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} evaluation summary: {path}")

    summary_frame = pd.read_csv(path, keep_default_na=False)
    if len(summary_frame) != 1:
        raise ValueError(f"{label} evaluation summary must contain exactly one row.")
    summary = summary_frame.iloc[0].to_dict()

    for count_name in ("n_gold_examples", "n_evaluated_examples"):
        if int(summary[count_name]) != EXPECTED_VALIDATION_ROWS:
            raise ValueError(
                f"{label} {count_name} must be {EXPECTED_VALIDATION_ROWS}; "
                f"found {summary[count_name]}."
            )
    if int(summary["n_extra_prediction_docids"]) != 0:
        raise ValueError(f"{label} contains extra prediction docids.")

    for metric in (
        "average_exact_match",
        "average_exact_precision",
        "average_exact_recall",
        "average_exact_f1",
        "average_token_f1",
        "average_jaccard_similarity",
    ):
        summary[metric] = float(summary[metric])
    return summary


def build_model_summary(
    evaluation: pd.DataFrame,
    overall: dict[str, Any],
) -> dict[str, Any]:
    by_field = evaluation.set_index("field")
    per_field = {}
    for field in EVAL_FIELDS:
        per_field[field] = {
            "exact_precision": float(by_field.loc[field, "exact_precision"]),
            "exact_recall": float(by_field.loc[field, "exact_recall"]),
            "exact_f1": float(by_field.loc[field, "exact_f1"]),
            "token_f1": float(by_field.loc[field, "token_f1"]),
            "jaccard_similarity": float(by_field.loc[field, "jaccard_similarity"]),
        }

    task_1 = per_field["food_safety_event"]["exact_f1"]
    task_2 = sum(per_field[field]["exact_f1"] for field in TASK_2_FIELDS) / len(
        TASK_2_FIELDS
    )
    seven_field_average = sum(
        per_field[field]["exact_f1"] for field in EVAL_FIELDS
    ) / len(EVAL_FIELDS)

    if not math.isclose(
        seven_field_average,
        float(overall["average_exact_f1"]),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Mean per-field exact F1 does not match the evaluator's average_exact_f1."
        )

    return {
        "n_examples": EXPECTED_VALIDATION_ROWS,
        "per_field": per_field,
        "task_1_food_safety_event_exact_f1": task_1,
        "task_2_six_field_average_exact_f1": task_2,
        "seven_field_average_exact_f1": seven_field_average,
        "average_token_f1": float(overall["average_token_f1"]),
        "average_jaccard_similarity": float(overall["average_jaccard_similarity"]),
    }


def save_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    two_evaluation_path = Path(args.two_epoch_evaluation)
    two_summary_path = Path(args.two_epoch_summary)
    two_evaluation = load_evaluation(two_evaluation_path, "two-epoch")
    two_overall = load_summary(two_summary_path, "two-epoch")
    two_epoch = build_model_summary(two_evaluation, two_overall)

    task_summary = {
        "metric_source": "unchanged outputs from scripts/predict_lora_sft.py and src/evaluate.py",
        "evaluation_file": str(two_evaluation_path),
        "evaluation_summary_file": str(two_summary_path),
        "task_1_definition": "food_safety_event exact_f1",
        "task_2_definition": "unweighted mean exact_f1 over the six extraction fields",
        **two_epoch,
    }
    task_summary_json = output_dir / "two_epoch_task_summary.json"
    task_summary_csv = output_dir / "two_epoch_task_summary.csv"
    save_json(task_summary_json, task_summary)
    pd.DataFrame(
        [
            {
                "n_examples": EXPECTED_VALIDATION_ROWS,
                "task_1_food_safety_event_exact_f1": two_epoch[
                    "task_1_food_safety_event_exact_f1"
                ],
                "task_2_six_field_average_exact_f1": two_epoch[
                    "task_2_six_field_average_exact_f1"
                ],
                "seven_field_average_exact_f1": two_epoch[
                    "seven_field_average_exact_f1"
                ],
                "average_token_f1": two_epoch["average_token_f1"],
                "average_jaccard_similarity": two_epoch[
                    "average_jaccard_similarity"
                ],
            }
        ]
    ).to_csv(task_summary_csv, index=False, encoding="utf-8")

    print(f"Saved two-epoch task summary to: {task_summary_json}")
    print(f"Saved two-epoch task summary CSV to: {task_summary_csv}")

    if args.one_epoch_evaluation is None and args.one_epoch_summary is None:
        print("One-epoch metrics were not supplied; comparison files were not created.")
        return
    if args.one_epoch_evaluation is None or args.one_epoch_summary is None:
        raise ValueError(
            "Supply both --one_epoch_evaluation and --one_epoch_summary, or neither."
        )

    one_evaluation_path = Path(args.one_epoch_evaluation)
    one_summary_path = Path(args.one_epoch_summary)
    one_evaluation = load_evaluation(one_evaluation_path, "one-epoch")
    one_overall = load_summary(one_summary_path, "one-epoch")
    one_epoch = build_model_summary(one_evaluation, one_overall)

    if not math.isclose(
        one_epoch["seven_field_average_exact_f1"],
        EXPECTED_ONE_EPOCH_AVERAGE_EXACT_F1,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "The supplied one-epoch baseline does not match the approved "
            f"average_exact_f1={EXPECTED_ONE_EPOCH_AVERAGE_EXACT_F1}."
        )

    comparison_rows = []

    def add_comparison(category: str, metric: str, one_value: float, two_value: float) -> None:
        difference = two_value - one_value
        comparison_rows.append(
            {
                "category": category,
                "metric": metric,
                "llama_1epoch": one_value,
                "llama_2epoch": two_value,
                "difference_2epoch_minus_1epoch": difference,
                "absolute_difference": abs(difference),
            }
        )

    for field in EVAL_FIELDS:
        add_comparison(
            "field_exact_f1",
            field,
            one_epoch["per_field"][field]["exact_f1"],
            two_epoch["per_field"][field]["exact_f1"],
        )

    add_comparison(
        "task_summary",
        "task_1_food_safety_event_exact_f1",
        one_epoch["task_1_food_safety_event_exact_f1"],
        two_epoch["task_1_food_safety_event_exact_f1"],
    )
    add_comparison(
        "task_summary",
        "task_2_six_field_average_exact_f1",
        one_epoch["task_2_six_field_average_exact_f1"],
        two_epoch["task_2_six_field_average_exact_f1"],
    )
    add_comparison(
        "overall",
        "seven_field_average_exact_f1",
        one_epoch["seven_field_average_exact_f1"],
        two_epoch["seven_field_average_exact_f1"],
    )

    comparison_csv = output_dir / "llama_1epoch_vs_2epoch_validation_comparison.csv"
    comparison_json = output_dir / "llama_1epoch_vs_2epoch_validation_comparison.json"
    pd.DataFrame(comparison_rows).to_csv(
        comparison_csv, index=False, encoding="utf-8"
    )
    save_json(
        comparison_json,
        {
            "one_epoch_evaluation_file": str(one_evaluation_path),
            "one_epoch_summary_file": str(one_summary_path),
            "two_epoch_evaluation_file": str(two_evaluation_path),
            "two_epoch_summary_file": str(two_summary_path),
            "task_1_definition": "food_safety_event exact_f1",
            "task_2_definition": "unweighted mean exact_f1 over the six extraction fields",
            "one_epoch": one_epoch,
            "two_epoch": two_epoch,
            "comparison": comparison_rows,
        },
    )

    print(f"Saved one-epoch versus two-epoch comparison to: {comparison_csv}")
    print(f"Saved comparison JSON to: {comparison_json}")
    print(
        "Two-epoch seven-field average_exact_f1: "
        f"{two_epoch['seven_field_average_exact_f1']}"
    )


if __name__ == "__main__":
    main()
