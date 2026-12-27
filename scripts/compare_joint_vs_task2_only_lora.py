"""Compare joint seven-field and Task-2-only Llama predictions on official validation."""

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

from src.evaluate import evaluate_predictions, exact_match


TASK2_FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
FIELD_LABELS = {
    "organization": "Organization",
    "product": "Product",
    "cause": "Cause",
    "disease": "Disease",
    "number_of_people_affected": "Number affected",
    "location": "Location",
}
GOLD_PATH = PROJECT_ROOT / "data/processed/force_2025/validation.csv"
TASK2_PREDICTIONS = PROJECT_ROOT / (
    "outputs/task2_only_v1/llama_1epoch_eval/official_validation/"
    "llama3_1_8b_lora_sft_task2_only_v1_official_validation_predictions.csv"
)
FRESH_JOINT_PREDICTIONS = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_multiseed/seed42/"
    "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_"
    "multiseed_seed42_validation_predictions.csv"
)
HISTORICAL_JOINT_PREDICTIONS = PROJECT_ROOT / (
    "outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
    "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
)
HISTORICAL_JOINT_EVALUATION = PROJECT_ROOT / (
    "outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
    "lora_sft_direct_json_v2_response_only_full_1epoch_validation_evaluation.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/task2_only_v1/comparison/official_validation"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, default=GOLD_PATH)
    parser.add_argument("--task2_predictions", type=Path, default=TASK2_PREDICTIONS)
    parser.add_argument("--fresh_joint_predictions", type=Path, default=FRESH_JOINT_PREDICTIONS)
    parser.add_argument("--historical_joint_predictions", type=Path, default=HISTORICAL_JOINT_PREDICTIONS)
    parser.add_argument("--historical_joint_evaluation", type=Path, default=HISTORICAL_JOINT_EVALUATION)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_frame(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ["docid", *TASK2_FIELDS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")
    frame = frame[required].copy()
    frame["docid"] = frame["docid"].astype(str)
    if len(frame) != 357 or frame["docid"].nunique() != 357:
        raise ValueError(f"{label} must contain exactly 357 unique docids")
    return frame


def evaluate(predictions: pd.DataFrame, gold: pd.DataFrame) -> dict[str, Any]:
    return evaluate_predictions(
        predictions=predictions,
        gold=gold,
        fields=TASK2_FIELDS,
        id_col="docid",
        require_all_gold=True,
    )


def metric_map(result: dict[str, Any], metric: str) -> dict[str, float]:
    frame = result["per_field"].set_index("field")
    return {field: float(frame.loc[field, metric]) for field in TASK2_FIELDS}


def build_fix_break(
    joint: pd.DataFrame, task2: pd.DataFrame, gold: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = (
        gold[["docid", *TASK2_FIELDS]]
        .merge(joint, on="docid", suffixes=("_gold", "_joint"), validate="one_to_one")
        .merge(task2, on="docid", validate="one_to_one")
    )
    row_records = []
    for _, row in merged.iterrows():
        for field in TASK2_FIELDS:
            gold_value = row[f"{field}_gold"]
            joint_value = row[f"{field}_joint"]
            task2_value = row[field]
            joint_correct = bool(exact_match(joint_value, gold_value))
            task2_correct = bool(exact_match(task2_value, gold_value))
            if not joint_correct and task2_correct:
                status = "joint_wrong_task2_correct"
            elif joint_correct and not task2_correct:
                status = "joint_correct_task2_wrong"
            elif joint_correct and task2_correct:
                status = "both_correct"
            else:
                status = "both_wrong"
            row_records.append(
                {
                    "docid": row["docid"],
                    "field": field,
                    "gold": gold_value,
                    "joint_prediction": joint_value,
                    "task2_only_prediction": task2_value,
                    "joint_correct": joint_correct,
                    "task2_only_correct": task2_correct,
                    "status": status,
                }
            )
    row_level = pd.DataFrame(row_records)
    status_order = [
        "joint_wrong_task2_correct",
        "joint_correct_task2_wrong",
        "both_correct",
        "both_wrong",
    ]
    summary_rows = []
    for field in TASK2_FIELDS:
        subset = row_level[row_level["field"] == field]
        counts = subset["status"].value_counts()
        summary_rows.append(
            {
                "field": field,
                **{status: int(counts.get(status, 0)) for status in status_order},
            }
        )
    return pd.DataFrame(summary_rows), row_level


def main() -> None:
    args = parse_args()
    gold = load_frame(args.gold, "official validation gold")
    task2 = load_frame(args.task2_predictions, "Task-2-only predictions")

    if args.fresh_joint_predictions.is_file():
        primary_path = args.fresh_joint_predictions
        primary_label = "fresh_joint_seed42"
    else:
        primary_path = args.historical_joint_predictions
        primary_label = "historical_joint_baseline"
    joint = load_frame(primary_path, primary_label)
    if set(gold["docid"]) != set(task2["docid"]) or set(gold["docid"]) != set(joint["docid"]):
        raise ValueError("Gold, joint, and Task-2 predictions do not have identical docid membership")

    joint_result = evaluate(joint, gold)
    task2_result = evaluate(task2, gold)
    joint_f1 = metric_map(joint_result, "exact_f1")
    task2_f1 = metric_map(task2_result, "exact_f1")
    joint_token_f1 = metric_map(joint_result, "token_f1")
    task2_token_f1 = metric_map(task2_result, "token_f1")
    joint_jaccard = metric_map(joint_result, "jaccard_similarity")
    task2_jaccard = metric_map(task2_result, "jaccard_similarity")
    all_metric_rows = [
        {
            "field": field,
            "joint_exact_f1": joint_f1[field],
            "task2_only_exact_f1": task2_f1[field],
            "exact_f1_difference": task2_f1[field] - joint_f1[field],
            "joint_token_f1": joint_token_f1[field],
            "task2_only_token_f1": task2_token_f1[field],
            "token_f1_difference": task2_token_f1[field] - joint_token_f1[field],
            "joint_jaccard": joint_jaccard[field],
            "task2_only_jaccard": task2_jaccard[field],
            "jaccard_difference": task2_jaccard[field] - joint_jaccard[field],
        }
        for field in TASK2_FIELDS
    ]
    comparison_rows = [
        {
            "field": FIELD_LABELS[field],
            "joint_7field_llama_exact_f1": joint_f1[field],
            "task2_only_llama_exact_f1": task2_f1[field],
            "difference": task2_f1[field] - joint_f1[field],
        }
        for field in TASK2_FIELDS
    ]
    comparison_rows.append(
        {
            "field": "Task 2 Average F1",
            "joint_7field_llama_exact_f1": joint_result["overall"]["average_exact_f1"],
            "task2_only_llama_exact_f1": task2_result["overall"]["average_exact_f1"],
            "difference": (
                task2_result["overall"]["average_exact_f1"]
                - joint_result["overall"]["average_exact_f1"]
            ),
        }
    )
    comparison = pd.DataFrame(comparison_rows)
    fix_break, row_level = build_fix_break(joint, task2, gold)

    historical_eval = pd.read_csv(args.historical_joint_evaluation, keep_default_na=False)
    historical_eval = historical_eval[historical_eval["field"].isin(TASK2_FIELDS)].copy()
    historical_task2_average = float(historical_eval["exact_f1"].astype(float).mean())
    if abs(historical_task2_average - 0.7347195435108774) > 1e-12:
        raise ValueError("Historical baseline Task-2 average differs from the frozen project metric")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.output_dir / "per_field_f1_comparison.csv", index=False, encoding="utf-8")
    pd.DataFrame(all_metric_rows).to_csv(
        args.output_dir / "per_field_all_metrics_comparison.csv",
        index=False,
        encoding="utf-8",
    )
    fix_break.to_csv(args.output_dir / "fix_break_summary.csv", index=False, encoding="utf-8")
    row_level.to_csv(args.output_dir / "row_level_comparison.csv", index=False, encoding="utf-8")

    metric_summary = {
        "primary_comparator": primary_label,
        "primary_comparator_predictions": str(primary_path),
        "task2_predictions": str(args.task2_predictions),
        "n_examples": 357,
        "fields": TASK2_FIELDS,
        "primary_joint": joint_result["overall"],
        "task2_only": task2_result["overall"],
        "historical_joint_baseline": {
            "task2_average_exact_f1": historical_task2_average,
            "included_as_primary": primary_label == "historical_joint_baseline",
            "source_evaluation": str(args.historical_joint_evaluation),
        },
    }
    (args.output_dir / "comparison_summary.json").write_text(
        json.dumps(metric_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    markdown = [
        f"Primary comparator: `{primary_label}`",
        "",
        "| Field | Joint 7-field Llama | Task-2-only Llama | Difference |",
        "|---|---:|---:|---:|",
    ]
    for row in comparison_rows:
        markdown.append(
            f"| {row['field']} | {row['joint_7field_llama_exact_f1']:.10f} | "
            f"{row['task2_only_llama_exact_f1']:.10f} | {row['difference']:+.10f} |"
        )
    markdown.extend(
        [
            "",
            "Historical joint baseline (reported separately): "
            f"Task-2 Average Exact F1 = {historical_task2_average:.10f}.",
        ]
    )
    (args.output_dir / "comparison_report.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    print("\n".join(markdown))
    print(f"Saved comparison artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
