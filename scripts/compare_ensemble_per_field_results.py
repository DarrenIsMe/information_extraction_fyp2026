"""
Compare per-field performance across Llama/Qwen ensemble methods.

This script only reads existing evaluation CSV files and writes summary tables.
It does not train models, run inference, or modify any predictions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "ensemble_per_field_comparison"
)

FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]

METHODS = [
    {
        "method": "Llama LoRA",
        "key": "llama_lora",
        "evaluation_csv": (
            "outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
            "lora_sft_direct_json_v2_response_only_full_1epoch_validation_evaluation.csv"
        ),
        "summary_csv": (
            "outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
            "lora_sft_direct_json_v2_response_only_full_1epoch_validation_evaluation_summary.csv"
        ),
    },
    {
        "method": "Qwen LoRA",
        "key": "qwen_lora",
        "evaluation_csv": (
            "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
            "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_evaluation.csv"
        ),
        "summary_csv": (
            "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
            "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_evaluation_summary.csv"
        ),
    },
    {
        "method": "Qwen verifier V1 applied",
        "key": "qwen_verifier_v1_applied",
        "evaluation_csv": (
            "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
            "qwen_verifier_v1_applied/combined_evaluation.csv"
        ),
        "summary_csv": (
            "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
            "qwen_verifier_v1_applied/combined_evaluation_summary.csv"
        ),
    },
    {
        "method": "Global margin selector",
        "key": "global_margin_selector",
        "evaluation_csv": (
            "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
            "qwen_verifier_margin_sweep/best_combined_evaluation.csv"
        ),
        "summary_csv": (
            "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
            "qwen_verifier_margin_sweep/best_combined_evaluation_summary.csv"
        ),
    },
    {
        "method": "Per-field margin selector",
        "key": "per_field_margin_selector",
        "evaluation_csv": (
            "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
            "qwen_verifier_margin_sweep_per_field/final_combined_evaluation.csv"
        ),
        "summary_csv": (
            "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
            "qwen_verifier_margin_sweep_per_field/final_combined_evaluation_summary.csv"
        ),
    },
]

FIELD_COLUMN_ALTERNATIVES = {
    "field": ["field", "Field"],
    "exact_f1": ["exact_f1", "exact_match_f1", "exact_F1", "Exact F1"],
    "token_f1": ["token_f1", "soft_f1", "token_F1", "Token F1"],
    "jaccard_similarity": ["jaccard_similarity", "jaccard", "Jaccard Similarity"],
}

SUMMARY_COLUMN_ALTERNATIVES = {
    "average_exact_f1": ["average_exact_f1", "avg_exact_f1", "average_exact_F1"],
    "average_token_f1": ["average_token_f1", "avg_token_f1", "average_soft_f1"],
    "average_jaccard_similarity": [
        "average_jaccard_similarity",
        "avg_jaccard_similarity",
        "average_jaccard",
    ],
}


def resolve_path(relative_path: str) -> Path:
    return PROJECT_ROOT / relative_path


def check_expected_files() -> None:
    missing_paths = []

    for method in METHODS:
        for path_key in ["evaluation_csv", "summary_csv"]:
            path = resolve_path(method[path_key])
            if not path.exists():
                missing_paths.append(path)

    if missing_paths:
        print("ERROR: Missing expected evaluation files:", file=sys.stderr)
        for path in missing_paths:
            print(f"  {path}", file=sys.stderr)
        raise SystemExit(1)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def find_column(df: pd.DataFrame, logical_name: str, alternatives: dict[str, list[str]], csv_path: Path) -> str:
    for candidate in alternatives[logical_name]:
        if candidate in df.columns:
            return candidate

    lower_to_original = {column.lower(): column for column in df.columns}
    for candidate in alternatives[logical_name]:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]

    raise ValueError(
        f"Could not find column for '{logical_name}' in {csv_path}.\n"
        f"Tried: {alternatives[logical_name]}\n"
        f"Actual columns: {list(df.columns)}"
    )


def to_float(value: Any, column_name: str, csv_path: Path) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not parse {column_name}='{value}' as a number in {csv_path}") from exc


def load_method_results(method: dict[str, str]) -> dict[str, Any]:
    evaluation_path = resolve_path(method["evaluation_csv"])
    summary_path = resolve_path(method["summary_csv"])

    evaluation_df = read_csv(evaluation_path)
    summary_df = read_csv(summary_path)

    field_col = find_column(evaluation_df, "field", FIELD_COLUMN_ALTERNATIVES, evaluation_path)
    exact_f1_col = find_column(evaluation_df, "exact_f1", FIELD_COLUMN_ALTERNATIVES, evaluation_path)
    token_f1_col = find_column(evaluation_df, "token_f1", FIELD_COLUMN_ALTERNATIVES, evaluation_path)
    jaccard_col = find_column(evaluation_df, "jaccard_similarity", FIELD_COLUMN_ALTERNATIVES, evaluation_path)

    missing_fields = sorted(set(FIELDS) - set(evaluation_df[field_col]))
    extra_fields = sorted(set(evaluation_df[field_col]) - set(FIELDS))
    if missing_fields:
        raise ValueError(
            f"{evaluation_path} is missing expected fields: {missing_fields}.\n"
            f"Actual fields: {evaluation_df[field_col].tolist()}"
        )
    if extra_fields:
        raise ValueError(
            f"{evaluation_path} has unexpected fields: {extra_fields}.\n"
            f"Expected fields: {FIELDS}"
        )

    if len(summary_df) != 1:
        raise ValueError(f"{summary_path} should contain exactly one summary row, found {len(summary_df)} rows.")

    average_exact_col = find_column(summary_df, "average_exact_f1", SUMMARY_COLUMN_ALTERNATIVES, summary_path)
    average_token_col = find_column(summary_df, "average_token_f1", SUMMARY_COLUMN_ALTERNATIVES, summary_path)
    average_jaccard_col = find_column(
        summary_df,
        "average_jaccard_similarity",
        SUMMARY_COLUMN_ALTERNATIVES,
        summary_path,
    )

    evaluation_by_field = evaluation_df.set_index(field_col, drop=False)
    summary_row = summary_df.iloc[0]

    exact_f1_by_field = {
        field: to_float(evaluation_by_field.loc[field, exact_f1_col], exact_f1_col, evaluation_path)
        for field in FIELDS
    }
    token_f1_by_field = {
        field: to_float(evaluation_by_field.loc[field, token_f1_col], token_f1_col, evaluation_path)
        for field in FIELDS
    }
    jaccard_by_field = {
        field: to_float(evaluation_by_field.loc[field, jaccard_col], jaccard_col, evaluation_path)
        for field in FIELDS
    }

    return {
        "method": method["method"],
        "key": method["key"],
        "exact_f1_by_field": exact_f1_by_field,
        "token_f1_by_field": token_f1_by_field,
        "jaccard_by_field": jaccard_by_field,
        "average_exact_f1": to_float(summary_row[average_exact_col], average_exact_col, summary_path),
        "average_token_f1": to_float(summary_row[average_token_col], average_token_col, summary_path),
        "average_jaccard_similarity": to_float(summary_row[average_jaccard_col], average_jaccard_col, summary_path),
    }


def build_metric_comparison(results: list[dict[str, Any]], metric_key: str, average_key: str) -> pd.DataFrame:
    rows = []

    for result in results:
        row = {"method": result["method"]}
        row.update(result[metric_key])
        row["average"] = result[average_key]
        rows.append(row)

    return pd.DataFrame(rows, columns=["method"] + FIELDS + ["average"])


def build_method_overall_summary(results: list[dict[str, Any]]) -> pd.DataFrame:
    llama = next(result for result in results if result["key"] == "llama_lora")
    rows = []

    for result in results:
        rows.append(
            {
                "method": result["method"],
                "average_exact_f1": result["average_exact_f1"],
                "average_token_f1": result["average_token_f1"],
                "average_jaccard_similarity": result["average_jaccard_similarity"],
                "exact_f1_improvement_over_llama": result["average_exact_f1"] - llama["average_exact_f1"],
                "token_f1_improvement_over_llama": result["average_token_f1"] - llama["average_token_f1"],
                "jaccard_improvement_over_llama": (
                    result["average_jaccard_similarity"] - llama["average_jaccard_similarity"]
                ),
            }
        )

    return pd.DataFrame(rows)


def build_per_field_exact_f1_winners(results: list[dict[str, Any]]) -> pd.DataFrame:
    llama = next(result for result in results if result["key"] == "llama_lora")
    rows = []

    for field in FIELDS:
        best_result = max(results, key=lambda result: result["exact_f1_by_field"][field])
        best_exact_f1 = best_result["exact_f1_by_field"][field]
        llama_exact_f1 = llama["exact_f1_by_field"][field]
        rows.append(
            {
                "field": field,
                "best_method": best_result["method"],
                "best_exact_f1": best_exact_f1,
                "llama_exact_f1": llama_exact_f1,
                "improvement_over_llama": best_exact_f1 - llama_exact_f1,
            }
        )

    return pd.DataFrame(rows)


def save_outputs(
    exact_f1_comparison: pd.DataFrame,
    token_f1_comparison: pd.DataFrame,
    jaccard_comparison: pd.DataFrame,
    method_overall_summary: pd.DataFrame,
    per_field_winners: pd.DataFrame,
    run_summary: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    exact_f1_comparison.to_csv(OUTPUT_DIR / "per_field_exact_f1_comparison.csv", index=False, encoding="utf-8")
    token_f1_comparison.to_csv(OUTPUT_DIR / "per_field_token_f1_comparison.csv", index=False, encoding="utf-8")
    jaccard_comparison.to_csv(OUTPUT_DIR / "per_field_jaccard_comparison.csv", index=False, encoding="utf-8")
    method_overall_summary.to_csv(OUTPUT_DIR / "method_overall_summary.csv", index=False, encoding="utf-8")
    per_field_winners.to_csv(OUTPUT_DIR / "per_field_exact_f1_winners.csv", index=False, encoding="utf-8")

    with (OUTPUT_DIR / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def make_run_summary(results: list[dict[str, Any]], per_field_winners: pd.DataFrame) -> dict[str, Any]:
    by_key = {result["key"]: result for result in results}
    best_result = max(results, key=lambda result: result["average_exact_f1"])

    winners_dict = {
        row["field"]: {
            "best_method": row["best_method"],
            "best_exact_f1": float(row["best_exact_f1"]),
            "llama_exact_f1": float(row["llama_exact_f1"]),
            "improvement_over_llama": float(row["improvement_over_llama"]),
        }
        for _, row in per_field_winners.iterrows()
    }

    return {
        "best_method_by_average_exact_f1": best_result["method"],
        "best_average_exact_f1": best_result["average_exact_f1"],
        "llama_average_exact_f1": by_key["llama_lora"]["average_exact_f1"],
        "per_field_margin_average_exact_f1": by_key["per_field_margin_selector"]["average_exact_f1"],
        "per_field_margin_improvement_over_llama": (
            by_key["per_field_margin_selector"]["average_exact_f1"]
            - by_key["llama_lora"]["average_exact_f1"]
        ),
        "global_margin_average_exact_f1": by_key["global_margin_selector"]["average_exact_f1"],
        "qwen_verifier_v1_average_exact_f1": by_key["qwen_verifier_v1_applied"]["average_exact_f1"],
        "qwen_lora_average_exact_f1": by_key["qwen_lora"]["average_exact_f1"],
        "per_field_exact_f1_winners": winners_dict,
    }


def print_summary(run_summary: dict[str, Any], per_field_winners: pd.DataFrame) -> None:
    print(
        "Best method by average exact F1: "
        f"{run_summary['best_method_by_average_exact_f1']} "
        f"({run_summary['best_average_exact_f1']})"
    )
    print(
        "Per-field margin selector improvement over Llama: "
        f"{run_summary['per_field_margin_improvement_over_llama']}"
    )
    print("Per-field exact F1 winners:")
    for _, row in per_field_winners.iterrows():
        print(
            f"  {row['field']}: {row['best_method']} "
            f"({row['best_exact_f1']}, improvement over Llama {row['improvement_over_llama']})"
        )


def main() -> None:
    check_expected_files()

    results = [load_method_results(method) for method in METHODS]
    exact_f1_comparison = build_metric_comparison(results, "exact_f1_by_field", "average_exact_f1")
    token_f1_comparison = build_metric_comparison(results, "token_f1_by_field", "average_token_f1")
    jaccard_comparison = build_metric_comparison(results, "jaccard_by_field", "average_jaccard_similarity")
    method_overall_summary = build_method_overall_summary(results)
    per_field_winners = build_per_field_exact_f1_winners(results)
    run_summary = make_run_summary(results, per_field_winners)

    save_outputs(
        exact_f1_comparison=exact_f1_comparison,
        token_f1_comparison=token_f1_comparison,
        jaccard_comparison=jaccard_comparison,
        method_overall_summary=method_overall_summary,
        per_field_winners=per_field_winners,
        run_summary=run_summary,
    )

    print(f"Saved ensemble per-field comparison outputs to: {OUTPUT_DIR}")
    print_summary(run_summary, per_field_winners)


if __name__ == "__main__":
    main()
