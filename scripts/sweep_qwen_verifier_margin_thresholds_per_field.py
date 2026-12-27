"""
Sweep per-field Qwen verifier margin thresholds for Llama/Qwen ensembling.

This is a post-processing experiment only. Llama predictions remain the
default. For each Llama/Qwen disagreement field, the script switches to Qwen
only when:

    qwen_label_logprob - llama_label_logprob >= threshold_for_that_field

Each field threshold is tuned independently on validation exact F1, then the
best per-field thresholds are combined and evaluated once.
"""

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

from scripts.sweep_qwen_verifier_margin_thresholds import (  # noqa: E402
    BASELINE_LLAMA_EXACT_F1,
    DEFAULT_LLAMA_PREDICTIONS,
    DEFAULT_QWEN_PREDICTIONS,
    DEFAULT_VERIFIER_DIR,
    QWEN_VERIFIER_V1_EXACT_F1,
    check_docid_coverage,
    load_gold,
    make_thresholds,
    prepare_gold,
    prepare_predictions,
    prepare_verifier_decisions,
    read_csv,
    resolve_verifier_decisions_path,
    sanity_check_verifier_rows,
)
from src.evaluate import EVAL_FIELDS, evaluate_predictions  # noqa: E402


DEFAULT_OUTPUT_DIR = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_margin_sweep_per_field"
)

GLOBAL_MARGIN_BEST_EXACT_F1 = 0.7640482701707877
NEVER_USE_QWEN_THRESHOLD = 999.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep per-field Qwen verifier logprob margin thresholds."
    )
    parser.add_argument("--llama-predictions", default=DEFAULT_LLAMA_PREDICTIONS)
    parser.add_argument("--qwen-predictions", default=DEFAULT_QWEN_PREDICTIONS)
    parser.add_argument("--verifier-dir", default=DEFAULT_VERIFIER_DIR)
    parser.add_argument("--verifier-decisions", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gold-csv", default=None)
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--id-col", default="docid")
    parser.add_argument("--threshold-min", type=float, default=-5.0)
    parser.add_argument("--threshold-max", type=float, default=5.0)
    parser.add_argument("--threshold-step", type=float, default=0.25)
    return parser.parse_args()


def make_combined_for_single_field_threshold(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    field_to_tune: str,
    threshold: float,
    id_col: str,
) -> tuple[pd.DataFrame, int, int]:
    combined = llama_df.copy()
    combined_by_docid = combined.set_index(id_col, drop=False)
    qwen_by_docid = qwen_df.set_index(id_col, drop=False)
    field_rows = verifier_df[verifier_df["field"] == field_to_tune]

    num_qwen_selected = 0
    num_llama_selected = 0

    for _, row in field_rows.iterrows():
        docid = row[id_col]

        if row["margin"] >= threshold:
            combined_by_docid.loc[docid, field_to_tune] = qwen_by_docid.loc[docid, field_to_tune]
            num_qwen_selected += 1
        else:
            num_llama_selected += 1

    combined = combined_by_docid.reset_index(drop=True)
    return combined[[id_col] + EVAL_FIELDS].copy(), num_qwen_selected, num_llama_selected


def is_better_threshold(candidate: dict[str, Any], current_best: dict[str, Any] | None) -> bool:
    if current_best is None:
        return True

    if candidate["average_exact_f1"] > current_best["average_exact_f1"]:
        return True

    if candidate["average_exact_f1"] < current_best["average_exact_f1"]:
        return False

    # Tie-break toward Llama default by choosing fewer Qwen replacements.
    if candidate["num_qwen_selected_for_field"] < current_best["num_qwen_selected_for_field"]:
        return True

    if candidate["num_qwen_selected_for_field"] > current_best["num_qwen_selected_for_field"]:
        return False

    # If the replacement count is also tied, prefer the stricter threshold.
    return candidate["threshold"] > current_best["threshold"]


def tune_threshold_for_field(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    field: str,
    thresholds: list[float],
    id_col: str,
) -> dict[str, Any]:
    best_row = None
    total_disagreements = int((verifier_df["field"] == field).sum())

    for threshold in thresholds:
        combined, num_qwen_selected, num_llama_selected = make_combined_for_single_field_threshold(
            llama_df=llama_df,
            qwen_df=qwen_df,
            verifier_df=verifier_df,
            field_to_tune=field,
            threshold=threshold,
            id_col=id_col,
        )
        result = evaluate_predictions(
            predictions=combined,
            gold=gold_df[[id_col] + EVAL_FIELDS],
            fields=EVAL_FIELDS,
            id_col=id_col,
            require_all_gold=True,
        )
        row = {
            "field": field,
            "threshold": float(threshold),
            "average_exact_f1": float(result["overall"]["average_exact_f1"]),
            "num_qwen_selected_for_field": int(num_qwen_selected),
            "num_llama_selected_for_field": int(num_llama_selected),
            "total_disagreements_for_field": total_disagreements,
        }

        if is_better_threshold(row, best_row):
            best_row = row

    if best_row is None:
        raise RuntimeError(f"No thresholds were evaluated for field: {field}")

    return best_row


def tune_per_field_thresholds(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    thresholds: list[float],
    id_col: str,
) -> tuple[dict[str, float], pd.DataFrame]:
    rows = []
    per_field_thresholds = {}

    for field in EVAL_FIELDS:
        best_row = tune_threshold_for_field(
            llama_df=llama_df,
            qwen_df=qwen_df,
            verifier_df=verifier_df,
            gold_df=gold_df,
            field=field,
            thresholds=thresholds,
            id_col=id_col,
        )
        per_field_thresholds[field] = float(best_row["threshold"])
        rows.append(
            {
                "field": field,
                "best_threshold": float(best_row["threshold"]),
                "best_average_exact_f1_when_tuned_alone": float(best_row["average_exact_f1"]),
                "num_qwen_selected_for_field": int(best_row["num_qwen_selected_for_field"]),
                "num_llama_selected_for_field": int(best_row["num_llama_selected_for_field"]),
                "total_disagreements_for_field": int(best_row["total_disagreements_for_field"]),
            }
        )

    return per_field_thresholds, pd.DataFrame(rows)


def make_final_combined_predictions(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    per_field_thresholds: dict[str, float],
    id_col: str,
) -> tuple[pd.DataFrame, int, int]:
    combined = llama_df.copy()
    combined_by_docid = combined.set_index(id_col, drop=False)
    qwen_by_docid = qwen_df.set_index(id_col, drop=False)

    total_qwen_selected = 0
    total_llama_selected = 0

    for _, row in verifier_df.iterrows():
        docid = row[id_col]
        field = row["field"]
        threshold = per_field_thresholds[field]

        if row["margin"] >= threshold:
            combined_by_docid.loc[docid, field] = qwen_by_docid.loc[docid, field]
            total_qwen_selected += 1
        else:
            total_llama_selected += 1

    combined = combined_by_docid.reset_index(drop=True)
    return combined[[id_col] + EVAL_FIELDS].copy(), total_qwen_selected, total_llama_selected


def save_outputs(
    output_dir: Path,
    per_field_threshold_summary: pd.DataFrame,
    per_field_thresholds: dict[str, float],
    final_combined_predictions: pd.DataFrame,
    final_result: dict[str, Any],
    total_qwen_selected: int,
    total_llama_selected: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    per_field_threshold_summary.to_csv(
        output_dir / "per_field_threshold_summary.csv",
        index=False,
        encoding="utf-8",
    )

    with (output_dir / "final_per_field_thresholds.json").open("w", encoding="utf-8") as f:
        json.dump(per_field_thresholds, f, indent=2, ensure_ascii=False)

    final_combined_predictions.to_csv(
        output_dir / "final_combined_predictions.csv",
        index=False,
        encoding="utf-8",
    )
    final_result["per_field"].to_csv(
        output_dir / "final_combined_evaluation.csv",
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame([final_result["overall"]]).to_csv(
        output_dir / "final_combined_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )

    overall = final_result["overall"]
    run_summary = {
        "final_average_exact_f1": float(overall["average_exact_f1"]),
        "final_average_token_f1": float(overall["average_token_f1"]),
        "final_average_jaccard_similarity": float(overall["average_jaccard_similarity"]),
        "baseline_llama_exact_f1": BASELINE_LLAMA_EXACT_F1,
        "global_margin_best_exact_f1": GLOBAL_MARGIN_BEST_EXACT_F1,
        "qwen_verifier_v1_exact_f1": QWEN_VERIFIER_V1_EXACT_F1,
        "improvement_over_llama": float(overall["average_exact_f1"] - BASELINE_LLAMA_EXACT_F1),
        "improvement_over_global_margin": float(overall["average_exact_f1"] - GLOBAL_MARGIN_BEST_EXACT_F1),
        "improvement_over_qwen_verifier_v1": float(overall["average_exact_f1"] - QWEN_VERIFIER_V1_EXACT_F1),
        "per_field_thresholds": per_field_thresholds,
        "total_qwen_selected": int(total_qwen_selected),
        "total_llama_selected": int(total_llama_selected),
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()

    llama_df = prepare_predictions(read_csv(args.llama_predictions), args.id_col, "Llama predictions")
    qwen_df = prepare_predictions(read_csv(args.qwen_predictions), args.id_col, "Qwen predictions")
    gold_df = prepare_gold(load_gold(args.gold_csv, args.processed_dir), args.id_col)

    verifier_path = resolve_verifier_decisions_path(args.verifier_dir, args.verifier_decisions)
    verifier_df = prepare_verifier_decisions(read_csv(verifier_path), args.id_col)

    check_docid_coverage(gold_df, llama_df, qwen_df, args.id_col)
    sanity_check_verifier_rows(gold_df, llama_df, qwen_df, verifier_df, args.id_col)

    thresholds = make_thresholds(args.threshold_min, args.threshold_max, args.threshold_step)
    thresholds.append(NEVER_USE_QWEN_THRESHOLD)

    per_field_thresholds, per_field_threshold_summary = tune_per_field_thresholds(
        llama_df=llama_df,
        qwen_df=qwen_df,
        verifier_df=verifier_df,
        gold_df=gold_df,
        thresholds=thresholds,
        id_col=args.id_col,
    )
    final_combined_predictions, total_qwen_selected, total_llama_selected = make_final_combined_predictions(
        llama_df=llama_df,
        qwen_df=qwen_df,
        verifier_df=verifier_df,
        per_field_thresholds=per_field_thresholds,
        id_col=args.id_col,
    )
    final_result = evaluate_predictions(
        predictions=final_combined_predictions,
        gold=gold_df[[args.id_col] + EVAL_FIELDS],
        fields=EVAL_FIELDS,
        id_col=args.id_col,
        require_all_gold=True,
    )

    output_dir = Path(args.output_dir)
    save_outputs(
        output_dir=output_dir,
        per_field_threshold_summary=per_field_threshold_summary,
        per_field_thresholds=per_field_thresholds,
        final_combined_predictions=final_combined_predictions,
        final_result=final_result,
        total_qwen_selected=total_qwen_selected,
        total_llama_selected=total_llama_selected,
    )

    print(f"Saved per-field margin sweep outputs to: {output_dir}")
    print(f"Final average_exact_f1: {final_result['overall']['average_exact_f1']}")
    print(f"Total Qwen selected: {total_qwen_selected}")
    print(f"Total Llama selected: {total_llama_selected}")
    print("Per-field thresholds:")
    for field, threshold in per_field_thresholds.items():
        print(f"  {field}: {threshold}")


if __name__ == "__main__":
    main()
