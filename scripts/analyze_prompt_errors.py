"""
Generalized error analysis utility for prompt experiments.

Usage examples:
  python scripts/analyze_prompt_errors.py --run-name llama3_1_8b_prompt_v6_validation_full --split validation
  python scripts/analyze_prompt_errors.py --run-name llama3_1_8b_prompt_v5_validation_full_full --split validation

This creates outputs in `outputs/error_analysis/` prefixed with the run name.
"""

from pathlib import Path
import sys
import argparse
import pandas as pd

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (
    EVAL_FIELDS,
    normalize_text,
    exact_match,
    token_f1,
    jaccard_similarity,
    tokenize,
)


def assign_error_type(gold_norm: str, pred_norm: str, tf1: float, jac: float) -> str:
    gold_has_value = gold_norm != ""
    pred_has_value = pred_norm != ""

    if not gold_has_value and not pred_has_value:
        return "both_empty_correct"

    if gold_has_value and not pred_has_value:
        return "false_negative"

    if not gold_has_value and pred_has_value:
        return "false_positive"

    if gold_norm == pred_norm:
        return "exact_correct"

    if tf1 == 0.0:
        return "wrong_no_overlap"

    gold_tokens = tokenize(gold_norm)
    pred_tokens = tokenize(pred_norm)

    gold_len = len(gold_tokens)
    pred_len = len(pred_tokens)

    if pred_len < gold_len:
        return "partial_overlap_too_short"
    elif pred_len > gold_len:
        return "partial_overlap_overlong"
    else:
        return "partial_overlap_same_length"


def analyze(run_name: str, split: str, output_dir: Path):
    print("Starting error analysis for:", run_name, "split:", split)

    pred_path = PROJECT_ROOT / output_dir / f"{run_name}_predictions.csv"
    gold_path = PROJECT_ROOT / f"data/processed/force_2025/{split}.csv"
    output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not pred_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")
    if not gold_path.exists():
        raise FileNotFoundError(f"Gold labels file not found: {gold_path}")

    print(f"Loading predictions from: {pred_path}")
    predictions_df = pd.read_csv(pred_path, dtype=str, keep_default_na=False)

    print(f"Loading gold labels from: {gold_path}")
    gold_df = pd.read_csv(gold_path, dtype=str, keep_default_na=False)

    merged_df = predictions_df.merge(
        gold_df[[*EVAL_FIELDS, "docid", "text"]],
        on="docid",
        suffixes=("_pred", "_gold"),
    )

    print(f"Merged {len(merged_df)} rows")

    error_rows = []

    for idx, row in merged_df.iterrows():
        docid = row["docid"]
        fse_gold = row.get("food_safety_event_gold", "")
        fse_pred = row.get("food_safety_event_pred", "")
        text = row.get("text", "")
        text_snippet = text.replace("\n", " ").replace("\r", " ")[:800]

        for field in EVAL_FIELDS:
            gold_value = row.get(f"{field}_gold", "")
            pred_value = row.get(f"{field}_pred", "")

            gold_norm = normalize_text(gold_value)
            pred_norm = normalize_text(pred_value)

            em = exact_match(gold_value, pred_value)
            tf1 = token_f1(gold_value, pred_value)
            jac = jaccard_similarity(gold_value, pred_value)
            etype = assign_error_type(gold_norm, pred_norm, tf1, jac)

            error_rows.append(
                {
                    "docid": docid,
                    "field": field,
                    "gold": gold_value,
                    "prediction": pred_value,
                    "exact_match": em,
                    "token_f1": tf1,
                    "jaccard_similarity": jac,
                    "error_type": etype,
                    "food_safety_event_gold": fse_gold,
                    "food_safety_event_pred": fse_pred,
                    "text": text,
                    "text_snippet": text_snippet,
                }
            )

    error_df = pd.DataFrame(error_rows)

    long_path = output_dir / f"{run_name}_error_analysis_long.csv"
    summary_path = output_dir / f"{run_name}_error_summary_by_field.csv"
    worst_path = output_dir / f"{run_name}_worst_cases_by_field.csv"

    error_df.to_csv(long_path, index=False, encoding="utf-8")
    print(f"Saved long error analysis: {long_path}")

    summary_rows = []
    for field in EVAL_FIELDS:
        field_errors = error_df[error_df["field"] == field]
        error_counts = field_errors["error_type"].value_counts().to_dict()
        summary_row = {
            "field": field,
            "n_examples": len(field_errors),
            "average_exact_match": field_errors["exact_match"].mean(),
            "average_token_f1": field_errors["token_f1"].mean(),
            "average_jaccard_similarity": field_errors["jaccard_similarity"].mean(),
        }
        for etype in [
            "exact_correct",
            "both_empty_correct",
            "false_negative",
            "false_positive",
            "wrong_no_overlap",
            "partial_overlap_too_short",
            "partial_overlap_overlong",
            "partial_overlap_same_length",
        ]:
            summary_row[f"count_{etype}"] = error_counts.get(etype, 0)
        summary_rows.append(summary_row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"Saved field summary: {summary_path}")

    worst_rows = []
    for field in EVAL_FIELDS:
        field_errors = error_df[error_df["field"] == field]
        sorted_field = field_errors.sort_values(by=["exact_match", "token_f1", "jaccard_similarity"]) 
        worst = sorted_field.head(5)
        worst_rows.append(worst)

    if worst_rows:
        worst_df = pd.concat(worst_rows, ignore_index=True)
        worst_df.to_csv(worst_path, index=False, encoding="utf-8")
        print(f"Saved worst cases: {worst_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Rows loaded: {len(predictions_df)}")
    print(f"Evaluated rows (merged): {len(error_df) // len(EVAL_FIELDS)} examples × {len(EVAL_FIELDS)} fields = {len(error_df)} rows")
    print(f"Output directory: {output_dir}")

    weakest_em = summary_df.nsmallest(3, "average_exact_match")[["field", "average_exact_match", "average_token_f1", "n_examples"]]
    print("\nWeakest fields by exact match:")
    for _, row in weakest_em.iterrows():
        print(f"  {row['field']:35s} EM={row['average_exact_match']:.3f} TF1={row['average_token_f1']:.3f} (n={int(row['n_examples'])})")

    weakest_tf1 = summary_df.nsmallest(3, "average_token_f1")[["field", "average_exact_match", "average_token_f1", "n_examples"]]
    print("\nWeakest fields by token F1:")
    for _, row in weakest_tf1.iterrows():
        print(f"  {row['field']:35s} EM={row['average_exact_match']:.3f} TF1={row['average_token_f1']:.3f} (n={int(row['n_examples'])})")

    print("\nError type distribution (all fields):")
    etype_counts = error_df["error_type"].value_counts()
    for etype, count in etype_counts.items():
        pct = 100 * count / len(error_df)
        print(f"  {etype:40s}: {count:5d} ({pct:5.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True, help="Run name prefix e.g. llama3_1_8b_prompt_v6_validation_full")
    parser.add_argument("--split", required=True, help="Data split to use for gold labels (train/validation/test)")
    parser.add_argument(
        "--output-dir",
        default="outputs/baseline_prompting",
        help="Output directory containing predictions and where analysis files will be saved",
    )
    args = parser.parse_args()

    analyze(args.run_name, args.split, Path(args.output_dir))
