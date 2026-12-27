"""
Apply Qwen verifier choices to Llama/Qwen LoRA-SFT predictions and evaluate.

The verifier is used only when the two model predictions disagree after the
same normalization used by the project evaluation code. Gold labels are used
for evaluation and analysis only, never to choose a combined prediction.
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

from src.data_loader import load_processed_data
from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text, value_to_string


DEFAULT_LLAMA_PREDICTIONS = (
    "outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
    "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
)
DEFAULT_QWEN_PREDICTIONS = (
    "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
    "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
)
DEFAULT_VERIFIER_DECISIONS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v1/qwen_verifier_decisions.csv"
)
DEFAULT_OUTPUT_DIR = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v1_applied"
)

KNOWN_BASELINES = {
    "llama_lora_average_exact_f1": 0.7678148308124447,
    "qwen_lora_average_exact_f1": 0.7501478414179351,
    "llama_default_combiner_average_exact_f1": 0.7678148308124447,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply Qwen verifier choices to Llama/Qwen full-validation predictions."
    )
    parser.add_argument("--llama-predictions", default=DEFAULT_LLAMA_PREDICTIONS)
    parser.add_argument("--qwen-predictions", default=DEFAULT_QWEN_PREDICTIONS)
    parser.add_argument("--verifier-decisions", default=DEFAULT_VERIFIER_DECISIONS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gold-csv", default=None)
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--id-col", default="docid")
    return parser.parse_args()


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_gold(gold_csv: str | None, processed_dir: str | None) -> pd.DataFrame:
    if gold_csv:
        return read_csv(gold_csv)
    _, validation_df, _ = load_processed_data(processed_dir)
    return validation_df


def require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}. Actual columns: {list(df.columns)}")


def prepare_predictions(df: pd.DataFrame, id_col: str, name: str) -> pd.DataFrame:
    require_columns(df, [id_col] + EVAL_FIELDS, name)
    prepared = df[[id_col] + EVAL_FIELDS].copy()
    prepared[id_col] = prepared[id_col].astype(str)
    duplicates = prepared[prepared[id_col].duplicated()][id_col].tolist()
    if duplicates:
        raise ValueError(f"{name} has duplicate {id_col} values. Examples: {duplicates[:10]}")
    return prepared


def prepare_gold(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    require_columns(df, [id_col] + EVAL_FIELDS, "gold")
    prepared = df[[id_col] + EVAL_FIELDS].copy()
    prepared[id_col] = prepared[id_col].astype(str)
    duplicates = prepared[prepared[id_col].duplicated()][id_col].tolist()
    if duplicates:
        raise ValueError(f"gold has duplicate {id_col} values. Examples: {duplicates[:10]}")
    return prepared


def prepare_verifier_decisions(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    required_columns = [id_col, "field", "parsed_choice"]
    require_columns(df, required_columns, "verifier decisions")
    prepared = df.copy()
    prepared[id_col] = prepared[id_col].astype(str)
    prepared["field"] = prepared["field"].astype(str)
    prepared["parsed_choice"] = prepared["parsed_choice"].astype(str).str.strip().str.lower()

    invalid_fields = sorted(set(prepared["field"]) - set(EVAL_FIELDS))
    if invalid_fields:
        raise ValueError(f"verifier decisions contain unexpected fields: {invalid_fields}")

    duplicates = prepared[prepared.duplicated([id_col, "field"])][[id_col, "field"]]
    if not duplicates.empty:
        examples = duplicates.head(10).to_dict(orient="records")
        raise ValueError(f"verifier decisions have duplicate docid+field rows. Examples: {examples}")

    return prepared.set_index([id_col, "field"], drop=False)


def check_docid_coverage(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    id_col: str,
) -> None:
    gold_docids = set(gold_df[id_col])
    llama_docids = set(llama_df[id_col])
    qwen_docids = set(qwen_df[id_col])

    missing_llama = sorted(gold_docids - llama_docids)
    missing_qwen = sorted(gold_docids - qwen_docids)
    if missing_llama or missing_qwen:
        raise ValueError(
            "Some gold docids are missing predictions.\n"
            f"Missing from Llama: {missing_llama[:10]} count={len(missing_llama)}\n"
            f"Missing from Qwen: {missing_qwen[:10]} count={len(missing_qwen)}"
        )


def values_agree(left: Any, right: Any) -> bool:
    return normalize_text(left) == normalize_text(right)


def build_combined_predictions(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    id_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    check_docid_coverage(gold_df, llama_df, qwen_df, id_col)

    llama_by_docid = llama_df.set_index(id_col, drop=False)
    qwen_by_docid = qwen_df.set_index(id_col, drop=False)

    combined_rows = []
    missing_rows = []
    counts = {
        "n_agreed_fields": 0,
        "n_disagreement_fields": 0,
        "n_verifier_llama_choices": 0,
        "n_verifier_qwen_choices": 0,
        "n_missing_verifier_decisions": 0,
    }

    for _, gold_row in gold_df.iterrows():
        docid = value_to_string(gold_row[id_col])
        llama_row = llama_by_docid.loc[docid]
        qwen_row = qwen_by_docid.loc[docid]
        combined_row = {id_col: docid}

        for field in EVAL_FIELDS:
            llama_value = llama_row[field]
            qwen_value = qwen_row[field]

            if values_agree(llama_value, qwen_value):
                counts["n_agreed_fields"] += 1
                combined_row[field] = llama_value
                continue

            counts["n_disagreement_fields"] += 1
            verifier_key = (docid, field)
            if verifier_key not in verifier_df.index:
                counts["n_missing_verifier_decisions"] += 1
                combined_row[field] = llama_value
                missing_rows.append(
                    {
                        id_col: docid,
                        "field": field,
                        "llama_value": llama_value,
                        "qwen_value": qwen_value,
                        "fallback_value": llama_value,
                        "reason": "missing_verifier_decision",
                    }
                )
                continue

            parsed_choice = verifier_df.loc[verifier_key, "parsed_choice"]
            if parsed_choice == "qwen":
                counts["n_verifier_qwen_choices"] += 1
                combined_row[field] = qwen_value
            elif parsed_choice == "llama":
                counts["n_verifier_llama_choices"] += 1
                combined_row[field] = llama_value
            else:
                counts["n_missing_verifier_decisions"] += 1
                combined_row[field] = llama_value
                missing_rows.append(
                    {
                        id_col: docid,
                        "field": field,
                        "llama_value": llama_value,
                        "qwen_value": qwen_value,
                        "fallback_value": llama_value,
                        "reason": f"invalid_parsed_choice:{parsed_choice}",
                    }
                )

        combined_rows.append(combined_row)

    combined = pd.DataFrame(combined_rows)
    expected_columns = [id_col] + EVAL_FIELDS
    combined = combined[expected_columns].copy()
    if list(combined.columns) != expected_columns:
        raise RuntimeError(f"Combined predictions columns are wrong: {list(combined.columns)}")
    if len(combined) != len(gold_df):
        raise RuntimeError(f"Combined predictions has {len(combined)} rows, expected {len(gold_df)}.")

    missing = pd.DataFrame(missing_rows)
    return combined, missing, counts


def save_outputs(
    output_dir: Path,
    combined: pd.DataFrame,
    missing: pd.DataFrame,
    gold_df: pd.DataFrame,
    counts: dict[str, int],
    id_col: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    combined.to_csv(output_dir / "combined_predictions_qwen_verifier.csv", index=False, encoding="utf-8")

    result = evaluate_predictions(
        predictions=combined,
        gold=gold_df[[id_col] + EVAL_FIELDS],
        fields=EVAL_FIELDS,
        id_col=id_col,
        require_all_gold=True,
    )
    per_field = result["per_field"]
    overall = result["overall"]

    per_field.to_csv(output_dir / "combined_evaluation.csv", index=False, encoding="utf-8")
    pd.DataFrame([overall]).to_csv(output_dir / "combined_evaluation_summary.csv", index=False, encoding="utf-8")

    if not missing.empty:
        missing.to_csv(output_dir / "missing_verifier_decisions.csv", index=False, encoding="utf-8")

    per_field_exact_f1 = {
        row["field"]: float(row["exact_f1"])
        for _, row in per_field.iterrows()
    }
    summary = {
        "n_examples": int(overall["n_evaluated_examples"]),
        "n_fields_total": int(len(gold_df) * len(EVAL_FIELDS)),
        "n_agreed_fields": int(counts["n_agreed_fields"]),
        "n_disagreement_fields": int(counts["n_disagreement_fields"]),
        "n_verifier_llama_choices": int(counts["n_verifier_llama_choices"]),
        "n_verifier_qwen_choices": int(counts["n_verifier_qwen_choices"]),
        "n_missing_verifier_decisions": int(counts["n_missing_verifier_decisions"]),
        "average_exact_f1": float(overall["average_exact_f1"]),
        "average_token_f1": float(overall["average_token_f1"]),
        "average_jaccard_similarity": float(overall["average_jaccard_similarity"]),
        "per_field_exact_f1": per_field_exact_f1,
        **KNOWN_BASELINES,
    }
    with (output_dir / "verifier_application_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main() -> None:
    args = parse_args()

    llama_df = prepare_predictions(read_csv(args.llama_predictions), args.id_col, "Llama predictions")
    qwen_df = prepare_predictions(read_csv(args.qwen_predictions), args.id_col, "Qwen predictions")
    verifier_df = prepare_verifier_decisions(read_csv(args.verifier_decisions), args.id_col)
    gold_df = prepare_gold(load_gold(args.gold_csv, args.processed_dir), args.id_col)

    combined, missing, counts = build_combined_predictions(
        gold_df=gold_df,
        llama_df=llama_df,
        qwen_df=qwen_df,
        verifier_df=verifier_df,
        id_col=args.id_col,
    )

    output_dir = Path(args.output_dir)
    summary = save_outputs(
        output_dir=output_dir,
        combined=combined,
        missing=missing,
        gold_df=gold_df,
        counts=counts,
        id_col=args.id_col,
    )

    print(f"Saved Qwen-verifier combined outputs to: {output_dir}")
    print(f"n_examples: {summary['n_examples']}")
    print(f"n_disagreement_fields: {summary['n_disagreement_fields']}")
    print(f"n_missing_verifier_decisions: {summary['n_missing_verifier_decisions']}")
    print(f"average_exact_f1: {summary['average_exact_f1']}")


if __name__ == "__main__":
    main()
