"""
Apply Qwen verifier V2 choices to LLaMA/Qwen predictions and evaluate.

LLaMA remains the default. Qwen replaces LLaMA only when the V2 verifier
explicitly chose source == "qwen". This script does not run model inference.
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

from src.data_loader import load_processed_data  # noqa: E402
from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text, value_to_string  # noqa: E402


LLAMA_PREDICTION_CANDIDATES = [
    (
        "outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
        "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
    ),
    (
        "outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
        "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
    ),
]
DEFAULT_QWEN_PREDICTIONS = (
    "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
    "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
)
DEFAULT_VERIFIER_DECISIONS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v2_field_rubric/qwen_verifier_v2_decisions.csv"
)
DEFAULT_OUTPUT_DIR = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v2_field_rubric_applied"
)

BASELINE_LLAMA_EXACT_F1 = 0.7678148308124447
QWEN_LORA_EXACT_F1 = 0.7501478414179351
QWEN_VERIFIER_V1_EXACT_F1 = 0.7564269790810553
GLOBAL_MARGIN_EXACT_F1 = 0.7640482701707877
PER_FIELD_MARGIN_EXACT_F1 = 0.7726818723946947
ORACLE_EXACT_F1 = 0.8306554808795361


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Apply Qwen verifier V2 choices and evaluate.")
    parser.add_argument("--llama-predictions", default=None)
    parser.add_argument("--qwen-predictions", default=DEFAULT_QWEN_PREDICTIONS)
    parser.add_argument("--verifier-decisions", default=DEFAULT_VERIFIER_DECISIONS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gold-csv", default=None)
    parser.add_argument("--processed-dir", default=None)
    parser.add_argument("--id-col", default="docid")
    return parser.parse_args()


def resolve_llama_predictions_path(path_arg: str | None) -> Path:
    if path_arg:
        path = Path(path_arg)
        if not path.exists():
            raise FileNotFoundError(f"Missing LLaMA predictions file: {path}")
        return path
    checked = []
    for relative_path in LLAMA_PREDICTION_CANDIDATES:
        path = PROJECT_ROOT / relative_path
        checked.append(path)
        if path.exists():
            return path
    message = "Missing LLaMA predictions file. Tried:\n" + "\n".join(f"  {path}" for path in checked)
    raise FileNotFoundError(message)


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
    require_columns(df, [id_col, "field", "chosen_source"], "V2 verifier decisions")
    prepared = df.copy()
    prepared[id_col] = prepared[id_col].astype(str)
    prepared["field"] = prepared["field"].astype(str)
    prepared["chosen_source"] = prepared["chosen_source"].astype(str).str.strip().str.lower()
    invalid_fields = sorted(set(prepared["field"]) - set(EVAL_FIELDS))
    if invalid_fields:
        raise ValueError(f"V2 verifier decisions contain unexpected fields: {invalid_fields}")
    invalid_choices = sorted(set(prepared["chosen_source"]) - {"llama", "qwen"})
    if invalid_choices:
        raise ValueError(f"V2 verifier decisions contain invalid chosen_source values: {invalid_choices}")
    duplicates = prepared[prepared.duplicated([id_col, "field"])][[id_col, "field"]]
    if not duplicates.empty:
        examples = duplicates.head(10).to_dict(orient="records")
        raise ValueError(f"V2 verifier decisions have duplicate docid+field rows. Examples: {examples}")
    return prepared.set_index([id_col, "field"], drop=False)


def values_agree(left: Any, right: Any) -> bool:
    return normalize_text(left) == normalize_text(right)


def check_docid_coverage(gold_df: pd.DataFrame, llama_df: pd.DataFrame, qwen_df: pd.DataFrame, id_col: str) -> None:
    gold_docids = set(gold_df[id_col])
    missing_llama = sorted(gold_docids - set(llama_df[id_col]))
    missing_qwen = sorted(gold_docids - set(qwen_df[id_col]))
    if missing_llama or missing_qwen:
        raise ValueError(
            "Some gold docids are missing predictions.\n"
            f"Missing from LLaMA: {missing_llama[:10]} count={len(missing_llama)}\n"
            f"Missing from Qwen: {missing_qwen[:10]} count={len(missing_qwen)}"
        )


def build_combined_predictions(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    id_col: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    check_docid_coverage(gold_df, llama_df, qwen_df, id_col)
    llama_by_docid = llama_df.set_index(id_col, drop=False)
    qwen_by_docid = qwen_df.set_index(id_col, drop=False)
    rows = []
    choices_by_field = {
        field: {"llama": 0, "qwen": 0, "missing_or_agree": 0}
        for field in EVAL_FIELDS
    }
    counts = {
        "num_llama_choices": 0,
        "num_qwen_choices": 0,
        "num_agreed_fields": 0,
        "num_disagreement_fields": 0,
        "num_missing_verifier_decisions": 0,
    }

    for _, gold_row in gold_df.iterrows():
        docid = value_to_string(gold_row[id_col])
        combined_row = {id_col: docid}
        for field in EVAL_FIELDS:
            llama_value = llama_by_docid.loc[docid, field]
            qwen_value = qwen_by_docid.loc[docid, field]
            if values_agree(llama_value, qwen_value):
                counts["num_agreed_fields"] += 1
                choices_by_field[field]["missing_or_agree"] += 1
                combined_row[field] = llama_value
                continue

            counts["num_disagreement_fields"] += 1
            key = (docid, field)
            if key not in verifier_df.index:
                counts["num_missing_verifier_decisions"] += 1
                choices_by_field[field]["missing_or_agree"] += 1
                combined_row[field] = llama_value
                continue

            chosen_source = verifier_df.loc[key, "chosen_source"]
            if chosen_source == "qwen":
                counts["num_qwen_choices"] += 1
                choices_by_field[field]["qwen"] += 1
                combined_row[field] = qwen_value
            else:
                counts["num_llama_choices"] += 1
                choices_by_field[field]["llama"] += 1
                combined_row[field] = llama_value

        rows.append(combined_row)

    combined = pd.DataFrame(rows)[[id_col] + EVAL_FIELDS].copy()
    counts["choices_by_field"] = choices_by_field
    return combined, counts


def save_outputs(
    output_dir: Path,
    combined: pd.DataFrame,
    gold_df: pd.DataFrame,
    counts: dict[str, Any],
    id_col: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_dir / "combined_predictions.csv", index=False, encoding="utf-8")
    result = evaluate_predictions(
        predictions=combined,
        gold=gold_df[[id_col] + EVAL_FIELDS],
        fields=EVAL_FIELDS,
        id_col=id_col,
        require_all_gold=True,
    )
    result["per_field"].to_csv(output_dir / "combined_evaluation.csv", index=False, encoding="utf-8")
    pd.DataFrame([result["overall"]]).to_csv(
        output_dir / "combined_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )
    overall = result["overall"]
    run_summary = {
        "verifier_version": "qwen_verifier_v2_field_rubric",
        "average_exact_f1": float(overall["average_exact_f1"]),
        "average_token_f1": float(overall["average_token_f1"]),
        "average_jaccard_similarity": float(overall["average_jaccard_similarity"]),
        "baseline_llama_exact_f1": BASELINE_LLAMA_EXACT_F1,
        "qwen_lora_exact_f1": QWEN_LORA_EXACT_F1,
        "qwen_verifier_v1_exact_f1": QWEN_VERIFIER_V1_EXACT_F1,
        "global_margin_exact_f1": GLOBAL_MARGIN_EXACT_F1,
        "per_field_margin_exact_f1": PER_FIELD_MARGIN_EXACT_F1,
        "oracle_exact_f1": ORACLE_EXACT_F1,
        "improvement_over_llama": float(overall["average_exact_f1"] - BASELINE_LLAMA_EXACT_F1),
        "improvement_over_v1": float(overall["average_exact_f1"] - QWEN_VERIFIER_V1_EXACT_F1),
        "improvement_over_per_field_margin": float(overall["average_exact_f1"] - PER_FIELD_MARGIN_EXACT_F1),
        "num_llama_choices": int(counts["num_llama_choices"]),
        "num_qwen_choices": int(counts["num_qwen_choices"]),
        "num_agreed_fields": int(counts["num_agreed_fields"]),
        "num_disagreement_fields": int(counts["num_disagreement_fields"]),
        "num_missing_verifier_decisions": int(counts["num_missing_verifier_decisions"]),
        "choices_by_field": counts["choices_by_field"],
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)
    return run_summary


def main() -> None:
    args = parse_args()
    try:
        llama_path = resolve_llama_predictions_path(args.llama_predictions)
        llama_df = prepare_predictions(read_csv(llama_path), args.id_col, "LLaMA predictions")
        qwen_df = prepare_predictions(read_csv(args.qwen_predictions), args.id_col, "Qwen predictions")
        verifier_df = prepare_verifier_decisions(read_csv(args.verifier_decisions), args.id_col)
        gold_df = prepare_gold(load_gold(args.gold_csv, args.processed_dir), args.id_col)
        combined, counts = build_combined_predictions(gold_df, llama_df, qwen_df, verifier_df, args.id_col)
        summary = save_outputs(Path(args.output_dir), combined, gold_df, counts, args.id_col)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Saved Qwen verifier V2 applied outputs to: {args.output_dir}")
    print(f"average_exact_f1: {summary['average_exact_f1']}")
    print(f"num_llama_choices: {summary['num_llama_choices']}")
    print(f"num_qwen_choices: {summary['num_qwen_choices']}")


if __name__ == "__main__":
    main()
