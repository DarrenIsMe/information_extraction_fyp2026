"""
Sweep Qwen verifier margin thresholds for Llama/Qwen LoRA-SFT ensembling.

This is a post-processing experiment only. It starts from Llama predictions as
the default and switches a disagreement field to Qwen only when:

    qwen_label_logprob - llama_label_logprob >= threshold

The final predictions are evaluated with the existing project evaluator.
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
from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text


DEFAULT_LLAMA_PREDICTIONS = (
    "outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
    "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
)
DEFAULT_QWEN_PREDICTIONS = (
    "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
    "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
)
DEFAULT_VERIFIER_DIR = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v1"
)
DEFAULT_OUTPUT_DIR = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_margin_sweep"
)

BASELINE_LLAMA_EXACT_F1 = 0.7678148308124447
QWEN_VERIFIER_V1_EXACT_F1 = 0.7564269790810553


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep global Qwen verifier logprob margin thresholds."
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


def resolve_verifier_decisions_path(verifier_dir: str | Path, verifier_decisions: str | None) -> Path:
    if verifier_decisions:
        return Path(verifier_decisions)
    return Path(verifier_dir) / "qwen_verifier_decisions.csv"


def first_existing_column(df: pd.DataFrame, candidates: list[str], name: str) -> str:
    for column in candidates:
        if column in df.columns:
            return column
    raise ValueError(
        f"Could not find a {name} column. Tried: {candidates}. "
        f"Actual columns: {list(df.columns)}"
    )


def prepare_verifier_decisions(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    llama_value_col = first_existing_column(
        df,
        ["llama_value", "llama3_1_8b_lora_sft_value"],
        "Llama candidate value",
    )
    qwen_value_col = first_existing_column(
        df,
        ["qwen_value", "qwen2_5_7b_lora_sft_value"],
        "Qwen candidate value",
    )
    llama_logprob_col = first_existing_column(
        df,
        ["llama_label_logprob"],
        "Llama label logprob",
    )
    qwen_logprob_col = first_existing_column(
        df,
        ["qwen_label_logprob"],
        "Qwen label logprob",
    )
    require_columns(df, [id_col, "field"], "verifier decisions")

    prepared = df[[id_col, "field", llama_value_col, qwen_value_col, llama_logprob_col, qwen_logprob_col]].copy()
    prepared = prepared.rename(
        columns={
            llama_value_col: "llama_value",
            qwen_value_col: "qwen_value",
            llama_logprob_col: "llama_label_logprob",
            qwen_logprob_col: "qwen_label_logprob",
        }
    )
    prepared[id_col] = prepared[id_col].astype(str)
    prepared["field"] = prepared["field"].astype(str)

    invalid_fields = sorted(set(prepared["field"]) - set(EVAL_FIELDS))
    if invalid_fields:
        raise ValueError(f"verifier decisions contain unexpected fields: {invalid_fields}")

    duplicates = prepared[prepared.duplicated([id_col, "field"])][[id_col, "field"]]
    if not duplicates.empty:
        examples = duplicates.head(10).to_dict(orient="records")
        raise ValueError(f"verifier decisions have duplicate docid+field rows. Examples: {examples}")

    prepared["llama_label_logprob"] = pd.to_numeric(prepared["llama_label_logprob"], errors="raise")
    prepared["qwen_label_logprob"] = pd.to_numeric(prepared["qwen_label_logprob"], errors="raise")
    prepared["margin"] = prepared["qwen_label_logprob"] - prepared["llama_label_logprob"]
    return prepared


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


def make_thresholds(min_value: float, max_value: float, step: float) -> list[float]:
    if step <= 0:
        raise ValueError("--threshold-step must be greater than 0.")
    thresholds = []
    value = min_value
    epsilon = step / 1000.0
    while value <= max_value + epsilon:
        thresholds.append(round(value, 10))
        value += step
    return thresholds


def make_combined_for_threshold(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    threshold: float,
    id_col: str,
) -> tuple[pd.DataFrame, int, int]:
    combined = llama_df.copy()
    combined_by_docid = combined.set_index(id_col, drop=False)
    qwen_by_docid = qwen_df.set_index(id_col, drop=False)

    num_qwen_selected = 0
    num_llama_selected = 0

    for _, row in verifier_df.iterrows():
        docid = row[id_col]
        field = row["field"]
        qwen_value = qwen_by_docid.loc[docid, field]

        if row["margin"] >= threshold:
            combined_by_docid.loc[docid, field] = qwen_value
            num_qwen_selected += 1
        else:
            num_llama_selected += 1

    combined = combined_by_docid.reset_index(drop=True)
    return combined[[id_col] + EVAL_FIELDS].copy(), num_qwen_selected, num_llama_selected


def sanity_check_verifier_rows(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    id_col: str,
) -> None:
    llama_by_docid = llama_df.set_index(id_col, drop=False)
    qwen_by_docid = qwen_df.set_index(id_col, drop=False)
    disagreement_keys = set()
    missing_keys = []
    extra_agreement_rows = []

    for _, row in gold_df.iterrows():
        docid = row[id_col]
        for field in EVAL_FIELDS:
            if normalize_text(llama_by_docid.loc[docid, field]) != normalize_text(qwen_by_docid.loc[docid, field]):
                disagreement_keys.add((docid, field))

    for _, row in verifier_df.iterrows():
        docid = row[id_col]
        field = row["field"]
        if docid not in llama_by_docid.index or docid not in qwen_by_docid.index:
            missing_keys.append({"docid": docid, "field": field})
            continue
        if normalize_text(llama_by_docid.loc[docid, field]) == normalize_text(qwen_by_docid.loc[docid, field]):
            extra_agreement_rows.append({"docid": docid, "field": field})

    if missing_keys:
        raise ValueError(f"Verifier rows reference missing prediction docids. Examples: {missing_keys[:10]}")
    if extra_agreement_rows:
        raise ValueError(
            "Verifier rows should represent disagreements, but some model values agree. "
            f"Examples: {extra_agreement_rows[:10]}"
        )

    verifier_keys = set(zip(verifier_df[id_col], verifier_df["field"]))
    missing_verifier_keys = sorted(disagreement_keys - verifier_keys)
    extra_verifier_keys = sorted(verifier_keys - disagreement_keys)
    if missing_verifier_keys or extra_verifier_keys:
        raise ValueError(
            "Verifier rows do not exactly cover Llama/Qwen disagreement fields.\n"
            f"Missing verifier rows: {missing_verifier_keys[:10]} count={len(missing_verifier_keys)}\n"
            f"Extra verifier rows: {extra_verifier_keys[:10]} count={len(extra_verifier_keys)}"
        )


def sweep_thresholds(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    thresholds: list[float],
    id_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    rows = []
    best_combined = None
    best_result = None
    best_row = None

    for threshold in thresholds:
        combined, num_qwen_selected, num_llama_selected = make_combined_for_threshold(
            llama_df=llama_df,
            qwen_df=qwen_df,
            verifier_df=verifier_df,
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
        overall = result["overall"]
        row = {
            "threshold": threshold,
            "num_qwen_selected": num_qwen_selected,
            "num_llama_selected": num_llama_selected,
            "average_exact_f1": float(overall["average_exact_f1"]),
            "average_token_f1": float(overall["average_token_f1"]),
            "average_jaccard_similarity": float(overall["average_jaccard_similarity"]),
        }
        rows.append(row)

        if best_row is None or row["average_exact_f1"] > best_row["average_exact_f1"]:
            best_row = row
            best_combined = combined
            best_result = result

    if best_combined is None or best_result is None or best_row is None:
        raise RuntimeError("No thresholds were evaluated.")

    return pd.DataFrame(rows), best_combined, best_result, best_row


def save_outputs(
    output_dir: Path,
    sweep_summary: pd.DataFrame,
    best_combined: pd.DataFrame,
    best_result: dict[str, Any],
    best_row: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    sweep_summary.to_csv(output_dir / "threshold_sweep_summary.csv", index=False, encoding="utf-8")
    best_combined.to_csv(output_dir / "best_combined_predictions.csv", index=False, encoding="utf-8")
    best_evaluation = best_result["per_field"]
    best_evaluation.to_csv(output_dir / "best_combined_evaluation.csv", index=False, encoding="utf-8")

    pd.DataFrame([best_result["overall"]]).to_csv(
        output_dir / "best_combined_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )

    run_summary = {
        "best_threshold": float(best_row["threshold"]),
        "best_average_exact_f1": float(best_row["average_exact_f1"]),
        "baseline_llama_exact_f1": BASELINE_LLAMA_EXACT_F1,
        "qwen_verifier_v1_exact_f1": QWEN_VERIFIER_V1_EXACT_F1,
        "improvement_over_llama": float(best_row["average_exact_f1"] - BASELINE_LLAMA_EXACT_F1),
        "improvement_over_qwen_verifier_v1": float(best_row["average_exact_f1"] - QWEN_VERIFIER_V1_EXACT_F1),
        "num_qwen_selected_at_best_threshold": int(best_row["num_qwen_selected"]),
        "num_llama_selected_at_best_threshold": int(best_row["num_llama_selected"]),
    }
    with (output_dir / "best_threshold_run_summary.json").open("w", encoding="utf-8") as f:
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
    sweep_summary, best_combined, best_result, best_row = sweep_thresholds(
        llama_df=llama_df,
        qwen_df=qwen_df,
        verifier_df=verifier_df,
        gold_df=gold_df,
        thresholds=thresholds,
        id_col=args.id_col,
    )

    output_dir = Path(args.output_dir)
    save_outputs(
        output_dir=output_dir,
        sweep_summary=sweep_summary,
        best_combined=best_combined,
        best_result=best_result,
        best_row=best_row,
    )

    print(f"Saved margin sweep outputs to: {output_dir}")
    print(f"Best threshold: {best_row['threshold']}")
    print(f"Best average_exact_f1: {best_row['average_exact_f1']}")
    print(f"Qwen selected at best threshold: {best_row['num_qwen_selected']}")
    print(f"Llama selected at best threshold: {best_row['num_llama_selected']}")


if __name__ == "__main__":
    main()
