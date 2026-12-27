"""
Analyze cases where the per-field margin selector changed LLaMA to Qwen.

This is CPU-only post-processing. It reads existing prediction, verifier,
threshold, and gold files. It does not train models or run inference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_processed_data  # noqa: E402
from src.evaluate import EVAL_FIELDS, normalize_text  # noqa: E402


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
QWEN_PREDICTIONS = (
    "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
    "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
)
FINAL_SELECTOR_PREDICTIONS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_margin_sweep_per_field/final_combined_predictions.csv"
)
VERIFIER_DECISIONS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_v1/qwen_verifier_decisions.csv"
)
PER_FIELD_THRESHOLDS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_margin_sweep_per_field/final_per_field_thresholds.json"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "per_field_selector_change_analysis"
)

ID_COL = "docid"


def resolve_existing_path(relative_path: str) -> Path:
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Missing expected file: {path}")
    return path


def resolve_llama_predictions_path() -> Path:
    checked_paths = []
    for relative_path in LLAMA_PREDICTION_CANDIDATES:
        path = PROJECT_ROOT / relative_path
        checked_paths.append(path)
        if path.exists():
            return path

    message_lines = ["Missing LLaMA predictions file. Tried:"]
    message_lines.extend(f"  {path}" for path in checked_paths)
    raise FileNotFoundError("\n".join(message_lines))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def require_columns(df: pd.DataFrame, columns: list[str], name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}. Actual columns: {list(df.columns)}")


def first_existing_column(df: pd.DataFrame, candidates: list[str], name: str) -> str:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise ValueError(f"Could not find {name}. Tried {candidates}. Actual columns: {list(df.columns)}")


def prepare_prediction_df(df: pd.DataFrame, name: str) -> pd.DataFrame:
    require_columns(df, [ID_COL] + EVAL_FIELDS, name)
    prepared = df[[ID_COL] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)

    duplicated_docids = prepared[prepared[ID_COL].duplicated()][ID_COL].tolist()
    if duplicated_docids:
        raise ValueError(f"{name} has duplicate {ID_COL} values. Examples: {duplicated_docids[:10]}")

    return prepared


def prepare_gold_df(validation_df: pd.DataFrame) -> pd.DataFrame:
    require_columns(validation_df, [ID_COL, "text"] + EVAL_FIELDS, "validation gold")
    prepared = validation_df[[ID_COL, "text"] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)

    duplicated_docids = prepared[prepared[ID_COL].duplicated()][ID_COL].tolist()
    if duplicated_docids:
        raise ValueError(f"validation gold has duplicate {ID_COL} values. Examples: {duplicated_docids[:10]}")

    return prepared


def prepare_verifier_df(df: pd.DataFrame) -> pd.DataFrame:
    llama_logprob_col = first_existing_column(df, ["llama_label_logprob"], "LLaMA label logprob column")
    qwen_logprob_col = first_existing_column(df, ["qwen_label_logprob"], "Qwen label logprob column")
    require_columns(df, [ID_COL, "field", llama_logprob_col, qwen_logprob_col], "verifier decisions")

    prepared = df[[ID_COL, "field", llama_logprob_col, qwen_logprob_col]].copy()
    prepared = prepared.rename(
        columns={
            llama_logprob_col: "llama_label_logprob",
            qwen_logprob_col: "qwen_label_logprob",
        }
    )
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    prepared["field"] = prepared["field"].astype(str)

    unexpected_fields = sorted(set(prepared["field"]) - set(EVAL_FIELDS))
    if unexpected_fields:
        raise ValueError(f"Verifier decisions contain unexpected fields: {unexpected_fields}")

    duplicated = prepared[prepared.duplicated([ID_COL, "field"])][[ID_COL, "field"]]
    if not duplicated.empty:
        examples = duplicated.head(10).to_dict(orient="records")
        raise ValueError(f"Verifier decisions have duplicate docid+field rows. Examples: {examples}")

    prepared["llama_label_logprob"] = pd.to_numeric(prepared["llama_label_logprob"], errors="raise")
    prepared["qwen_label_logprob"] = pd.to_numeric(prepared["qwen_label_logprob"], errors="raise")
    prepared["margin"] = prepared["qwen_label_logprob"] - prepared["llama_label_logprob"]
    return prepared


def load_thresholds(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8") as f:
        raw_thresholds = json.load(f)

    missing_fields = sorted(set(EVAL_FIELDS) - set(raw_thresholds))
    extra_fields = sorted(set(raw_thresholds) - set(EVAL_FIELDS))
    if missing_fields or extra_fields:
        raise ValueError(
            f"Threshold file has unexpected fields.\n"
            f"Missing: {missing_fields}\n"
            f"Extra: {extra_fields}"
        )

    return {field: float(raw_thresholds[field]) for field in EVAL_FIELDS}


def check_docid_coverage(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    final_df: pd.DataFrame,
) -> None:
    gold_docids = set(gold_df[ID_COL])
    messages = []

    for name, df in [
        ("LLaMA predictions", llama_df),
        ("Qwen predictions", qwen_df),
        ("final selector predictions", final_df),
    ]:
        missing = sorted(gold_docids - set(df[ID_COL]))
        if missing:
            messages.append(f"{name} missing gold docids: {missing[:10]} count={len(missing)}")

    if messages:
        raise ValueError("\n".join(messages))


def classify_case(llama_correct: bool, qwen_correct: bool) -> str:
    if not llama_correct and qwen_correct:
        return "qwen_fixed_llama"
    if llama_correct and not qwen_correct:
        return "qwen_broke_llama"
    if llama_correct and qwen_correct:
        return "both_correct_different"
    return "both_wrong"


def build_changed_cases(
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    final_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    llama_by_docid = llama_df.set_index(ID_COL, drop=False)
    qwen_by_docid = qwen_df.set_index(ID_COL, drop=False)
    final_by_docid = final_df.set_index(ID_COL, drop=False)
    gold_by_docid = gold_df.set_index(ID_COL, drop=False)

    rows = []
    for _, verifier_row in verifier_df.iterrows():
        docid = verifier_row[ID_COL]
        field = verifier_row["field"]

        if docid not in gold_by_docid.index:
            raise ValueError(f"Verifier row references docid not found in gold validation data: {docid}")

        llama_value = llama_by_docid.loc[docid, field]
        qwen_value = qwen_by_docid.loc[docid, field]
        final_value = final_by_docid.loc[docid, field]
        gold_value = gold_by_docid.loc[docid, field]

        final_norm = normalize_text(final_value)
        llama_norm = normalize_text(llama_value)
        qwen_norm = normalize_text(qwen_value)

        final_chose_qwen = final_norm == qwen_norm and final_norm != llama_norm
        if not final_chose_qwen:
            continue

        gold_norm = normalize_text(gold_value)
        llama_correct = llama_norm == gold_norm
        qwen_correct = qwen_norm == gold_norm
        selector_correct = final_norm == gold_norm

        rows.append(
            {
                "docid": docid,
                "field": field,
                "gold_value": gold_value,
                "llama_value": llama_value,
                "qwen_value": qwen_value,
                "final_value": final_value,
                "llama_correct": llama_correct,
                "qwen_correct": qwen_correct,
                "selector_correct": selector_correct,
                "case_type": classify_case(llama_correct, qwen_correct),
                "llama_label_logprob": float(verifier_row["llama_label_logprob"]),
                "qwen_label_logprob": float(verifier_row["qwen_label_logprob"]),
                "margin": float(verifier_row["margin"]),
                "threshold": float(thresholds[field]),
                "text": gold_by_docid.loc[docid, "text"],
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "docid",
            "field",
            "gold_value",
            "llama_value",
            "qwen_value",
            "final_value",
            "llama_correct",
            "qwen_correct",
            "selector_correct",
            "case_type",
            "llama_label_logprob",
            "qwen_label_logprob",
            "margin",
            "threshold",
            "text",
        ],
    )


def count_case_type(changed_cases: pd.DataFrame, case_type: str) -> int:
    if changed_cases.empty:
        return 0
    return int((changed_cases["case_type"] == case_type).sum())


def build_summary_overall(changed_cases: pd.DataFrame) -> pd.DataFrame:
    total_changed = int(len(changed_cases))
    qwen_fixed = count_case_type(changed_cases, "qwen_fixed_llama")
    qwen_broke = count_case_type(changed_cases, "qwen_broke_llama")
    both_wrong = count_case_type(changed_cases, "both_wrong")
    both_correct = count_case_type(changed_cases, "both_correct_different")
    selector_correct = int(changed_cases["selector_correct"].sum()) if total_changed else 0
    selector_wrong = total_changed - selector_correct

    row = {
        "total_changed_to_qwen": total_changed,
        "qwen_fixed_llama_count": qwen_fixed,
        "qwen_broke_llama_count": qwen_broke,
        "both_wrong_count": both_wrong,
        "both_correct_different_count": both_correct,
        "selector_correct_count": selector_correct,
        "selector_wrong_count": selector_wrong,
        "selector_accuracy_on_changed_cases": selector_correct / total_changed if total_changed else 0.0,
        "net_gain": qwen_fixed - qwen_broke,
    }
    return pd.DataFrame([row])


def build_summary_by_field(changed_cases: pd.DataFrame) -> pd.DataFrame:
    case_types = [
        "qwen_fixed_llama",
        "qwen_broke_llama",
        "both_wrong",
        "both_correct_different",
    ]
    rows = []

    for field in EVAL_FIELDS:
        field_cases = changed_cases[changed_cases["field"] == field] if not changed_cases.empty else changed_cases
        counts = {
            case_type: int((field_cases["case_type"] == case_type).sum()) if not field_cases.empty else 0
            for case_type in case_types
        }
        total_changed = int(len(field_cases))

        for case_type in case_types:
            rows.append(
                {
                    "field": field,
                    "case_type": case_type,
                    "count": counts[case_type],
                    "total_changed_to_qwen": total_changed,
                    "qwen_fixed_llama_count": counts["qwen_fixed_llama"],
                    "qwen_broke_llama_count": counts["qwen_broke_llama"],
                    "both_wrong_count": counts["both_wrong"],
                    "both_correct_different_count": counts["both_correct_different"],
                    "net_gain": counts["qwen_fixed_llama"] - counts["qwen_broke_llama"],
                }
            )

    return pd.DataFrame(rows)


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: make_json_safe(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]


def make_json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def save_outputs(
    changed_cases: pd.DataFrame,
    summary_by_field: pd.DataFrame,
    summary_overall: pd.DataFrame,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    changed_cases.to_csv(OUTPUT_DIR / "selector_changed_cases.csv", index=False, encoding="utf-8")
    summary_by_field.to_csv(
        OUTPUT_DIR / "selector_changed_cases_summary_by_field.csv",
        index=False,
        encoding="utf-8",
    )
    summary_overall.to_csv(
        OUTPUT_DIR / "selector_changed_cases_summary_overall.csv",
        index=False,
        encoding="utf-8",
    )

    qwen_fixed = changed_cases[changed_cases["case_type"] == "qwen_fixed_llama"].copy()
    qwen_broke = changed_cases[changed_cases["case_type"] == "qwen_broke_llama"].copy()
    qwen_fixed = qwen_fixed.sort_values(["field", "margin"], ascending=[True, False])
    qwen_broke = qwen_broke.sort_values(["field", "margin"], ascending=[True, False])
    qwen_fixed.to_csv(OUTPUT_DIR / "qwen_fixed_llama_examples.csv", index=False, encoding="utf-8")
    qwen_broke.to_csv(OUTPUT_DIR / "qwen_broke_llama_examples.csv", index=False, encoding="utf-8")

    run_summary = {
        "overall": {
            key: make_json_safe(value)
            for key, value in summary_overall.iloc[0].to_dict().items()
        },
        "by_field": dataframe_to_records(summary_by_field),
    }
    with (OUTPUT_DIR / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def print_summary(summary_overall: pd.DataFrame, summary_by_field: pd.DataFrame) -> None:
    overall = summary_overall.iloc[0]
    print(f"Total changed to Qwen: {overall['total_changed_to_qwen']}")
    print(f"Qwen fixed LLaMA count: {overall['qwen_fixed_llama_count']}")
    print(f"Qwen broke LLaMA count: {overall['qwen_broke_llama_count']}")
    print(f"Both wrong count: {overall['both_wrong_count']}")
    print(f"Net gain: {overall['net_gain']}")
    print("")
    print("Summary by field:")

    compact = (
        summary_by_field[
            [
                "field",
                "total_changed_to_qwen",
                "qwen_fixed_llama_count",
                "qwen_broke_llama_count",
                "both_wrong_count",
                "both_correct_different_count",
                "net_gain",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(compact.to_string(index=False))


def main() -> None:
    try:
        llama_path = resolve_llama_predictions_path()
        qwen_path = resolve_existing_path(QWEN_PREDICTIONS)
        final_path = resolve_existing_path(FINAL_SELECTOR_PREDICTIONS)
        verifier_path = resolve_existing_path(VERIFIER_DECISIONS)
        thresholds_path = resolve_existing_path(PER_FIELD_THRESHOLDS)

        print(f"Using LLaMA predictions: {llama_path}")

        llama_df = prepare_prediction_df(read_csv(llama_path), "LLaMA predictions")
        qwen_df = prepare_prediction_df(read_csv(qwen_path), "Qwen predictions")
        final_df = prepare_prediction_df(read_csv(final_path), "final selector predictions")
        verifier_df = prepare_verifier_df(read_csv(verifier_path))
        thresholds = load_thresholds(thresholds_path)

        _, validation_df, _ = load_processed_data()
        gold_df = prepare_gold_df(validation_df)

        check_docid_coverage(gold_df, llama_df, qwen_df, final_df)

        changed_cases = build_changed_cases(
            llama_df=llama_df,
            qwen_df=qwen_df,
            final_df=final_df,
            verifier_df=verifier_df,
            gold_df=gold_df,
            thresholds=thresholds,
        )
        summary_by_field = build_summary_by_field(changed_cases)
        summary_overall = build_summary_overall(changed_cases)

        save_outputs(
            changed_cases=changed_cases,
            summary_by_field=summary_by_field,
            summary_overall=summary_overall,
        )

        print(f"Saved per-field selector change analysis outputs to: {OUTPUT_DIR}")
        print_summary(summary_overall, summary_by_field)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
