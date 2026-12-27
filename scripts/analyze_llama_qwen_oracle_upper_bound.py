"""
Analyze the oracle upper bound for choosing between LLaMA and Qwen.

This script uses gold labels to estimate the best possible field-level selector
between the two models. It is not deployable because it uses validation gold.
It is only an upper-bound diagnostic for future verifier/ensemble work.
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
from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text  # noqa: E402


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
PER_FIELD_SELECTOR_PREDICTIONS = (
    "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "qwen_verifier_margin_sweep_per_field/final_combined_predictions.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama3_1_8b_vs_qwen2_5_7b_full_validation/"
    "llama_qwen_oracle_upper_bound"
)

ID_COL = "docid"

LLAMA_AVERAGE_EXACT_F1 = 0.7678148308124447
QWEN_AVERAGE_EXACT_F1 = 0.7501478414179351
PER_FIELD_SELECTOR_AVERAGE_EXACT_F1 = 0.7726818723946947

CHOICE_TYPES = [
    "models_agree",
    "llama_correct_qwen_wrong",
    "qwen_correct_llama_wrong",
    "both_correct",
    "both_wrong",
]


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


def check_docid_coverage(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    per_field_selector_df: pd.DataFrame,
) -> None:
    gold_docids = set(gold_df[ID_COL])
    messages = []

    for name, df in [
        ("LLaMA predictions", llama_df),
        ("Qwen predictions", qwen_df),
        ("per-field selector predictions", per_field_selector_df),
    ]:
        missing = sorted(gold_docids - set(df[ID_COL]))
        if missing:
            messages.append(f"{name} missing gold docids: {missing[:10]} count={len(missing)}")

    if messages:
        raise ValueError("\n".join(messages))


def choose_oracle_value(
    gold_value: Any,
    llama_value: Any,
    qwen_value: Any,
) -> dict[str, Any]:
    gold_norm = normalize_text(gold_value)
    llama_norm = normalize_text(llama_value)
    qwen_norm = normalize_text(qwen_value)

    llama_correct = llama_norm == gold_norm
    qwen_correct = qwen_norm == gold_norm

    if llama_norm == qwen_norm:
        oracle_choice = "llama"
        oracle_value = llama_value
        oracle_choice_type = "models_agree"
    elif llama_correct and not qwen_correct:
        oracle_choice = "llama"
        oracle_value = llama_value
        oracle_choice_type = "llama_correct_qwen_wrong"
    elif qwen_correct and not llama_correct:
        oracle_choice = "qwen"
        oracle_value = qwen_value
        oracle_choice_type = "qwen_correct_llama_wrong"
    elif llama_correct and qwen_correct:
        oracle_choice = "llama"
        oracle_value = llama_value
        oracle_choice_type = "both_correct"
    else:
        oracle_choice = "llama"
        oracle_value = llama_value
        oracle_choice_type = "both_wrong"

    return {
        "oracle_value": oracle_value,
        "llama_correct": llama_correct,
        "qwen_correct": qwen_correct,
        "oracle_correct": normalize_text(oracle_value) == gold_norm,
        "oracle_choice": oracle_choice,
        "oracle_choice_type": oracle_choice_type,
    }


def build_oracle_outputs(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    llama_by_docid = llama_df.set_index(ID_COL, drop=False)
    qwen_by_docid = qwen_df.set_index(ID_COL, drop=False)

    prediction_rows = []
    detail_rows = []

    for _, gold_row in gold_df.iterrows():
        docid = gold_row[ID_COL]
        prediction_row = {ID_COL: docid}

        for field in EVAL_FIELDS:
            gold_value = gold_row[field]
            llama_value = llama_by_docid.loc[docid, field]
            qwen_value = qwen_by_docid.loc[docid, field]
            choice = choose_oracle_value(gold_value, llama_value, qwen_value)

            prediction_row[field] = choice["oracle_value"]
            detail_rows.append(
                {
                    "docid": docid,
                    "field": field,
                    "gold_value": gold_value,
                    "llama_value": llama_value,
                    "qwen_value": qwen_value,
                    "oracle_value": choice["oracle_value"],
                    "llama_correct": choice["llama_correct"],
                    "qwen_correct": choice["qwen_correct"],
                    "oracle_correct": choice["oracle_correct"],
                    "oracle_choice": choice["oracle_choice"],
                    "oracle_choice_type": choice["oracle_choice_type"],
                    "text": gold_row["text"],
                }
            )

        prediction_rows.append(prediction_row)

    oracle_predictions = pd.DataFrame(prediction_rows, columns=[ID_COL] + EVAL_FIELDS)
    oracle_choice_details = pd.DataFrame(
        detail_rows,
        columns=[
            "docid",
            "field",
            "gold_value",
            "llama_value",
            "qwen_value",
            "oracle_value",
            "llama_correct",
            "qwen_correct",
            "oracle_correct",
            "oracle_choice",
            "oracle_choice_type",
            "text",
        ],
    )
    return oracle_predictions, oracle_choice_details


def count_choice_type(df: pd.DataFrame, choice_type: str) -> int:
    return int((df["oracle_choice_type"] == choice_type).sum())


def build_summary_by_field(oracle_choice_details: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for field in EVAL_FIELDS:
        field_rows = oracle_choice_details[oracle_choice_details["field"] == field]
        counts = {choice_type: count_choice_type(field_rows, choice_type) for choice_type in CHOICE_TYPES}
        oracle_qwen_choices = int((field_rows["oracle_choice"] == "qwen").sum())
        oracle_llama_choices = int((field_rows["oracle_choice"] == "llama").sum())

        rows.append(
            {
                "field": field,
                "total_fields": int(len(field_rows)),
                "models_agree_count": counts["models_agree"],
                "llama_correct_qwen_wrong_count": counts["llama_correct_qwen_wrong"],
                "qwen_correct_llama_wrong_count": counts["qwen_correct_llama_wrong"],
                "both_correct_count": counts["both_correct"],
                "both_wrong_count": counts["both_wrong"],
                "oracle_qwen_choices": oracle_qwen_choices,
                "oracle_llama_choices": oracle_llama_choices,
                "possible_qwen_gain_over_llama": (
                    counts["qwen_correct_llama_wrong"] - counts["llama_correct_qwen_wrong"]
                ),
            }
        )

    return pd.DataFrame(rows)


def build_summary_overall(oracle_choice_details: pd.DataFrame) -> pd.DataFrame:
    counts = {choice_type: count_choice_type(oracle_choice_details, choice_type) for choice_type in CHOICE_TYPES}
    oracle_qwen_choices = int((oracle_choice_details["oracle_choice"] == "qwen").sum())
    oracle_llama_choices = int((oracle_choice_details["oracle_choice"] == "llama").sum())

    row = {
        "total_doc_field_pairs": int(len(oracle_choice_details)),
        "models_agree_count": counts["models_agree"],
        "llama_correct_qwen_wrong_count": counts["llama_correct_qwen_wrong"],
        "qwen_correct_llama_wrong_count": counts["qwen_correct_llama_wrong"],
        "both_correct_count": counts["both_correct"],
        "both_wrong_count": counts["both_wrong"],
        "oracle_qwen_choices": oracle_qwen_choices,
        "oracle_llama_choices": oracle_llama_choices,
        "possible_qwen_gain_over_llama": (
            counts["qwen_correct_llama_wrong"] - counts["llama_correct_qwen_wrong"]
        ),
    }
    return pd.DataFrame([row])


def make_json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: make_json_safe(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]


def build_gain_summary(
    oracle_result: dict[str, Any],
    summary_overall: pd.DataFrame,
    summary_by_field: pd.DataFrame,
) -> dict[str, Any]:
    overall = oracle_result["overall"]
    oracle_average_exact_f1 = float(overall["average_exact_f1"])

    return {
        "llama_average_exact_f1": LLAMA_AVERAGE_EXACT_F1,
        "qwen_average_exact_f1": QWEN_AVERAGE_EXACT_F1,
        "per_field_selector_average_exact_f1": PER_FIELD_SELECTOR_AVERAGE_EXACT_F1,
        "oracle_average_exact_f1": oracle_average_exact_f1,
        "oracle_average_token_f1": float(overall["average_token_f1"]),
        "oracle_average_jaccard_similarity": float(overall["average_jaccard_similarity"]),
        "oracle_improvement_over_llama": oracle_average_exact_f1 - LLAMA_AVERAGE_EXACT_F1,
        "oracle_improvement_over_qwen": oracle_average_exact_f1 - QWEN_AVERAGE_EXACT_F1,
        "oracle_improvement_over_per_field_selector": (
            oracle_average_exact_f1 - PER_FIELD_SELECTOR_AVERAGE_EXACT_F1
        ),
        "remaining_gap_between_per_field_selector_and_oracle": (
            oracle_average_exact_f1 - PER_FIELD_SELECTOR_AVERAGE_EXACT_F1
        ),
        "overall_choice_counts": {
            key: make_json_safe(value)
            for key, value in summary_overall.iloc[0].to_dict().items()
        },
        "per_field_choice_counts": dataframe_to_records(summary_by_field),
    }


def save_outputs(
    oracle_predictions: pd.DataFrame,
    oracle_result: dict[str, Any],
    oracle_choice_details: pd.DataFrame,
    summary_by_field: pd.DataFrame,
    summary_overall: pd.DataFrame,
    gain_summary: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    oracle_predictions.to_csv(OUTPUT_DIR / "oracle_combined_predictions.csv", index=False, encoding="utf-8")
    oracle_result["per_field"].to_csv(OUTPUT_DIR / "oracle_evaluation.csv", index=False, encoding="utf-8")
    pd.DataFrame([oracle_result["overall"]]).to_csv(
        OUTPUT_DIR / "oracle_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )
    oracle_choice_details.to_csv(OUTPUT_DIR / "oracle_choice_details.csv", index=False, encoding="utf-8")
    summary_by_field.to_csv(OUTPUT_DIR / "oracle_choice_summary_by_field.csv", index=False, encoding="utf-8")
    summary_overall.to_csv(OUTPUT_DIR / "oracle_choice_summary_overall.csv", index=False, encoding="utf-8")

    with (OUTPUT_DIR / "oracle_gain_summary.json").open("w", encoding="utf-8") as f:
        json.dump(gain_summary, f, indent=2, ensure_ascii=False)


def print_summary(
    oracle_result: dict[str, Any],
    gain_summary: dict[str, Any],
    summary_overall: pd.DataFrame,
    summary_by_field: pd.DataFrame,
) -> None:
    overall_counts = summary_overall.iloc[0]

    print(f"Oracle average exact F1: {oracle_result['overall']['average_exact_f1']}")
    print(f"Oracle improvement over LLaMA: {gain_summary['oracle_improvement_over_llama']}")
    print(
        "Oracle improvement over per-field selector: "
        f"{gain_summary['oracle_improvement_over_per_field_selector']}"
    )
    print(
        "Qwen-correct/LLaMA-wrong cases: "
        f"{overall_counts['qwen_correct_llama_wrong_count']}"
    )
    print(
        "LLaMA-correct/Qwen-wrong cases: "
        f"{overall_counts['llama_correct_qwen_wrong_count']}"
    )
    print("")
    print("Per-field oracle gain summary:")
    print(
        summary_by_field[
            [
                "field",
                "qwen_correct_llama_wrong_count",
                "llama_correct_qwen_wrong_count",
                "possible_qwen_gain_over_llama",
                "oracle_qwen_choices",
                "oracle_llama_choices",
            ]
        ].to_string(index=False)
    )


def main() -> None:
    try:
        llama_path = resolve_llama_predictions_path()
        qwen_path = resolve_existing_path(QWEN_PREDICTIONS)
        per_field_selector_path = resolve_existing_path(PER_FIELD_SELECTOR_PREDICTIONS)

        print(f"Using LLaMA predictions: {llama_path}")

        llama_df = prepare_prediction_df(read_csv(llama_path), "LLaMA predictions")
        qwen_df = prepare_prediction_df(read_csv(qwen_path), "Qwen predictions")
        per_field_selector_df = prepare_prediction_df(
            read_csv(per_field_selector_path),
            "per-field selector predictions",
        )

        _, validation_df, _ = load_processed_data()
        gold_df = prepare_gold_df(validation_df)

        check_docid_coverage(
            gold_df=gold_df,
            llama_df=llama_df,
            qwen_df=qwen_df,
            per_field_selector_df=per_field_selector_df,
        )

        oracle_predictions, oracle_choice_details = build_oracle_outputs(
            gold_df=gold_df,
            llama_df=llama_df,
            qwen_df=qwen_df,
        )
        oracle_result = evaluate_predictions(
            predictions=oracle_predictions,
            gold=gold_df[[ID_COL] + EVAL_FIELDS],
            fields=EVAL_FIELDS,
            id_col=ID_COL,
            require_all_gold=True,
        )
        summary_by_field = build_summary_by_field(oracle_choice_details)
        summary_overall = build_summary_overall(oracle_choice_details)
        gain_summary = build_gain_summary(
            oracle_result=oracle_result,
            summary_overall=summary_overall,
            summary_by_field=summary_by_field,
        )

        save_outputs(
            oracle_predictions=oracle_predictions,
            oracle_result=oracle_result,
            oracle_choice_details=oracle_choice_details,
            summary_by_field=summary_by_field,
            summary_overall=summary_overall,
            gain_summary=gain_summary,
        )

        print(f"Saved oracle upper-bound outputs to: {OUTPUT_DIR}")
        print_summary(
            oracle_result=oracle_result,
            gain_summary=gain_summary,
            summary_overall=summary_overall,
            summary_by_field=summary_by_field,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
