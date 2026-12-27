"""
Analyze oracle upper bounds for LLaMA, Qwen, and Mistral LoRA-SFT predictions.

This script uses validation gold labels to estimate the best possible field-level
selector across model outputs. It is an upper-bound diagnostic only; it is not a
deployable ensemble because it uses gold labels.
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


ID_COL = "docid"
EXPECTED_VALIDATION_DOCIDS = 357

LLAMA_PREDICTIONS = (
    "outputs/llama3_1_8b_lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256/"
    "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
)
QWEN_PREDICTIONS = (
    "outputs/qwen2_5_7b_lora_sft_eval/direct_json_v2_response_only_full_1epoch/"
    "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
)
MISTRAL_PREDICTIONS = (
    "outputs/mistral_7b_instruct_v0_3_lora_sft_eval/"
    "direct_json_v2_response_only_truncation_fixed_full_1epoch/"
    "mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch_"
    "validation_full_predictions.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama_qwen_mistral_full_validation/oracle_upper_bound"
)

MODEL_PATHS = {
    "llama": LLAMA_PREDICTIONS,
    "qwen": QWEN_PREDICTIONS,
    "mistral": MISTRAL_PREDICTIONS,
}

MODEL_F1 = {
    "llama": 0.7678148308124447,
    "qwen": 0.7501478414179351,
    "mistral": 0.7504729339228415,
}
EXISTING_LLAMA_QWEN_ORACLE_AVERAGE_EXACT_F1 = 0.8306554808795361

SUMMARY_COUNT_COLUMNS = [
    "llama_correct",
    "llama_wrong",
    "qwen_correct",
    "qwen_wrong",
    "mistral_correct",
    "mistral_wrong",
    "mistral_correct_llama_wrong",
    "qwen_correct_llama_wrong",
    "mistral_correct_both_llama_qwen_wrong",
    "qwen_correct_both_llama_mistral_wrong",
    "llama_correct_both_qwen_mistral_wrong",
    "all_three_correct",
    "all_three_wrong",
]

ORACLE_COMBOS = [
    ("llama_qwen", ["llama", "qwen"]),
    ("llama_mistral", ["llama", "mistral"]),
    ("qwen_mistral", ["qwen", "mistral"]),
    ("llama_qwen_mistral", ["llama", "qwen", "mistral"]),
]


def resolve_existing_path(relative_path: str) -> Path:
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Missing expected prediction file: {path}")
    return path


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
    require_no_duplicate_docids(prepared, name)
    if prepared[ID_COL].nunique() != EXPECTED_VALIDATION_DOCIDS:
        raise ValueError(f"{name} has {prepared[ID_COL].nunique()} unique docids, expected {EXPECTED_VALIDATION_DOCIDS}.")
    return prepared


def prepare_gold_df(validation_df: pd.DataFrame) -> pd.DataFrame:
    require_columns(validation_df, [ID_COL, "text"] + EVAL_FIELDS, "validation gold")
    prepared = validation_df[[ID_COL, "text"] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    require_no_duplicate_docids(prepared, "validation gold")
    if prepared[ID_COL].nunique() != EXPECTED_VALIDATION_DOCIDS:
        raise ValueError(
            f"validation gold has {prepared[ID_COL].nunique()} unique docids, "
            f"expected {EXPECTED_VALIDATION_DOCIDS}."
        )
    return prepared


def require_no_duplicate_docids(df: pd.DataFrame, name: str) -> None:
    duplicated = df[df[ID_COL].duplicated()][ID_COL].tolist()
    if duplicated:
        raise ValueError(f"{name} has duplicate {ID_COL} values. Examples: {duplicated[:10]}")


def check_docid_coverage(gold_df: pd.DataFrame, predictions_by_model: dict[str, pd.DataFrame]) -> None:
    gold_docids = set(gold_df[ID_COL])
    messages = []
    for model_name, df in predictions_by_model.items():
        model_docids = set(df[ID_COL])
        missing = sorted(gold_docids - model_docids)
        extra = sorted(model_docids - gold_docids)
        if missing:
            messages.append(f"{model_name} predictions missing validation docids: {missing[:10]} count={len(missing)}")
        if extra:
            messages.append(f"{model_name} predictions contain extra docids: {extra[:10]} count={len(extra)}")
    if messages:
        raise ValueError("\n".join(messages))


def model_correctness(gold_value: Any, values_by_model: dict[str, Any]) -> dict[str, bool]:
    gold_norm = normalize_text(gold_value)
    return {
        model_name: normalize_text(model_value) == gold_norm
        for model_name, model_value in values_by_model.items()
    }


def choose_oracle_value(
    values_by_model: dict[str, Any],
    correct_by_model: dict[str, bool],
    model_order: list[str],
) -> tuple[str, Any]:
    for model_name in model_order:
        if correct_by_model[model_name]:
            return model_name, values_by_model[model_name]
    fallback_model = model_order[0]
    return fallback_model, values_by_model[fallback_model]


def build_oracle_predictions(
    gold_df: pd.DataFrame,
    predictions_by_model: dict[str, pd.DataFrame],
    model_order: list[str],
) -> pd.DataFrame:
    prediction_indexes = {
        model_name: df.set_index(ID_COL, drop=False)
        for model_name, df in predictions_by_model.items()
    }
    rows = []

    for _, gold_row in gold_df.iterrows():
        docid = gold_row[ID_COL]
        output_row = {ID_COL: docid}
        for field in EVAL_FIELDS:
            values_by_model = {
                model_name: prediction_indexes[model_name].loc[docid, field]
                for model_name in model_order
            }
            correct_by_model = model_correctness(gold_row[field], values_by_model)
            _, oracle_value = choose_oracle_value(values_by_model, correct_by_model, model_order)
            output_row[field] = oracle_value
        rows.append(output_row)

    return pd.DataFrame(rows, columns=[ID_COL] + EVAL_FIELDS)


def build_three_model_outputs(
    gold_df: pd.DataFrame,
    predictions_by_model: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_indexes = {
        model_name: df.set_index(ID_COL, drop=False)
        for model_name, df in predictions_by_model.items()
    }
    prediction_rows = []
    detail_rows = []

    for _, gold_row in gold_df.iterrows():
        docid = gold_row[ID_COL]
        prediction_row = {ID_COL: docid}
        for field in EVAL_FIELDS:
            values_by_model = {
                model_name: prediction_indexes[model_name].loc[docid, field]
                for model_name in ["llama", "qwen", "mistral"]
            }
            correct_by_model = model_correctness(gold_row[field], values_by_model)
            oracle_choice, oracle_value = choose_oracle_value(
                values_by_model=values_by_model,
                correct_by_model=correct_by_model,
                model_order=["llama", "qwen", "mistral"],
            )
            prediction_row[field] = oracle_value

            llama_correct = correct_by_model["llama"]
            qwen_correct = correct_by_model["qwen"]
            mistral_correct = correct_by_model["mistral"]
            detail_rows.append(
                {
                    "docid": docid,
                    "field": field,
                    "gold_value": gold_row[field],
                    "llama_value": values_by_model["llama"],
                    "qwen_value": values_by_model["qwen"],
                    "mistral_value": values_by_model["mistral"],
                    "oracle_value": oracle_value,
                    "llama_correct": llama_correct,
                    "qwen_correct": qwen_correct,
                    "mistral_correct": mistral_correct,
                    "oracle_correct": normalize_text(oracle_value) == normalize_text(gold_row[field]),
                    "oracle_choice": oracle_choice,
                    "mistral_correct_llama_wrong": mistral_correct and not llama_correct,
                    "qwen_correct_llama_wrong": qwen_correct and not llama_correct,
                    "mistral_correct_both_llama_qwen_wrong": (
                        mistral_correct and not llama_correct and not qwen_correct
                    ),
                    "qwen_correct_both_llama_mistral_wrong": (
                        qwen_correct and not llama_correct and not mistral_correct
                    ),
                    "llama_correct_both_qwen_mistral_wrong": (
                        llama_correct and not qwen_correct and not mistral_correct
                    ),
                    "all_three_correct": llama_correct and qwen_correct and mistral_correct,
                    "all_three_wrong": not llama_correct and not qwen_correct and not mistral_correct,
                    "text": gold_row["text"],
                }
            )
        prediction_rows.append(prediction_row)

    oracle_predictions = pd.DataFrame(prediction_rows, columns=[ID_COL] + EVAL_FIELDS)
    choice_details = pd.DataFrame(detail_rows)
    return oracle_predictions, choice_details


def count_true(df: pd.DataFrame, column: str) -> int:
    return int(df[column].astype(bool).sum())


def build_summary_row(df: pd.DataFrame, label: str) -> dict[str, Any]:
    return {
        "field": label,
        "total_doc_field_pairs": int(len(df)),
        "llama_correct": count_true(df, "llama_correct"),
        "llama_wrong": int((~df["llama_correct"].astype(bool)).sum()),
        "qwen_correct": count_true(df, "qwen_correct"),
        "qwen_wrong": int((~df["qwen_correct"].astype(bool)).sum()),
        "mistral_correct": count_true(df, "mistral_correct"),
        "mistral_wrong": int((~df["mistral_correct"].astype(bool)).sum()),
        "mistral_correct_llama_wrong": count_true(df, "mistral_correct_llama_wrong"),
        "qwen_correct_llama_wrong": count_true(df, "qwen_correct_llama_wrong"),
        "mistral_correct_both_llama_qwen_wrong": count_true(df, "mistral_correct_both_llama_qwen_wrong"),
        "qwen_correct_both_llama_mistral_wrong": count_true(df, "qwen_correct_both_llama_mistral_wrong"),
        "llama_correct_both_qwen_mistral_wrong": count_true(df, "llama_correct_both_qwen_mistral_wrong"),
        "all_three_correct": count_true(df, "all_three_correct"),
        "all_three_wrong": count_true(df, "all_three_wrong"),
    }


def build_summary_by_field(choice_details: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in EVAL_FIELDS:
        rows.append(build_summary_row(choice_details[choice_details["field"] == field], field))
    return pd.DataFrame(rows)


def build_summary_overall(choice_details: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([build_summary_row(choice_details, "overall")])


def evaluate_oracle(
    label: str,
    model_order: list[str],
    gold_df: pd.DataFrame,
    predictions_by_model: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    predictions = build_oracle_predictions(gold_df, predictions_by_model, model_order)
    result = evaluate_predictions(
        predictions=predictions,
        gold=gold_df[[ID_COL] + EVAL_FIELDS],
        fields=EVAL_FIELDS,
        id_col=ID_COL,
        require_all_gold=True,
    )
    return {
        "oracle": label,
        "models": "+".join(model_order),
        "average_exact_f1": float(result["overall"]["average_exact_f1"]),
        "average_exact_match": float(result["overall"]["average_exact_match"]),
        "average_token_f1": float(result["overall"]["average_token_f1"]),
        "average_jaccard_similarity": float(result["overall"]["average_jaccard_similarity"]),
        "predictions": predictions,
        "result": result,
    }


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
    three_model_result: dict[str, Any],
    pairwise_summary: pd.DataFrame,
    summary_overall: pd.DataFrame,
    summary_by_field: pd.DataFrame,
) -> dict[str, Any]:
    three_model_f1 = float(three_model_result["overall"]["average_exact_f1"])
    mistral_unique_fixes = int(summary_overall.iloc[0]["mistral_correct_both_llama_qwen_wrong"])

    return {
        "llama_average_exact_f1": MODEL_F1["llama"],
        "qwen_average_exact_f1": MODEL_F1["qwen"],
        "mistral_average_exact_f1": MODEL_F1["mistral"],
        "existing_llama_qwen_oracle_average_exact_f1": EXISTING_LLAMA_QWEN_ORACLE_AVERAGE_EXACT_F1,
        "three_model_oracle_average_exact_f1": three_model_f1,
        "three_model_oracle_improvement_over_llama": three_model_f1 - MODEL_F1["llama"],
        "three_model_oracle_improvement_over_existing_llama_qwen_oracle": (
            three_model_f1 - EXISTING_LLAMA_QWEN_ORACLE_AVERAGE_EXACT_F1
        ),
        "mistral_correct_both_llama_qwen_wrong_count": mistral_unique_fixes,
        "pairwise_oracle_results": dataframe_to_records(pairwise_summary),
        "overall_choice_counts": {
            key: make_json_safe(value)
            for key, value in summary_overall.iloc[0].to_dict().items()
        },
        "per_field_choice_counts": dataframe_to_records(summary_by_field),
    }


def save_outputs(
    three_model_predictions: pd.DataFrame,
    three_model_result: dict[str, Any],
    choice_details: pd.DataFrame,
    summary_by_field: pd.DataFrame,
    summary_overall: pd.DataFrame,
    pairwise_summary: pd.DataFrame,
    gain_summary: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    three_model_predictions.to_csv(OUTPUT_DIR / "three_model_oracle_predictions.csv", index=False, encoding="utf-8")
    three_model_result["per_field"].to_csv(
        OUTPUT_DIR / "three_model_oracle_evaluation.csv",
        index=False,
        encoding="utf-8",
    )
    pd.DataFrame([three_model_result["overall"]]).to_csv(
        OUTPUT_DIR / "three_model_oracle_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )
    choice_details.to_csv(OUTPUT_DIR / "oracle_choice_details.csv", index=False, encoding="utf-8")
    summary_by_field.to_csv(OUTPUT_DIR / "oracle_choice_summary_by_field.csv", index=False, encoding="utf-8")
    summary_overall.to_csv(OUTPUT_DIR / "oracle_choice_summary_overall.csv", index=False, encoding="utf-8")
    pairwise_summary.to_csv(OUTPUT_DIR / "pairwise_oracle_comparison.csv", index=False, encoding="utf-8")
    with (OUTPUT_DIR / "oracle_gain_summary.json").open("w", encoding="utf-8") as f:
        json.dump(gain_summary, f, indent=2, ensure_ascii=False)


def print_summary(gain_summary: dict[str, Any], pairwise_summary: pd.DataFrame) -> None:
    print(f"Three-model oracle average exact F1: {gain_summary['three_model_oracle_average_exact_f1']}")
    print(
        "Improvement over existing LLaMA+Qwen oracle: "
        f"{gain_summary['three_model_oracle_improvement_over_existing_llama_qwen_oracle']}"
    )
    print(
        "Mistral-correct cases where both LLaMA and Qwen are wrong: "
        f"{gain_summary['mistral_correct_both_llama_qwen_wrong_count']}"
    )
    print("")
    print("Pairwise and three-model oracle exact F1:")
    print(pairwise_summary[["oracle", "models", "average_exact_f1"]].to_string(index=False))


def main() -> None:
    try:
        prediction_paths = {
            model_name: resolve_existing_path(relative_path)
            for model_name, relative_path in MODEL_PATHS.items()
        }
        for model_name, path in prediction_paths.items():
            print(f"Using {model_name} predictions: {path}")

        predictions_by_model = {
            model_name: prepare_prediction_df(read_csv(path), f"{model_name} predictions")
            for model_name, path in prediction_paths.items()
        }

        _, validation_df, _ = load_processed_data()
        gold_df = prepare_gold_df(validation_df)
        check_docid_coverage(gold_df, predictions_by_model)

        three_model_predictions, choice_details = build_three_model_outputs(gold_df, predictions_by_model)
        three_model_result = evaluate_predictions(
            predictions=three_model_predictions,
            gold=gold_df[[ID_COL] + EVAL_FIELDS],
            fields=EVAL_FIELDS,
            id_col=ID_COL,
            require_all_gold=True,
        )

        oracle_results = [
            evaluate_oracle(label, model_order, gold_df, predictions_by_model)
            for label, model_order in ORACLE_COMBOS
        ]
        pairwise_summary = pd.DataFrame(
            [
                {
                    "oracle": item["oracle"],
                    "models": item["models"],
                    "average_exact_f1": item["average_exact_f1"],
                    "average_exact_match": item["average_exact_match"],
                    "average_token_f1": item["average_token_f1"],
                    "average_jaccard_similarity": item["average_jaccard_similarity"],
                }
                for item in oracle_results
            ]
        )
        summary_by_field = build_summary_by_field(choice_details)
        summary_overall = build_summary_overall(choice_details)
        gain_summary = build_gain_summary(
            three_model_result=three_model_result,
            pairwise_summary=pairwise_summary,
            summary_overall=summary_overall,
            summary_by_field=summary_by_field,
        )

        save_outputs(
            three_model_predictions=three_model_predictions,
            three_model_result=three_model_result,
            choice_details=choice_details,
            summary_by_field=summary_by_field,
            summary_overall=summary_overall,
            pairwise_summary=pairwise_summary,
            gain_summary=gain_summary,
        )
        print(f"Saved oracle upper-bound outputs to: {OUTPUT_DIR}")
        print_summary(gain_summary, pairwise_summary)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
