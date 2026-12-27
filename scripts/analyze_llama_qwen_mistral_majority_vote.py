"""
Analyze normalized majority voting for LLaMA, Qwen, and Mistral LoRA-SFT predictions.

This is a deterministic post-processing experiment. It never uses validation gold
to choose a prediction; gold labels are used only after voting for evaluation and
offline error analysis.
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
EXPECTED_DOCID_FIELD_PAIRS = EXPECTED_VALIDATION_DOCIDS * len(EVAL_FIELDS)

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
    / "outputs/lora_model_comparison/llama_qwen_mistral_full_validation/majority_vote"
)

MODEL_PATHS = {
    "llama": LLAMA_PREDICTIONS,
    "qwen": QWEN_PREDICTIONS,
    "mistral": MISTRAL_PREDICTIONS,
}

STANDALONE_F1 = {
    "llama": 0.7678148308124447,
    "qwen": 0.7501478414179351,
    "mistral": 0.7504729339228415,
}
THREE_MODEL_ORACLE_EXACT_F1 = 0.8521403907758864

AGREEMENT_PATTERNS = [
    "all_three_agree",
    "llama_qwen_agree",
    "llama_mistral_agree",
    "qwen_mistral_agree",
    "all_three_different",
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


def require_no_duplicate_docids(df: pd.DataFrame, name: str) -> None:
    duplicated = df[df[ID_COL].duplicated()][ID_COL].tolist()
    if duplicated:
        raise ValueError(f"{name} has duplicate {ID_COL} values. Examples: {duplicated[:10]}")


def prepare_prediction_df(df: pd.DataFrame, name: str) -> pd.DataFrame:
    require_columns(df, [ID_COL] + EVAL_FIELDS, name)
    prepared = df[[ID_COL] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    require_no_duplicate_docids(prepared, name)

    unique_docids = prepared[ID_COL].nunique()
    if unique_docids != EXPECTED_VALIDATION_DOCIDS:
        raise ValueError(f"{name} has {unique_docids} unique docids, expected {EXPECTED_VALIDATION_DOCIDS}.")
    return prepared


def prepare_gold_df(validation_df: pd.DataFrame) -> pd.DataFrame:
    require_columns(validation_df, [ID_COL, "text"] + EVAL_FIELDS, "validation gold")
    prepared = validation_df[[ID_COL, "text"] + EVAL_FIELDS].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    require_no_duplicate_docids(prepared, "validation gold")

    unique_docids = prepared[ID_COL].nunique()
    if unique_docids != EXPECTED_VALIDATION_DOCIDS:
        raise ValueError(
            f"validation gold has {unique_docids} unique docids, expected {EXPECTED_VALIDATION_DOCIDS}."
        )
    return prepared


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


def load_inputs() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    paths = {
        model_name: resolve_existing_path(relative_path)
        for model_name, relative_path in MODEL_PATHS.items()
    }
    for model_name, path in paths.items():
        print(f"Using {model_name} predictions: {path}")

    predictions_by_model = {
        model_name: prepare_prediction_df(read_csv(path), f"{model_name} predictions")
        for model_name, path in paths.items()
    }
    _, validation_df, _ = load_processed_data()
    gold_df = prepare_gold_df(validation_df)
    check_docid_coverage(gold_df, predictions_by_model)
    return gold_df, predictions_by_model


def exact_correct(predicted_value: Any, gold_value: Any) -> bool:
    return normalize_text(predicted_value) == normalize_text(gold_value)


def choose_majority_value(
    llama_value: Any,
    qwen_value: Any,
    mistral_value: Any,
) -> dict[str, Any]:
    llama_norm = normalize_text(llama_value)
    qwen_norm = normalize_text(qwen_value)
    mistral_norm = normalize_text(mistral_value)

    if llama_norm == qwen_norm == mistral_norm:
        return {
            "agreement_pattern": "all_three_agree",
            "selected_source": "all_three",
            "selected_value": llama_value,
        }
    if llama_norm == qwen_norm:
        return {
            "agreement_pattern": "llama_qwen_agree",
            "selected_source": "llama_qwen",
            "selected_value": llama_value,
        }
    if llama_norm == mistral_norm:
        return {
            "agreement_pattern": "llama_mistral_agree",
            "selected_source": "llama_mistral",
            "selected_value": llama_value,
        }
    if qwen_norm == mistral_norm:
        return {
            "agreement_pattern": "qwen_mistral_agree",
            "selected_source": "qwen_mistral",
            "selected_value": qwen_value,
        }
    return {
        "agreement_pattern": "all_three_different",
        "selected_source": "llama_fallback",
        "selected_value": llama_value,
    }


def build_majority_outputs(
    gold_df: pd.DataFrame,
    predictions_by_model: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    indexes = {
        model_name: df.set_index(ID_COL, drop=False)
        for model_name, df in predictions_by_model.items()
    }
    prediction_rows = []
    decision_rows = []

    for _, gold_row in gold_df.iterrows():
        docid = gold_row[ID_COL]
        prediction_row = {ID_COL: docid}

        for field in EVAL_FIELDS:
            gold_value = gold_row[field]
            llama_value = indexes["llama"].loc[docid, field]
            qwen_value = indexes["qwen"].loc[docid, field]
            mistral_value = indexes["mistral"].loc[docid, field]
            choice = choose_majority_value(llama_value, qwen_value, mistral_value)
            selected_value = choice["selected_value"]
            prediction_row[field] = selected_value

            llama_correct = exact_correct(llama_value, gold_value)
            qwen_correct = exact_correct(qwen_value, gold_value)
            mistral_correct = exact_correct(mistral_value, gold_value)
            selected_correct = exact_correct(selected_value, gold_value)
            decision_rows.append(
                {
                    "docid": docid,
                    "field": field,
                    "llama_value": llama_value,
                    "qwen_value": qwen_value,
                    "mistral_value": mistral_value,
                    "normalized_llama_value": normalize_text(llama_value),
                    "normalized_qwen_value": normalize_text(qwen_value),
                    "normalized_mistral_value": normalize_text(mistral_value),
                    "agreement_pattern": choice["agreement_pattern"],
                    "selected_source": choice["selected_source"],
                    "selected_value": selected_value,
                    "gold_value": gold_value,
                    "llama_correct": llama_correct,
                    "qwen_correct": qwen_correct,
                    "mistral_correct": mistral_correct,
                    "selected_correct": selected_correct,
                }
            )

        prediction_rows.append(prediction_row)

    predictions = pd.DataFrame(prediction_rows, columns=[ID_COL] + EVAL_FIELDS)
    decisions = pd.DataFrame(decision_rows)
    if len(decisions) != EXPECTED_DOCID_FIELD_PAIRS:
        raise ValueError(f"Built {len(decisions)} decisions, expected {EXPECTED_DOCID_FIELD_PAIRS}.")
    return predictions, decisions


def summarize_group(df: pd.DataFrame, extra_keys: dict[str, Any]) -> dict[str, Any]:
    count = int(len(df))
    selected_correct_count = int(df["selected_correct"].astype(bool).sum()) if count else 0
    return {
        **extra_keys,
        "count": count,
        "percentage_of_all_doc_field_pairs": count / EXPECTED_DOCID_FIELD_PAIRS if EXPECTED_DOCID_FIELD_PAIRS else 0.0,
        "selected_correct_count": selected_correct_count,
        "selected_accuracy": selected_correct_count / count if count else None,
        "llama_correct_count": int(df["llama_correct"].astype(bool).sum()) if count else 0,
        "qwen_correct_count": int(df["qwen_correct"].astype(bool).sum()) if count else 0,
        "mistral_correct_count": int(df["mistral_correct"].astype(bool).sum()) if count else 0,
    }


def build_pattern_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pattern in AGREEMENT_PATTERNS:
        rows.append(
            summarize_group(
                decisions[decisions["agreement_pattern"] == pattern],
                {"agreement_pattern": pattern},
            )
        )
    return pd.DataFrame(rows)


def build_pattern_by_field_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in EVAL_FIELDS:
        field_rows = decisions[decisions["field"] == field]
        for pattern in AGREEMENT_PATTERNS:
            rows.append(
                summarize_group(
                    field_rows[field_rows["agreement_pattern"] == pattern],
                    {"field": field, "agreement_pattern": pattern},
                )
            )
    return pd.DataFrame(rows)


def correct_model_names(row: pd.Series) -> str:
    names = []
    for model_name in ["llama", "qwen", "mistral"]:
        if bool(row[f"{model_name}_correct"]):
            names.append(model_name)
    return "|".join(names)


def build_failure_analysis(decisions: pd.DataFrame) -> pd.DataFrame:
    failures = decisions[
        (~decisions["selected_correct"].astype(bool))
        & (
            decisions["llama_correct"].astype(bool)
            | decisions["qwen_correct"].astype(bool)
            | decisions["mistral_correct"].astype(bool)
        )
    ].copy()
    if failures.empty:
        return pd.DataFrame(
            columns=[
                "docid",
                "field",
                "agreement_pattern",
                "llama_value",
                "qwen_value",
                "mistral_value",
                "selected_value",
                "gold_value",
                "which_model_was_correct",
            ]
        )
    failures["which_model_was_correct"] = failures.apply(correct_model_names, axis=1)
    return failures[
        [
            "docid",
            "field",
            "agreement_pattern",
            "llama_value",
            "qwen_value",
            "mistral_value",
            "selected_value",
            "gold_value",
            "which_model_was_correct",
        ]
    ].copy()


def make_json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: make_json_safe(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]


def build_summary_json(
    result: dict[str, Any],
    decisions: pd.DataFrame,
    pattern_summary: pd.DataFrame,
    failure_analysis: pd.DataFrame,
) -> dict[str, Any]:
    overall = result["overall"]
    average_exact_f1 = float(overall["average_exact_f1"])
    all_three_different = decisions[decisions["agreement_pattern"] == "all_three_different"]
    wrong_majority_singleton_correct = failure_analysis[
        failure_analysis["agreement_pattern"].isin(
            ["llama_qwen_agree", "llama_mistral_agree", "qwen_mistral_agree"]
        )
    ]

    return {
        "n_validation_docids": EXPECTED_VALIDATION_DOCIDS,
        "n_docid_field_pairs": int(len(decisions)),
        "average_exact_f1": average_exact_f1,
        "average_exact_match": float(overall["average_exact_match"]),
        "average_token_f1": float(overall["average_token_f1"]),
        "average_jaccard_similarity": float(overall["average_jaccard_similarity"]),
        "standalone_llama_exact_f1": STANDALONE_F1["llama"],
        "standalone_qwen_exact_f1": STANDALONE_F1["qwen"],
        "standalone_mistral_exact_f1": STANDALONE_F1["mistral"],
        "existing_3_model_oracle_exact_f1": THREE_MODEL_ORACLE_EXACT_F1,
        "improvement_over_llama": average_exact_f1 - STANDALONE_F1["llama"],
        "gap_to_oracle": THREE_MODEL_ORACLE_EXACT_F1 - average_exact_f1,
        "agreement_pattern_counts": {
            row["agreement_pattern"]: int(row["count"])
            for row in pattern_summary.to_dict(orient="records")
        },
        "majority_or_fallback_failures_where_another_model_correct_count": int(len(failure_analysis)),
        "majority_correct_count": int(
            decisions[
                decisions["agreement_pattern"].isin(
                    ["all_three_agree", "llama_qwen_agree", "llama_mistral_agree", "qwen_mistral_agree"]
                )
                & decisions["selected_correct"].astype(bool)
            ].shape[0]
        ),
        "singleton_correct_against_wrong_majority_count": int(len(wrong_majority_singleton_correct)),
        "all_three_different_llama_fallback_correct_count": int(
            all_three_different["selected_correct"].astype(bool).sum()
        ),
        "all_three_different_llama_fallback_wrong_qwen_or_mistral_correct_count": int(
            all_three_different[
                (~all_three_different["selected_correct"].astype(bool))
                & (
                    all_three_different["qwen_correct"].astype(bool)
                    | all_three_different["mistral_correct"].astype(bool)
                )
            ].shape[0]
        ),
        "string_selection_rule": (
            "Values are compared with normalize_text(). When normalized values agree but original strings differ, "
            "the selected original string is LLaMA's if LLaMA is in the agreeing group; otherwise Qwen's for "
            "Qwen+Mistral agreement. All-three-different cases fall back to LLaMA."
        ),
        "pattern_summary": dataframe_to_records(pattern_summary),
    }


def save_outputs(
    predictions: pd.DataFrame,
    result: dict[str, Any],
    decisions: pd.DataFrame,
    pattern_summary: pd.DataFrame,
    pattern_by_field_summary: pd.DataFrame,
    failure_analysis: pd.DataFrame,
    summary_json: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUTPUT_DIR / "majority_vote_predictions.csv", index=False, encoding="utf-8")
    result["per_field"].to_csv(OUTPUT_DIR / "majority_vote_evaluation.csv", index=False, encoding="utf-8")
    pd.DataFrame([result["overall"]]).to_csv(
        OUTPUT_DIR / "majority_vote_evaluation_summary.csv",
        index=False,
        encoding="utf-8",
    )
    decisions.to_csv(OUTPUT_DIR / "majority_vote_decisions.csv", index=False, encoding="utf-8")
    pattern_summary.to_csv(OUTPUT_DIR / "majority_vote_pattern_summary.csv", index=False, encoding="utf-8")
    pattern_by_field_summary.to_csv(
        OUTPUT_DIR / "majority_vote_pattern_by_field_summary.csv",
        index=False,
        encoding="utf-8",
    )
    failure_analysis.to_csv(OUTPUT_DIR / "majority_vote_failure_analysis.csv", index=False, encoding="utf-8")
    with (OUTPUT_DIR / "majority_vote_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)


def print_terminal_summary(summary: dict[str, Any]) -> None:
    print(f"Majority-vote average exact F1: {summary['average_exact_f1']}")
    print(f"Improvement over LLaMA: {summary['improvement_over_llama']}")
    print(f"Gap to 3-model oracle: {summary['gap_to_oracle']}")
    print("Agreement-pattern counts:")
    for pattern, count in summary["agreement_pattern_counts"].items():
        print(f"  {pattern}: {count}")
    print(
        "Majority wrong / singleton correct cases: "
        f"{summary['singleton_correct_against_wrong_majority_count']}"
    )
    print(
        "All-three-different fallback failures: "
        f"{summary['all_three_different_llama_fallback_wrong_qwen_or_mistral_correct_count']}"
    )


def main() -> None:
    try:
        gold_df, predictions_by_model = load_inputs()
        majority_predictions, decisions = build_majority_outputs(gold_df, predictions_by_model)
        result = evaluate_predictions(
            predictions=majority_predictions,
            gold=gold_df[[ID_COL] + EVAL_FIELDS],
            fields=EVAL_FIELDS,
            id_col=ID_COL,
            require_all_gold=True,
        )
        pattern_summary = build_pattern_summary(decisions)
        pattern_by_field_summary = build_pattern_by_field_summary(decisions)
        failure_analysis = build_failure_analysis(decisions)
        summary_json = build_summary_json(
            result=result,
            decisions=decisions,
            pattern_summary=pattern_summary,
            failure_analysis=failure_analysis,
        )
        save_outputs(
            predictions=majority_predictions,
            result=result,
            decisions=decisions,
            pattern_summary=pattern_summary,
            pattern_by_field_summary=pattern_by_field_summary,
            failure_analysis=failure_analysis,
            summary_json=summary_json,
        )
        print(f"Saved majority-vote outputs to: {OUTPUT_DIR}")
        print_terminal_summary(summary_json)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
