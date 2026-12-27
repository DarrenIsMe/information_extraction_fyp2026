#!/usr/bin/env python
"""
DEV-only error analysis for LLaMA 3.1 8B LoRA-SFT predictions.

This is analysis-only: it does not retrain models, change prompts, create
correction rules, use validation data, call LLMs, use embeddings, or modify any
existing prediction/evaluation outputs.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import EVAL_FIELDS, normalize_text, parse_json_safely


ID_COL = "docid"
EXPECTED_DEV_DOCIDS = 317
EXPECTED_FIELD_COUNT = 7
EXPECTED_DOCID_FIELD_PAIRS = EXPECTED_DEV_DOCIDS * EXPECTED_FIELD_COUNT

LLAMA_DEV_PREDICTIONS = PROJECT_ROOT / (
    "outputs/llama3_1_8b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
    "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"
)
DEV_CHAT_JSONL = PROJECT_ROOT / "data/sft/direct_json_v2/dev_chat.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "outputs/lora_model_comparison/llama_dev_error_analysis"

NA_LIKE_NORMALIZED_VALUES = {
    "",
    "nan",
    "n/a",
    "na",
    "none",
    "null",
    "unknown",
    "missing",
    "-",
    "not available",
    "not applicable",
    "not mentioned",
    "not specified",
    "no information",
    "no information available",
}

ERROR_CATEGORIES = [
    "missed_value",
    "spurious_value",
    "prediction_is_subset_of_gold",
    "gold_is_subset_of_prediction",
    "numeric_mismatch",
    "partial_token_overlap",
    "completely_different",
    "exact_correct",
]

OUTPUT_COLUMNS = [
    "docid",
    "field",
    "prediction",
    "gold",
    "exact_correct",
    "error_category",
    "gold_is_NA_like",
    "prediction_is_NA_like",
    "gold_appears_in_article",
    "prediction_appears_in_article",
    "gold_occurrence_count",
    "prediction_occurrence_count",
    "gold_word_count",
    "prediction_word_count",
    "gold_character_length",
    "prediction_character_length",
    "token_jaccard",
    "gold_context",
    "prediction_context",
]


def require_existing_inputs() -> None:
    missing = [path for path in [LLAMA_DEV_PREDICTIONS, DEV_CHAT_JSONL] if not path.exists()]
    if missing:
        message = "Missing required input file(s):\n" + "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(message)


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}. Actual columns: {list(df.columns)}")


def validate_docids(df: pd.DataFrame, label: str, require_text: bool = False) -> pd.DataFrame:
    required_columns = [ID_COL, *EVAL_FIELDS]
    if require_text:
        required_columns.insert(1, "text")
    require_columns(df, required_columns, label)

    prepared = df[required_columns].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)

    duplicate_docids = prepared.loc[prepared[ID_COL].duplicated(), ID_COL].tolist()
    if duplicate_docids:
        raise ValueError(f"{label} has duplicate docids. Examples: {duplicate_docids[:10]}")

    unique_docids = prepared[ID_COL].nunique()
    if unique_docids != EXPECTED_DEV_DOCIDS:
        raise ValueError(f"{label} has {unique_docids} unique docids; expected {EXPECTED_DEV_DOCIDS}.")

    return prepared


def article_text_from_messages(messages: list[dict[str, Any]]) -> str:
    user_messages = [message for message in messages if message.get("role") == "user"]
    if not user_messages:
        raise ValueError("DEV chat row has no user message.")

    content = str(user_messages[-1].get("content", ""))
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start >= 0 and end > start:
        return content[start + len(marker) : end]
    return content


def load_dev_gold_and_articles() -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    with DEV_CHAT_JSONL.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record.get("messages", [])
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if not assistant_messages:
                raise ValueError(f"{DEV_CHAT_JSONL}:{line_number} has no assistant message.")

            parsed = parse_json_safely(assistant_messages[-1].get("content", ""))
            if parsed is None:
                raise ValueError(f"{DEV_CHAT_JSONL}:{line_number} assistant content is not valid JSON.")

            row = {
                ID_COL: str(record.get(ID_COL, "")),
                "text": article_text_from_messages(messages),
            }
            if not row[ID_COL]:
                raise ValueError(f"{DEV_CHAT_JSONL}:{line_number} has an empty docid.")

            for field in EVAL_FIELDS:
                row[field] = str(parsed.get(field, ""))
            rows.append(row)

    return validate_docids(pd.DataFrame(rows), "DEV gold", require_text=True)


def load_llama_predictions() -> pd.DataFrame:
    predictions = pd.read_csv(LLAMA_DEV_PREDICTIONS, dtype=str, keep_default_na=False)
    return validate_docids(predictions, "LLaMA DEV predictions")


def is_na_like(value: Any) -> bool:
    return normalize_text(value) in NA_LIKE_NORMALIZED_VALUES


def normalized_tokens(value: Any) -> set[str]:
    normalized = normalize_text(value)
    return set(re.findall(r"\b\w+\b", normalized))


def normalized_token_sequence(value: Any) -> list[str]:
    normalized = normalize_text(value)
    return re.findall(r"\b\w+\b", normalized)


def token_jaccard(prediction: Any, gold: Any) -> float:
    prediction_tokens = normalized_tokens(prediction)
    gold_tokens = normalized_tokens(gold)
    if not prediction_tokens and not gold_tokens:
        return 1.0
    if not prediction_tokens or not gold_tokens:
        return 0.0
    return len(prediction_tokens & gold_tokens) / len(prediction_tokens | gold_tokens)


def word_count(value: Any) -> int:
    text = str(value).strip()
    if not text:
        return 0
    return len(text.split())


def is_meaningful_substring(shorter: str, longer: str) -> bool:
    if not shorter or not longer or shorter == longer:
        return False
    if shorter in NA_LIKE_NORMALIZED_VALUES or longer in NA_LIKE_NORMALIZED_VALUES:
        return False
    if len(shorter) < 3:
        return False

    shorter_tokens = normalized_token_sequence(shorter)
    longer_tokens = normalized_token_sequence(longer)
    if not shorter_tokens or len(shorter_tokens) > len(longer_tokens):
        return False

    window_size = len(shorter_tokens)
    for start in range(len(longer_tokens) - window_size + 1):
        if longer_tokens[start : start + window_size] == shorter_tokens:
            return True
    return False


def contains_numeric_content(value: Any) -> bool:
    return bool(re.search(r"\d", str(value)))


def classify_error(field: str, prediction: Any, gold: Any, jaccard: float) -> str:
    prediction_norm = normalize_text(prediction)
    gold_norm = normalize_text(gold)
    prediction_na = is_na_like(prediction)
    gold_na = is_na_like(gold)

    if prediction_norm == gold_norm:
        return "exact_correct"
    if not gold_na and prediction_na:
        return "missed_value"
    if gold_na and not prediction_na:
        return "spurious_value"
    if is_meaningful_substring(prediction_norm, gold_norm):
        return "prediction_is_subset_of_gold"
    if is_meaningful_substring(gold_norm, prediction_norm):
        return "gold_is_subset_of_prediction"
    if (
        field == "number_of_people_affected"
        and contains_numeric_content(prediction)
        and contains_numeric_content(gold)
    ):
        return "numeric_mismatch"
    if jaccard > 0:
        return "partial_token_overlap"
    return "completely_different"


def literal_occurrence_count(article_text: Any, value: Any) -> int:
    value_text = str(value).strip()
    if not value_text or is_na_like(value_text):
        return 0
    return str(article_text).lower().count(value_text.lower())


def context_window(article_text: Any, value: Any, radius: int = 150) -> str:
    value_text = str(value).strip()
    if not value_text or is_na_like(value_text):
        return ""

    article = str(article_text)
    index = article.lower().find(value_text.lower())
    if index < 0:
        return ""

    start = max(index - radius, 0)
    end = min(index + len(value_text) + radius, len(article))
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(article) else ""
    return prefix + article[start:end].replace("\n", " ").strip() + suffix


def build_all_field_comparisons(predictions: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    prediction_docids = set(predictions[ID_COL])
    gold_docids = set(gold[ID_COL])
    if prediction_docids != gold_docids:
        missing = sorted(gold_docids - prediction_docids)[:10]
        extra = sorted(prediction_docids - gold_docids)[:10]
        raise ValueError(f"DEV docid coverage mismatch. Missing predictions={missing}, extra predictions={extra}")

    predictions_by_docid = predictions.set_index(ID_COL, drop=False)
    gold_by_docid = gold.set_index(ID_COL, drop=False)

    rows = []
    for docid in sorted(gold_docids):
        article_text = gold_by_docid.loc[docid, "text"]
        for field in EVAL_FIELDS:
            prediction_value = predictions_by_docid.loc[docid, field]
            gold_value = gold_by_docid.loc[docid, field]
            exact_correct = normalize_text(prediction_value) == normalize_text(gold_value)
            jaccard = token_jaccard(prediction_value, gold_value)
            error_category = classify_error(field, prediction_value, gold_value, jaccard)

            gold_count = literal_occurrence_count(article_text, gold_value)
            prediction_count = literal_occurrence_count(article_text, prediction_value)
            rows.append(
                {
                    "docid": docid,
                    "field": field,
                    "prediction": prediction_value,
                    "gold": gold_value,
                    "exact_correct": exact_correct,
                    "error_category": error_category,
                    "gold_is_NA_like": is_na_like(gold_value),
                    "prediction_is_NA_like": is_na_like(prediction_value),
                    "gold_appears_in_article": gold_count > 0,
                    "prediction_appears_in_article": prediction_count > 0,
                    "gold_occurrence_count": gold_count,
                    "prediction_occurrence_count": prediction_count,
                    "gold_word_count": word_count(gold_value),
                    "prediction_word_count": word_count(prediction_value),
                    "gold_character_length": len(str(gold_value)),
                    "prediction_character_length": len(str(prediction_value)),
                    "token_jaccard": jaccard,
                    "gold_context": "" if exact_correct else context_window(article_text, gold_value),
                    "prediction_context": "" if exact_correct else context_window(article_text, prediction_value),
                }
            )

    comparisons = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if len(comparisons) != EXPECTED_DOCID_FIELD_PAIRS:
        raise ValueError(
            f"Built {len(comparisons)} docid-field comparisons; expected {EXPECTED_DOCID_FIELD_PAIRS}."
        )
    return comparisons


def build_error_summary_by_field(comparisons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in EVAL_FIELDS:
        field_rows = comparisons[comparisons["field"] == field]
        wrong_rows = field_rows[~field_rows["exact_correct"]]
        row = {
            "field": field,
            "total_examples": int(len(field_rows)),
            "exact_correct_count": int(field_rows["exact_correct"].sum()),
            "incorrect_count": int(len(wrong_rows)),
            "exact_accuracy": float(field_rows["exact_correct"].mean()),
        }
        for category in ERROR_CATEGORIES:
            if category == "exact_correct":
                continue
            row[f"{category}_count"] = int((field_rows["error_category"] == category).sum())
        row["gold_appears_in_article_when_wrong_count"] = int(wrong_rows["gold_appears_in_article"].sum())
        row["prediction_appears_in_article_when_wrong_count"] = int(
            wrong_rows["prediction_appears_in_article"].sum()
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_error_category_by_field(comparisons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    incorrect = comparisons[~comparisons["exact_correct"]]
    for field in EVAL_FIELDS:
        field_errors = incorrect[incorrect["field"] == field]
        denominator = len(field_errors)
        for category in ERROR_CATEGORIES:
            if category == "exact_correct":
                continue
            count = int((field_errors["error_category"] == category).sum())
            rows.append(
                {
                    "field": field,
                    "error_category": category,
                    "count": count,
                    "percentage_of_field_errors": count / denominator if denominator else 0.0,
                }
            )
    return pd.DataFrame(rows)


def build_article_grounding_summary_by_field(comparisons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    incorrect = comparisons[~comparisons["exact_correct"]]
    for field in EVAL_FIELDS:
        field_errors = incorrect[incorrect["field"] == field]
        count = len(field_errors)
        gold_appears = int(field_errors["gold_appears_in_article"].sum()) if count else 0
        prediction_appears = int(field_errors["prediction_appears_in_article"].sum()) if count else 0
        both_appear = int(
            (field_errors["gold_appears_in_article"] & field_errors["prediction_appears_in_article"]).sum()
        ) if count else 0
        neither_appear = int(
            (~field_errors["gold_appears_in_article"] & ~field_errors["prediction_appears_in_article"]).sum()
        ) if count else 0
        rows.append(
            {
                "field": field,
                "incorrect_count": int(count),
                "gold_appears_in_article_count": gold_appears,
                "gold_appears_in_article_rate": gold_appears / count if count else 0.0,
                "prediction_appears_in_article_count": prediction_appears,
                "prediction_appears_in_article_rate": prediction_appears / count if count else 0.0,
                "both_appear_count": both_appear,
                "neither_appear_count": neither_appear,
            }
        )
    return pd.DataFrame(rows)


def build_representative_errors(comparisons: pd.DataFrame) -> pd.DataFrame:
    incorrect = comparisons[~comparisons["exact_correct"]].copy()
    if incorrect.empty:
        return incorrect
    return (
        incorrect.sort_values(["field", "error_category", "docid"])
        .groupby(["field", "error_category"], as_index=False, group_keys=False)
        .head(5)
        .reset_index(drop=True)
    )


def build_run_summary(
    comparisons: pd.DataFrame,
    error_summary_by_field: pd.DataFrame,
    weakest_fields: pd.DataFrame,
    error_category_by_field: pd.DataFrame,
) -> dict[str, Any]:
    incorrect = comparisons[~comparisons["exact_correct"]]
    total_exact_correct = int(comparisons["exact_correct"].sum())
    total_incorrect = int(len(incorrect))
    category_totals = {
        category: int((comparisons["error_category"] == category).sum())
        for category in ERROR_CATEGORIES
    }
    wrong_gold_appears = int(incorrect["gold_appears_in_article"].sum()) if total_incorrect else 0
    wrong_prediction_appears = int(incorrect["prediction_appears_in_article"].sum()) if total_incorrect else 0

    top_error_categories = (
        pd.Series({category: count for category, count in category_totals.items() if category != "exact_correct"})
        .sort_values(ascending=False)
        .head(3)
    )
    top_by_field = {}
    for field in EVAL_FIELDS:
        field_errors = error_category_by_field[error_category_by_field["field"] == field]
        if field_errors.empty:
            top_by_field[field] = None
        else:
            top_row = field_errors.sort_values(["count", "error_category"], ascending=[False, True]).iloc[0]
            top_by_field[field] = {
                "error_category": top_row["error_category"],
                "count": int(top_row["count"]),
                "percentage_of_field_errors": float(top_row["percentage_of_field_errors"]),
            }

    return {
        "total_dev_docids": EXPECTED_DEV_DOCIDS,
        "total_docid_field_pairs": int(len(comparisons)),
        "total_exact_correct": total_exact_correct,
        "total_incorrect": total_incorrect,
        "overall_pair_accuracy": total_exact_correct / len(comparisons) if len(comparisons) else 0.0,
        "per_field_exact_accuracy": {
            row["field"]: float(row["exact_accuracy"])
            for _, row in error_summary_by_field.iterrows()
        },
        "error_category_totals": category_totals,
        "weakest_fields_ranked": weakest_fields[["field", "exact_accuracy", "incorrect_count"]].to_dict("records"),
        "wrong_cases_gold_appears_in_article_count": wrong_gold_appears,
        "wrong_cases_gold_appears_in_article_rate": (
            wrong_gold_appears / total_incorrect if total_incorrect else 0.0
        ),
        "wrong_cases_prediction_appears_in_article_count": wrong_prediction_appears,
        "wrong_cases_prediction_appears_in_article_rate": (
            wrong_prediction_appears / total_incorrect if total_incorrect else 0.0
        ),
        "top_3_error_categories_overall": [
            {"error_category": category, "count": int(count)}
            for category, count in top_error_categories.items()
        ],
        "top_error_category_for_each_field": top_by_field,
        "input_prediction_file": str(LLAMA_DEV_PREDICTIONS),
        "input_dev_gold_file": str(DEV_CHAT_JSONL),
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    if len(EVAL_FIELDS) != EXPECTED_FIELD_COUNT:
        raise ValueError(f"EVAL_FIELDS has {len(EVAL_FIELDS)} fields; expected {EXPECTED_FIELD_COUNT}.")

    require_existing_inputs()
    predictions = load_llama_predictions()
    gold = load_dev_gold_and_articles()
    comparisons = build_all_field_comparisons(predictions, gold)
    incorrect = comparisons[~comparisons["exact_correct"]].copy()
    error_summary_by_field = build_error_summary_by_field(comparisons)
    error_category_by_field = build_error_category_by_field(comparisons)
    article_grounding_summary = build_article_grounding_summary_by_field(comparisons)
    weakest_fields = error_summary_by_field.sort_values(
        ["exact_accuracy", "incorrect_count", "field"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    representative_errors = build_representative_errors(comparisons)
    run_summary = build_run_summary(
        comparisons,
        error_summary_by_field,
        weakest_fields,
        error_category_by_field,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparisons.to_csv(OUTPUT_DIR / "all_field_comparisons.csv", index=False, encoding="utf-8")
    incorrect.to_csv(OUTPUT_DIR / "incorrect_examples.csv", index=False, encoding="utf-8")
    error_summary_by_field.to_csv(OUTPUT_DIR / "error_summary_by_field.csv", index=False, encoding="utf-8")
    error_category_by_field.to_csv(OUTPUT_DIR / "error_category_by_field.csv", index=False, encoding="utf-8")
    article_grounding_summary.to_csv(
        OUTPUT_DIR / "article_grounding_summary_by_field.csv",
        index=False,
        encoding="utf-8",
    )
    weakest_fields.to_csv(OUTPUT_DIR / "weakest_fields.csv", index=False, encoding="utf-8")
    representative_errors.to_csv(OUTPUT_DIR / "representative_errors.csv", index=False, encoding="utf-8")
    write_json(OUTPUT_DIR / "run_summary.json", run_summary)

    print("LLaMA DEV error analysis completed.")
    print(f"Total DEV docids: {EXPECTED_DEV_DOCIDS}")
    print(f"Total docid-field pairs: {len(comparisons)}")
    print(f"Total incorrect: {len(incorrect)}")
    print(f"Overall pair accuracy: {run_summary['overall_pair_accuracy']}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
