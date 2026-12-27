"""
Evaluation utilities for FORCE / SMM4H 2025 Task 5.

This file evaluates model predictions against validation labels.

Supported metrics:
- exact match per field
- exact-match precision, recall, and F1 per field
- token-level F1 / soft F1 per field
- average exact match across fields
- average exact precision, recall, and F1 across fields
- average token F1 across fields

It also contains simple JSON helpers for later LLM prompting experiments.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union
import json
import re
import unicodedata

import pandas as pd


EVAL_FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]


# Different ways a missing answer may appear.
EMPTY_VALUES = {
    "",
    "nan",
    "none",
    "null",
    "na",
    "n/a",
    "not available",
    "not applicable",
    "not mentioned",
    "not specified",
    "unknown",
    "missing",
    "-",
}


NORMALIZED_EMPTY_VALUES = {
    "",
    "nan",
    "none",
    "null",
    "na",
    "n a",
    "not available",
    "not applicable",
    "not mentioned",
    "not specified",
    "unknown",
    "missing",
}


def value_to_string(value: Any) -> str:
    """
    Convert any value into a string safely.

    This handles None, NaN, lists, dictionaries, numbers, and normal strings.
    """
    if value is None:
        return ""

    if isinstance(value, (list, tuple, set)):
        return "; ".join(value_to_string(item) for item in value)

    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value)


def normalize_text(value: Any) -> str:
    """
    Normalize text before comparing prediction and gold label.

    This reduces unfair mismatches caused by:
    - uppercase/lowercase differences
    - punctuation differences
    - extra spaces
    - simple formatting differences
    """
    text = value_to_string(value)

    # Normalize unicode characters such as fancy quotes.
    text = unicodedata.normalize("NFKC", text)

    text = text.strip().lower()

    if text in EMPTY_VALUES:
        return ""

    # Standardize common symbol.
    text = text.replace("&", " and ")

    # Remove apostrophes without splitting words.
    text = re.sub(r"[’'`]", "", text)

    # Replace punctuation and symbols with spaces.
    text = re.sub(r"[^a-z0-9]+", " ", text)

    # Collapse repeated spaces.
    text = re.sub(r"\s+", " ", text).strip()

    if text in NORMALIZED_EMPTY_VALUES:
        return ""

    return text


def tokenize(value: Any) -> list[str]:
    """
    Normalize text and split it into tokens.
    """
    normalized = normalize_text(value)

    if normalized == "":
        return []

    return normalized.split()


def exact_match(prediction: Any, gold: Any) -> float:
    """
    Exact match after normalization.

    Returns 1.0 if the prediction and gold are exactly the same.
    Otherwise returns 0.0.
    """
    return float(normalize_text(prediction) == normalize_text(gold))


def token_f1(prediction: Any, gold: Any) -> float:
    """
    Token-level F1 score between prediction and gold.

    This gives partial credit when the prediction overlaps with the gold answer.
    """
    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(gold)

    # If both are empty, the prediction is correct.
    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return 1.0

    # If only one is empty, the prediction is wrong.
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)

    overlap = pred_counter & gold_counter
    num_same = sum(overlap.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)

    return 2 * precision * recall / (precision + recall)

def jaccard_similarity(prediction: Any, gold: Any) -> float:
    """
    Token-level Jaccard similarity between prediction and gold.

    Jaccard = number of shared unique tokens / number of total unique tokens.

    This gives partial credit when the model extracts part of the correct span.
    """
    pred_tokens = set(tokenize(prediction))
    gold_tokens = set(tokenize(gold))

    # If both are empty, the prediction is correct.
    if len(pred_tokens) == 0 and len(gold_tokens) == 0:
        return 1.0

    # If only one is empty, there is no overlap.
    if len(pred_tokens) == 0 or len(gold_tokens) == 0:
        return 0.0

    intersection = pred_tokens.intersection(gold_tokens)
    union = pred_tokens.union(gold_tokens)

    return len(intersection) / len(union)

def exact_prf(predictions: Iterable[Any], golds: Iterable[Any]) -> dict:
    """
    Compute exact-match Precision, Recall, and F1 for one field.

    For each example:
    - TP: gold has value, prediction has value, and they match exactly
    - FP: prediction has value but gold is empty, or prediction is wrong
    - FN: gold has value but prediction is empty, or prediction is wrong

    A wrong non-empty prediction when gold is non-empty counts as both FP and FN.
    True negatives, where both gold and prediction are empty, are ignored.
    """
    tp = 0
    fp = 0
    fn = 0

    for pred_value, gold_value in zip(predictions, golds):
        pred_norm = normalize_text(pred_value)
        gold_norm = normalize_text(gold_value)

        pred_has_value = pred_norm != ""
        gold_has_value = gold_norm != ""

        if pred_has_value and gold_has_value and pred_norm == gold_norm:
            tp += 1

        elif pred_has_value and gold_has_value and pred_norm != gold_norm:
            fp += 1
            fn += 1

        elif pred_has_value and not gold_has_value:
            fp += 1

        elif not pred_has_value and gold_has_value:
            fn += 1

        else:
            # both empty = true negative, ignored for precision/recall/F1
            pass

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "exact_precision": precision,
        "exact_recall": recall,
        "exact_f1": f1,
    }

def _check_required_columns(
    df: pd.DataFrame,
    required_columns: Iterable[str],
    df_name: str,
) -> None:
    """
    Check that a dataframe contains required columns.
    """
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"{df_name} is missing required columns: {missing_columns}\n"
            f"Actual columns: {list(df.columns)}"
        )


def _check_no_duplicate_docids(
    df: pd.DataFrame,
    id_col: str,
    df_name: str,
) -> None:
    """
    Check that each docid appears only once.
    """
    duplicated_docids = df[df[id_col].duplicated()][id_col].unique().tolist()

    if duplicated_docids:
        raise ValueError(
            f"{df_name} contains duplicated {id_col} values.\n"
            f"Examples: {duplicated_docids[:10]}"
        )


def evaluate_predictions(
    predictions: pd.DataFrame,
    gold: pd.DataFrame,
    fields: Optional[list[str]] = None,
    id_col: str = "docid",
    require_all_gold: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate predictions against gold labels.

    Args:
        predictions:
            DataFrame containing docid and predicted fields.

        gold:
            DataFrame containing docid and gold label fields.
            Usually this is the validation dataframe.

        fields:
            Fields to evaluate. If None, uses EVAL_FIELDS.

        id_col:
            Column used to match predictions to gold labels.

        require_all_gold:
            If True, every gold docid must have a prediction.

    Returns:
        A dictionary with:
            result["per_field"] -> per-field scores as a DataFrame
            result["overall"]   -> average scores as a dictionary
    """
    fields = fields or EVAL_FIELDS
    required_columns = [id_col] + fields

    _check_required_columns(predictions, required_columns, "predictions")
    _check_required_columns(gold, required_columns, "gold")

    _check_no_duplicate_docids(predictions, id_col, "predictions")
    _check_no_duplicate_docids(gold, id_col, "gold")

    pred_eval = predictions[required_columns].copy()
    gold_eval = gold[required_columns].copy()

    # Merge by docid instead of trusting row order.
    merged = gold_eval.merge(
        pred_eval,
        on=id_col,
        how="left",
        suffixes=("_gold", "_pred"),
        indicator=True,
    )

    missing_predictions = merged[merged["_merge"] != "both"][id_col].tolist()

    if missing_predictions and require_all_gold:
        raise ValueError(
            f"There are {len(missing_predictions)} gold rows without predictions.\n"
            f"Example missing docids: {missing_predictions[:10]}"
        )

    # Only evaluate rows that have both gold and prediction.
    merged = merged[merged["_merge"] == "both"].drop(columns=["_merge"])

    prediction_docids = set(pred_eval[id_col])
    gold_docids = set(gold_eval[id_col])
    extra_prediction_docids = prediction_docids - gold_docids

    per_field_rows = []

    for field in fields:
        gold_col = f"{field}_gold"
        pred_col = f"{field}_pred"

        exact_scores = []
        token_f1_scores = []
        jaccard_scores = []

        gold_values = []
        pred_values = []

        for _, row in merged.iterrows():
            gold_value = row[gold_col]
            pred_value = row[pred_col]

            gold_values.append(gold_value)
            pred_values.append(pred_value)

            exact_scores.append(exact_match(pred_value, gold_value))
            token_f1_scores.append(token_f1(pred_value, gold_value))
            jaccard_scores.append(jaccard_similarity(pred_value, gold_value))

        prf_scores = exact_prf(pred_values, gold_values)

        per_field_rows.append(
            {
                "field": field,
                "exact_match": sum(exact_scores) / len(exact_scores),
                "exact_precision": prf_scores["exact_precision"],
                "exact_recall": prf_scores["exact_recall"],
                "exact_f1": prf_scores["exact_f1"],
                "token_f1": sum(token_f1_scores) / len(token_f1_scores),
                "jaccard_similarity": sum(jaccard_scores) / len(jaccard_scores),
                "n_examples": len(exact_scores),
                "tp": prf_scores["tp"],
                "fp": prf_scores["fp"],
                "fn": prf_scores["fn"],
            }
        )

    per_field = pd.DataFrame(per_field_rows)

    overall = {
        "n_gold_examples": len(gold_eval),
        "n_evaluated_examples": len(merged),
        "n_extra_prediction_docids": len(extra_prediction_docids),
        "average_exact_match": float(per_field["exact_match"].mean()),
        "average_exact_precision": float(per_field["exact_precision"].mean()),
        "average_exact_recall": float(per_field["exact_recall"].mean()),
        "average_exact_f1": float(per_field["exact_f1"].mean()),
        "average_token_f1": float(per_field["token_f1"].mean()),
        "average_jaccard_similarity": float(per_field["jaccard_similarity"].mean()),
    }

    return {
        "per_field": per_field,
        "overall": overall,
    }


def evaluate_prediction_file(
    prediction_csv_path: Union[str, Path],
    gold_csv_path: Union[str, Path],
    fields: Optional[list[str]] = None,
    id_col: str = "docid",
) -> Dict[str, Any]:
    """
    Evaluate a prediction CSV file against a gold CSV file.
    """
    prediction_csv_path = Path(prediction_csv_path)
    gold_csv_path = Path(gold_csv_path)

    predictions = pd.read_csv(prediction_csv_path, dtype=str, keep_default_na=False)
    gold = pd.read_csv(gold_csv_path, dtype=str, keep_default_na=False)

    return evaluate_predictions(
        predictions=predictions,
        gold=gold,
        fields=fields,
        id_col=id_col,
    )


def extract_json_substring(text: Any) -> Optional[str]:
    """
    Extract the first JSON-looking object from a string.

    Useful later because LLMs may return text like:
        Here is the answer:
        {"organization": "ABC", "product": "milk"}
    """
    text = value_to_string(text)

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return None

    return text[start : end + 1]


def parse_json_safely(text: Any) -> Optional[dict]:
    """
    Try to parse a JSON object from text.

    Returns a dictionary if successful.
    Returns None if parsing fails.
    """
    if isinstance(text, dict):
        return text

    json_substring = extract_json_substring(text)

    if json_substring is None:
        return None

    try:
        parsed = json.loads(json_substring)
    except json.JSONDecodeError:
        return None

    if not isinstance(parsed, dict):
        return None

    return parsed


def is_valid_json_object(text: Any) -> bool:
    """
    Check whether text contains a valid JSON object.
    """
    return parse_json_safely(text) is not None


def json_to_prediction_row(
    docid: Any,
    json_text: Any,
    fields: Optional[list[str]] = None,
) -> dict:
    """
    Convert one LLM JSON output into one prediction row.

    This will be useful later in notebooks/02_baseline_prompting.ipynb.
    """
    fields = fields or EVAL_FIELDS
    parsed = parse_json_safely(json_text)

    row = {
        "docid": value_to_string(docid),
    }

    for field in fields:
        if parsed is None:
            row[field] = ""
        else:
            row[field] = value_to_string(parsed.get(field, ""))

    return row