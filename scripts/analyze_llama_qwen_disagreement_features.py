"""
Analyze features for every LLaMA-Qwen field-level disagreement.

This is CPU-only post-processing. It reads existing predictions, verifier
decisions, thresholds, and validation gold data. It does not train models or
run inference.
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

from src.data_loader import load_processed_data  # noqa: E402
from src.evaluate import EVAL_FIELDS, normalize_text, value_to_string  # noqa: E402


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
    "disagreement_feature_analysis"
)

ID_COL = "docid"
GLOBAL_MARGIN_BEST_THRESHOLD = 2.5
MARGIN_BUCKETS = [
    "margin < 0",
    "0 <= margin < 1",
    "1 <= margin < 2",
    "2 <= margin < 3",
    "3 <= margin < 4",
    "4 <= margin < 5",
    "margin >= 5",
]
DISAGREEMENT_TYPES = [
    "qwen_correct_llama_wrong",
    "llama_correct_qwen_wrong",
    "both_wrong",
    "both_correct_different",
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


def check_docid_coverage(gold_df: pd.DataFrame, llama_df: pd.DataFrame, qwen_df: pd.DataFrame) -> None:
    gold_docids = set(gold_df[ID_COL])
    messages = []

    for name, df in [("LLaMA predictions", llama_df), ("Qwen predictions", qwen_df)]:
        missing = sorted(gold_docids - set(df[ID_COL]))
        if missing:
            messages.append(f"{name} missing gold docids: {missing[:10]} count={len(missing)}")

    if messages:
        raise ValueError("\n".join(messages))


def expected_disagreement_keys(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
) -> set[tuple[str, str]]:
    llama_by_docid = llama_df.set_index(ID_COL, drop=False)
    qwen_by_docid = qwen_df.set_index(ID_COL, drop=False)
    keys = set()

    for _, gold_row in gold_df.iterrows():
        docid = gold_row[ID_COL]
        for field in EVAL_FIELDS:
            if normalize_text(llama_by_docid.loc[docid, field]) != normalize_text(qwen_by_docid.loc[docid, field]):
                keys.add((docid, field))

    return keys


def check_verifier_covers_disagreements(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
) -> None:
    expected_keys = expected_disagreement_keys(gold_df, llama_df, qwen_df)
    verifier_keys = set(zip(verifier_df[ID_COL], verifier_df["field"]))

    missing_verifier_keys = sorted(expected_keys - verifier_keys)
    extra_verifier_keys = sorted(verifier_keys - expected_keys)
    if missing_verifier_keys or extra_verifier_keys:
        raise ValueError(
            "Verifier decisions do not exactly cover LLaMA-Qwen disagreement fields.\n"
            f"Missing verifier rows: {missing_verifier_keys[:10]} count={len(missing_verifier_keys)}\n"
            f"Extra verifier rows: {extra_verifier_keys[:10]} count={len(extra_verifier_keys)}"
        )


def is_na_value(value: Any) -> bool:
    return normalize_text(value) == ""


def simple_len_tokens(value: Any) -> int:
    normalized = normalize_text(value)
    if normalized == "":
        return 0
    return len(normalized.split())


def normalized_whitespace_lower(value: Any) -> str:
    text = value_to_string(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def value_in_text(value: Any, text: Any) -> bool:
    if is_na_value(value):
        return False
    value_text = normalized_whitespace_lower(value)
    article_text = normalized_whitespace_lower(text)
    if value_text == "":
        return False
    return value_text in article_text


def classify_disagreement(llama_correct: bool, qwen_correct: bool) -> str:
    if qwen_correct and not llama_correct:
        return "qwen_correct_llama_wrong"
    if llama_correct and not qwen_correct:
        return "llama_correct_qwen_wrong"
    if llama_correct and qwen_correct:
        return "both_correct_different"
    return "both_wrong"


def build_disagreement_features(
    gold_df: pd.DataFrame,
    llama_df: pd.DataFrame,
    qwen_df: pd.DataFrame,
    verifier_df: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    gold_by_docid = gold_df.set_index(ID_COL, drop=False)
    llama_by_docid = llama_df.set_index(ID_COL, drop=False)
    qwen_by_docid = qwen_df.set_index(ID_COL, drop=False)

    rows = []
    for _, verifier_row in verifier_df.iterrows():
        docid = verifier_row[ID_COL]
        field = verifier_row["field"]

        gold_value = gold_by_docid.loc[docid, field]
        llama_value = llama_by_docid.loc[docid, field]
        qwen_value = qwen_by_docid.loc[docid, field]
        text = gold_by_docid.loc[docid, "text"]

        gold_norm = normalize_text(gold_value)
        llama_norm = normalize_text(llama_value)
        qwen_norm = normalize_text(qwen_value)
        llama_correct = llama_norm == gold_norm
        qwen_correct = qwen_norm == gold_norm

        qwen_value_is_na = is_na_value(qwen_value)
        llama_value_is_na = is_na_value(llama_value)
        gold_value_is_na = is_na_value(gold_value)

        llama_len_chars = len(value_to_string(llama_value))
        qwen_len_chars = len(value_to_string(qwen_value))
        gold_len_chars = len(value_to_string(gold_value))

        llama_value_in_text = value_in_text(llama_value, text)
        qwen_value_in_text = value_in_text(qwen_value, text)
        gold_value_in_text = value_in_text(gold_value, text)

        margin = float(verifier_row["margin"])
        per_field_threshold = float(thresholds[field])

        rows.append(
            {
                "docid": docid,
                "field": field,
                "gold_value": gold_value,
                "llama_value": llama_value,
                "qwen_value": qwen_value,
                "llama_correct": llama_correct,
                "qwen_correct": qwen_correct,
                "disagreement_type": classify_disagreement(llama_correct, qwen_correct),
                "llama_label_logprob": float(verifier_row["llama_label_logprob"]),
                "qwen_label_logprob": float(verifier_row["qwen_label_logprob"]),
                "margin": margin,
                "per_field_threshold": per_field_threshold,
                "selected_by_global_margin_best": margin >= GLOBAL_MARGIN_BEST_THRESHOLD,
                "selected_by_per_field_margin": margin >= per_field_threshold,
                "qwen_value_is_na": qwen_value_is_na,
                "llama_value_is_na": llama_value_is_na,
                "gold_value_is_na": gold_value_is_na,
                "qwen_overextracts_na": gold_value_is_na and llama_correct and not qwen_value_is_na,
                "llama_overextracts_na": gold_value_is_na and qwen_correct and not llama_value_is_na,
                "llama_len_chars": llama_len_chars,
                "qwen_len_chars": qwen_len_chars,
                "gold_len_chars": gold_len_chars,
                "llama_len_tokens_simple": simple_len_tokens(llama_value),
                "qwen_len_tokens_simple": simple_len_tokens(qwen_value),
                "gold_len_tokens_simple": simple_len_tokens(gold_value),
                "qwen_longer_than_llama": qwen_len_chars > llama_len_chars,
                "qwen_shorter_than_llama": qwen_len_chars < llama_len_chars,
                "llama_value_in_text": llama_value_in_text,
                "qwen_value_in_text": qwen_value_in_text,
                "gold_value_in_text": gold_value_in_text,
                "qwen_exact_text_span_advantage": qwen_value_in_text and not llama_value_in_text,
                "llama_exact_text_span_advantage": llama_value_in_text and not qwen_value_in_text,
                "both_values_in_text": qwen_value_in_text and llama_value_in_text,
                "neither_value_in_text": not qwen_value_in_text and not llama_value_in_text,
                "text": text,
            }
        )

    return pd.DataFrame(rows)


def count_bool(df: pd.DataFrame, column: str) -> int:
    if df.empty:
        return 0
    return int(df[column].sum())


def count_type(df: pd.DataFrame, disagreement_type: str) -> int:
    if df.empty:
        return 0
    return int((df["disagreement_type"] == disagreement_type).sum())


def summarize_group(group: pd.DataFrame, key_name: str, key_value: str) -> dict[str, Any]:
    return {
        key_name: key_value,
        "count": int(len(group)),
        "mean_margin": float(group["margin"].mean()) if not group.empty else 0.0,
        "median_margin": float(group["margin"].median()) if not group.empty else 0.0,
        "mean_llama_label_logprob": float(group["llama_label_logprob"].mean()) if not group.empty else 0.0,
        "mean_qwen_label_logprob": float(group["qwen_label_logprob"].mean()) if not group.empty else 0.0,
        "mean_llama_len_chars": float(group["llama_len_chars"].mean()) if not group.empty else 0.0,
        "mean_qwen_len_chars": float(group["qwen_len_chars"].mean()) if not group.empty else 0.0,
        "qwen_value_is_na_count": count_bool(group, "qwen_value_is_na"),
        "llama_value_is_na_count": count_bool(group, "llama_value_is_na"),
        "gold_value_is_na_count": count_bool(group, "gold_value_is_na"),
        "qwen_overextracts_na_count": count_bool(group, "qwen_overextracts_na"),
        "llama_overextracts_na_count": count_bool(group, "llama_overextracts_na"),
        "qwen_value_in_text_count": count_bool(group, "qwen_value_in_text"),
        "llama_value_in_text_count": count_bool(group, "llama_value_in_text"),
        "qwen_exact_text_span_advantage_count": count_bool(group, "qwen_exact_text_span_advantage"),
        "llama_exact_text_span_advantage_count": count_bool(group, "llama_exact_text_span_advantage"),
        "selected_by_global_margin_best_count": count_bool(group, "selected_by_global_margin_best"),
        "selected_by_per_field_margin_count": count_bool(group, "selected_by_per_field_margin"),
    }


def build_disagreement_type_summary(features_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for disagreement_type in DISAGREEMENT_TYPES:
        group = features_df[features_df["disagreement_type"] == disagreement_type]
        rows.append(summarize_group(group, "disagreement_type", disagreement_type))
    return pd.DataFrame(rows)


def build_field_disagreement_summary(features_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in EVAL_FIELDS:
        group = features_df[features_df["field"] == field]
        rows.append(
            {
                "field": field,
                "total_disagreements": int(len(group)),
                "qwen_correct_llama_wrong_count": count_type(group, "qwen_correct_llama_wrong"),
                "llama_correct_qwen_wrong_count": count_type(group, "llama_correct_qwen_wrong"),
                "both_wrong_count": count_type(group, "both_wrong"),
                "both_correct_different_count": count_type(group, "both_correct_different"),
                "mean_margin": float(group["margin"].mean()) if not group.empty else 0.0,
                "median_margin": float(group["margin"].median()) if not group.empty else 0.0,
                "qwen_overextracts_na_count": count_bool(group, "qwen_overextracts_na"),
                "llama_overextracts_na_count": count_bool(group, "llama_overextracts_na"),
                "qwen_value_in_text_count": count_bool(group, "qwen_value_in_text"),
                "llama_value_in_text_count": count_bool(group, "llama_value_in_text"),
                "qwen_exact_text_span_advantage_count": count_bool(group, "qwen_exact_text_span_advantage"),
                "llama_exact_text_span_advantage_count": count_bool(group, "llama_exact_text_span_advantage"),
                "selected_by_global_margin_best_count": count_bool(group, "selected_by_global_margin_best"),
                "selected_by_per_field_margin_count": count_bool(group, "selected_by_per_field_margin"),
            }
        )
    return pd.DataFrame(rows)


def margin_bucket(margin: float) -> str:
    if margin < 0:
        return "margin < 0"
    if margin < 1:
        return "0 <= margin < 1"
    if margin < 2:
        return "1 <= margin < 2"
    if margin < 3:
        return "2 <= margin < 3"
    if margin < 4:
        return "3 <= margin < 4"
    if margin < 5:
        return "4 <= margin < 5"
    return "margin >= 5"


def build_margin_bucket_summary(features_df: pd.DataFrame) -> pd.DataFrame:
    working = features_df.copy()
    working["margin_bucket"] = working["margin"].apply(margin_bucket)
    rows = []

    for bucket in MARGIN_BUCKETS:
        group = working[working["margin_bucket"] == bucket]
        count = int(len(group))
        qwen_correct = count_type(group, "qwen_correct_llama_wrong")
        llama_correct = count_type(group, "llama_correct_qwen_wrong")
        both_wrong = count_type(group, "both_wrong")
        rows.append(
            {
                "margin_bucket": bucket,
                "count": count,
                "qwen_correct_llama_wrong_count": qwen_correct,
                "llama_correct_qwen_wrong_count": llama_correct,
                "both_wrong_count": both_wrong,
                "qwen_correct_rate": qwen_correct / count if count else 0.0,
                "llama_correct_rate": llama_correct / count if count else 0.0,
                "both_wrong_rate": both_wrong / count if count else 0.0,
            }
        )

    return pd.DataFrame(rows)


def build_na_failure_outputs(features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    qwen_by_field_rows = []
    llama_by_field_rows = []

    for field in EVAL_FIELDS:
        group = features_df[features_df["field"] == field]
        qwen_by_field_rows.append(
            {
                "field": field,
                "qwen_overextracts_na_count": count_bool(group, "qwen_overextracts_na"),
            }
        )
        llama_by_field_rows.append(
            {
                "field": field,
                "llama_overextracts_na_count": count_bool(group, "llama_overextracts_na"),
            }
        )

    qwen_by_field = pd.DataFrame(qwen_by_field_rows)
    llama_by_field = pd.DataFrame(llama_by_field_rows)

    summary = pd.DataFrame(
        [
            {
                "total_disagreements": int(len(features_df)),
                "gold_na_count": count_bool(features_df, "gold_value_is_na"),
                "qwen_overextracts_na_count": count_bool(features_df, "qwen_overextracts_na"),
                "llama_overextracts_na_count": count_bool(features_df, "llama_overextracts_na"),
                "qwen_overextracts_na_by_field": json.dumps(
                    dict(zip(qwen_by_field["field"], qwen_by_field["qwen_overextracts_na_count"])),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "llama_overextracts_na_by_field": json.dumps(
                    dict(zip(llama_by_field["field"], llama_by_field["llama_overextracts_na_count"])),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        ]
    )
    return summary, qwen_by_field, llama_by_field


def build_text_span_advantage_summary(features_df: pd.DataFrame) -> pd.DataFrame:
    qwen_advantage = features_df["qwen_exact_text_span_advantage"]
    llama_advantage = features_df["llama_exact_text_span_advantage"]
    qwen_advantage_count = int(qwen_advantage.sum())
    llama_advantage_count = int(llama_advantage.sum())
    qwen_advantage_correct = int((qwen_advantage & features_df["qwen_correct"]).sum())
    llama_advantage_correct = int((llama_advantage & features_df["llama_correct"]).sum())

    return pd.DataFrame(
        [
            {
                "total_disagreements": int(len(features_df)),
                "qwen_exact_text_span_advantage_count": qwen_advantage_count,
                "llama_exact_text_span_advantage_count": llama_advantage_count,
                "qwen_exact_text_span_advantage_and_qwen_correct_count": qwen_advantage_correct,
                "llama_exact_text_span_advantage_and_llama_correct_count": llama_advantage_correct,
                "qwen_text_span_advantage_precision": (
                    qwen_advantage_correct / qwen_advantage_count if qwen_advantage_count else 0.0
                ),
                "llama_text_span_advantage_precision": (
                    llama_advantage_correct / llama_advantage_count if llama_advantage_count else 0.0
                ),
            }
        ]
    )


def make_json_safe(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {key: make_json_safe(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]


def build_key_findings(
    disagreement_type_summary: pd.DataFrame,
    features_df: pd.DataFrame,
    text_span_summary: pd.DataFrame,
) -> list[str]:
    findings = []
    by_type = disagreement_type_summary.set_index("disagreement_type", drop=False)
    qwen_mean_margin = float(by_type.loc["qwen_correct_llama_wrong", "mean_margin"])
    llama_mean_margin = float(by_type.loc["llama_correct_qwen_wrong", "mean_margin"])

    if qwen_mean_margin > llama_mean_margin:
        findings.append(
            "Mean verifier margin is higher for Qwen-correct/LLaMA-wrong disagreements than for "
            "LLaMA-correct/Qwen-wrong disagreements."
        )
    elif qwen_mean_margin < llama_mean_margin:
        findings.append(
            "Mean verifier margin is lower for Qwen-correct/LLaMA-wrong disagreements than for "
            "LLaMA-correct/Qwen-wrong disagreements."
        )
    else:
        findings.append(
            "Mean verifier margin is the same for Qwen-correct/LLaMA-wrong and "
            "LLaMA-correct/Qwen-wrong disagreements."
        )

    qwen_overextracts_na_count = count_bool(features_df, "qwen_overextracts_na")
    if qwen_overextracts_na_count > 0:
        findings.append(f"Qwen over-extracts non-empty values for gold N/A cases {qwen_overextracts_na_count} times.")
    else:
        findings.append("Qwen over-extraction on gold N/A cases was not observed in disagreement rows.")

    text_span = text_span_summary.iloc[0]
    qwen_precision = float(text_span["qwen_text_span_advantage_precision"])
    llama_precision = float(text_span["llama_text_span_advantage_precision"])
    findings.append(
        "Exact text-span advantage precision: "
        f"Qwen={qwen_precision:.4f}, LLaMA={llama_precision:.4f}."
    )

    return findings


def build_run_summary(
    features_df: pd.DataFrame,
    field_summary: pd.DataFrame,
    margin_bucket_summary: pd.DataFrame,
    text_span_summary: pd.DataFrame,
    key_findings: list[str],
) -> dict[str, Any]:
    return {
        "total_disagreements": int(len(features_df)),
        "disagreement_type_counts": {
            disagreement_type: count_type(features_df, disagreement_type)
            for disagreement_type in DISAGREEMENT_TYPES
        },
        "field_disagreement_counts": {
            row["field"]: int(row["total_disagreements"])
            for _, row in field_summary.iterrows()
        },
        "margin_bucket_counts": {
            row["margin_bucket"]: int(row["count"])
            for _, row in margin_bucket_summary.iterrows()
        },
        "qwen_overextracts_na_count": count_bool(features_df, "qwen_overextracts_na"),
        "llama_overextracts_na_count": count_bool(features_df, "llama_overextracts_na"),
        "qwen_exact_text_span_advantage_count": count_bool(features_df, "qwen_exact_text_span_advantage"),
        "llama_exact_text_span_advantage_count": count_bool(features_df, "llama_exact_text_span_advantage"),
        "selected_by_global_margin_best_count": count_bool(features_df, "selected_by_global_margin_best"),
        "selected_by_per_field_margin_count": count_bool(features_df, "selected_by_per_field_margin"),
        "text_span_advantage_summary": {
            key: make_json_safe(value)
            for key, value in text_span_summary.iloc[0].to_dict().items()
        },
        "key_findings_auto_generated": key_findings,
    }


def save_outputs(
    features_df: pd.DataFrame,
    disagreement_type_summary: pd.DataFrame,
    field_summary: pd.DataFrame,
    margin_bucket_summary: pd.DataFrame,
    na_failure_summary: pd.DataFrame,
    qwen_overextracts_na_by_field: pd.DataFrame,
    llama_overextracts_na_by_field: pd.DataFrame,
    text_span_summary: pd.DataFrame,
    run_summary: dict[str, Any],
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    features_df.to_csv(OUTPUT_DIR / "disagreement_features.csv", index=False, encoding="utf-8")
    disagreement_type_summary.to_csv(
        OUTPUT_DIR / "disagreement_type_summary.csv",
        index=False,
        encoding="utf-8",
    )
    field_summary.to_csv(OUTPUT_DIR / "field_disagreement_summary.csv", index=False, encoding="utf-8")
    margin_bucket_summary.to_csv(OUTPUT_DIR / "margin_bucket_summary.csv", index=False, encoding="utf-8")
    na_failure_summary.to_csv(OUTPUT_DIR / "na_failure_summary.csv", index=False, encoding="utf-8")
    qwen_overextracts_na_by_field.to_csv(
        OUTPUT_DIR / "qwen_overextracts_na_by_field.csv",
        index=False,
        encoding="utf-8",
    )
    llama_overextracts_na_by_field.to_csv(
        OUTPUT_DIR / "llama_overextracts_na_by_field.csv",
        index=False,
        encoding="utf-8",
    )
    text_span_summary.to_csv(OUTPUT_DIR / "text_span_advantage_summary.csv", index=False, encoding="utf-8")

    with (OUTPUT_DIR / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def print_outputs(
    features_df: pd.DataFrame,
    field_summary: pd.DataFrame,
    margin_bucket_summary: pd.DataFrame,
    na_failure_summary: pd.DataFrame,
    text_span_summary: pd.DataFrame,
) -> None:
    print(f"Total disagreements: {len(features_df)}")
    print("")
    print("Disagreement type counts:")
    print(features_df["disagreement_type"].value_counts().to_string())
    print("")
    print("Field summary:")
    print(field_summary.to_string(index=False))
    print("")
    print("Margin bucket summary:")
    print(margin_bucket_summary.to_string(index=False))
    print("")
    print("N/A failure counts:")
    print(na_failure_summary.to_string(index=False))
    print("")
    print("Text-span advantage summary:")
    print(text_span_summary.to_string(index=False))


def main() -> None:
    try:
        llama_path = resolve_llama_predictions_path()
        qwen_path = resolve_existing_path(QWEN_PREDICTIONS)
        verifier_path = resolve_existing_path(VERIFIER_DECISIONS)
        thresholds_path = resolve_existing_path(PER_FIELD_THRESHOLDS)

        print(f"Using LLaMA predictions: {llama_path}")

        llama_df = prepare_prediction_df(read_csv(llama_path), "LLaMA predictions")
        qwen_df = prepare_prediction_df(read_csv(qwen_path), "Qwen predictions")
        verifier_df = prepare_verifier_df(read_csv(verifier_path))
        thresholds = load_thresholds(thresholds_path)

        _, validation_df, _ = load_processed_data()
        gold_df = prepare_gold_df(validation_df)

        check_docid_coverage(gold_df, llama_df, qwen_df)
        check_verifier_covers_disagreements(gold_df, llama_df, qwen_df, verifier_df)

        features_df = build_disagreement_features(
            gold_df=gold_df,
            llama_df=llama_df,
            qwen_df=qwen_df,
            verifier_df=verifier_df,
            thresholds=thresholds,
        )
        disagreement_type_summary = build_disagreement_type_summary(features_df)
        field_summary = build_field_disagreement_summary(features_df)
        margin_bucket_summary = build_margin_bucket_summary(features_df)
        (
            na_failure_summary,
            qwen_overextracts_na_by_field,
            llama_overextracts_na_by_field,
        ) = build_na_failure_outputs(features_df)
        text_span_summary = build_text_span_advantage_summary(features_df)
        key_findings = build_key_findings(disagreement_type_summary, features_df, text_span_summary)
        run_summary = build_run_summary(
            features_df=features_df,
            field_summary=field_summary,
            margin_bucket_summary=margin_bucket_summary,
            text_span_summary=text_span_summary,
            key_findings=key_findings,
        )

        save_outputs(
            features_df=features_df,
            disagreement_type_summary=disagreement_type_summary,
            field_summary=field_summary,
            margin_bucket_summary=margin_bucket_summary,
            na_failure_summary=na_failure_summary,
            qwen_overextracts_na_by_field=qwen_overextracts_na_by_field,
            llama_overextracts_na_by_field=llama_overextracts_na_by_field,
            text_span_summary=text_span_summary,
            run_summary=run_summary,
        )

        print(f"Saved disagreement feature analysis outputs to: {OUTPUT_DIR}")
        print_outputs(
            features_df=features_df,
            field_summary=field_summary,
            margin_bucket_summary=margin_bucket_summary,
            na_failure_summary=na_failure_summary,
            text_span_summary=text_span_summary,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
