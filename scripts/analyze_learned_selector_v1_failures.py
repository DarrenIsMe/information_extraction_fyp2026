#!/usr/bin/env python
"""
Failure analysis for learned selector V1.

This script is analysis-only. It does not retrain, retune, change thresholds,
modify selector outputs, or alter any prediction/evaluation files.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import EVAL_FIELDS, normalize_text
from train_and_evaluate_learned_override_selector_v1 import (
    FEATURE_COLUMNS as V1_FEATURE_COLUMNS,
    build_features as build_v1_features,
    load_validation_gold_and_articles,
)


ID_COL = "docid"
EXPECTED_VALIDATION_DOCIDS = 357
EXPECTED_FIELDS = len(EVAL_FIELDS)
EXPECTED_DECISION_ROWS = EXPECTED_VALIDATION_DOCIDS * EXPECTED_FIELDS
EXPECTED_QM_VS_LLAMA_CASES = 140

LEARNED_SELECTOR_DIR = PROJECT_ROOT / "outputs/lora_model_comparison/llama_qwen_mistral_learned_selector_v1"
LEARNED_DECISIONS_PATH = LEARNED_SELECTOR_DIR / "validation_selector_decisions.csv"
LEARNED_RUN_SUMMARY_PATH = LEARNED_SELECTOR_DIR / "run_summary.json"

MAJORITY_VOTE_DIR = (
    PROJECT_ROOT / "outputs/lora_model_comparison/llama_qwen_mistral_full_validation/majority_vote"
)
MAJORITY_DECISIONS_PATH = MAJORITY_VOTE_DIR / "majority_vote_decisions.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/lora_model_comparison/llama_qwen_mistral_learned_selector_v1_failure_analysis"
)

FEATURE_COLUMNS = V1_FEATURE_COLUMNS
NUMERIC_FEATURE_COLUMNS = [column for column in FEATURE_COLUMNS if column != "field"]

CASE_COLUMNS = [
    "docid",
    "field",
    "llama_value",
    "qwen_value",
    "mistral_value",
    "gold_value",
    "override_probability",
    "learned_predicted_override",
    "learned_selected_value",
    "learned_selected_correct",
    "majority_selected_value",
    "majority_selected_correct",
    "llama_correct",
    "qm_correct",
    "failure_category",
    *NUMERIC_FEATURE_COLUMNS,
]


def require_existing_files(paths: list[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        message = "Missing required input file(s):\n" + "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(message)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def require_columns(df: pd.DataFrame, columns: list[str], label: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}. Actual columns: {list(df.columns)}")


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n", ""}:
        return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def prepare_decisions(df: pd.DataFrame, label: str) -> pd.DataFrame:
    required = [
        ID_COL,
        "field",
        "llama_value",
        "qwen_value",
        "mistral_value",
        "agreement_pattern",
        "selected_value",
        "gold_value",
        "llama_correct",
        "qwen_correct",
        "mistral_correct",
        "selected_correct",
    ]
    require_columns(df, required, label)

    prepared = df.copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)

    duplicate_pairs = prepared.loc[prepared.duplicated([ID_COL, "field"]), [ID_COL, "field"]]
    if not duplicate_pairs.empty:
        raise ValueError(f"{label} has duplicate docid-field rows: {duplicate_pairs.head(10).to_dict('records')}")

    unique_docids = prepared[ID_COL].nunique()
    if unique_docids != EXPECTED_VALIDATION_DOCIDS:
        raise ValueError(f"{label} has {unique_docids} unique docids; expected {EXPECTED_VALIDATION_DOCIDS}.")

    fields = set(prepared["field"])
    expected_fields = set(EVAL_FIELDS)
    if fields != expected_fields:
        raise ValueError(f"{label} fields differ from EVAL_FIELDS. Missing={expected_fields - fields}, extra={fields - expected_fields}")

    if len(prepared) != EXPECTED_DECISION_ROWS:
        raise ValueError(f"{label} has {len(prepared)} decision rows; expected {EXPECTED_DECISION_ROWS}.")

    for column in ["llama_correct", "qwen_correct", "mistral_correct", "selected_correct"]:
        prepared[column] = prepared[column].map(parse_bool)

    return prepared


def check_alignment(learned: pd.DataFrame, majority: pd.DataFrame) -> None:
    learned_pairs = set(zip(learned[ID_COL], learned["field"]))
    majority_pairs = set(zip(majority[ID_COL], majority["field"]))
    if learned_pairs != majority_pairs:
        missing = sorted(learned_pairs - majority_pairs)[:10]
        extra = sorted(majority_pairs - learned_pairs)[:10]
        raise ValueError(f"Learned and majority docid-field rows do not match. missing={missing}, extra={extra}")

    merged = learned.merge(
        majority,
        on=[ID_COL, "field"],
        suffixes=("_learned", "_majority"),
        how="inner",
    )
    for column in ["llama_value", "qwen_value", "mistral_value", "gold_value"]:
        learned_norm = merged[f"{column}_learned"].map(normalize_text)
        majority_norm = merged[f"{column}_majority"].map(normalize_text)
        mismatched = merged[learned_norm != majority_norm]
        if not mismatched.empty:
            examples = mismatched[[ID_COL, "field", f"{column}_learned", f"{column}_majority"]].head(10)
            raise ValueError(
                f"Candidate/gold column {column} does not correspond between learned and majority decisions. "
                f"Examples: {examples.to_dict('records')}"
            )


def outcome_group(row: pd.Series) -> str:
    qm_correct = bool(row["qm_correct"])
    llama_correct = bool(row["llama_correct"])
    if qm_correct and not llama_correct:
        return "QM_correct_LLaMA_wrong"
    if llama_correct and not qm_correct:
        return "LLaMA_correct_QM_wrong"
    return "both_wrong"


def failure_category(row: pd.Series) -> str:
    majority_correct = bool(row["majority_selected_correct"])
    learned_correct = bool(row["learned_selected_correct"])
    if majority_correct and learned_correct:
        return "majority_correct_learned_correct"
    if majority_correct and not learned_correct:
        return "majority_correct_learned_wrong"
    if not majority_correct and learned_correct:
        return "majority_wrong_learned_correct"
    return "majority_wrong_learned_wrong"


def build_case_comparison(learned: pd.DataFrame, majority: pd.DataFrame) -> pd.DataFrame:
    merged = learned.merge(
        majority,
        on=[ID_COL, "field"],
        suffixes=("_learned", "_majority"),
        how="inner",
    )

    llama_norm = merged["llama_value_learned"].map(normalize_text)
    qwen_norm = merged["qwen_value_learned"].map(normalize_text)
    mistral_norm = merged["mistral_value_learned"].map(normalize_text)
    cases = merged[(qwen_norm == mistral_norm) & (llama_norm != qwen_norm)].copy()

    if len(cases) != EXPECTED_QM_VS_LLAMA_CASES:
        raise ValueError(
            f"Found {len(cases)} Qwen+Mistral-vs-LLaMA validation cases; "
            f"expected {EXPECTED_QM_VS_LLAMA_CASES}."
        )

    majority_selected_norm = cases["selected_value_majority"].map(normalize_text)
    bad_majority_selection = cases[majority_selected_norm != cases["qwen_value_learned"].map(normalize_text)]
    if not bad_majority_selection.empty:
        raise ValueError(
            "Plain majority did not select the Qwen/Mistral value for every QM-vs-LLaMA case. "
            f"Examples: {bad_majority_selection[[ID_COL, 'field']].head(10).to_dict('records')}"
        )

    cases["override_probability"] = pd.to_numeric(cases["override_probability"], errors="coerce")
    cases["learned_predicted_override"] = cases["predicted_override"].map(parse_bool)
    cases["learned_selected_value"] = cases["selected_value_learned"]
    cases["learned_selected_correct"] = cases["selected_correct_learned"].map(parse_bool)
    cases["majority_selected_value"] = cases["selected_value_majority"]
    cases["majority_selected_correct"] = cases["selected_correct_majority"].map(parse_bool)
    cases["llama_correct"] = cases["llama_correct_learned"].map(parse_bool)
    cases["qm_correct"] = cases["qwen_correct_learned"].map(parse_bool)
    cases["failure_category"] = cases.apply(failure_category, axis=1)
    cases["outcome_group"] = cases.apply(outcome_group, axis=1)

    for source, target in [
        ("llama_value_learned", "llama_value"),
        ("qwen_value_learned", "qwen_value"),
        ("mistral_value_learned", "mistral_value"),
        ("gold_value_learned", "gold_value"),
    ]:
        cases[target] = cases[source]

    if cases["override_probability"].isna().any():
        missing = cases.loc[cases["override_probability"].isna(), [ID_COL, "field"]].head(10)
        raise ValueError(f"Missing/non-numeric override probabilities in examples: {missing.to_dict('records')}")

    return cases


def attach_v1_features(case_comparison: pd.DataFrame, validation_articles: pd.DataFrame) -> pd.DataFrame:
    require_columns(validation_articles, [ID_COL, "text"], "official validation articles")
    validation_articles = validation_articles.copy()
    validation_articles[ID_COL] = validation_articles[ID_COL].astype(str)

    unique_docids = validation_articles[ID_COL].nunique()
    if unique_docids != EXPECTED_VALIDATION_DOCIDS:
        raise ValueError(
            f"official validation articles have {unique_docids} unique docids; "
            f"expected {EXPECTED_VALIDATION_DOCIDS}."
        )
    duplicate_docids = validation_articles.loc[validation_articles[ID_COL].duplicated(), ID_COL].tolist()
    if duplicate_docids:
        raise ValueError(f"official validation articles contain duplicate docids: {duplicate_docids[:10]}")

    article_by_docid = validation_articles.set_index(ID_COL)["text"].to_dict()
    rows = []
    for _, row in case_comparison.iterrows():
        docid = str(row[ID_COL])
        if docid not in article_by_docid:
            raise ValueError(f"Missing official validation article text for docid={docid}")

        # Mirrors V1 exactly: features use field, LLaMA value, Qwen/QM value, and article text only.
        # Validation gold is not read or used here.
        features = build_v1_features(
            field=str(row["field"]),
            llama_value=row["llama_value"],
            qm_value=row["qwen_value"],
            article_text=article_by_docid[docid],
        )
        feature_row = row.to_dict()
        for feature_name in NUMERIC_FEATURE_COLUMNS:
            feature_row[feature_name] = features[feature_name]
        rows.append(feature_row)

    return pd.DataFrame(rows)


def write_case_subsets(case_comparison: pd.DataFrame) -> None:
    case_comparison[CASE_COLUMNS].to_csv(OUTPUT_DIR / "case_level_comparison.csv", index=False, encoding="utf-8")

    rejected_good = case_comparison[
        case_comparison["qm_correct"]
        & ~case_comparison["llama_correct"]
        & ~case_comparison["learned_predicted_override"]
    ]
    avoided_bad = case_comparison[
        ~case_comparison["qm_correct"]
        & case_comparison["llama_correct"]
        & ~case_comparison["learned_predicted_override"]
    ]
    bad_overrides = case_comparison[
        ~case_comparison["qm_correct"]
        & case_comparison["llama_correct"]
        & case_comparison["learned_predicted_override"]
    ]
    correct_overrides = case_comparison[
        case_comparison["qm_correct"]
        & ~case_comparison["llama_correct"]
        & case_comparison["learned_predicted_override"]
    ]

    rejected_good[CASE_COLUMNS].to_csv(
        OUTPUT_DIR / "learned_rejected_good_overrides.csv", index=False, encoding="utf-8"
    )
    avoided_bad[CASE_COLUMNS].to_csv(
        OUTPUT_DIR / "learned_avoided_bad_overrides.csv", index=False, encoding="utf-8"
    )
    bad_overrides[CASE_COLUMNS].to_csv(OUTPUT_DIR / "learned_bad_overrides.csv", index=False, encoding="utf-8")
    correct_overrides[CASE_COLUMNS].to_csv(
        OUTPUT_DIR / "learned_correct_overrides.csv", index=False, encoding="utf-8"
    )


def build_failure_summary_by_field(case_comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for field in EVAL_FIELDS:
        field_rows = case_comparison[case_comparison["field"] == field]
        majority_correct_count = int(field_rows["majority_selected_correct"].sum())
        learned_correct_count = int(field_rows["learned_selected_correct"].sum())
        rejected_good = int(
            (field_rows["qm_correct"] & ~field_rows["llama_correct"] & ~field_rows["learned_predicted_override"]).sum()
        )
        avoided_bad = int(
            (~field_rows["qm_correct"] & field_rows["llama_correct"] & ~field_rows["learned_predicted_override"]).sum()
        )
        bad_override = int(
            (~field_rows["qm_correct"] & field_rows["llama_correct"] & field_rows["learned_predicted_override"]).sum()
        )
        correct_override = int(
            (field_rows["qm_correct"] & ~field_rows["llama_correct"] & field_rows["learned_predicted_override"]).sum()
        )
        learned_net_gain = int(
            (field_rows["learned_selected_correct"] & ~field_rows["llama_correct"]).sum()
            - (~field_rows["learned_selected_correct"] & field_rows["llama_correct"]).sum()
        )
        majority_net_gain = int(
            (field_rows["majority_selected_correct"] & ~field_rows["llama_correct"]).sum()
            - (~field_rows["majority_selected_correct"] & field_rows["llama_correct"]).sum()
        )
        rows.append(
            {
                "field": field,
                "total_qm_vs_llama_cases": int(len(field_rows)),
                "majority_correct_count": majority_correct_count,
                "learned_correct_count": learned_correct_count,
                "rejected_good_override_count": rejected_good,
                "avoided_bad_override_count": avoided_bad,
                "bad_override_count": bad_override,
                "correct_override_count": correct_override,
                "learned_net_gain_vs_llama": learned_net_gain,
                "majority_net_gain_vs_llama": majority_net_gain,
            }
        )
    return pd.DataFrame(rows)


def build_probability_outcome_summary(case_comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group_name in ["QM_correct_LLaMA_wrong", "LLaMA_correct_QM_wrong", "both_wrong"]:
        values = case_comparison.loc[case_comparison["outcome_group"] == group_name, "override_probability"]
        rows.append(
            {
                "outcome_group": group_name,
                "count": int(values.count()),
                "mean_probability": float(values.mean()) if not values.empty else None,
                "median_probability": float(values.median()) if not values.empty else None,
                "min_probability": float(values.min()) if not values.empty else None,
                "max_probability": float(values.max()) if not values.empty else None,
                "std_probability": float(values.std()) if len(values) > 1 else None,
                "q25_probability": float(values.quantile(0.25)) if not values.empty else None,
                "q75_probability": float(values.quantile(0.75)) if not values.empty else None,
            }
        )
    return pd.DataFrame(rows)


def probability_bin(probability: float) -> str:
    if probability < 0.0 or probability > 1.0 or math.isnan(probability):
        return "out_of_range"
    if probability == 1.0:
        return "[0.9, 1.0]"
    lower = math.floor(probability * 10) / 10
    upper = lower + 0.1
    return f"[{lower:.1f}, {upper:.1f})"


def build_probability_bins(case_comparison: pd.DataFrame) -> pd.DataFrame:
    labels = [f"[{i / 10:.1f}, {(i + 1) / 10:.1f})" for i in range(9)] + ["[0.9, 1.0]"]
    labelled = case_comparison.copy()
    labelled["probability_bin"] = labelled["override_probability"].map(probability_bin)

    rows = []
    for label in labels:
        bin_rows = labelled[labelled["probability_bin"] == label]
        count = int(len(bin_rows))
        qm_correct = int(bin_rows["qm_correct"].sum()) if count else 0
        llama_correct = int(bin_rows["llama_correct"].sum()) if count else 0
        both_wrong = int((~bin_rows["qm_correct"] & ~bin_rows["llama_correct"]).sum()) if count else 0
        rows.append(
            {
                "probability_bin": label,
                "case_count": count,
                "qm_correct_count": qm_correct,
                "llama_correct_count": llama_correct,
                "both_wrong_count": both_wrong,
                "qm_correctness_rate": qm_correct / count if count else None,
                "llama_correctness_rate": llama_correct / count if count else None,
            }
        )
    return pd.DataFrame(rows)


def build_feature_outcome_summary(case_comparison: pd.DataFrame) -> pd.DataFrame:
    available_features = [column for column in NUMERIC_FEATURE_COLUMNS if column in case_comparison.columns]
    rows = []
    for group_name in ["QM_correct_LLaMA_wrong", "LLaMA_correct_QM_wrong", "both_wrong"]:
        group_rows = case_comparison[case_comparison["outcome_group"] == group_name]
        for feature in available_features:
            values = pd.to_numeric(group_rows[feature], errors="coerce")
            rows.append(
                {
                    "outcome_group": group_name,
                    "feature": feature,
                    "count": int(values.count()),
                    "mean": float(values.mean()) if values.count() else None,
                    "median": float(values.median()) if values.count() else None,
                    "min": float(values.min()) if values.count() else None,
                    "max": float(values.max()) if values.count() else None,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["outcome_group", "feature", "count", "mean", "median", "min", "max"],
    )


def safe_int(value: Any) -> int:
    return int(value) if pd.notna(value) else 0


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def build_run_summary(
    case_comparison: pd.DataFrame,
    field_summary: pd.DataFrame,
    probability_summary: pd.DataFrame,
    learned_run_summary: dict[str, Any],
    feature_summary: pd.DataFrame,
) -> dict[str, Any]:
    majority_correct = int(case_comparison["majority_selected_correct"].sum())
    learned_correct = int(case_comparison["learned_selected_correct"].sum())
    rejected_good = int(
        (case_comparison["qm_correct"] & ~case_comparison["llama_correct"] & ~case_comparison["learned_predicted_override"]).sum()
    )
    avoided_bad = int(
        (~case_comparison["qm_correct"] & case_comparison["llama_correct"] & ~case_comparison["learned_predicted_override"]).sum()
    )
    correct_overrides = int(
        (case_comparison["qm_correct"] & ~case_comparison["llama_correct"] & case_comparison["learned_predicted_override"]).sum()
    )
    bad_overrides = int(
        (~case_comparison["qm_correct"] & case_comparison["llama_correct"] & case_comparison["learned_predicted_override"]).sum()
    )

    majority_net = int(
        (case_comparison["majority_selected_correct"] & ~case_comparison["llama_correct"]).sum()
        - (~case_comparison["majority_selected_correct"] & case_comparison["llama_correct"]).sum()
    )
    learned_net = int(
        (case_comparison["learned_selected_correct"] & ~case_comparison["llama_correct"]).sum()
        - (~case_comparison["learned_selected_correct"] & case_comparison["llama_correct"]).sum()
    )

    biggest_rejected = field_summary.sort_values(
        ["rejected_good_override_count", "total_qm_vs_llama_cases"], ascending=False
    ).head(3)
    biggest_bad = field_summary.sort_values(
        ["bad_override_count", "total_qm_vs_llama_cases"], ascending=False
    ).head(3)
    biggest_learned_loss = field_summary.assign(
        learned_minus_majority_correct=field_summary["learned_correct_count"] - field_summary["majority_correct_count"]
    ).sort_values(["learned_minus_majority_correct", "total_qm_vs_llama_cases"]).head(3)

    return {
        "total_qm_vs_llama_cases": int(len(case_comparison)),
        "majority_correct_count": majority_correct,
        "learned_correct_count": learned_correct,
        "rejected_good_overrides": rejected_good,
        "avoided_bad_overrides": avoided_bad,
        "correct_learned_overrides": correct_overrides,
        "bad_learned_overrides": bad_overrides,
        "majority_net_fixes_minus_breaks": majority_net,
        "learned_net_fixes_minus_breaks": learned_net,
        "difference_in_net_gain": learned_net - majority_net,
        "key_probability_statistics_by_outcome": probability_summary.to_dict("records"),
        "field_level_biggest_failure_concentrations": {
            "highest_rejected_good_override_fields": biggest_rejected.to_dict("records"),
            "highest_bad_override_fields": biggest_bad.to_dict("records"),
            "largest_learned_correct_count_loss_vs_majority": biggest_learned_loss.to_dict("records"),
        },
        "feature_outcome_summary_note": (
            "V1 feature columns were recomputed from official validation article text plus candidate values. "
            "Validation gold was not used for feature computation."
        ),
        "learned_selector_validation_average_exact_f1": learned_run_summary.get("validation_average_exact_f1"),
        "learned_selector_run_summary_path": str(LEARNED_RUN_SUMMARY_PATH),
        "majority_vote_decision_path": str(MAJORITY_DECISIONS_PATH),
        "analysis_scope": "Only Qwen+Mistral agree and LLaMA disagrees validation cases.",
        "threshold_changed_or_tuned": False,
    }


def main() -> None:
    require_existing_files([LEARNED_DECISIONS_PATH, LEARNED_RUN_SUMMARY_PATH, MAJORITY_DECISIONS_PATH])

    learned = prepare_decisions(read_csv(LEARNED_DECISIONS_PATH), "learned selector decisions")
    majority = prepare_decisions(read_csv(MAJORITY_DECISIONS_PATH), "plain majority decisions")
    check_alignment(learned, majority)

    learned_run_summary = json.loads(LEARNED_RUN_SUMMARY_PATH.read_text(encoding="utf-8"))
    case_comparison = build_case_comparison(learned, majority)
    validation_articles = load_validation_gold_and_articles()
    case_comparison = attach_v1_features(case_comparison, validation_articles)
    field_summary = build_failure_summary_by_field(case_comparison)
    probability_summary = build_probability_outcome_summary(case_comparison)
    probability_bins = build_probability_bins(case_comparison)
    feature_summary = build_feature_outcome_summary(case_comparison)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_case_subsets(case_comparison)
    field_summary.to_csv(OUTPUT_DIR / "failure_summary_by_field.csv", index=False, encoding="utf-8")
    probability_summary.to_csv(OUTPUT_DIR / "probability_outcome_summary.csv", index=False, encoding="utf-8")
    probability_bins.to_csv(OUTPUT_DIR / "probability_bins.csv", index=False, encoding="utf-8")
    feature_summary.to_csv(OUTPUT_DIR / "feature_outcome_summary.csv", index=False, encoding="utf-8")
    run_summary = build_run_summary(
        case_comparison,
        field_summary,
        probability_summary,
        learned_run_summary,
        feature_summary,
    )
    write_json(OUTPUT_DIR / "run_summary.json", run_summary)

    print("Learned selector V1 failure analysis completed.")
    print(f"Total Qwen+Mistral-vs-LLaMA cases: {run_summary['total_qm_vs_llama_cases']}")
    print(f"Majority correct count: {run_summary['majority_correct_count']}")
    print(f"Learned correct count: {run_summary['learned_correct_count']}")
    print(f"Rejected good overrides: {run_summary['rejected_good_overrides']}")
    print(f"Avoided bad overrides: {run_summary['avoided_bad_overrides']}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
