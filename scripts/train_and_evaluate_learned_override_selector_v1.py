#!/usr/bin/env python
"""
V1 learned override selector for the FORCE three-model LoRA-SFT ensemble.

Research question:
Learn when Qwen+Mistral agreement should override LLaMA.

Methodology:
- Train only on the 317-row SFT dev split.
- Evaluate once on the 357-row official validation split.
- Never use validation gold for feature computation, model training, threshold
  selection, or parameter selection.

V1 scope:
- The classifier is only used when normalize_text(Qwen) == normalize_text(Mistral)
  and normalize_text(LLaMA) != normalize_text(Qwen).
- All other cases keep LLaMA.
"""

from __future__ import annotations

import importlib.util
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_processed_data
from src.evaluate import EVAL_FIELDS, evaluate_predictions, normalize_text, parse_json_safely


ID_COL = "docid"
EXPECTED_DEV_DOCIDS = 317
EXPECTED_VALIDATION_DOCIDS = 357

STANDALONE_LLAMA_EXACT_F1 = 0.7678148308124447
PLAIN_MAJORITY_VOTE_EXACT_F1 = 0.7788226719900896
DEV_TUNED_FIELD_SELECTOR_EXACT_F1 = 0.7787215789212832
THREE_MODEL_ORACLE_EXACT_F1 = 0.8521403907758864

SFT_DEV_CHAT_PATH = Path("data/sft/direct_json_v2/dev_chat.jsonl")

DEV_PREDICTION_PATHS = {
    "llama": Path(
        "outputs/llama3_1_8b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_sft_dev_maxnew256/"
        "llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"
    ),
    "qwen": Path(
        "outputs/qwen2_5_7b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_sft_dev/"
        "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_sft_dev_full_predictions.csv"
    ),
    "mistral": Path(
        "outputs/mistral_7b_instruct_v0_3_lora_sft_eval/"
        "direct_json_v2_response_only_truncation_fixed_full_1epoch_sft_dev/"
        "mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch_sft_dev_full_predictions.csv"
    ),
}

VALIDATION_PREDICTION_PATHS = {
    "llama": Path(
        "outputs/llama3_1_8b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch_maxnew256/"
        "lora_sft_direct_json_v2_response_only_full_1epoch_validation_predictions.csv"
    ),
    "qwen": Path(
        "outputs/qwen2_5_7b_lora_sft_eval/"
        "direct_json_v2_response_only_full_1epoch/"
        "qwen2_5_7b_lora_sft_direct_json_v2_response_only_full_1epoch_validation_full_predictions.csv"
    ),
    "mistral": Path(
        "outputs/mistral_7b_instruct_v0_3_lora_sft_eval/"
        "direct_json_v2_response_only_truncation_fixed_full_1epoch/"
        "mistral_7b_instruct_v0_3_lora_sft_direct_json_v2_response_only_truncation_fixed_full_1epoch_validation_full_predictions.csv"
    ),
}

OUTPUT_DIR = Path("outputs/lora_model_comparison/llama_qwen_mistral_learned_selector_v1")

CATEGORICAL_FEATURES = ["field"]
NUMERIC_FEATURES = [
    "llama_character_length",
    "qm_character_length",
    "llama_word_count",
    "qm_word_count",
    "length_difference",
    "absolute_length_difference",
    "llama_candidate_appears_in_article",
    "qm_candidate_appears_in_article",
    "llama_candidate_occurrence_count",
    "qm_candidate_occurrence_count",
    "llama_candidate_is_substring_of_qm",
    "qm_candidate_is_substring_of_llama",
    "llama_contains_digit",
    "qm_contains_digit",
    "llama_is_NA_like",
    "qm_is_NA_like",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

NA_LIKE_NORMALIZED_VALUES = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "unknown",
    "not available",
    "not applicable",
    "not mentioned",
    "not specified",
    "no information",
}


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def require_existing_files(paths: dict[str, Path] | list[Path]) -> None:
    if isinstance(paths, dict):
        labelled_paths = list(paths.items())
    else:
        labelled_paths = [(str(path), path) for path in paths]

    missing = [(label, path) for label, path in labelled_paths if not project_path(path).exists()]
    if missing:
        lines = ["Missing required input file(s):"]
        for label, path in missing:
            lines.append(f"- {label}: {path}")
        raise FileNotFoundError("\n".join(lines))


def check_sklearn_available() -> None:
    missing = []
    for package_name in ["sklearn"]:
        if importlib.util.find_spec(package_name) is None:
            missing.append(package_name)
    if missing:
        raise ImportError(
            "scikit-learn is required for this V1 learned selector but is not available "
            f"in the current Python environment. Missing import(s): {missing}. "
            "Do not install packages from this script; run it in an environment that already has sklearn."
        )


def import_joblib_or_pickle() -> Any:
    if importlib.util.find_spec("joblib") is not None:
        import joblib

        return joblib
    return None


def write_model(path: Path, model: Any) -> str:
    joblib_module = import_joblib_or_pickle()
    if joblib_module is not None:
        joblib_module.dump(model, path)
        return "joblib"

    with path.open("wb") as handle:
        pickle.dump(model, handle)
    return "pickle"


def validate_frame(df: pd.DataFrame, label: str, expected_docids: int, require_text: bool = False) -> pd.DataFrame:
    required_columns = [ID_COL, *EVAL_FIELDS]
    if require_text:
        required_columns.insert(1, "text")

    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(f"{label} is missing required columns: {missing_columns}")

    prepared = df[required_columns].copy()
    prepared[ID_COL] = prepared[ID_COL].astype(str)
    duplicate_docids = prepared.loc[prepared[ID_COL].duplicated(), ID_COL].tolist()
    if duplicate_docids:
        raise ValueError(f"{label} contains duplicate docids, first duplicates: {duplicate_docids[:10]}")

    unique_docids = prepared[ID_COL].nunique()
    if unique_docids != expected_docids:
        raise ValueError(f"{label} has {unique_docids} unique docids; expected {expected_docids}.")

    return prepared


def read_prediction_csv(path: Path, label: str, expected_docids: int) -> pd.DataFrame:
    df = pd.read_csv(project_path(path), dtype=str, keep_default_na=False)
    return validate_frame(df, label, expected_docids)


def article_text_from_messages(messages: list[dict[str, Any]]) -> str:
    user_messages = [message for message in messages if message.get("role") == "user"]
    if not user_messages:
        raise ValueError("SFT dev record has no user message.")

    content = str(user_messages[-1].get("content", ""))
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start >= 0 and end > start:
        return content[start + len(marker) : end]
    return content


def load_sft_dev_gold_and_articles(path: Path) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    with project_path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record.get("messages", [])
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if not assistant_messages:
                raise ValueError(f"{path}:{line_number} has no assistant message.")

            labels = parse_json_safely(assistant_messages[-1].get("content", ""))
            if labels is None:
                raise ValueError(f"{path}:{line_number} assistant content is not valid extraction JSON.")

            row = {
                ID_COL: str(record.get(ID_COL, "")),
                "text": article_text_from_messages(messages),
            }
            if not row[ID_COL]:
                raise ValueError(f"{path}:{line_number} has an empty docid.")

            for field in EVAL_FIELDS:
                row[field] = str(labels.get(field, ""))
            rows.append(row)

    return validate_frame(pd.DataFrame(rows), "SFT dev gold", EXPECTED_DEV_DOCIDS, require_text=True)


def load_validation_gold_and_articles() -> pd.DataFrame:
    _, validation_df, _ = load_processed_data()
    return validate_frame(validation_df, "official validation gold", EXPECTED_VALIDATION_DOCIDS, require_text=True)


def assert_same_docids(frames: dict[str, pd.DataFrame], label: str) -> list[str]:
    docid_sets = {name: set(frame[ID_COL]) for name, frame in frames.items()}
    reference_name = next(iter(docid_sets))
    reference_docids = docid_sets[reference_name]

    mismatches = []
    for name, docids in docid_sets.items():
        if docids != reference_docids:
            missing = sorted(reference_docids - docids)[:10]
            extra = sorted(docids - reference_docids)[:10]
            mismatches.append(f"{name}: missing={missing}, extra={extra}")

    if mismatches:
        raise ValueError(f"{label} docid coverage mismatch:\n" + "\n".join(mismatches))

    return sorted(reference_docids)


def by_docid(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return df.set_index(ID_COL, drop=False).to_dict(orient="index")


def is_na_like(value: Any) -> bool:
    return normalize_text(value) in NA_LIKE_NORMALIZED_VALUES


def contains_digit(value: Any) -> bool:
    return any(character.isdigit() for character in str(value))


def word_count(value: Any) -> int:
    text = str(value).strip()
    if not text:
        return 0
    return len(text.split())


def occurrence_count(article_text: Any, candidate_value: Any) -> int:
    candidate = str(candidate_value).strip()
    if not candidate or is_na_like(candidate):
        return 0
    return str(article_text).lower().count(candidate.lower())


def candidate_appears(article_text: Any, candidate_value: Any) -> bool:
    return occurrence_count(article_text, candidate_value) > 0


def build_features(field: str, llama_value: Any, qm_value: Any, article_text: Any) -> dict[str, Any]:
    llama_text = str(llama_value)
    qm_text = str(qm_value)
    llama_norm = normalize_text(llama_text)
    qm_norm = normalize_text(qm_text)
    llama_length = len(llama_text)
    qm_length = len(qm_text)

    return {
        "field": field,
        "llama_character_length": llama_length,
        "qm_character_length": qm_length,
        "llama_word_count": word_count(llama_text),
        "qm_word_count": word_count(qm_text),
        "length_difference": qm_length - llama_length,
        "absolute_length_difference": abs(qm_length - llama_length),
        "llama_candidate_appears_in_article": int(candidate_appears(article_text, llama_text)),
        "qm_candidate_appears_in_article": int(candidate_appears(article_text, qm_text)),
        "llama_candidate_occurrence_count": occurrence_count(article_text, llama_text),
        "qm_candidate_occurrence_count": occurrence_count(article_text, qm_text),
        "llama_candidate_is_substring_of_qm": int(bool(llama_norm) and llama_norm in qm_norm),
        "qm_candidate_is_substring_of_llama": int(bool(qm_norm) and qm_norm in llama_norm),
        "llama_contains_digit": int(contains_digit(llama_text)),
        "qm_contains_digit": int(contains_digit(qm_text)),
        "llama_is_NA_like": int(is_na_like(llama_text)),
        "qm_is_NA_like": int(is_na_like(qm_text)),
    }


def agreement_pattern(llama_norm: str, qwen_norm: str, mistral_norm: str) -> str:
    if llama_norm == qwen_norm == mistral_norm:
        return "all_three_agree"
    if qwen_norm == mistral_norm and llama_norm != qwen_norm:
        return "qwen_mistral_agree_llama_disagrees"
    if llama_norm == qwen_norm:
        return "llama_qwen_agree"
    if llama_norm == mistral_norm:
        return "llama_mistral_agree"
    return "all_three_different"


def build_dev_training_rows(
    dev_gold: pd.DataFrame,
    dev_predictions: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    docids = assert_same_docids(
        {
            "gold": dev_gold,
            "llama": dev_predictions["llama"],
            "qwen": dev_predictions["qwen"],
            "mistral": dev_predictions["mistral"],
        },
        "DEV",
    )
    gold_rows = by_docid(dev_gold)
    prediction_rows = {name: by_docid(df) for name, df in dev_predictions.items()}

    rows = []
    for docid in docids:
        article_text = gold_rows[docid]["text"]
        for field in EVAL_FIELDS:
            llama_value = prediction_rows["llama"][docid][field]
            qwen_value = prediction_rows["qwen"][docid][field]
            mistral_value = prediction_rows["mistral"][docid][field]
            gold_value = gold_rows[docid][field]

            llama_norm = normalize_text(llama_value)
            qwen_norm = normalize_text(qwen_value)
            mistral_norm = normalize_text(mistral_value)
            gold_norm = normalize_text(gold_value)

            if not (qwen_norm == mistral_norm and llama_norm != qwen_norm):
                continue

            llama_correct = llama_norm == gold_norm
            qm_correct = qwen_norm == gold_norm
            if qm_correct and not llama_correct:
                label = 1
                reason = "informative_qm_correct_llama_wrong"
            elif llama_correct and not qm_correct:
                label = 0
                reason = "informative_llama_correct_qm_wrong"
            else:
                label = None
                reason = "excluded_both_wrong"

            feature_values = build_features(field, llama_value, qwen_value, article_text)
            rows.append(
                {
                    ID_COL: docid,
                    "field": field,
                    "llama_value": llama_value,
                    "qwen_value": qwen_value,
                    "mistral_value": mistral_value,
                    "qm_value": qwen_value,
                    "gold_value": gold_value,
                    "llama_correct": llama_correct,
                    "qwen_correct": qm_correct,
                    "mistral_correct": mistral_norm == gold_norm,
                    "label": label,
                    "training_inclusion_reason": reason,
                    **feature_values,
                }
            )

    return pd.DataFrame(rows)


def create_pipeline() -> Any:
    check_sklearn_available()
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    preprocessor = ColumnTransformer(
        transformers=[
            ("field", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def train_selector(training_rows: pd.DataFrame) -> Any:
    included = training_rows[training_rows["label"].notna()].copy()
    class_counts = included["label"].astype(int).value_counts().to_dict()
    if len(included) == 0:
        raise ValueError("No informative DEV training rows are available for the learned selector.")
    if set(class_counts) != {0, 1}:
        raise ValueError(
            "LogisticRegression requires both classes in DEV training rows. "
            f"Observed class counts: {class_counts}"
        )

    pipeline = create_pipeline()
    pipeline.fit(included[FEATURE_COLUMNS], included["label"].astype(int))
    return pipeline


def summarize_training_rows(training_rows: pd.DataFrame) -> dict[str, Any]:
    included = training_rows[training_rows["label"].notna()].copy()
    class_counts = included["label"].astype(int).value_counts().to_dict() if not included.empty else {}
    positive = int(class_counts.get(1, 0))
    negative = int(class_counts.get(0, 0))
    larger = max(positive, negative) if positive or negative else 0
    smaller = min(positive, negative) if positive and negative else 0

    return {
        "total_qwen_mistral_vs_llama_disagreement_rows": int(len(training_rows)),
        "informative_training_rows": int(len(included)),
        "override_positive_rows": positive,
        "keep_llama_rows": negative,
        "excluded_both_wrong_rows": int((training_rows["training_inclusion_reason"] == "excluded_both_wrong").sum()),
        "class_weight": None,
        "class_imbalance_ratio_larger_over_smaller": (larger / smaller) if smaller else None,
        "fixed_classifier_configuration": {
            "model": "sklearn.linear_model.LogisticRegression",
            "C": 1.0,
            "max_iter": 1000,
            "random_state": 42,
            "class_weight": None,
            "threshold": 0.5,
        },
    }


def predict_override_probability(model: Any, feature_row: dict[str, Any]) -> float:
    feature_df = pd.DataFrame([feature_row], columns=FEATURE_COLUMNS)
    class_labels = list(model.named_steps["classifier"].classes_)
    probabilities = model.predict_proba(feature_df)[0]
    positive_index = class_labels.index(1)
    return float(probabilities[positive_index])


def apply_selector_to_validation(
    model: Any,
    validation_gold: pd.DataFrame,
    validation_predictions: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    docids = assert_same_docids(
        {
            "gold": validation_gold,
            "llama": validation_predictions["llama"],
            "qwen": validation_predictions["qwen"],
            "mistral": validation_predictions["mistral"],
        },
        "VALIDATION",
    )
    gold_rows = by_docid(validation_gold)
    prediction_rows = {name: by_docid(df) for name, df in validation_predictions.items()}

    selected_rows = []
    decision_rows = []
    analysis = {
        "validation_classifier_calls": 0,
        "predicted_overrides": 0,
        "classifier_fixes_llama_count": 0,
        "classifier_breaks_llama_count": 0,
        "classifier_both_wrong_count": 0,
    }

    for docid in docids:
        selected_row = {ID_COL: docid}
        article_text = gold_rows[docid]["text"]

        for field in EVAL_FIELDS:
            llama_value = prediction_rows["llama"][docid][field]
            qwen_value = prediction_rows["qwen"][docid][field]
            mistral_value = prediction_rows["mistral"][docid][field]

            llama_norm = normalize_text(llama_value)
            qwen_norm = normalize_text(qwen_value)
            mistral_norm = normalize_text(mistral_value)
            pattern = agreement_pattern(llama_norm, qwen_norm, mistral_norm)

            classifier_used = False
            override_probability = None
            predicted_override = False
            selected_source = "llama_default"
            selected_value = llama_value

            if pattern == "qwen_mistral_agree_llama_disagrees":
                classifier_used = True
                analysis["validation_classifier_calls"] += 1
                # This feature row is deliberately built before reading any validation gold field.
                feature_row = build_features(field, llama_value, qwen_value, article_text)
                override_probability = predict_override_probability(model, feature_row)
                predicted_override = override_probability >= 0.5
                if predicted_override:
                    analysis["predicted_overrides"] += 1
                    selected_source = "qwen_mistral_learned_override"
                    selected_value = qwen_value

            gold_value = gold_rows[docid][field]
            gold_norm = normalize_text(gold_value)
            llama_correct = llama_norm == gold_norm
            qwen_correct = qwen_norm == gold_norm
            mistral_correct = mistral_norm == gold_norm
            selected_correct = normalize_text(selected_value) == gold_norm

            if classifier_used:
                if predicted_override and qwen_correct and not llama_correct:
                    analysis["classifier_fixes_llama_count"] += 1
                elif predicted_override and llama_correct and not qwen_correct:
                    analysis["classifier_breaks_llama_count"] += 1
                if not llama_correct and not qwen_correct:
                    analysis["classifier_both_wrong_count"] += 1

            selected_row[field] = selected_value
            decision_rows.append(
                {
                    ID_COL: docid,
                    "field": field,
                    "llama_value": llama_value,
                    "qwen_value": qwen_value,
                    "mistral_value": mistral_value,
                    "agreement_pattern": pattern,
                    "classifier_used": classifier_used,
                    "override_probability": override_probability,
                    "predicted_override": predicted_override,
                    "selected_source": selected_source,
                    "selected_value": selected_value,
                    "gold_value": gold_value,
                    "llama_correct": llama_correct,
                    "qwen_correct": qwen_correct,
                    "mistral_correct": mistral_correct,
                    "selected_correct": selected_correct,
                }
            )

        selected_rows.append(selected_row)

    analysis["classifier_net_fixes_minus_breaks"] = (
        analysis["classifier_fixes_llama_count"] - analysis["classifier_breaks_llama_count"]
    )
    return pd.DataFrame(selected_rows), pd.DataFrame(decision_rows), analysis


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if math.isnan(number):
        return None
    return number


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    check_sklearn_available()
    require_existing_files([SFT_DEV_CHAT_PATH])
    require_existing_files(DEV_PREDICTION_PATHS)
    require_existing_files(VALIDATION_PREDICTION_PATHS)

    dev_predictions = {
        name: read_prediction_csv(path, f"DEV {name} predictions", EXPECTED_DEV_DOCIDS)
        for name, path in DEV_PREDICTION_PATHS.items()
    }
    validation_predictions = {
        name: read_prediction_csv(path, f"VALIDATION {name} predictions", EXPECTED_VALIDATION_DOCIDS)
        for name, path in VALIDATION_PREDICTION_PATHS.items()
    }
    dev_gold = load_sft_dev_gold_and_articles(SFT_DEV_CHAT_PATH)
    validation_gold = load_validation_gold_and_articles()

    dev_training_rows = build_dev_training_rows(dev_gold, dev_predictions)
    training_summary = summarize_training_rows(dev_training_rows)
    model = train_selector(dev_training_rows)

    selected_predictions, validation_decisions, validation_override_analysis = apply_selector_to_validation(
        model,
        validation_gold,
        validation_predictions,
    )
    evaluation = evaluate_predictions(selected_predictions, validation_gold)
    per_field = evaluation["per_field"]
    overall = evaluation["overall"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_training_rows.to_csv(OUTPUT_DIR / "dev_training_examples.csv", index=False)
    write_json(OUTPUT_DIR / "dev_training_summary.json", training_summary)
    model_persistence = write_model(OUTPUT_DIR / "learned_selector_model.pkl", model)
    validation_decisions.to_csv(OUTPUT_DIR / "validation_selector_decisions.csv", index=False)
    selected_predictions.to_csv(OUTPUT_DIR / "validation_selected_predictions.csv", index=False)
    per_field.to_csv(OUTPUT_DIR / "validation_evaluation.csv", index=False)
    pd.DataFrame([overall]).to_csv(OUTPUT_DIR / "validation_evaluation_summary.csv", index=False)

    validation_average_exact_f1 = safe_float(overall["average_exact_f1"])
    run_summary = {
        "model_type": "sklearn LogisticRegression",
        "model_persistence": model_persistence,
        "feature_list": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "dev_classifier_training_row_counts": training_summary,
        "validation_number_of_classifier_calls": validation_override_analysis["validation_classifier_calls"],
        "number_of_predicted_overrides": validation_override_analysis["predicted_overrides"],
        "validation_override_analysis": validation_override_analysis,
        "validation_average_exact_f1": validation_average_exact_f1,
        "validation_average_exact_match": safe_float(overall["average_exact_match"]),
        "validation_average_token_f1": safe_float(overall["average_token_f1"]),
        "validation_average_jaccard_similarity": safe_float(overall["average_jaccard_similarity"]),
        "standalone_llama_exact_f1": STANDALONE_LLAMA_EXACT_F1,
        "plain_majority_vote_exact_f1": PLAIN_MAJORITY_VOTE_EXACT_F1,
        "dev_tuned_field_selector_exact_f1": DEV_TUNED_FIELD_SELECTOR_EXACT_F1,
        "three_model_oracle_exact_f1": THREE_MODEL_ORACLE_EXACT_F1,
        "improvement_over_llama": validation_average_exact_f1 - STANDALONE_LLAMA_EXACT_F1,
        "improvement_over_plain_majority": validation_average_exact_f1 - PLAIN_MAJORITY_VOTE_EXACT_F1,
        "improvement_over_dev_tuned_field_selector": (
            validation_average_exact_f1 - DEV_TUNED_FIELD_SELECTOR_EXACT_F1
        ),
        "gap_to_oracle": THREE_MODEL_ORACLE_EXACT_F1 - validation_average_exact_f1,
        "validation_gold_used_for_training_or_threshold_selection": False,
        "validation_feature_generation_accesses_gold_fields": False,
        "probability_threshold": 0.5,
        "dev_prediction_paths": {name: str(path) for name, path in DEV_PREDICTION_PATHS.items()},
        "validation_prediction_paths": {name: str(path) for name, path in VALIDATION_PREDICTION_PATHS.items()},
    }
    write_json(OUTPUT_DIR / "run_summary.json", run_summary)

    print("Learned override selector V1 completed.")
    print(f"DEV informative training rows: {training_summary['informative_training_rows']}")
    print(f"Validation classifier calls: {validation_override_analysis['validation_classifier_calls']}")
    print(f"Validation predicted overrides: {validation_override_analysis['predicted_overrides']}")
    print(f"Validation average exact F1: {validation_average_exact_f1}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
