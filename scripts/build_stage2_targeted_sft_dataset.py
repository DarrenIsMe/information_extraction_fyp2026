#!/usr/bin/env python
"""
Build and analyze a proposed Stage-2 targeted SFT dataset for FORCE.

This script is analysis/selection only. It does not train, run inference, use
validation/test data, create Slurm jobs, oversample records, or modify the
original train/dev datasets.
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import EVAL_FIELDS, normalize_text, parse_json_safely


TRAIN_CHAT_JSONL = PROJECT_ROOT / "data/sft/direct_json_v2/train_chat.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data/sft/stage2_targeted_v1"
STAGE2_JSONL = OUTPUT_DIR / "stage2_train_chat.jsonl"

EXPECTED_TRAIN_EXAMPLES = 2855
WEAK_FIELDS = ["product", "cause", "disease", "number_of_people_affected", "location"]
STRONG_RETENTION_FIELDS = ["food_safety_event", "organization"]
SELECTION_SEED = 42
HARD_SCORE_THRESHOLD = 4
TARGET_ORDINARY_RETENTION_RATIO = 0.30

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

CRITERIA_DEFINITIONS = {
    "cause_non_literal": (
        "cause is non-N/A and the stripped original cause label does not appear as a "
        "case-insensitive literal phrase in the original article text"
    ),
    "cause_multi_token": "cause is non-N/A and has at least 4 normalized word tokens",
    "number_multiple_numbers": (
        "number_of_people_affected is non-N/A and the article contains at least 2 distinct numeric expressions "
        "or the gold number label structurally contains multiple numbers"
    ),
    "number_complex_label": (
        "number_of_people_affected is non-N/A and its structure is integer_with_text, range, "
        "multiple_numbers, or non_numeric_text"
    ),
    "product_long_label": "product is non-N/A and has at least 5 normalized word tokens",
    "product_non_literal": (
        "product is non-N/A and the stripped original product label does not appear as a "
        "case-insensitive literal phrase in the original article text"
    ),
    "location_long_label": "location is non-N/A and has at least 3 normalized word tokens",
    "location_non_literal": (
        "location is non-N/A and the stripped original location label does not appear as a "
        "case-insensitive literal phrase in the original article text"
    ),
    "disease_non_literal": (
        "disease is non-N/A and the stripped original disease label does not appear as a "
        "case-insensitive literal phrase in the original article text"
    ),
    "disease_long_label": "disease is non-N/A and has at least 3 normalized word tokens",
}
CRITERIA = list(CRITERIA_DEFINITIONS)


def is_na_like(value: Any) -> bool:
    return normalize_text(value) in NA_LIKE_NORMALIZED_VALUES


def word_tokens(value: Any) -> list[str]:
    return re.findall(r"\b\w+\b", normalize_text(value))


def word_count(value: Any) -> int:
    text = str(value).strip()
    return len(text.split()) if text else 0


def article_text_from_messages(messages: list[dict[str, Any]]) -> str:
    user_messages = [message for message in messages if message.get("role") == "user"]
    if not user_messages:
        raise ValueError("Training record has no user message.")

    content = str(user_messages[-1].get("content", ""))
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start >= 0 and end > start:
        return content[start + len(marker) : end]
    return content


def literal_label_in_article(label: Any, article_text: Any) -> bool:
    label_text = str(label).strip()
    if not label_text or is_na_like(label_text):
        return False
    return label_text.lower() in str(article_text).lower()


def numeric_expressions(value: Any) -> list[str]:
    return re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", str(value))


def distinct_numeric_expression_count(value: Any) -> int:
    return len({number.replace(",", "") for number in numeric_expressions(value)})


def classify_number_structure(value: Any) -> str:
    text = str(value).strip()
    numbers = numeric_expressions(text)
    if re.search(r"\d+\s*(?:-|–|—|to)\s*\d+", text, flags=re.IGNORECASE):
        return "range"
    if len(numbers) > 1:
        return "multiple_numbers"
    if len(numbers) == 1:
        text_without_number = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", "", text).strip()
        text_without_number = re.sub(r"[^\w]+", "", text_without_number)
        if text_without_number == "":
            return "pure_integer"
        return "integer_with_text"
    return "non_numeric_text"


def load_training_records() -> tuple[list[dict[str, Any]], pd.DataFrame]:
    if not TRAIN_CHAT_JSONL.exists():
        raise FileNotFoundError(f"Missing training file: {TRAIN_CHAT_JSONL}")

    records = []
    profile_rows = []
    with TRAIN_CHAT_JSONL.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            messages = record.get("messages", [])
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if not assistant_messages:
                raise ValueError(f"{TRAIN_CHAT_JSONL}:{line_number} has no assistant message.")

            parsed = parse_json_safely(assistant_messages[-1].get("content", ""))
            if parsed is None:
                raise ValueError(f"{TRAIN_CHAT_JSONL}:{line_number} assistant content is not valid JSON.")

            missing_fields = [field for field in EVAL_FIELDS if field not in parsed]
            if missing_fields:
                raise ValueError(f"{TRAIN_CHAT_JSONL}:{line_number} missing EVAL_FIELDS: {missing_fields}")

            docid = str(record.get("docid", ""))
            if not docid:
                raise ValueError(f"{TRAIN_CHAT_JSONL}:{line_number} has an empty docid.")

            article_text = article_text_from_messages(messages)
            records.append(
                {
                    "docid": docid,
                    "raw_line": raw_line if raw_line.endswith("\n") else raw_line + "\n",
                    "record": record,
                }
            )

            profile = {
                "docid": docid,
                "article_text": article_text,
                "article_word_count": word_count(article_text),
            }
            for field in EVAL_FIELDS:
                profile[field] = str(parsed.get(field, ""))
            profile_rows.append(profile)

    if len(records) != EXPECTED_TRAIN_EXAMPLES:
        raise ValueError(f"Loaded {len(records)} training examples; expected {EXPECTED_TRAIN_EXAMPLES}.")

    profiles = pd.DataFrame(profile_rows)
    duplicate_docids = profiles.loc[profiles["docid"].duplicated(), "docid"].tolist()
    if duplicate_docids:
        raise ValueError(f"Training data has duplicate docids. Examples: {duplicate_docids[:10]}")
    if profiles["docid"].nunique() != EXPECTED_TRAIN_EXAMPLES:
        raise ValueError(
            f"Training data has {profiles['docid'].nunique()} unique docids; expected {EXPECTED_TRAIN_EXAMPLES}."
        )

    return records, profiles


def compute_criteria(row: pd.Series) -> dict[str, bool]:
    article_text = row["article_text"]
    cause_present = not is_na_like(row["cause"])
    product_present = not is_na_like(row["product"])
    disease_present = not is_na_like(row["disease"])
    number_present = not is_na_like(row["number_of_people_affected"])
    location_present = not is_na_like(row["location"])
    number_structure = classify_number_structure(row["number_of_people_affected"])

    return {
        "cause_non_literal": cause_present and not literal_label_in_article(row["cause"], article_text),
        "cause_multi_token": cause_present and len(word_tokens(row["cause"])) >= 4,
        "number_multiple_numbers": number_present
        and (
            distinct_numeric_expression_count(article_text) >= 2
            or number_structure == "multiple_numbers"
        ),
        "number_complex_label": number_present
        and number_structure in {"integer_with_text", "range", "multiple_numbers", "non_numeric_text"},
        "product_long_label": product_present and len(word_tokens(row["product"])) >= 5,
        "product_non_literal": product_present and not literal_label_in_article(row["product"], article_text),
        "location_long_label": location_present and len(word_tokens(row["location"])) >= 3,
        "location_non_literal": location_present and not literal_label_in_article(row["location"], article_text),
        "disease_non_literal": disease_present and not literal_label_in_article(row["disease"], article_text),
        "disease_long_label": disease_present and len(word_tokens(row["disease"])) >= 3,
    }


def build_all_training_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in profiles.iterrows():
        criteria = compute_criteria(row)
        hard_score = sum(int(value) for value in criteria.values())
        profile = {
            "docid": row["docid"],
            "hard_score": hard_score,
            "is_hard_example": hard_score >= HARD_SCORE_THRESHOLD,
            **criteria,
            "article_word_count": int(row["article_word_count"]),
        }
        for field in WEAK_FIELDS:
            profile[f"{field}_present"] = not is_na_like(row[field])
        rows.append(profile)

    return pd.DataFrame(
        rows,
        columns=[
            "docid",
            "hard_score",
            "is_hard_example",
            *CRITERIA,
            "article_word_count",
            *[f"{field}_present" for field in WEAK_FIELDS],
        ],
    )


def select_stage2_examples(all_profiles: pd.DataFrame) -> pd.DataFrame:
    hard = all_profiles[all_profiles["is_hard_example"]].copy()
    ordinary = all_profiles[~all_profiles["is_hard_example"]].copy()

    desired_ordinary_count = round(
        TARGET_ORDINARY_RETENTION_RATIO * len(hard) / (1.0 - TARGET_ORDINARY_RETENTION_RATIO)
    )
    selected_ordinary_count = min(desired_ordinary_count, len(ordinary))
    ordinary_docids = sorted(ordinary["docid"].astype(str).tolist())
    selected_ordinary_docids = set(random.Random(SELECTION_SEED).sample(ordinary_docids, selected_ordinary_count))

    selected = all_profiles[
        all_profiles["is_hard_example"] | all_profiles["docid"].astype(str).isin(selected_ordinary_docids)
    ].copy()
    selected["selection_source"] = selected["is_hard_example"].map(
        lambda is_hard: "hard" if bool(is_hard) else "ordinary_retention"
    )
    selected = selected.sort_values(["selection_source", "docid"], kind="stable").reset_index(drop=True)

    duplicate_docids = selected.loc[selected["docid"].duplicated(), "docid"].tolist()
    if duplicate_docids:
        raise ValueError(f"Selected examples contain duplicate docids. Examples: {duplicate_docids[:10]}")
    if set(hard["docid"]) - set(selected["docid"]):
        missing = sorted(set(hard["docid"]) - set(selected["docid"]))[:10]
        raise ValueError(f"Not all hard examples were included. Missing examples: {missing}")

    return selected


def build_criterion_summary(all_profiles: pd.DataFrame) -> pd.DataFrame:
    hard_count = int(all_profiles["is_hard_example"].sum())
    rows = []
    for criterion in CRITERIA:
        matched = int(all_profiles[criterion].sum())
        matched_hard = int((all_profiles[criterion] & all_profiles["is_hard_example"]).sum())
        rows.append(
            {
                "criterion": criterion,
                "matched_example_count": matched,
                "percentage_of_training_set": matched / len(all_profiles),
                "percentage_of_hard_examples": matched_hard / hard_count if hard_count else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_criterion_overlap_matrix(all_profiles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for criterion_a in CRITERIA:
        row = {"criterion": criterion_a}
        for criterion_b in CRITERIA:
            row[criterion_b] = int((all_profiles[criterion_a] & all_profiles[criterion_b]).sum())
        rows.append(row)
    return pd.DataFrame(rows, columns=["criterion", *CRITERIA])


def build_hard_score_distribution(all_profiles: pd.DataFrame) -> pd.DataFrame:
    counts = Counter(all_profiles["hard_score"])
    max_score = max(counts) if counts else 0
    rows = []
    for score in range(max_score + 1):
        count = int(counts.get(score, 0))
        rows.append(
            {
                "hard_score": score,
                "example_count": count,
                "percentage": count / len(all_profiles),
            }
        )
    return pd.DataFrame(rows)


def build_field_distribution(original_profiles: pd.DataFrame, selected_docids: set[str]) -> pd.DataFrame:
    selected_profiles = original_profiles[original_profiles["docid"].astype(str).isin(selected_docids)]
    rows = []
    for field in EVAL_FIELDS:
        original_non_na = int((~original_profiles[field].map(is_na_like)).sum())
        stage2_non_na = int((~selected_profiles[field].map(is_na_like)).sum())
        original_rate = original_non_na / len(original_profiles)
        stage2_rate = stage2_non_na / len(selected_profiles) if len(selected_profiles) else 0.0
        rows.append(
            {
                "field": field,
                "original_non_na_count": original_non_na,
                "original_non_na_rate": original_rate,
                "stage2_non_na_count": stage2_non_na,
                "stage2_non_na_rate": stage2_rate,
                "rate_difference": stage2_rate - original_rate,
            }
        )
    return pd.DataFrame(rows)


def write_stage2_jsonl(records: list[dict[str, Any]], selected_docids: set[str]) -> int:
    record_by_docid = {record["docid"]: record for record in records}
    missing = sorted(selected_docids - set(record_by_docid))[:10]
    if missing:
        raise ValueError(f"Selected docids missing from original records: {missing}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    count = 0
    with STAGE2_JSONL.open("w", encoding="utf-8", newline="") as handle:
        for docid in sorted(selected_docids):
            handle.write(record_by_docid[docid]["raw_line"])
            count += 1
    return count


def verify_selected_records(records: list[dict[str, Any]], selected_docids: set[str]) -> None:
    record_by_docid = {record["docid"]: record for record in records}
    for docid in selected_docids:
        record = record_by_docid[docid]["record"]
        messages = record.get("messages", [])
        assistant_messages = [message for message in messages if message.get("role") == "assistant"]
        if not assistant_messages:
            raise ValueError(f"Selected record docid={docid} has no assistant message.")
        parsed = parse_json_safely(assistant_messages[-1].get("content", ""))
        if parsed is None:
            raise ValueError(f"Selected record docid={docid} assistant JSON cannot be parsed.")
        missing = [field for field in EVAL_FIELDS if field not in parsed]
        if missing:
            raise ValueError(f"Selected record docid={docid} missing EVAL_FIELDS: {missing}")


def build_summary(
    all_profiles: pd.DataFrame,
    selected: pd.DataFrame,
    criterion_summary: pd.DataFrame,
    hard_score_distribution: pd.DataFrame,
    field_distribution: pd.DataFrame,
) -> dict[str, Any]:
    hard_count = int(all_profiles["is_hard_example"].sum())
    ordinary_count = len(all_profiles) - hard_count
    selected_hard = int(selected["is_hard_example"].sum())
    selected_ordinary = len(selected) - selected_hard
    return {
        "original_train_size": int(len(all_profiles)),
        "hard_example_count": hard_count,
        "ordinary_example_count": int(ordinary_count),
        "selected_hard_count": selected_hard,
        "selected_ordinary_count": int(selected_ordinary),
        "final_stage2_size": int(len(selected)),
        "final_hard_percentage": selected_hard / len(selected) if len(selected) else 0.0,
        "final_ordinary_percentage": selected_ordinary / len(selected) if len(selected) else 0.0,
        "target_ordinary_percentage": TARGET_ORDINARY_RETENTION_RATIO,
        "selection_seed": SELECTION_SEED,
        "hard_score_threshold": HARD_SCORE_THRESHOLD,
        "criteria_definitions": CRITERIA_DEFINITIONS,
        "criterion_counts": {
            row["criterion"]: int(row["matched_example_count"])
            for _, row in criterion_summary.iterrows()
        },
        "hard_score_distribution": hard_score_distribution.to_dict("records"),
        "original_vs_stage2_per_field_non_na_rates": field_distribution.to_dict("records"),
        "confirmation_no_duplicate_docids": not selected["docid"].duplicated().any(),
        "confirmation_original_chat_records_preserved": (
            "stage2_train_chat.jsonl is written from the exact original selected raw JSONL records; "
            "prompts and assistant labels are not rewritten."
        ),
        "validation_or_test_data_used": False,
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    records, parsed_profiles = load_training_records()
    all_profiles = build_all_training_profiles(parsed_profiles)
    selected = select_stage2_examples(all_profiles)
    selected_docids = set(selected["docid"].astype(str))

    verify_selected_records(records, selected_docids)
    stage2_count = write_stage2_jsonl(records, selected_docids)
    if stage2_count != len(selected):
        raise ValueError(f"Stage-2 JSONL count {stage2_count} does not equal selected CSV count {len(selected)}.")

    criterion_summary = build_criterion_summary(all_profiles)
    overlap_matrix = build_criterion_overlap_matrix(all_profiles)
    hard_score_distribution = build_hard_score_distribution(all_profiles)
    field_distribution = build_field_distribution(parsed_profiles, selected_docids)
    summary = build_summary(
        all_profiles,
        selected,
        criterion_summary,
        hard_score_distribution,
        field_distribution,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_columns = ["docid", "hard_score", "is_hard_example", "selection_source", *CRITERIA]
    selected[selected_columns].to_csv(OUTPUT_DIR / "selected_examples.csv", index=False, encoding="utf-8")
    all_profile_columns = [
        "docid",
        "hard_score",
        "is_hard_example",
        *CRITERIA,
        "article_word_count",
        *[f"{field}_present" for field in WEAK_FIELDS],
    ]
    all_profiles[all_profile_columns].to_csv(OUTPUT_DIR / "all_training_profiles.csv", index=False, encoding="utf-8")
    criterion_summary.to_csv(OUTPUT_DIR / "criterion_summary.csv", index=False, encoding="utf-8")
    overlap_matrix.to_csv(OUTPUT_DIR / "criterion_overlap_matrix.csv", index=False, encoding="utf-8")
    hard_score_distribution.to_csv(OUTPUT_DIR / "hard_score_distribution.csv", index=False, encoding="utf-8")
    field_distribution.to_csv(OUTPUT_DIR / "original_vs_stage2_field_distribution.csv", index=False, encoding="utf-8")
    write_json(OUTPUT_DIR / "stage2_selection_summary.json", summary)

    print("Stage-2 targeted SFT dataset V1 built.")
    print(f"Original train size: {len(all_profiles)}")
    print(f"Hard examples: {summary['hard_example_count']}")
    print(f"Selected ordinary examples: {summary['selected_ordinary_count']}")
    print(f"Final Stage-2 size: {summary['final_stage2_size']}")
    print(f"Final hard percentage: {summary['final_hard_percentage']:.4f}")
    print(f"Final ordinary percentage: {summary['final_ordinary_percentage']:.4f}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
