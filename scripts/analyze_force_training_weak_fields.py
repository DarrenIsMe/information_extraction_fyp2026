#!/usr/bin/env python
"""
Analyze weak-field labels in the FORCE LoRA-SFT training data.

This script is analysis-only. It does not train/fine-tune models, run inference,
modify datasets, create oversampled data, or use validation/test data.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import normalize_text, parse_json_safely


TRAIN_CHAT_JSONL = PROJECT_ROOT / "data/sft/direct_json_v2/train_chat.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "outputs/data_analysis/force_training_weak_fields"

EXPECTED_TRAIN_EXAMPLES = 2855
WEAK_FIELDS = ["product", "cause", "disease", "number_of_people_affected", "location"]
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


def is_na_like(value: Any) -> bool:
    return normalize_text(value) in NA_LIKE_NORMALIZED_VALUES


def word_tokens(value: Any) -> list[str]:
    return re.findall(r"\b\w+\b", normalize_text(value))


def word_count(value: Any) -> int:
    return len(str(value).strip().split()) if str(value).strip() else 0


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


def load_training_records() -> pd.DataFrame:
    if not TRAIN_CHAT_JSONL.exists():
        raise FileNotFoundError(f"Missing training file: {TRAIN_CHAT_JSONL}")

    rows = []
    with TRAIN_CHAT_JSONL.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            messages = record.get("messages", [])
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if not assistant_messages:
                raise ValueError(f"{TRAIN_CHAT_JSONL}:{line_number} has no assistant message.")

            parsed = parse_json_safely(assistant_messages[-1].get("content", ""))
            if parsed is None:
                raise ValueError(f"{TRAIN_CHAT_JSONL}:{line_number} assistant content is not valid JSON.")

            missing_fields = [field for field in WEAK_FIELDS if field not in parsed]
            if missing_fields:
                raise ValueError(f"{TRAIN_CHAT_JSONL}:{line_number} missing weak fields: {missing_fields}")

            docid = str(record.get("docid", ""))
            if not docid:
                raise ValueError(f"{TRAIN_CHAT_JSONL}:{line_number} has an empty docid.")

            article = article_text_from_messages(messages)
            row = {
                "docid": docid,
                "article_text": article,
                "article_character_length": len(article),
                "article_word_count": word_count(article),
            }
            for field in WEAK_FIELDS:
                row[field] = str(parsed.get(field, ""))
            rows.append(row)

    df = pd.DataFrame(rows)
    if len(df) != EXPECTED_TRAIN_EXAMPLES:
        raise ValueError(f"Loaded {len(df)} training examples; expected {EXPECTED_TRAIN_EXAMPLES}.")
    duplicate_docids = df.loc[df["docid"].duplicated(), "docid"].tolist()
    if duplicate_docids:
        raise ValueError(f"Training data has duplicate docids. Examples: {duplicate_docids[:10]}")
    if df["docid"].nunique() != EXPECTED_TRAIN_EXAMPLES:
        raise ValueError(f"Training data has {df['docid'].nunique()} unique docids; expected {EXPECTED_TRAIN_EXAMPLES}.")
    return df


def literal_occurrence_count(article_text: Any, label: Any) -> int:
    label_text = str(label).strip()
    if not label_text or is_na_like(label_text):
        return 0
    return str(article_text).lower().count(label_text.lower())


def gold_token_coverage(article_text: Any, label: Any) -> dict[str, Any]:
    gold_tokens = set(word_tokens(label))
    article_tokens = set(word_tokens(article_text))
    if not gold_tokens:
        return {
            "token_coverage": 0.0,
            "any_gold_token_in_article": False,
            "all_gold_tokens_in_article": False,
        }
    overlap = gold_tokens & article_tokens
    return {
        "token_coverage": len(overlap) / len(gold_tokens),
        "any_gold_token_in_article": bool(overlap),
        "all_gold_tokens_in_article": len(overlap) == len(gold_tokens),
    }


def first_token_context(article_text: Any, label: Any, radius: int = 150) -> str:
    article = str(article_text)
    for token in word_tokens(label):
        match = re.search(rf"\b{re.escape(token)}\b", article, flags=re.IGNORECASE)
        if match:
            start = max(match.start() - radius, 0)
            end = min(match.end() + radius, len(article))
            prefix = "..." if start > 0 else ""
            suffix = "..." if end < len(article) else ""
            return prefix + article[start:end].replace("\n", " ").strip() + suffix
    return ""


def safe_mean(values: list[float]) -> float | None:
    return float(statistics.mean(values)) if values else None


def safe_median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def safe_quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    series = pd.Series(values)
    return float(series.quantile(q))


def classify_number_structure(value: Any) -> str:
    text = str(value).strip()
    numbers = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)
    if re.search(r"\d+\s*(?:-|–|—|to)\s*\d+", text, flags=re.IGNORECASE):
        return "range"
    if len(numbers) > 1:
        return "multiple_numbers"
    if len(numbers) == 1:
        normalized_number = numbers[0].replace(",", "")
        text_without_number = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", "", text).strip()
        text_without_number = re.sub(r"[^\w]+", "", text_without_number)
        if text_without_number == "":
            return "pure_integer"
        return "integer_with_text"
    return "non_numeric_text"


def build_field_analysis(training_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    top_value_rows = []
    non_literal_rows = []

    for field in WEAK_FIELDS:
        field_values = training_df[field].astype(str)
        non_na_mask = ~field_values.map(is_na_like)
        present = training_df[non_na_mask].copy()
        na_count = int((~non_na_mask).sum())
        non_na_count = int(non_na_mask.sum())
        normalized_values = present[field].map(normalize_text)
        value_counts = Counter(normalized_values)

        for rank, (value, count) in enumerate(value_counts.most_common(20), start=1):
            top_value_rows.append(
                {
                    "field": field,
                    "normalized_value": value,
                    "count": int(count),
                    "rank": rank,
                }
            )

        label_char_lengths = [len(str(value)) for value in present[field]]
        label_word_counts = [word_count(value) for value in present[field]]
        article_word_counts = present["article_word_count"].astype(float).tolist()

        literal_count = 0
        non_literal_coverages: list[float] = []
        full_token_coverage_non_literal_count = 0
        zero_token_coverage_non_literal_count = 0

        for _, row in present.iterrows():
            gold = row[field]
            occurrences = literal_occurrence_count(row["article_text"], gold)
            if occurrences > 0:
                literal_count += 1
                continue

            coverage = gold_token_coverage(row["article_text"], gold)
            token_coverage = float(coverage["token_coverage"])
            non_literal_coverages.append(token_coverage)
            if coverage["all_gold_tokens_in_article"]:
                full_token_coverage_non_literal_count += 1
            if token_coverage == 0.0:
                zero_token_coverage_non_literal_count += 1

            non_literal_rows.append(
                {
                    "docid": row["docid"],
                    "field": field,
                    "gold": gold,
                    "token_coverage": token_coverage,
                    "any_gold_token_in_article": bool(coverage["any_gold_token_in_article"]),
                    "all_gold_tokens_in_article": bool(coverage["all_gold_tokens_in_article"]),
                    "article_context": first_token_context(row["article_text"], gold),
                    "article_word_count": int(row["article_word_count"]),
                }
            )

        singleton_label_count = sum(1 for count in value_counts.values() if count == 1)
        non_literal_count = non_na_count - literal_count
        summary_rows.append(
            {
                "field": field,
                "total_examples": int(len(training_df)),
                "non_na_count": non_na_count,
                "na_count": na_count,
                "non_na_rate": non_na_count / len(training_df),
                "unique_non_na_labels": int(len(value_counts)),
                "singleton_label_count": int(singleton_label_count),
                "literal_gold_in_article_count": int(literal_count),
                "literal_gold_in_article_rate": literal_count / non_na_count if non_na_count else 0.0,
                "non_literal_count": int(non_literal_count),
                "mean_non_literal_token_coverage": safe_mean(non_literal_coverages),
                "median_non_literal_token_coverage": safe_median(non_literal_coverages),
                "full_token_coverage_non_literal_count": int(full_token_coverage_non_literal_count),
                "zero_token_coverage_non_literal_count": int(zero_token_coverage_non_literal_count),
                "mean_label_character_length": safe_mean(label_char_lengths),
                "median_label_character_length": safe_median(label_char_lengths),
                "mean_label_word_count": safe_mean(label_word_counts),
                "median_label_word_count": safe_median(label_word_counts),
                "min_label_word_count": min(label_word_counts) if label_word_counts else None,
                "max_label_word_count": max(label_word_counts) if label_word_counts else None,
                "single_token_count": int(sum(1 for count in label_word_counts if count == 1)),
                "multi_token_count": int(sum(1 for count in label_word_counts if count > 1)),
                "mean_article_character_length_when_present": safe_mean(
                    present["article_character_length"].astype(float).tolist()
                ),
                "median_article_character_length_when_present": safe_median(
                    present["article_character_length"].astype(float).tolist()
                ),
                "p75_article_character_length_when_present": safe_quantile(
                    present["article_character_length"].astype(float).tolist(), 0.75
                ),
                "p90_article_character_length_when_present": safe_quantile(
                    present["article_character_length"].astype(float).tolist(), 0.90
                ),
                "max_article_character_length_when_present": int(present["article_character_length"].max())
                if non_na_count
                else None,
                "mean_article_word_count_when_present": safe_mean(article_word_counts),
                "median_article_word_count_when_present": safe_median(article_word_counts),
                "p75_article_word_count_when_present": safe_quantile(article_word_counts, 0.75),
                "p90_article_word_count_when_present": safe_quantile(article_word_counts, 0.90),
                "max_article_word_count_when_present": int(present["article_word_count"].max()) if non_na_count else None,
            }
        )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(top_value_rows, columns=["field", "normalized_value", "count", "rank"]),
        pd.DataFrame(
            non_literal_rows,
            columns=[
                "docid",
                "field",
                "gold",
                "token_coverage",
                "any_gold_token_in_article",
                "all_gold_tokens_in_article",
                "article_context",
                "article_word_count",
            ],
        ),
    )


def build_number_field_structure(training_df: pd.DataFrame) -> pd.DataFrame:
    field = "number_of_people_affected"
    present = training_df[~training_df[field].map(is_na_like)].copy()
    categories = present[field].map(classify_number_structure)
    counts = categories.value_counts()
    rows = []
    for category in ["pure_integer", "integer_with_text", "range", "multiple_numbers", "non_numeric_text"]:
        count = int(counts.get(category, 0))
        rows.append(
            {
                "structure_category": category,
                "count": count,
                "percentage": count / len(present) if len(present) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_density_outputs(training_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    profile_rows = []
    for _, row in training_df.iterrows():
        profile = {
            "docid": row["docid"],
            "article_word_count": int(row["article_word_count"]),
        }
        count = 0
        for field in WEAK_FIELDS:
            present = not is_na_like(row[field])
            profile[f"{field}_present"] = present
            if present:
                count += 1
        profile["weak_field_non_na_count"] = count
        profile_rows.append(profile)

    profile = pd.DataFrame(profile_rows)
    distribution = profile["weak_field_non_na_count"].value_counts().to_dict()
    density_rows = []
    for count in range(0, len(WEAK_FIELDS) + 1):
        example_count = int(distribution.get(count, 0))
        density_rows.append(
            {
                "number_of_non_na_weak_fields": count,
                "example_count": example_count,
                "percentage": example_count / len(profile) if len(profile) else 0.0,
            }
        )
    return pd.DataFrame(density_rows), profile


def build_diagnostic_section(summary: pd.DataFrame) -> dict[str, Any]:
    low_literal = summary[summary["literal_gold_in_article_rate"] < 0.5]["field"].tolist()
    high_sparsity = summary[summary["non_na_rate"] < 0.25]["field"].tolist()
    diversity_rows = []
    for _, row in summary.iterrows():
        non_na_count = int(row["non_na_count"])
        diversity_ratio = float(row["unique_non_na_labels"]) / non_na_count if non_na_count else 0.0
        if diversity_ratio >= 0.5:
            diversity_rows.append(
                {
                    "field": row["field"],
                    "unique_non_na_labels": int(row["unique_non_na_labels"]),
                    "non_na_count": non_na_count,
                    "unique_to_non_na_ratio": diversity_ratio,
                }
            )
    return {
        "fields_with_low_literal_grounding_below_0_50": low_literal,
        "fields_with_high_sparsity_non_na_rate_below_0_25": high_sparsity,
        "fields_with_high_value_diversity_unique_to_non_na_ratio_at_least_0_50": diversity_rows,
    }


def build_run_summary(
    training_df: pd.DataFrame,
    weak_field_summary: pd.DataFrame,
    number_structure: pd.DataFrame,
    weak_field_density: pd.DataFrame,
) -> dict[str, Any]:
    weakest_literal = weak_field_summary.sort_values(["literal_gold_in_article_rate", "field"]).iloc[0]
    most_sparse = weak_field_summary.sort_values(["non_na_rate", "field"]).iloc[0]
    return {
        "total_train_examples": int(len(training_df)),
        "analyzed_fields": WEAK_FIELDS,
        "per_field_non_na_rates": {
            row["field"]: float(row["non_na_rate"])
            for _, row in weak_field_summary.iterrows()
        },
        "per_field_literal_grounding_rates": {
            row["field"]: float(row["literal_gold_in_article_rate"])
            for _, row in weak_field_summary.iterrows()
        },
        "per_field_unique_label_counts": {
            row["field"]: int(row["unique_non_na_labels"])
            for _, row in weak_field_summary.iterrows()
        },
        "weakest_literal_grounding_field": {
            "field": weakest_literal["field"],
            "literal_gold_in_article_rate": float(weakest_literal["literal_gold_in_article_rate"]),
        },
        "most_sparse_field": {
            "field": most_sparse["field"],
            "non_na_rate": float(most_sparse["non_na_rate"]),
        },
        "number_field_structural_distribution": number_structure.to_dict("records"),
        "weak_field_density_distribution": weak_field_density.to_dict("records"),
        "machine_generated_diagnostics": build_diagnostic_section(weak_field_summary),
        "input_file": str(TRAIN_CHAT_JSONL),
        "validation_or_test_data_used": False,
    }


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    training_df = load_training_records()
    weak_field_summary, top_values, non_literal = build_field_analysis(training_df)
    number_structure = build_number_field_structure(training_df)
    weak_field_density, per_example_profile = build_density_outputs(training_df)
    run_summary = build_run_summary(training_df, weak_field_summary, number_structure, weak_field_density)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    weak_field_summary.to_csv(OUTPUT_DIR / "weak_field_summary.csv", index=False, encoding="utf-8")
    top_values.to_csv(OUTPUT_DIR / "top_values_by_field.csv", index=False, encoding="utf-8")
    non_literal.to_csv(OUTPUT_DIR / "non_literal_labels.csv", index=False, encoding="utf-8")
    number_structure.to_csv(OUTPUT_DIR / "number_field_structure.csv", index=False, encoding="utf-8")
    weak_field_density.to_csv(OUTPUT_DIR / "weak_field_density.csv", index=False, encoding="utf-8")
    per_example_profile.to_csv(OUTPUT_DIR / "per_example_weak_field_profile.csv", index=False, encoding="utf-8")
    write_json(OUTPUT_DIR / "run_summary.json", run_summary)

    print("FORCE training weak-field analysis completed.")
    print(f"Training examples: {len(training_df)}")
    print(f"Analyzed fields: {', '.join(WEAK_FIELDS)}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
