"""Select transparent few-shot candidates from the SFT TRAIN split only.

The script never reads the SFT dev split or the official FORCE validation set.
It produces ranked evidence for human review; it does not create or lock a
final few-shot demonstration file.
"""

from __future__ import annotations

import os
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


EVAL_FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
EXTRACTION_FIELDS = EVAL_FIELDS[1:]
EVENT_CLASSES = ["Food Recall", "Foodborne Disease Outbreak", "Neither"]
MISSING_VALUES = {
    "",
    "n/a",
    "na",
    "none",
    "null",
    "not available",
    "not applicable",
    "not mentioned",
    "not specified",
    "-",
}
DEFAULT_TRAIN_JSONL = Path("data/sft/direct_json_v2/train_chat.jsonl")
DEFAULT_OUTPUT_DIR = Path(
    "outputs/llama3_1_8b_lora_sft_eval/fewshot_3shot_dev_v1/candidate_selection"
)
DEFAULT_LOCAL_TOKENIZER = Path(
    "outputs/llama3_1_8b_lora_sft/"
    "direct_json_v2_response_only_full_1epoch/final_adapter"
)

# These TRAIN docids were already identified in the deterministic FORCE data
# review as unusable, noncanonical, or annotation-conflicting near duplicates.
# Excluding them avoids using known review cases as demonstrations; this list
# is unrelated to model performance on SFT dev or official validation.
KNOWN_MANUAL_REVIEW_DOCIDS = {
    os.environ["FORCE_CASE_013"],
    os.environ["FORCE_CASE_007"],
    os.environ["FORCE_CASE_021"],
    os.environ["FORCE_CASE_022"],
    os.environ["FORCE_CASE_023"],
    os.environ["FORCE_CASE_019"],
    os.environ["FORCE_CASE_020"],
    os.environ["FORCE_CASE_009"],
    os.environ["FORCE_CASE_015"],
    os.environ["FORCE_CASE_024"],
    os.environ["FORCE_CASE_010"],
    os.environ["FORCE_CASE_017"],
    os.environ["FORCE_CASE_018"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank train-only FORCE few-shot demonstration candidates."
    )
    parser.add_argument("--train_jsonl", type=Path, default=DEFAULT_TRAIN_JSONL)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument(
        "--tokenizer_source",
        type=Path,
        default=DEFAULT_LOCAL_TOKENIZER,
        help="Local Llama tokenizer directory. No remote download is attempted.",
    )
    return parser.parse_args()


def is_missing(value: Any) -> bool:
    return str(value).strip().lower() in MISSING_VALUES


def presence_pattern(labels: dict[str, str]) -> tuple[bool, ...]:
    """Return field presence in the fixed EXTRACTION_FIELDS order.

    Literal ``Unknown`` is intentionally present. FORCE uses it as a labelled
    cause value in three TRAIN rows, while canonical missing values are ``N/A``.
    """
    return tuple(not is_missing(labels[field]) for field in EXTRACTION_FIELDS)


def pattern_code(pattern: tuple[bool, ...]) -> str:
    return "".join("1" if present else "0" for present in pattern)


def pattern_description(pattern: tuple[bool, ...]) -> str:
    return "; ".join(
        f"{field}={'present' if present else 'N/A'}"
        for field, present in zip(EXTRACTION_FIELDS, pattern)
    )


def pattern_from_code(code: str) -> tuple[bool, ...]:
    return tuple(character == "1" for character in code)


def extract_article(messages: list[dict[str, Any]]) -> str:
    user_messages = [message for message in messages if message.get("role") == "user"]
    if len(user_messages) != 1:
        raise ValueError(f"Expected exactly one user message, found {len(user_messages)}.")
    content = str(user_messages[0].get("content", ""))
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start < 0 or end <= start:
        raise ValueError("Could not locate the quoted article in the user message.")
    return content[start + len(marker) : end]


def extract_labels(messages: list[dict[str, Any]]) -> tuple[dict[str, str], str]:
    assistant_messages = [
        message for message in messages if message.get("role") == "assistant"
    ]
    if len(assistant_messages) != 1:
        raise ValueError(
            f"Expected exactly one assistant message, found {len(assistant_messages)}."
        )
    assistant_content = str(assistant_messages[0].get("content", ""))
    parsed = json.loads(assistant_content)
    if not isinstance(parsed, dict):
        raise ValueError("Assistant response is not a JSON object.")
    if list(parsed.keys()) != EVAL_FIELDS:
        raise ValueError(
            f"Assistant keys/order differ from the seven expected fields: {list(parsed.keys())}"
        )
    if not all(isinstance(parsed[field], str) for field in EVAL_FIELDS):
        raise ValueError("Every assistant field must contain a string.")
    return {field: parsed[field] for field in EVAL_FIELDS}, assistant_content


def load_local_tokenizer(tokenizer_source: Path) -> tuple[Any | None, str]:
    if not tokenizer_source.is_dir():
        return None, "estimated_chars_div_4_local_tokenizer_unavailable"
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None, "estimated_chars_div_4_transformers_unavailable"

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    return tokenizer, f"exact_{tokenizer_source.as_posix()}"


def count_tokens(text: str, tokenizer: Any | None) -> int:
    if tokenizer is not None:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])
    return math.ceil(len(text) / 4)


def normalize_for_duplicate_check(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def quality_issues(article: str) -> list[str]:
    issues = []
    stripped = article.strip()
    if len(stripped) < 80:
        issues.append("too_short_under_80_chars")
    if len(stripped) > 8000:
        issues.append("long_over_8000_chars")
    if re.search(r"<[^>]+>", stripped):
        issues.append("html_tag_detected")
    if "�" in stripped or "\x00" in stripped:
        issues.append("malformed_character_detected")
    if stripped.lower().startswith(("http://", "https://", "www.")) and " " not in stripped:
        issues.append("url_only")
    if (
        "table below shows outbreak investigations being managed by fda's core response teams"
        in stripped.lower()
    ):
        issues.append("ambiguous_fda_core_investigation_table")
    return issues


def ranking_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    return (
        candidate["distance_to_modal_pattern"],
        -candidate["pattern_train_count"],
        candidate["article_token_length"],
        candidate["article_character_length"],
        candidate["source_row_index"],
    )


def build_candidates(
    train_jsonl: Path,
    tokenizer: Any | None,
    token_length_method: str,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    if not train_jsonl.is_file():
        raise FileNotFoundError(f"Missing SFT train JSONL: {train_jsonl}")

    candidates = []
    rejected_counts: dict[str, int] = {}
    seen_article_hashes = set()
    class_row_counts = Counter()
    field_present_counts = {
        event_class: Counter() for event_class in EVENT_CLASSES
    }
    pattern_counts = {
        event_class: Counter() for event_class in EVENT_CLASSES
    }

    with train_jsonl.open("r", encoding="utf-8") as handle:
        for source_row_index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            docid = str(record.get("docid", ""))
            messages = record.get("messages", [])
            try:
                article = extract_article(messages)
                labels, assistant_content = extract_labels(messages)
            except (ValueError, json.JSONDecodeError) as error:
                reason = f"malformed_record:{type(error).__name__}"
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                continue

            event_class = labels["food_safety_event"]
            if event_class not in EVENT_CLASSES:
                reason = "noncanonical_event_class"
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                continue

            # Representativeness is estimated from every valid row in the SFT
            # TRAIN split. Candidate-only exclusions below do not alter these
            # empirical class statistics.
            pattern = presence_pattern(labels)
            code = pattern_code(pattern)
            class_row_counts[event_class] += 1
            pattern_counts[event_class][code] += 1
            for field, present in zip(EXTRACTION_FIELDS, pattern):
                field_present_counts[event_class][field] += int(present)

            if docid in KNOWN_MANUAL_REVIEW_DOCIDS:
                reason = "known_manual_review_case"
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                continue

            normalized_article = normalize_for_duplicate_check(article)
            article_hash = hashlib.sha256(normalized_article.encode("utf-8")).hexdigest()
            if article_hash in seen_article_hashes:
                reason = "exact_duplicate_article"
                rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                continue
            seen_article_hashes.add(article_hash)

            issues = quality_issues(article)
            if issues:
                for reason in issues:
                    rejected_counts[reason] = rejected_counts.get(reason, 0) + 1
                continue

            extraction_coverage = sum(
                not is_missing(labels[field]) for field in EXTRACTION_FIELDS
            )
            preview = re.sub(r"\s+", " ", article).strip()[:400]
            candidate = {
                "source_row_index": source_row_index,
                "source_line_number": source_row_index + 1,
                "docid": docid,
                "event_class": event_class,
                "article_character_length": len(article),
                "article_token_length": count_tokens(article, tokenizer),
                "token_length_method": token_length_method,
                "extraction_field_coverage_count": extraction_coverage,
                "presence_pattern_code": code,
                "presence_pattern": pattern_description(pattern),
                "article_preview": preview,
                "article": article,
                "assistant_json": assistant_content,
                "quality_issues": issues,
            }
            candidate.update(labels)
            candidates.append(candidate)

    class_statistics: dict[str, Any] = {}
    for event_class in EVENT_CLASSES:
        row_count = class_row_counts[event_class]
        if row_count == 0:
            raise ValueError(f"No valid TRAIN rows found for {event_class}.")
        maximum_pattern_count = max(pattern_counts[event_class].values())
        modal_codes = sorted(
            code
            for code, count in pattern_counts[event_class].items()
            if count == maximum_pattern_count
        )
        class_statistics[event_class] = {
            "train_row_count": row_count,
            "field_presence": {
                field: {
                    "present_count": field_present_counts[event_class][field],
                    "presence_rate": field_present_counts[event_class][field] / row_count,
                }
                for field in EXTRACTION_FIELDS
            },
            "modal_presence_pattern_codes": modal_codes,
            "modal_presence_patterns": [
                pattern_description(pattern_from_code(code)) for code in modal_codes
            ],
            "modal_pattern_count": maximum_pattern_count,
            "modal_pattern_rate": maximum_pattern_count / row_count,
            "presence_pattern_frequencies": [
                {
                    "presence_pattern_code": code,
                    "presence_pattern": pattern_description(pattern_from_code(code)),
                    "count": count,
                    "rate": count / row_count,
                }
                for code, count in sorted(
                    pattern_counts[event_class].items(),
                    key=lambda item: (-item[1], item[0]),
                )
            ],
        }

    for candidate in candidates:
        event_class = candidate["event_class"]
        candidate_pattern = pattern_from_code(candidate["presence_pattern_code"])
        modal_patterns = [
            pattern_from_code(code)
            for code in class_statistics[event_class]["modal_presence_pattern_codes"]
        ]
        candidate["distance_to_modal_pattern"] = min(
            sum(left != right for left, right in zip(candidate_pattern, modal_pattern))
            for modal_pattern in modal_patterns
        )
        candidate["pattern_train_count"] = pattern_counts[event_class][
            candidate["presence_pattern_code"]
        ]
        candidate["pattern_train_rate"] = (
            candidate["pattern_train_count"] / class_row_counts[event_class]
        )

    return candidates, rejected_counts, class_statistics


def write_outputs(
    output_dir: Path,
    candidates: list[dict[str, Any]],
    rejected_counts: dict[str, int],
    class_statistics: dict[str, Any],
    train_jsonl: Path,
    top_k: int,
    token_length_method: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ranked_candidates = []
    for event_class in EVENT_CLASSES:
        class_candidates = sorted(
            [candidate for candidate in candidates if candidate["event_class"] == event_class],
            key=ranking_key,
        )
        for rank, candidate in enumerate(class_candidates[:top_k], start=1):
            ranked = dict(candidate)
            ranked["rank_within_class"] = rank
            ranked["provisional_recommendation"] = rank == 1
            if candidate["distance_to_modal_pattern"] == 0:
                match_text = "matches the class modal presence pattern exactly"
            else:
                match_text = (
                    f"is {candidate['distance_to_modal_pattern']} field(s) from the "
                    "closest class modal presence pattern"
                )
            ranked["representativeness_reason"] = (
                f"{match_text}; this exact pattern occurs in "
                f"{candidate['pattern_train_count']}/"
                f"{class_statistics[event_class]['train_row_count']} TRAIN rows "
                f"({candidate['pattern_train_rate']:.2%}). Ties are resolved by "
                "shorter token/character length and then source row order."
            )
            ranked_candidates.append(ranked)

    json_payload = {
        "selection_status": "candidates_only_not_final_fixed_demonstrations",
        "source_file": str(train_jsonl),
        "source_split": "SFT train only",
        "sft_dev_used": False,
        "official_validation_used": False,
        "ranking_is_deterministic": True,
        "token_length_method": token_length_method,
        "presence_definition": {
            "missing_values": sorted(MISSING_VALUES),
            "literal_Unknown_is_present": True,
            "reason": "FORCE TRAIN contains literal Unknown as a preserved cause annotation rather than canonical N/A.",
        },
        "class_presence_statistics": class_statistics,
        "selection_logic": {
            "all": "valid seven-string-key JSON, unique article, 80-8000 chars, no HTML/malformed/url-only text, no ambiguous FDA CORE table, and not a known FORCE manual-review case",
            "ranking": "minimum Hamming distance from the class modal presence pattern(s), then higher empirical frequency of the exact pattern, shorter token length, shorter character length, and source row order",
            "statistics_population": "all valid canonical rows in the 2,855-row SFT TRAIN split, before candidate-only quality/manual-review/deduplication exclusions",
        },
        "rejected_counts": rejected_counts,
        "candidates": ranked_candidates,
    }
    with (output_dir / "fewshot_candidates_top10_per_class.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(json_payload, handle, indent=2, ensure_ascii=False)

    csv_columns = [
        "rank_within_class",
        "provisional_recommendation",
        "source_row_index",
        "source_line_number",
        "docid",
        "event_class",
        "article_character_length",
        "article_token_length",
        "token_length_method",
        "extraction_field_coverage_count",
        "presence_pattern_code",
        "presence_pattern",
        "distance_to_modal_pattern",
        "pattern_train_count",
        "pattern_train_rate",
        "representativeness_reason",
        *EVAL_FIELDS,
        "article_preview",
    ]
    with (output_dir / "fewshot_candidates_top10_per_class.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ranked_candidates)

    with (output_dir / "class_field_presence_rates.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        columns = ["event_class", "train_row_count", "field", "present_count", "presence_rate"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for event_class in EVENT_CLASSES:
            for field in EXTRACTION_FIELDS:
                field_stats = class_statistics[event_class]["field_presence"][field]
                writer.writerow(
                    {
                        "event_class": event_class,
                        "train_row_count": class_statistics[event_class]["train_row_count"],
                        "field": field,
                        **field_stats,
                    }
                )

    with (output_dir / "class_presence_pattern_frequencies.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        columns = [
            "event_class",
            "train_row_count",
            "is_modal",
            "presence_pattern_code",
            "presence_pattern",
            "count",
            "rate",
        ]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for event_class in EVENT_CLASSES:
            modal_codes = set(
                class_statistics[event_class]["modal_presence_pattern_codes"]
            )
            for row in class_statistics[event_class]["presence_pattern_frequencies"]:
                writer.writerow(
                    {
                        "event_class": event_class,
                        "train_row_count": class_statistics[event_class]["train_row_count"],
                        "is_modal": row["presence_pattern_code"] in modal_codes,
                        **row,
                    }
                )

    with (output_dir / "class_presence_statistics.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(class_statistics, handle, indent=2, ensure_ascii=False)

    summary = {
        "train_rows_read": sum(1 for line in train_jsonl.open("r", encoding="utf-8") if line.strip()),
        "eligible_candidate_counts": {
            event_class: sum(
                candidate["event_class"] == event_class for candidate in candidates
            )
            for event_class in EVENT_CLASSES
        },
        "top_k_saved_per_class": top_k,
        "provisional_recommended_docids": {
            event_class: next(
                candidate["docid"]
                for candidate in ranked_candidates
                if candidate["event_class"] == event_class
                and candidate["provisional_recommendation"]
            )
            for event_class in EVENT_CLASSES
        },
        "token_length_method": token_length_method,
        "class_presence_statistics": class_statistics,
        "final_demonstrations_locked": False,
        "sft_dev_used": False,
        "official_validation_used": False,
    }
    with (output_dir / "candidate_selection_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print(f"Saved {len(ranked_candidates)} ranked candidates to: {output_dir}")
    for event_class in EVENT_CLASSES:
        statistics = class_statistics[event_class]
        rates = ", ".join(
            f"{field}={statistics['field_presence'][field]['presence_rate']:.2%}"
            for field in EXTRACTION_FIELDS
        )
        print(f"{event_class} TRAIN presence rates ({statistics['train_row_count']} rows): {rates}")
        print(
            f"{event_class} modal pattern(s): "
            + " | ".join(statistics["modal_presence_patterns"])
            + f" ({statistics['modal_pattern_count']} rows, "
            f"{statistics['modal_pattern_rate']:.2%})"
        )
        recommended = next(
            candidate
            for candidate in ranked_candidates
            if candidate["event_class"] == event_class
            and candidate["provisional_recommendation"]
        )
        print(
            f"Provisional {event_class} recommendation: docid={recommended['docid']} "
            f"pattern={recommended['presence_pattern_code']} "
            f"tokens={recommended['article_token_length']} method={token_length_method}. "
            f"{recommended['representativeness_reason']}"
        )
    print("No final three-shot demonstration file was created.")


def main() -> None:
    args = parse_args()
    if args.top_k < 10:
        raise ValueError("--top_k must be at least 10.")
    tokenizer, token_length_method = load_local_tokenizer(args.tokenizer_source)
    candidates, rejected_counts, class_statistics = build_candidates(
        args.train_jsonl,
        tokenizer,
        token_length_method,
    )
    write_outputs(
        args.output_dir,
        candidates,
        rejected_counts,
        class_statistics,
        args.train_jsonl,
        args.top_k,
        token_length_method,
    )


if __name__ == "__main__":
    main()
