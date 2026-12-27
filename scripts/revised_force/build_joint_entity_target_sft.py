"""Build uncapped joint candidate-to-target SFT data for revised FORCE.

Local execution is tokenizer-free. It never trains a model, runs inference,
submits jobs, or changes source datasets. Optional candidate caps are disabled
unless --apply-caps is supplied after a TC1 exact-token audit is reviewed.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORCE_PATH = PROJECT_ROOT / "data" / "processed" / "force_2025" / "train.csv"
DIRECT_DIR = PROJECT_ROOT / "data" / "sft" / "direct_json_v2"
REVISED_PATH = (
    PROJECT_ROOT
    / "data"
    / "revised_force"
    / "entity_only_v1"
    / "revised_entity_only.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "revised_force"
    / "sft"
    / "joint_entity_target_v1"
)

EXPECTED_RECORDS = 3_172
EXPECTED_TRAIN = 2_855
EXPECTED_DEV = 317
EXPECTED_REVISED_EVENT_CHANGES = 233

FINAL_FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
ENTITY_FIELDS = FINAL_FIELDS[1:]
PROPOSED_CAPS = {
    "organization": 8,
    "product": 10,
    "cause": 8,
    "disease": 8,
    "number_of_people_affected": 10,
    "location": 12,
}
MISSING_VALUES = {"", "n/a", "na", "none", "null", "nan", "unknown"}
SANITY_SEED = "joint_entity_target_v1_sanity_examples"

SYSTEM_PROMPT = (
    "You are an information extraction system for food safety news monitoring. "
    "Return only valid JSON."
)

USER_PROMPT_TEMPLATE = '''Read the article and extract entity candidates and the final food safety answer.

Return only a valid JSON object with exactly this structure:
{{
  "entity_candidates": {{
    "organization": [],
    "product": [],
    "cause": [],
    "disease": [],
    "number_of_people_affected": [],
    "location": []
  }},
  "final_answer": {{
    "food_safety_event": "",
    "organization": "",
    "product": "",
    "cause": "",
    "disease": "",
    "number_of_people_affected": "",
    "location": ""
  }}
}}

Rules:
- Do not include markdown, explanations, reasoning, relationships, or relation triples.
- entity_candidates values must be JSON lists of strings. Preserve distinct supported mentions and their article order.
- final_answer values must be strings. Use "N/A" when no final value is available.
- The final answer must select the concise document-level food safety targets, not merely copy every candidate.

Article:
"""{article_text}"""
'''


def text_value(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def normalized_docid(value: Any) -> str:
    result = text_value(value).strip()
    if result.endswith(".0") and result[:-2].isdigit():
        return result[:-2]
    return result


def is_missing(value: Any) -> bool:
    return html.unescape(text_value(value)).strip().casefold() in MISSING_VALUES


def normalize_match_text(value: Any) -> str:
    result = html.unescape(text_value(value))
    result = unicodedata.normalize("NFKC", result).casefold()
    result = result.replace("&", " and ")
    result = re.sub(r"[’'`]", "", result)
    result = re.sub(r"[^a-z0-9]+", " ", result)
    return re.sub(r"\s+", " ", result).strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def assistant_json(record: dict[str, Any]) -> dict[str, Any]:
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise TypeError("SFT record has no messages list")
    assistants = [message for message in messages if message.get("role") == "assistant"]
    if len(assistants) != 1:
        raise ValueError(f"Expected one assistant message, found {len(assistants)}")
    parsed = json.loads(assistants[0].get("content", ""))
    if not isinstance(parsed, dict):
        raise TypeError("Assistant content is not a JSON object")
    return parsed


def article_from_direct_record(record: dict[str, Any]) -> str:
    messages = record.get("messages", [])
    users = [message for message in messages if message.get("role") == "user"]
    if len(users) != 1:
        raise ValueError(f"Expected one user message, found {len(users)}")
    content = text_value(users[0].get("content"))
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start < 0 or end <= start:
        raise ValueError("Could not extract article text from direct_json_v2 user prompt")
    return content[start + len(marker) : end]


def parse_mentions(value: Any, field: str, docid: str) -> tuple[list[str], int]:
    parsed = json.loads(text_value(value))
    if not isinstance(parsed, list) or any(not isinstance(item, str) for item in parsed):
        raise TypeError(f"docid={docid} {field}_mentions is not a string list")
    result: list[str] = []
    seen: set[str] = set()
    removed = 0
    for raw in parsed:
        mention = raw.strip()
        if not mention:
            raise ValueError(f"docid={docid} {field}_mentions contains a blank mention")
        if mention in seen:
            removed += 1
            continue
        seen.add(mention)
        result.append(mention)
    return result, removed


def validate_source_lineage(
    force: pd.DataFrame,
    revised: pd.DataFrame,
    direct_splits: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    if len(force) != EXPECTED_RECORDS or len(revised) != EXPECTED_RECORDS:
        raise ValueError("FORCE and revised sources must each contain 3,172 rows")
    if force["docid"].nunique() != EXPECTED_RECORDS:
        raise ValueError("FORCE docids are not unique")
    if revised["docid"].nunique() != EXPECTED_RECORDS:
        raise ValueError("Revised docids are not unique")

    force_ids = set(force["docid"])
    revised_ids = set(revised["docid"])
    if force_ids != revised_ids:
        raise ValueError("FORCE and revised docid sets differ")

    event_comparison = force[["docid", "food_safety_event"]].merge(
        revised[["docid", "revised_event_type"]], on="docid", validate="one_to_one"
    )
    revised_event_changes = int(
        (
            event_comparison["food_safety_event"]
            != event_comparison["revised_event_type"]
        ).sum()
    )
    if revised_event_changes != EXPECTED_REVISED_EVENT_CHANGES:
        raise ValueError(
            f"Expected 233 revised event-label changes, found {revised_event_changes}"
        )

    split_ids: dict[str, list[str]] = {}
    expected_counts = {"train": EXPECTED_TRAIN, "dev": EXPECTED_DEV}
    for split, records in direct_splits.items():
        ids = [normalized_docid(record.get("docid")) for record in records]
        if len(ids) != expected_counts[split] or len(set(ids)) != len(ids):
            raise ValueError(f"{split} membership count/uniqueness failed")
        split_ids[split] = ids
    if set(split_ids["train"]) & set(split_ids["dev"]):
        raise ValueError("Train and dev memberships overlap")
    if set(split_ids["train"]) | set(split_ids["dev"]) != force_ids:
        raise ValueError("Train/dev union does not equal the 3,172 FORCE training docids")

    force_by_id = force.set_index("docid")
    direct_target_matches = Counter()
    direct_article_exact_matches = 0
    direct_article_stripped_matches = 0
    for split, records in direct_splits.items():
        for record in records:
            docid = normalized_docid(record["docid"])
            direct_target = assistant_json(record)
            if set(direct_target) != set(FINAL_FIELDS):
                raise ValueError(f"docid={docid} direct target schema differs")
            for field in FINAL_FIELDS:
                if text_value(direct_target[field]) != text_value(force_by_id.at[docid, field]):
                    raise ValueError(f"docid={docid} direct target differs from FORCE: {field}")
                direct_target_matches[field] += 1
            direct_article = article_from_direct_record(record)
            force_article = text_value(force_by_id.at[docid, "text"])
            if direct_article == force_article:
                direct_article_exact_matches += 1
            if direct_article.strip() != force_article.strip():
                raise ValueError(f"docid={docid} direct article differs from FORCE text")
            direct_article_stripped_matches += 1

    return {
        "source_record_count": EXPECTED_RECORDS,
        "force_unique_docids": int(force["docid"].nunique()),
        "revised_unique_docids": int(revised["docid"].nunique()),
        "docid_sets_identical": True,
        "train_count": len(split_ids["train"]),
        "dev_count": len(split_ids["dev"]),
        "train_dev_disjoint": True,
        "train_dev_union_matches_force": True,
        "original_force_event_labels_used": EXPECTED_RECORDS,
        "revised_event_labels_excluded": True,
        "force_vs_revised_event_label_differences": revised_event_changes,
        "direct_article_exact_matches_force": direct_article_exact_matches,
        "direct_article_stripped_matches_force": direct_article_stripped_matches,
        "direct_target_matches_force": dict(direct_target_matches),
        "split_ids": split_ids,
    }


def candidate_match(target: str, mentions: list[str]) -> tuple[bool, bool]:
    if is_missing(target):
        return False, False
    stripped_target = target.strip()
    normalized_target = normalize_match_text(target)
    exact = any(stripped_target == mention for mention in mentions)
    normalized = bool(normalized_target) and any(
        normalized_target == normalize_match_text(mention) for mention in mentions
    )
    return exact, normalized


def apply_cap(
    mentions: list[str], target: str, cap: int
) -> tuple[list[str], dict[str, Any] | None]:
    if len(mentions) <= cap:
        return mentions, None
    normalized_target = "" if is_missing(target) else normalize_match_text(target)
    matching_indices = [
        index
        for index, mention in enumerate(mentions)
        if normalized_target and normalize_match_text(mention) == normalized_target
    ]
    selected = matching_indices[:cap]
    for index in range(len(mentions)):
        if len(selected) >= cap:
            break
        if index not in selected:
            selected.append(index)
    selected = sorted(selected)
    selected_set = set(selected)
    capped = [mentions[index] for index in selected]
    return capped, {
        "original_count": len(mentions),
        "capped_count": len(capped),
        "removed_count": len(mentions) - len(capped),
        "target_had_normalized_match_before": bool(matching_indices),
        "target_match_retained": bool(set(matching_indices) & selected_set),
        "removed_mentions": [
            mention for index, mention in enumerate(mentions) if index not in selected_set
        ],
    }


def build_examples(
    force: pd.DataFrame,
    revised: pd.DataFrame,
    split_by_docid: dict[str, str],
    article_by_docid: dict[str, str],
    apply_caps: bool,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    force_by_id = force.set_index("docid")
    examples: dict[str, dict[str, Any]] = {}
    cap_rows: list[dict[str, Any]] = []
    dedup_removed = Counter()

    for revised_row in revised.to_dict(orient="records"):
        docid = revised_row["docid"]
        force_row = force_by_id.loc[docid]
        candidates: dict[str, list[str]] = {}
        for field in ENTITY_FIELDS:
            mentions, removed = parse_mentions(revised_row[f"{field}_mentions"], field, docid)
            dedup_removed[field] += removed
            if apply_caps:
                mentions, cap_info = apply_cap(
                    mentions, text_value(force_row[field]), PROPOSED_CAPS[field]
                )
                if cap_info is not None:
                    cap_rows.append(
                        {
                            "docid": docid,
                            "split": split_by_docid[docid],
                            "field": field,
                            **{key: value for key, value in cap_info.items() if key != "removed_mentions"},
                            "removed_mentions": json.dumps(
                                cap_info["removed_mentions"], ensure_ascii=False, separators=(",", ":")
                            ),
                        }
                    )
            candidates[field] = mentions

        final_answer = {field: text_value(force_row[field]) for field in FINAL_FIELDS}
        article_text = article_by_docid[docid]
        target = {"entity_candidates": candidates, "final_answer": final_answer}
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": USER_PROMPT_TEMPLATE.format(
                    article_text=article_text
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(target, ensure_ascii=False, indent=2),
            },
        ]
        examples[docid] = {
            "docid": docid,
            "messages": messages,
            "article_text": article_text,
            "entity_candidates": candidates,
            "final_answer": final_answer,
        }
    return examples, cap_rows, dict(dedup_removed)


def validate_joint_record(record: dict[str, Any]) -> None:
    if set(record) != {"docid", "messages"}:
        raise ValueError("Joint JSONL record must contain only docid and messages")
    if not record["docid"]:
        raise ValueError("Joint JSONL docid is blank")
    messages = record["messages"]
    if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("Joint messages must have system/user/assistant roles")
    user_content = messages[1].get("content", "")
    if 'Article:\n"""' not in user_content:
        raise ValueError("Joint user prompt has no article marker")
    forbidden = ["xml_output", "relationship triples", "revised entity annotations:"]
    if any(value in user_content.casefold() for value in forbidden):
        raise ValueError("Joint user prompt contains forbidden supervision content")
    target = json.loads(messages[2].get("content", ""))
    if list(target) != ["entity_candidates", "final_answer"]:
        raise ValueError("Joint target top-level schema/order differs")
    candidates = target["entity_candidates"]
    final_answer = target["final_answer"]
    if list(candidates) != ENTITY_FIELDS or list(final_answer) != FINAL_FIELDS:
        raise ValueError("Joint nested schema/order differs")
    for field in ENTITY_FIELDS:
        if not isinstance(candidates[field], list):
            raise TypeError(f"Candidate field is not a list: {field}")
        if any(not isinstance(value, str) or not value for value in candidates[field]):
            raise TypeError(f"Candidate field has invalid strings: {field}")
        if len(candidates[field]) != len(set(candidates[field])):
            raise ValueError(f"Candidate field has exact duplicates: {field}")
    if any(not isinstance(final_answer[field], str) for field in FINAL_FIELDS):
        raise TypeError("Final-answer values must all be strings")


def percentile(values: list[int], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def percentage(count: int, denominator: int) -> float:
    return round(100.0 * count / denominator, 4) if denominator else 0.0


def build_coverage_outputs(
    examples: dict[str, dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    summary_rows = []
    distribution_rows = []
    detail_rows: list[dict[str, Any]] = []
    total_records = len(examples)

    for field in ENTITY_FIELDS:
        field_details = []
        for docid, example in examples.items():
            target = example["final_answer"][field]
            mentions = example["entity_candidates"][field]
            exact, normalized = candidate_match(target, mentions)
            row = {
                "docid": docid,
                "field": field,
                "force_is_na": is_missing(target),
                "force_target_exact_match": exact,
                "force_target_normalized_match": normalized,
                "force_target_normalized_match_only": normalized and not exact,
                "force_target_absent": not is_missing(target) and not normalized,
                "candidate_count": len(mentions),
                "candidate_list_empty": len(mentions) == 0,
                "candidate_list_singleton": len(mentions) == 1,
                "candidate_list_multiple": len(mentions) > 1,
            }
            field_details.append(row)
            detail_rows.append(row)

        counts = [row["candidate_count"] for row in field_details]
        force_na = sum(row["force_is_na"] for row in field_details)
        force_populated = total_records - force_na
        exact = sum(row["force_target_exact_match"] for row in field_details)
        normalized = sum(row["force_target_normalized_match"] for row in field_details)
        normalized_only = sum(row["force_target_normalized_match_only"] for row in field_details)
        absent = sum(row["force_target_absent"] for row in field_details)
        empty = sum(row["candidate_list_empty"] for row in field_details)
        singleton = sum(row["candidate_list_singleton"] for row in field_details)
        multiple = sum(row["candidate_list_multiple"] for row in field_details)
        force_na_nonempty = sum(
            row["force_is_na"] and row["candidate_count"] > 0 for row in field_details
        )
        force_populated_empty = sum(
            not row["force_is_na"] and row["candidate_count"] == 0
            for row in field_details
        )

        summary_rows.append(
            {
                "field": field,
                "records": total_records,
                "force_na_count": force_na,
                "force_na_percentage_all_records": percentage(force_na, total_records),
                "force_populated_count": force_populated,
                "force_target_exact_match_count": exact,
                "force_target_exact_match_percentage_of_populated": percentage(exact, force_populated),
                "force_target_normalized_match_count": normalized,
                "force_target_normalized_match_percentage_of_populated": percentage(normalized, force_populated),
                "force_target_normalized_match_only_count": normalized_only,
                "force_target_absent_count": absent,
                "force_target_absent_percentage_of_populated": percentage(absent, force_populated),
                "candidate_empty_count": empty,
                "candidate_empty_percentage": percentage(empty, total_records),
                "candidate_singleton_count": singleton,
                "candidate_singleton_percentage": percentage(singleton, total_records),
                "candidate_multiple_count": multiple,
                "candidate_multiple_percentage": percentage(multiple, total_records),
                "force_na_revised_nonempty_count": force_na_nonempty,
                "force_populated_revised_empty_count": force_populated_empty,
                "total_candidate_mentions": sum(counts),
                "mean_candidate_count": round(sum(counts) / total_records, 6),
                "median_candidate_count": statistics.median(counts),
                "p90_candidate_count": round(percentile(counts, 0.90), 4),
                "p95_candidate_count": round(percentile(counts, 0.95), 4),
                "p99_candidate_count": round(percentile(counts, 0.99), 4),
                "maximum_candidate_count": max(counts),
                "records_above_proposed_cap": sum(
                    count > PROPOSED_CAPS[field] for count in counts
                ),
            }
        )
        candidate_count_frequency = Counter(counts)
        for candidate_count in sorted(candidate_count_frequency):
            count = candidate_count_frequency[candidate_count]
            distribution_rows.append(
                {
                    "field": field,
                    "candidate_count": candidate_count,
                    "record_count": count,
                    "record_percentage": percentage(count, total_records),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(distribution_rows), detail_rows


def stable_key(label: str, docid: str) -> str:
    raw = f"{SANITY_SEED}|{label}|{docid}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def select_sanity_examples(
    examples: dict[str, dict[str, Any]], detail_rows: list[dict[str, Any]]
) -> list[tuple[str, str]]:
    by_key = {(row["docid"], row["field"]): row for row in detail_rows}
    selected: list[tuple[str, str]] = []
    used: set[str] = set()

    criteria: list[tuple[str, str | None, Callable[[dict[str, Any]], bool]]] = []
    for field in ENTITY_FIELDS:
        criteria.append(
            (
                f"{field}: singleton candidate with target present",
                field,
                lambda row: row["candidate_list_singleton"]
                and row["force_target_normalized_match"],
            )
        )
    for field in ENTITY_FIELDS:
        criteria.append(
            (
                f"{field}: multiple candidates with target present",
                field,
                lambda row: row["candidate_list_multiple"]
                and row["force_target_normalized_match"],
            )
        )
    for field in ["cause", "disease", "number_of_people_affected", "location"]:
        criteria.append(
            (
                f"{field}: populated FORCE target absent from candidates",
                field,
                lambda row: row["force_target_absent"],
            )
        )
    criteria.extend(
        [
            (
                "FORCE N/A with revised non-empty candidates",
                None,
                lambda row: row["force_is_na"] and row["candidate_count"] > 0,
            ),
            (
                "Revised empty with populated FORCE target",
                None,
                lambda row: not row["force_is_na"] and row["candidate_list_empty"],
            ),
        ]
    )

    for label, field, predicate in criteria:
        eligible = [
            row
            for row in detail_rows
            if row["docid"] not in used and (field is None or row["field"] == field) and predicate(row)
        ]
        if not eligible:
            raise ValueError(f"No unused sanity example satisfies: {label}")
        chosen = min(eligible, key=lambda row: stable_key(label, row["docid"]))
        selected.append((label, chosen["docid"]))
        used.add(chosen["docid"])

    while len(selected) < 20:
        remaining = [
            example
            for docid, example in examples.items()
            if docid not in used
        ]
        chosen = max(
            remaining,
            key=lambda example: (
                sum(len(values) for values in example["entity_candidates"].values()),
                example["docid"],
            ),
        )
        label = "Very long combined candidate list"
        selected.append((label, chosen["docid"]))
        used.add(chosen["docid"])
    return selected


def build_sanity_markdown(
    selected: list[tuple[str, str]],
    examples: dict[str, dict[str, Any]],
    split_by_docid: dict[str, str],
) -> str:
    lines = [
        "# Joint entity-target SFT sanity examples",
        "",
        "These 20 examples are selected deterministically from the uncapped data. Exact rendered token lengths are intentionally pending the TC1 tokenizer audit; no local approximation is used.",
        "",
    ]
    for index, (label, docid) in enumerate(selected, start=1):
        example = examples[docid]
        excerpt = re.sub(r"\s+", " ", example["article_text"]).strip()[:700]
        target = {
            "entity_candidates": example["entity_candidates"],
            "final_answer": example["final_answer"],
        }
        lines.extend(
            [
                f"## Example {index:02d}: docid {docid}",
                "",
                f"- Split: `{split_by_docid[docid]}`",
                f"- Selection reason: {label}",
                "- Rendered sequence length: `PENDING_TC1_EXACT_TOKEN_AUDIT`",
                "",
                "Article excerpt:",
                "",
                f"> {excerpt}",
                "",
                "```json",
                json.dumps(target, ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def build_readme(apply_caps: bool) -> str:
    variant = "capped" if apply_caps else "uncapped"
    return f"""# Joint revised-entity candidate-to-target SFT v1

## Research question

Can richer revised entity supervision improve final FORCE document-level extraction when candidate recognition and final target selection are trained jointly?

## Dataset definition

The model input is article text only. The exact article string is recovered from the corresponding locked `direct_json_v2` record so trailing-whitespace handling matches the baseline. The assistant target has two structured sections: `entity_candidates` contains revised relationship-free entity mentions, while `final_answer` contains the unchanged original FORCE seven-field target, including the original FORCE `food_safety_event` label. Revised event labels, XML, relationships, triples, and free-text reasoning are excluded.

The current built variant is **{variant}**. Exact duplicate mentions are removed after whitespace trimming while first occurrence order is preserved. No semantic merging, primary-entity inference, manual correction, or incident/background filtering is applied.

## Split control

Membership and row order come directly from `data/sft/direct_json_v2/train_chat.jsonl` and `dev_chat.jsonl`: 2,855 train and 317 internal-dev records. Their disjoint union is exactly the 3,172 original FORCE training docids. Official validation is not read by the builder and is never included.

## Sequence-length control

No local approximate token counts are used. The default build is uncapped. Run the CPU-only TC1 audit with the locked Llama tokenizer and repository training template before training. Candidate caps are implemented but disabled; they require the explicit `--apply-caps` flag after audit review.

On TC1, from the repository root:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
# Activate your local research environment.
python scripts/revised_force/analyze_joint_entity_target_lengths_tc1.py
```

This tokenizer-only command does not load model weights and does not require a GPU. It writes `token_length_audit/token_length_summary.json` and `token_length_audit/over_4096_examples.csv`.

## Rebuild locally

```powershell
python scripts/revised_force/build_joint_entity_target_sft.py
```

## Optional caps (not approved or applied)

After review, the proposed caps can be materialized separately with:

```powershell
python scripts/revised_force/build_joint_entity_target_sft.py --apply-caps
```

This writes a separate `capped/` variant and cap audit; it does not overwrite the uncapped JSONL files.

## Prepared experiment controls

See `fairness_comparison.md` for the direct comparison against the locked baseline. Training and official-validation launchers are prepared but must not be submitted until the exact token audit is reviewed and the uncapped/capped decision is explicit.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply-caps",
        action="store_true",
        help="Build a separate capped variant. Disabled by default and not yet approved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    force = pd.read_csv(FORCE_PATH, dtype=str, keep_default_na=False)
    revised = pd.read_csv(REVISED_PATH, dtype=str, keep_default_na=False)
    force["docid"] = force["docid"].map(normalized_docid)
    revised["docid"] = revised["docid"].map(normalized_docid)
    direct_paths = {
        "train": DIRECT_DIR / "train_chat.jsonl",
        "dev": DIRECT_DIR / "dev_chat.jsonl",
    }
    direct_splits = {split: read_jsonl(path) for split, path in direct_paths.items()}
    lineage = validate_source_lineage(force, revised, direct_splits)
    split_by_docid = {
        docid: split
        for split, docids in lineage["split_ids"].items()
        for docid in docids
    }
    article_by_docid = {
        normalized_docid(record["docid"]): article_from_direct_record(record)
        for records in direct_splits.values()
        for record in records
    }
    if len(article_by_docid) != EXPECTED_RECORDS:
        raise ValueError("Could not recover all 3,172 locked baseline article strings")
    examples, cap_rows, dedup_removed = build_examples(
        force,
        revised,
        split_by_docid,
        article_by_docid,
        apply_caps=args.apply_caps,
    )

    output_variant = "capped" if args.apply_caps else "uncapped"
    variant_dir = OUTPUT_DIR / output_variant
    output_paths = {
        split: variant_dir / f"{split}_chat.jsonl" for split in ["train", "dev"]
    }
    output_records: dict[str, list[dict[str, Any]]] = {}
    for split in ["train", "dev"]:
        records = [
            {"docid": docid, "messages": examples[docid]["messages"]}
            for docid in lineage["split_ids"][split]
        ]
        for record in records:
            validate_joint_record(record)
        output_records[split] = records
        write_jsonl(output_paths[split], records)

    coverage, distribution, detail_rows = build_coverage_outputs(examples)
    summary = {
        "experiment": "joint_entity_target_v1",
        "variant": output_variant,
        "candidate_caps_applied": args.apply_caps,
        "proposed_caps": PROPOSED_CAPS,
        "token_lengths_computed_locally": False,
        "token_length_status": "PENDING_TC1_EXACT_TOKEN_AUDIT",
        "lineage": {key: value for key, value in lineage.items() if key != "split_ids"},
        "normalization": {
            "mention_whitespace_trimmed": True,
            "exact_duplicates_removed_preserving_first_occurrence": True,
            "semantic_merging": False,
            "primary_entity_inference": False,
            "deduplicated_mentions_removed_by_field": dedup_removed,
        },
        "capping": {
            "capped_docid_field_rows": len(cap_rows),
            "removed_mentions": sum(row["removed_count"] for row in cap_rows),
        },
        "source_sha256": {
            "force_train": sha256_file(FORCE_PATH),
            "revised_entity_only": sha256_file(REVISED_PATH),
            "direct_train": sha256_file(direct_paths["train"]),
            "direct_dev": sha256_file(direct_paths["dev"]),
        },
        "output_sha256": {
            "train_chat": sha256_file(output_paths["train"]),
            "dev_chat": sha256_file(output_paths["dev"]),
        },
        "schema": {
            "input": "article text only",
            "article_text_source": "exact article string from locked direct_json_v2 membership record",
            "assistant_top_level_keys": ["entity_candidates", "final_answer"],
            "entity_candidate_fields": ENTITY_FIELDS,
            "final_answer_fields": FINAL_FIELDS,
            "final_answer_source": "original FORCE train.csv",
            "event_label_source": "original FORCE food_safety_event",
        },
    }

    variant_dir.mkdir(parents=True, exist_ok=True)
    if args.apply_caps:
        pd.DataFrame(cap_rows).to_csv(
            variant_dir / "cap_audit.csv", index=False, encoding="utf-8"
        )
        (variant_dir / "build_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    else:
        coverage.to_csv(OUTPUT_DIR / "target_coverage_summary.csv", index=False, encoding="utf-8")
        distribution.to_csv(
            OUTPUT_DIR / "candidate_count_distribution.csv", index=False, encoding="utf-8"
        )
        selected = select_sanity_examples(examples, detail_rows)
        (OUTPUT_DIR / "sanity_examples.md").write_text(
            build_sanity_markdown(selected, examples, split_by_docid),
            encoding="utf-8",
            newline="\n",
        )
        (OUTPUT_DIR / "README.md").write_text(
            build_readme(apply_caps=False), encoding="utf-8", newline="\n"
        )
        (OUTPUT_DIR / "build_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    print(f"Built variant: {output_variant}")
    print(f"Train/dev rows: {len(output_records['train'])}/{len(output_records['dev'])}")
    print(f"Candidate caps applied: {args.apply_caps}")
    print("Token lengths: PENDING_TC1_EXACT_TOKEN_AUDIT")
    print(f"Output directory: {variant_dir}")


if __name__ == "__main__":
    main()
