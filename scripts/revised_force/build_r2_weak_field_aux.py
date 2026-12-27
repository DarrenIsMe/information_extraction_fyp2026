"""Build Experiment R2-A weak-field auxiliary SFT data.

R2-A uses only structured NER mentions and typed RE triples from the augmented
workbook. It never uses XML free-text reasoning and never replaces the original
FORCE seven-field targets. Original direct_json_v2 split membership supplies the
train/dev boundary and the article text used in each auxiliary prompt.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKBOOK_PATH = PROJECT_ROOT / "data/raw/Training_Dataset_ver3.xlsx"
ORIGINAL_TRAIN_CSV = PROJECT_ROOT / "data/processed/force_2025/train.csv"
OFFICIAL_VALIDATION_CSV = PROJECT_ROOT / "data/processed/force_2025/validation.csv"
ORIGINAL_TRAIN_JSONL = PROJECT_ROOT / "data/sft/direct_json_v2/train_chat.jsonl"
ORIGINAL_DEV_JSONL = PROJECT_ROOT / "data/sft/direct_json_v2/dev_chat.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data/revised_force/sft/r2_weak_field_aux"
ANALYSIS_DIR = PROJECT_ROOT / "data/revised_force/analysis"

ENTITY_FIELDS = [
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
TARGET_KEYS = [
    "cause_mentions",
    "disease_mentions",
    "number_affected_mentions",
    "location_mentions",
    "relationships",
]
RELATION_SPECS = {
    "disease-cause": ("disease", "cause", "developed from"),
    "disease-number_affected": ("disease", "number_of_people_affected", "affected"),
    "cause-location": ("cause", "location", "occurred in"),
    "number_affected-location": ("number_of_people_affected", "location", "in"),
}
PRIMARY_WEAK_FIELDS = ["cause", "number_of_people_affected", "location"]
FORCE_FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
EXPECTED_ALL_ROWS = 3172
EXPECTED_TRAIN_ROWS = 2855
EXPECTED_DEV_ROWS = 317
EXPECTED_VALIDATION_ROWS = 357
EXPECTED_REVISED_EVENT_DIFFERENCES = 233
SELECTION_SCORE_THRESHOLD = 2
MAX_RELATIONSHIPS_PER_TYPE = 8
MAX_MENTIONS_PER_FIELD_BEFORE_REQUIRED_ENDPOINTS = 12
MAX_RENDERED_WHITESPACE_WORDS = 2200

SYSTEM_PROMPT = (
    "You are an auxiliary evidence extraction system for food safety news monitoring. "
    "Return only valid JSON."
)

USER_PROMPT_TEMPLATE = """Identify article-supported mentions and typed relationships that can help with the weak FORCE extraction fields.

Return only a valid JSON object with exactly these five keys:
{{
  "cause_mentions": [],
  "disease_mentions": [],
  "number_affected_mentions": [],
  "location_mentions": [],
  "relationships": []
}}

Rules:
- Copy concise mentions from the article; do not choose or normalize a single final FORCE label.
- Lists may be empty when the article provides no supported mention.
- Each relationship must contain exactly: "type", "head", and "tail".
- Relationship endpoints must also appear in the corresponding mention lists.
- Do not include organization, product, event labels, or free-text reasoning.
- Do not include markdown or text outside the JSON object.

Article:
\"\"\"{article_text}\"\"\""""


def text_value(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def normalized(value: Any) -> str:
    text = html.unescape(text_value(value))
    text = unicodedata.normalize("NFKC", text).casefold()
    if text in {"", "n/a", "na", "none", "null", "nan", "unknown"}:
        return ""
    text = text.replace("&", " and ")
    text = re.sub(r"[’'`]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def canonical_label(value: Any) -> str:
    value = html.unescape(text_value(value))
    return "N/A" if normalized(value) == "" else value


def unique_mentions(values: list[Any], article_text: str) -> list[str]:
    article_normalized = normalized(article_text)
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        raw = text_value(value)
        key = normalized(raw)
        if key and key in article_normalized and key not in seen:
            seen.add(key)
            result.append(raw)
    return result


def parse_structured_xml(payload: Any, article_text: str) -> tuple[dict[str, list[str]], dict[str, list[list[str]]]]:
    root = ET.fromstring(text_value(payload))
    entity_node = root.find("NER/entities")
    relation_node = root.find("RE/relationships")
    raw_entities = json.loads(entity_node.text) if entity_node is not None and entity_node.text else {}
    raw_relationships = json.loads(relation_node.text) if relation_node is not None and relation_node.text else {}

    entities = {
        field: unique_mentions(raw_entities.get(field, []), article_text)
        for field in ENTITY_FIELDS
    }
    relationships: dict[str, list[list[str]]] = {}
    for relation_type, (head_field, tail_field, expected_predicate) in RELATION_SPECS.items():
        head_by_normalized = {normalized(item): item for item in entities[head_field]}
        tail_by_normalized = {normalized(item): item for item in entities[tail_field]}
        kept: list[list[str]] = []
        seen: set[tuple[str, str, str]] = set()
        for triple in raw_relationships.get(relation_type, []):
            if not isinstance(triple, list) or len(triple) != 3:
                continue
            head_key = normalized(triple[0])
            tail_key = normalized(triple[2])
            predicate = text_value(triple[1])
            if head_key not in head_by_normalized or tail_key not in tail_by_normalized:
                continue
            if normalized(predicate) != normalized(expected_predicate):
                continue
            dedupe_key = (head_key, normalized(predicate), tail_key)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            kept.append([head_by_normalized[head_key], predicate, tail_by_normalized[tail_key]])
        relationships[relation_type] = kept
    return entities, relationships


def load_original_records(path: Path, split: str) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            docid = text_value(record.get("docid"))
            if not docid:
                raise ValueError(f"{path}:{line_number} has an empty docid")
            messages = record.get("messages", [])
            user_messages = [message for message in messages if message.get("role") == "user"]
            assistant_messages = [message for message in messages if message.get("role") == "assistant"]
            if len(user_messages) != 1 or len(assistant_messages) != 1:
                raise ValueError(f"{path}:{line_number} must have one user and one assistant message")
            article_text = extract_article(user_messages[0].get("content", ""), path, line_number)
            force_target = json.loads(assistant_messages[0].get("content", ""))
            records.append(
                {
                    "docid": docid,
                    "split": split,
                    "article_text": article_text,
                    "force_target": force_target,
                    "raw_record": record,
                }
            )
    return records


def extract_article(user_content: Any, path: Path, line_number: int) -> str:
    content = str(user_content)
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start < 0 or end <= start:
        raise ValueError(f"{path}:{line_number} does not contain the expected article block")
    return content[start + len(marker) : end]


def has_relation_chain(relationships: dict[str, list[list[str]]]) -> bool:
    disease_cause = bool(relationships["disease-cause"])
    disease_number = bool(relationships["disease-number_affected"])
    cause_location = bool(relationships["cause-location"])
    number_location = bool(relationships["number_affected-location"])
    return (disease_cause and (disease_number or cause_location)) or (
        number_location and (disease_number or cause_location)
    )


def build_aux_target(
    entities: dict[str, list[str]],
    relationships: dict[str, list[list[str]]],
) -> dict[str, Any]:
    compact_relationships = {
        relation_type: triples[:MAX_RELATIONSHIPS_PER_TYPE]
        for relation_type, triples in relationships.items()
    }
    required_endpoints: dict[str, set[str]] = {field: set() for field in ENTITY_FIELDS}
    for relation_type, triples in compact_relationships.items():
        head_field, tail_field, _ = RELATION_SPECS[relation_type]
        for head, _, tail in triples:
            required_endpoints[head_field].add(head)
            required_endpoints[tail_field].add(tail)

    compact_entities: dict[str, list[str]] = {}
    for field in ENTITY_FIELDS:
        required = required_endpoints[field]
        kept = [mention for mention in entities[field] if mention in required]
        for mention in entities[field]:
            if len(kept) >= MAX_MENTIONS_PER_FIELD_BEFORE_REQUIRED_ENDPOINTS:
                break
            if mention not in kept:
                kept.append(mention)
        compact_entities[field] = kept

    relation_rows = []
    for relation_type in RELATION_SPECS:
        for head, _, tail in compact_relationships[relation_type]:
            relation_rows.append(
                {
                    "type": relation_type,
                    "head": head,
                    "tail": tail,
                }
            )
    return {
        "cause_mentions": compact_entities["cause"],
        "disease_mentions": compact_entities["disease"],
        "number_affected_mentions": compact_entities["number_of_people_affected"],
        "location_mentions": compact_entities["location"],
        "relationships": relation_rows,
    }


def build_aux_record(docid: str, article_text: str, target: dict[str, Any]) -> dict[str, Any]:
    return {
        "docid": docid,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(article_text=article_text)},
            {"role": "assistant", "content": json.dumps(target, indent=2, ensure_ascii=False)},
        ],
    }


def validate_aux_target(target: dict[str, Any]) -> None:
    if list(target) != TARGET_KEYS:
        raise ValueError(f"R2-A target keys are not in the required order: {list(target)}")
    mention_key_by_field = {
        "cause": "cause_mentions",
        "disease": "disease_mentions",
        "number_of_people_affected": "number_affected_mentions",
        "location": "location_mentions",
    }
    for key in TARGET_KEYS[:-1]:
        if not isinstance(target[key], list) or not all(isinstance(item, str) for item in target[key]):
            raise ValueError(f"R2-A {key} must be a list of strings")
    for relation in target["relationships"]:
        if list(relation) != ["type", "head", "tail"]:
            raise ValueError(f"Malformed R2-A relationship: {relation}")
        relation_type = relation["type"]
        if relation_type not in RELATION_SPECS:
            raise ValueError(f"Unsupported R2-A relationship type: {relation_type}")
        head_field, tail_field, _ = RELATION_SPECS[relation_type]
        if relation["head"] not in target[mention_key_by_field[head_field]]:
            raise ValueError(f"Relationship head is not in its mention list: {relation}")
        if relation["tail"] not in target[mention_key_by_field[tail_field]]:
            raise ValueError(f"Relationship tail is not in its mention list: {relation}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_sanity_report(path: Path, summary: dict[str, Any]) -> None:
    train = summary["r2_a"]["train"]
    dev = summary["r2_a"]["dev"]
    lines = [
        "# R2 pre-training sanity report",
        "",
        "Status: **PASS — prepared only; no GPU job submitted.**",
        "",
        "## R2-A auxiliary dataset",
        "",
        f"- Selected train records: **{train['selected_records']:,}** from the original 2,855-ID train membership.",
        f"- Selected dev records: **{dev['selected_records']:,}** from the original 317-ID DEV membership.",
        "- Selection requires at least two structured ambiguity signals: multiple cause mentions, multiple count mentions, multiple locations, or a typed relation chain spanning at least three weak-field entity types.",
        "- A conservative 2,200 rendered-whitespace-word gate excludes unusually long records that could endanger complete assistant-response supervision at 4,096 tokens.",
        "- Assistant targets contain structured mention arrays and typed relations only.",
        "- XML NER/RE/ED free-text reasoning is not used.",
        "",
        "## Required controls",
        "",
        f"1. Official validation ID overlap with R2-A train: **{summary['leakage_checks']['official_validation_id_overlap_with_r2_a_train']}**.",
        f"2. Official validation normalized-text overlap with R2-A train: **{summary['leakage_checks']['official_validation_text_overlap_with_r2_a_train']}**.",
        f"3. Original DEV IDs appearing in R2-A train: **{summary['leakage_checks']['original_dev_ids_in_r2_a_train']}**.",
        "4. R2-B points directly to the immutable original `direct_json_v2` train/dev JSONLs.",
        f"5. All seven original SFT fields match original processed FORCE labels for **{EXPECTED_ALL_ROWS:,}/{EXPECTED_ALL_ROWS:,}** records per field.",
        f"6. Original SFT event labels differ from the revised workbook policy for **{summary['r2_b']['differences_from_revised_event_labels']:,}** records, confirming the 233 R1 revisions are excluded.",
        "7. R2-A user inputs contain only task instructions and the original article; XML structures occur only in assistant targets.",
        "8. Official validation inference uses `scripts/predict_lora_sft.py` unchanged, so its article-only seven-key prompt and evaluator are preserved.",
        "",
        "## Schema",
        "",
        "```json",
        json.dumps(summary["r2_a"]["schema_example"], indent=2, ensure_ascii=False),
        "```",
        "",
        "The schema is mention-level auxiliary supervision, not corrected flat gold.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    required_paths = [
        WORKBOOK_PATH,
        ORIGINAL_TRAIN_CSV,
        OFFICIAL_VALIDATION_CSV,
        ORIGINAL_TRAIN_JSONL,
        ORIGINAL_DEV_JSONL,
    ]
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing R2 source files:\n" + "\n".join(str(path) for path in missing))

    original_train_records = load_original_records(ORIGINAL_TRAIN_JSONL, "train")
    original_dev_records = load_original_records(ORIGINAL_DEV_JSONL, "dev")
    if len(original_train_records) != EXPECTED_TRAIN_ROWS or len(original_dev_records) != EXPECTED_DEV_ROWS:
        raise ValueError("Original direct_json_v2 split counts are not 2,855/317")

    all_original_records = original_train_records + original_dev_records
    original_by_docid = {record["docid"]: record for record in all_original_records}
    if len(original_by_docid) != EXPECTED_ALL_ROWS:
        raise ValueError("Original direct_json_v2 does not contain 3,172 unique docids")

    workbook = pd.read_excel(WORKBOOK_PATH, dtype=str, keep_default_na=False)
    if len(workbook) != EXPECTED_ALL_ROWS or workbook["docid"].astype(str).nunique() != EXPECTED_ALL_ROWS:
        raise ValueError("Augmented workbook does not contain 3,172 unique docids")
    workbook["docid"] = workbook["docid"].astype(str)
    if set(workbook["docid"]) != set(original_by_docid):
        raise ValueError("Augmented workbook docids do not exactly match direct_json_v2")

    processed_train = pd.read_csv(ORIGINAL_TRAIN_CSV, dtype=str, keep_default_na=False)
    validation = pd.read_csv(OFFICIAL_VALIDATION_CSV, dtype=str, keep_default_na=False)
    if len(processed_train) != EXPECTED_ALL_ROWS or len(validation) != EXPECTED_VALIDATION_ROWS:
        raise ValueError("Processed train/validation counts are not 3,172/357")
    processed_by_docid = processed_train.assign(docid=processed_train["docid"].astype(str)).set_index("docid")

    train_output: list[dict[str, Any]] = []
    dev_output: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    signal_counts = Counter()
    mention_counts = Counter()
    relationship_counts = Counter()
    original_field_matches = Counter()
    revised_event_differences = 0

    for workbook_row in workbook.itertuples(index=False):
        docid = str(workbook_row.docid)
        original = original_by_docid[docid]
        article_text = original["article_text"]
        entities, relationships = parse_structured_xml(workbook_row.xml_output, article_text)
        target = build_aux_target(entities, relationships)
        validate_aux_target(target)

        signals = {
            "multiple_cause_mentions": len(entities["cause"]) > 1,
            "multiple_number_affected_mentions": len(entities["number_of_people_affected"]) > 1,
            "multiple_location_mentions": len(entities["location"]) > 1,
            "weak_field_relation_chain": has_relation_chain(relationships),
        }
        selection_score = sum(signals.values())
        ambiguity_selected = selection_score >= SELECTION_SCORE_THRESHOLD
        for key, value in signals.items():
            signal_counts[key] += int(value)
        for field, mentions in entities.items():
            mention_counts[field] += len(mentions)
        for relation_type, triples in relationships.items():
            relationship_counts[relation_type] += len(triples)

        aux_record = build_aux_record(docid, article_text, target)
        rendered_whitespace_words = len(
            "\n".join(message["content"] for message in aux_record["messages"]).split()
        )
        length_eligible = rendered_whitespace_words <= MAX_RENDERED_WHITESPACE_WORDS
        selected = ambiguity_selected and length_eligible
        if selected:
            if original["split"] == "train":
                train_output.append(aux_record)
            else:
                dev_output.append(aux_record)

        manifest_rows.append(
            {
                "docid": docid,
                "original_split": original["split"],
                "selected": selected,
                "ambiguity_selected_before_length_gate": ambiguity_selected,
                "length_eligible": length_eligible,
                "rendered_whitespace_word_count": rendered_whitespace_words,
                "selection_score": selection_score,
                **signals,
                "cause_mention_count": len(entities["cause"]),
                "disease_mention_count": len(entities["disease"]),
                "number_affected_mention_count": len(entities["number_of_people_affected"]),
                "location_mention_count": len(entities["location"]),
                **{
                    f"{relation_type}_count": len(relationships[relation_type])
                    for relation_type in RELATION_SPECS
                },
            }
        )

        for field in FORCE_FIELDS:
            force_value = canonical_label(original["force_target"][field])
            processed_value = canonical_label(processed_by_docid.loc[docid, field])
            original_field_matches[field] += int(force_value == processed_value)
        force_event = canonical_label(original["force_target"]["food_safety_event"])
        revised_event = canonical_label(workbook_row.event_type)
        revised_event_differences += int(force_event != revised_event)

    train_ids = {record["docid"] for record in train_output}
    dev_ids = {record["docid"] for record in dev_output}
    original_dev_ids = {record["docid"] for record in original_dev_records}
    validation_ids = set(validation["docid"].astype(str))
    validation_texts = {normalized(value) for value in validation["text"] if normalized(value)}
    r2_a_train_texts = {
        normalized(original_by_docid[docid]["article_text"])
        for docid in train_ids
        if normalized(original_by_docid[docid]["article_text"])
    }

    if train_ids & dev_ids:
        raise ValueError("R2-A train and dev selections overlap")
    if train_ids & original_dev_ids:
        raise ValueError("An original DEV ID appears in R2-A training")
    if train_ids & validation_ids:
        raise ValueError("An official validation ID appears in R2-A training")
    if r2_a_train_texts & validation_texts:
        raise ValueError("An official validation article appears in R2-A training by normalized text")
    if any(original_field_matches[field] != EXPECTED_ALL_ROWS for field in FORCE_FIELDS):
        raise ValueError(f"Original direct_json_v2 targets do not match processed FORCE: {dict(original_field_matches)}")
    if revised_event_differences != EXPECTED_REVISED_EVENT_DIFFERENCES:
        raise ValueError("Original-vs-revised event difference count is not 233")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUTPUT_DIR / "train_chat.jsonl"
    dev_path = OUTPUT_DIR / "dev_chat.jsonl"
    manifest_path = OUTPUT_DIR / "selection_manifest.csv"
    write_jsonl(train_path, train_output)
    write_jsonl(dev_path, dev_output)
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    schema_example = {
        "cause_mentions": ["article-supported cause mention"],
        "disease_mentions": ["article-supported disease mention"],
        "number_affected_mentions": ["article-supported count mention"],
        "location_mentions": ["article-supported location mention"],
        "relationships": [
            {
                "type": "disease-number_affected",
                "head": "article-supported disease mention",
                "tail": "article-supported count mention",
            }
        ],
    }
    summary = {
        "experiment": "R2 weak-field auxiliary supervision",
        "build_pass": True,
        "sources": {
            "augmented_workbook": str(WORKBOOK_PATH.relative_to(PROJECT_ROOT)),
            "original_train_jsonl": str(ORIGINAL_TRAIN_JSONL.relative_to(PROJECT_ROOT)),
            "original_dev_jsonl": str(ORIGINAL_DEV_JSONL.relative_to(PROJECT_ROOT)),
            "original_processed_train": str(ORIGINAL_TRAIN_CSV.relative_to(PROJECT_ROOT)),
            "official_validation": str(OFFICIAL_VALIDATION_CSV.relative_to(PROJECT_ROOT)),
        },
        "r2_a": {
            "task": "article-only weak-field mention extraction and typed relation extraction",
            "selection_rule": (
                "Select records with at least 2 of 4 structured signals: multiple cause mentions, "
                "multiple number-affected mentions, multiple location mentions, or a relation chain "
                "spanning at least three weak-field entity types; exclude rendered records above "
                "2,200 whitespace-delimited words to reduce 4,096-token response-truncation risk."
            ),
            "selection_score_threshold": SELECTION_SCORE_THRESHOLD,
            "target_compaction": {
                "maximum_relationships_per_type": MAX_RELATIONSHIPS_PER_TYPE,
                "standalone_mentions_per_field_before_required_endpoints": MAX_MENTIONS_PER_FIELD_BEFORE_REQUIRED_ENDPOINTS,
                "relationship_predicate_omitted_because_type_uniquely_defines_it": True,
                "required_relationship_endpoints_always_retained": True,
                "maximum_rendered_whitespace_words": MAX_RENDERED_WHITESPACE_WORDS,
            },
            "train": {
                "original_membership_records": EXPECTED_TRAIN_ROWS,
                "selected_records": len(train_output),
            },
            "dev": {
                "original_membership_records": EXPECTED_DEV_ROWS,
                "selected_records": len(dev_output),
            },
            "signal_counts_all_3172": dict(signal_counts),
            "mention_counts_in_selected_targets": {
                field: sum(
                    len(json.loads(record["messages"][2]["content"])[TARGET_KEYS[index]])
                    for record in train_output + dev_output
                )
                for index, field in enumerate(ENTITY_FIELDS)
            },
            "relationship_counts_in_selected_targets": dict(
                Counter(
                    relation["type"]
                    for record in train_output + dev_output
                    for relation in json.loads(record["messages"][2]["content"])["relationships"]
                )
            ),
            "entity_fields_used": ENTITY_FIELDS,
            "relationship_types_used": list(RELATION_SPECS),
            "free_text_reasoning_used": False,
            "organization_or_product_used": False,
            "xml_available_in_user_input": False,
            "schema_keys": TARGET_KEYS,
            "schema_example": schema_example,
            "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
            "user_prompt_template_sha256": hashlib.sha256(USER_PROMPT_TEMPLATE.encode("utf-8")).hexdigest(),
        },
        "r2_b": {
            "train_file": str(ORIGINAL_TRAIN_JSONL.relative_to(PROJECT_ROOT)),
            "dev_file": str(ORIGINAL_DEV_JSONL.relative_to(PROJECT_ROOT)),
            "train_records": EXPECTED_TRAIN_ROWS,
            "dev_records": EXPECTED_DEV_ROWS,
            "targets_are_original_direct_json_v2": True,
            "original_force_field_matches": dict(original_field_matches),
            "original_event_label_matches": original_field_matches["food_safety_event"],
            "differences_from_revised_event_labels": revised_event_differences,
            "train_sha256": sha256_file(ORIGINAL_TRAIN_JSONL),
            "dev_sha256": sha256_file(ORIGINAL_DEV_JSONL),
        },
        "leakage_checks": {
            "official_validation_id_overlap_with_r2_a_train": len(train_ids & validation_ids),
            "official_validation_text_overlap_with_r2_a_train": len(r2_a_train_texts & validation_texts),
            "original_dev_ids_in_r2_a_train": len(train_ids & original_dev_ids),
            "r2_a_train_dev_id_overlap": len(train_ids & dev_ids),
        },
        "outputs": {
            "train_jsonl": str(train_path.relative_to(PROJECT_ROOT)),
            "dev_jsonl": str(dev_path.relative_to(PROJECT_ROOT)),
            "selection_manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
        },
    }
    summary_path = OUTPUT_DIR / "build_summary.json"
    write_json(summary_path, summary)
    write_sanity_report(ANALYSIS_DIR / "r2_pretraining_sanity_report.md", summary)

    print("R2-A weak-field auxiliary dataset built and verified.")
    print(f"Selected train/dev: {len(train_output)}/{len(dev_output)}")
    print(f"Original-vs-revised event differences retained outside R2: {revised_event_differences}")
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
