"""Build Experiment R1 data with event-label revisions only.

The script fails before writing final R1 artifacts if IDs, prompts, article text,
the six extraction targets, field order, or split membership differ from the
locked direct_json_v2 experiment.
"""

from __future__ import annotations

import copy
import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REVISED_WORKBOOK = PROJECT_ROOT / "data" / "raw" / "Training_Dataset_ver3.xlsx"
ORIGINAL_PROCESSED = PROJECT_ROOT / "data" / "processed" / "force_2025" / "train.csv"
ORIGINAL_SFT = PROJECT_ROOT / "data" / "sft" / "direct_json_v2"
TRAIN_IDS_FILE = ORIGINAL_SFT / "splits" / "sft_train_docids.csv"
DEV_IDS_FILE = ORIGINAL_SFT / "splits" / "sft_dev_docids.csv"
ORIGINAL_TRAIN_JSONL = ORIGINAL_SFT / "train_chat.jsonl"
ORIGINAL_DEV_JSONL = ORIGINAL_SFT / "dev_chat.jsonl"

R1_PROCESSED = PROJECT_ROOT / "data" / "revised_force" / "processed" / "r1_event_revision_train.csv"
R1_SFT_DIR = PROJECT_ROOT / "data" / "revised_force" / "sft" / "r1_event_revision"
R1_TRAIN_JSONL = R1_SFT_DIR / "train_chat.jsonl"
R1_DEV_JSONL = R1_SFT_DIR / "dev_chat.jsonl"
REPORT_JSON = PROJECT_ROOT / "data" / "revised_force" / "analysis" / "r1_controlled_comparison.json"
REPORT_MD = PROJECT_ROOT / "data" / "revised_force" / "analysis" / "r1_pretraining_sanity_report.md"

FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
EXTRACTION_FIELDS = FIELDS[1:]
PROCESSED_COLUMNS = ["docid", "text"] + FIELDS
EVENT_LINE = re.compile(r'("food_safety_event"\s*:\s*)"(?:[^"\\]|\\.)*"')


def docid(value: Any) -> str:
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") and text[:-2].isdigit() else text


def missing_to_na(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        if pd.isna(value):
            return "N/A"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    # The supervisor workbook stores literal HTML entities in some flat labels
    # (for example "Alli &amp; Rose LLC"). The locked direct_json_v2 targets use
    # decoded text. Decode them so the six extraction targets remain byte-for-byte
    # identical; this is representation handling, not an annotation revision.
    text = html.unescape(text)
    return "N/A" if text == "" else text


def target_equivalent(value: Any) -> str:
    """Normalize only storage-level HTML encoding for source reconciliation."""
    text = missing_to_na(value)
    for _ in range(3):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return text


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if "docid" not in record or "messages" not in record:
                raise ValueError(f"{path}:{line_number} is missing docid/messages.")
            records.append(record)
    return records


def assistant_content(record: dict[str, Any]) -> str:
    messages = [message for message in record["messages"] if message.get("role") == "assistant"]
    if len(messages) != 1:
        raise ValueError(f"docid={record.get('docid')} does not have exactly one assistant message.")
    return messages[0]["content"]


def assistant_labels(record: dict[str, Any]) -> dict[str, str]:
    labels = json.loads(assistant_content(record))
    if list(labels) != FIELDS:
        raise ValueError(
            f"docid={record.get('docid')} assistant field order/schema differs: {list(labels)}"
        )
    if any(not isinstance(labels[field], str) for field in FIELDS):
        raise ValueError(f"docid={record.get('docid')} has a non-string assistant target.")
    return labels


def replace_event_only(record: dict[str, Any], revised_event: str) -> dict[str, Any]:
    updated = copy.deepcopy(record)
    assistant = next(message for message in updated["messages"] if message.get("role") == "assistant")
    old_content = assistant["content"]
    new_content, replacements = EVENT_LINE.subn(
        lambda match: match.group(1) + json.dumps(revised_event, ensure_ascii=False),
        old_content,
        count=1,
    )
    if replacements != 1:
        raise ValueError(f"docid={record.get('docid')} event target could not be replaced exactly once.")
    assistant["content"] = new_content
    return updated


def hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_split(
    split_name: str,
    original_records: list[dict[str, Any]],
    expected_ids: set[str],
    original_by_id: dict[str, dict[str, str]],
    revised_by_id: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    actual_ids = [docid(record["docid"]) for record in original_records]
    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError(f"{split_name} original JSONL contains duplicate docids.")
    if set(actual_ids) != expected_ids:
        raise ValueError(f"{split_name} original JSONL IDs differ from its locked split-ID file.")

    revised_records: list[dict[str, Any]] = []
    event_changed_ids: list[str] = []
    prompt_differences = 0
    article_text_differences = 0
    extraction_differences = {field: 0 for field in EXTRACTION_FIELDS}
    unexpected_assistant_differences = 0
    unchanged_record_differences = 0

    for original_record in original_records:
        identifier = docid(original_record["docid"])
        old_labels = assistant_labels(original_record)
        source_old = original_by_id[identifier]
        source_revised = revised_by_id[identifier]

        for field in FIELDS:
            labels_match_source = (
                old_labels[field] == source_old[field]
                if field == "food_safety_event"
                else target_equivalent(old_labels[field]) == target_equivalent(source_old[field])
            )
            if not labels_match_source:
                raise ValueError(
                    f"docid={identifier} old JSONL {field}={old_labels[field]!r} "
                    f"does not match processed FORCE {source_old[field]!r}."
                )
        for field in EXTRACTION_FIELDS:
            if source_revised[field] != source_old[field]:
                raise ValueError(
                    f"STOP: unintended revised extraction difference for docid={identifier}, "
                    f"field={field}: {source_old[field]!r} -> {source_revised[field]!r}."
                )

        revised_record = replace_event_only(original_record, source_revised["food_safety_event"])
        new_labels = assistant_labels(revised_record)
        if source_old["food_safety_event"] != source_revised["food_safety_event"]:
            event_changed_ids.append(identifier)

        old_nonassistant = [message for message in original_record["messages"] if message.get("role") != "assistant"]
        new_nonassistant = [message for message in revised_record["messages"] if message.get("role") != "assistant"]
        prompt_differences += old_nonassistant != new_nonassistant
        old_user = [message["content"] for message in original_record["messages"] if message.get("role") == "user"]
        new_user = [message["content"] for message in revised_record["messages"] if message.get("role") == "user"]
        article_text_differences += old_user != new_user

        for field in EXTRACTION_FIELDS:
            extraction_differences[field] += old_labels[field] != new_labels[field]
        unexpected_assistant_differences += any(
            old_labels[field] != new_labels[field] for field in EXTRACTION_FIELDS
        )
        if identifier not in event_changed_ids:
            unchanged_record_differences += original_record != revised_record

        expected_new_labels = dict(old_labels)
        expected_new_labels["food_safety_event"] = source_revised["food_safety_event"]
        if new_labels != expected_new_labels:
            raise ValueError(f"STOP: docid={identifier} changed beyond the intended event target.")
        revised_records.append(revised_record)

    metrics = {
        "records": len(original_records),
        "unique_docids": len(set(actual_ids)),
        "same_ids": set(actual_ids) == expected_ids,
        "same_order_as_original": [docid(record["docid"]) for record in revised_records] == actual_ids,
        "prompt_differences": prompt_differences,
        "article_text_differences": article_text_differences,
        "extraction_label_differences": extraction_differences,
        "records_with_any_extraction_difference": unexpected_assistant_differences,
        "event_label_differences": len(event_changed_ids),
        "event_changed_docids": event_changed_ids,
        "unchanged_event_records_with_any_record_difference": unchanged_record_differences,
        "system_prompt_sha256": sorted({
            hash_text(message["content"])
            for record in revised_records
            for message in record["messages"]
            if message.get("role") == "system"
        }),
    }
    if (
        prompt_differences
        or article_text_differences
        or unexpected_assistant_differences
        or unchanged_record_differences
    ):
        raise ValueError(f"STOP: {split_name} contains unintended controlled-experiment differences: {metrics}")
    return revised_records, metrics


def main() -> None:
    original = pd.read_csv(ORIGINAL_PROCESSED, dtype=str, keep_default_na=False)
    revised = pd.read_excel(REVISED_WORKBOOK, dtype=str)
    original["docid"] = original["docid"].map(docid)
    revised["docid"] = revised["docid"].map(docid)
    if original["docid"].duplicated().any() or revised["docid"].duplicated().any():
        raise ValueError("Duplicate docids found in source data.")
    if set(original["docid"]) != set(revised["docid"]):
        raise ValueError("Revised workbook IDs do not exactly equal processed FORCE train IDs.")

    revised_indexed = revised.set_index("docid")
    r1 = original[["docid", "text"]].copy()
    r1["food_safety_event"] = r1["docid"].map(revised_indexed["event_type"]).map(missing_to_na)
    for field in EXTRACTION_FIELDS:
        r1[field] = r1["docid"].map(revised_indexed[field]).map(missing_to_na)
    r1 = r1[PROCESSED_COLUMNS]

    extraction_mismatches = {
        field: int((r1[field] != original[field].map(missing_to_na)).sum())
        for field in EXTRACTION_FIELDS
    }
    if any(extraction_mismatches.values()):
        raise ValueError(f"STOP: revised flat extraction fields differ from original: {extraction_mismatches}")
    event_changes_total = int((r1["food_safety_event"] != original["food_safety_event"]).sum())
    if event_changes_total != 233:
        raise ValueError(f"Expected 233 revised events, found {event_changes_total}.")

    original_by_id = {
        row["docid"]: {field: missing_to_na(row[field]) for field in FIELDS}
        for row in original.to_dict(orient="records")
    }
    revised_by_id = {
        row["docid"]: {field: missing_to_na(row[field]) for field in FIELDS}
        for row in r1.to_dict(orient="records")
    }
    train_ids = set(pd.read_csv(TRAIN_IDS_FILE, dtype=str)["docid"].map(docid))
    dev_ids = set(pd.read_csv(DEV_IDS_FILE, dtype=str)["docid"].map(docid))
    if len(train_ids) != 2855 or len(dev_ids) != 317 or train_ids & dev_ids:
        raise ValueError("Locked train/dev split files do not contain the expected disjoint 2,855/317 IDs.")
    if train_ids | dev_ids != set(original["docid"]):
        raise ValueError("Locked train/dev split does not partition all 3,172 FORCE training IDs.")

    new_train, train_metrics = build_split(
        "train", read_jsonl(ORIGINAL_TRAIN_JSONL), train_ids, original_by_id, revised_by_id
    )
    new_dev, dev_metrics = build_split(
        "dev", read_jsonl(ORIGINAL_DEV_JSONL), dev_ids, original_by_id, revised_by_id
    )
    if train_metrics["event_label_differences"] + dev_metrics["event_label_differences"] != 233:
        raise ValueError("Train/dev revised-event counts do not sum to 233.")

    # All checks passed: write only to the isolated revised_force workspace.
    R1_PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    R1_SFT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    r1.to_csv(R1_PROCESSED, index=False, encoding="utf-8")
    write_jsonl(R1_TRAIN_JSONL, new_train)
    write_jsonl(R1_DEV_JSONL, new_dev)

    report = {
        "experiment": "R1 event revision only",
        "source_workbook": str(REVISED_WORKBOOK),
        "original_processed_train": str(ORIGINAL_PROCESSED),
        "processed_output": str(R1_PROCESSED),
        "processed_rows": len(r1),
        "processed_columns": list(r1.columns),
        "processed_article_text_differences_vs_original": int((r1["text"] != original["text"]).sum()),
        "processed_extraction_label_differences_vs_original": extraction_mismatches,
        "processed_event_label_differences_vs_original": event_changes_total,
        "train": train_metrics,
        "dev": dev_metrics,
        "total_event_label_differences": event_changes_total,
        "controlled_experiment_pass": True,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_MD.write_text(
        "\n".join([
            "# R1 Pre-training Sanity Report",
            "",
            "R1 changes only the supervisor-revised event supervision. No training or inference was run.",
            "",
            f"- Processed rows: {len(r1)}",
            f"- Train/dev rows: {train_metrics['records']} / {dev_metrics['records']}",
            f"- Revised event labels in train/dev: {train_metrics['event_label_differences']} / {dev_metrics['event_label_differences']}",
            f"- Prompt differences in train/dev: {train_metrics['prompt_differences']} / {dev_metrics['prompt_differences']}",
            f"- Article-text differences in train/dev: {train_metrics['article_text_differences']} / {dev_metrics['article_text_differences']}",
            f"- Extraction-label differences: {json.dumps(extraction_mismatches, sort_keys=True)}",
            "- Split membership and order: identical to direct_json_v2",
            "- Controlled comparison: PASS",
            "",
        ]),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
