"""Build the model-specific cleaned SFT dataset for the FORCE cleaning ablation.

The original direct_json_v2 train/dev membership and row order are authoritative.
This script removes only the seven frozen FORCE Cleaned V1 exclusions, substitutes
the cleaned article text, and preserves the original prompt scaffold byte-for-byte.
"""

from __future__ import annotations

import os
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_SFT_DIR = PROJECT_ROOT / "data/sft/direct_json_v2"
ORIGINAL_PROCESSED = PROJECT_ROOT / "data/processed/force_2025/train.csv"
CLEAN_PROCESSED = PROJECT_ROOT / "data/processed_clean/force_v1/train.csv"
OUTPUT_DIR = PROJECT_ROOT / "data/sft/direct_json_clean_v1"
SPLIT_DIR = OUTPUT_DIR / "splits"

FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
EXCLUDED_DOCIDS = [os.environ["FORCE_CASE_008"], os.environ["FORCE_CASE_009"], os.environ["FORCE_CASE_010"], os.environ["FORCE_CASE_011"], os.environ["FORCE_CASE_012"], os.environ["FORCE_CASE_013"], os.environ["FORCE_CASE_007"]]
ARTICLE_START = 'Article:\n"""'
ARTICLE_END = '"""'

EXPECTED_HASHES = {
    "original_processed_train": "e5475e9bb066b2f497b55fbc23ed8f6072f265c01cae9184580f78ead5e6bfac",
    "clean_processed_train": "8c9180969b6b39430adab2d0608e3af02d37dfbf36be4597fb9fbd9dc0bfab5a",
    "original_train_chat": "527da5d857b18f5a1d5f8c4414e3dcea86fc8b8e4b0957fb3a4e83585ddd0f6c",
    "original_dev_chat": "1b1a12db35e4e22f36e50e4a92ba8895ac28325093a073401131a99c9c50c7cf",
    "original_train_membership": "a33840c893aeea5e097a9d18e5f7a700a2917ef9c00cf888514e4f6d1587fc99",
    "original_dev_membership": "46fe4c1d536787f3c1c2f91fa1f839400c7ef6fc88a697c29fcd54bb2f58bb9d",
}


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_hash(path: Path, expected: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Locked source hash mismatch for {relative(path)}: {actual} != {expected}")


def read_csv_by_docid(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    docids = [row["docid"] for row in rows]
    if len(docids) != len(set(docids)):
        raise ValueError(f"Duplicate docids in {relative(path)}")
    return docids, {row["docid"]: row for row in rows}


def read_membership(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or list(rows[0]) != ["docid"]:
        raise ValueError(f"Expected a single docid column in {relative(path)}")
    return [row["docid"] for row in rows]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {relative(path)}:{line_number}") from exc
    return rows


def message_content(row: dict[str, Any], role: str) -> str:
    values = [message.get("content") for message in row["messages"] if message.get("role") == role]
    if len(values) != 1 or not isinstance(values[0], str):
        raise ValueError(f"docid={row.get('docid')} must have exactly one string {role} message")
    return values[0]


def split_article(user_prompt: str) -> tuple[str, str, str]:
    marker_index = user_prompt.find(ARTICLE_START)
    if marker_index < 0:
        raise ValueError("User prompt does not contain the locked article marker")
    article_start = marker_index + len(ARTICLE_START)
    article_end = user_prompt.rfind(ARTICLE_END)
    if article_end < article_start:
        raise ValueError("User prompt does not contain the locked closing triple quote")
    return user_prompt[:article_start], user_prompt[article_start:article_end], user_prompt[article_end:]


def labels_from_assistant(row: dict[str, Any]) -> dict[str, str]:
    parsed = json.loads(message_content(row, "assistant"))
    if list(parsed) != FIELDS or not all(isinstance(parsed[field], str) for field in FIELDS):
        raise ValueError(f"Invalid locked assistant schema for docid={row['docid']}")
    return parsed


def target_json(source_row: dict[str, str]) -> str:
    return json.dumps({field: source_row[field] for field in FIELDS}, ensure_ascii=False, indent=2)


def build_split(
    split_name: str,
    original_rows: list[dict[str, Any]],
    original_membership: list[str],
    original_processed_by_id: dict[str, dict[str, str]],
    clean_processed_by_id: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    row_ids = [str(row["docid"]) for row in original_rows]
    if row_ids != original_membership:
        raise ValueError(f"Locked {split_name} JSONL order does not match its membership CSV")

    output_rows: list[dict[str, Any]] = []
    removed: list[str] = []
    text_changed = 0
    assistant_changed = 0
    wrapper_checks = 0

    for original_row in original_rows:
        docid = str(original_row["docid"])
        if docid in EXCLUDED_DOCIDS:
            removed.append(docid)
            if docid in clean_processed_by_id:
                raise ValueError(f"Frozen exclusion docid={docid} unexpectedly exists in cleaned train.csv")
            continue
        if docid not in clean_processed_by_id:
            raise ValueError(f"Retained docid={docid} is missing from cleaned train.csv")

        locked_labels = labels_from_assistant(original_row)
        processed_labels = {field: original_processed_by_id[docid][field] for field in FIELDS}
        if locked_labels != processed_labels:
            raise ValueError(f"Locked SFT target differs from original processed labels for docid={docid}")

        original_user = message_content(original_row, "user")
        prompt_prefix, original_article, prompt_suffix = split_article(original_user)
        if original_article != original_processed_by_id[docid]["text"].strip():
            raise ValueError(f"Locked SFT article differs from original processed text for docid={docid}")

        clean_source = clean_processed_by_id[docid]
        clean_article_text = clean_source["text"].strip()
        clean_user = f"{prompt_prefix}{clean_article_text}{prompt_suffix}"
        clean_target = target_json(clean_source)
        clean_messages = [
            {"role": "system", "content": message_content(original_row, "system")},
            {"role": "user", "content": clean_user},
            {"role": "assistant", "content": clean_target},
        ]
        output_rows.append({"docid": docid, "messages": clean_messages})

        clean_prefix, clean_article, clean_suffix = split_article(clean_user)
        if (clean_prefix, clean_suffix) != (prompt_prefix, prompt_suffix):
            raise ValueError(f"Prompt scaffold changed for docid={docid}")
        if clean_article != clean_article_text:
            raise ValueError(f"Clean article substitution failed for docid={docid}")
        wrapper_checks += 1
        text_changed += int(original_article != clean_article)
        assistant_changed += int(message_content(original_row, "assistant") != clean_target)

    return output_rows, {
        "original_count": len(original_rows),
        "clean_count": len(output_rows),
        "removed_docids_in_original_order": removed,
        "retained_membership_and_order_preserved": [row["docid"] for row in output_rows]
        == [docid for docid in original_membership if docid not in EXCLUDED_DOCIDS],
        "prompt_scaffold_byte_checks": wrapper_checks,
        "article_text_changed_rows": text_changed,
        "assistant_target_changed_rows": assistant_changed,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_membership(path: Path, docids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["docid"])
        writer.writerows([[docid] for docid in docids])


def main() -> None:
    source_paths = {
        "original_processed_train": ORIGINAL_PROCESSED,
        "clean_processed_train": CLEAN_PROCESSED,
        "original_train_chat": ORIGINAL_SFT_DIR / "train_chat.jsonl",
        "original_dev_chat": ORIGINAL_SFT_DIR / "dev_chat.jsonl",
        "original_train_membership": ORIGINAL_SFT_DIR / "splits/sft_train_docids.csv",
        "original_dev_membership": ORIGINAL_SFT_DIR / "splits/sft_dev_docids.csv",
    }
    for name, path in source_paths.items():
        verify_hash(path, EXPECTED_HASHES[name])

    original_docids, original_processed_by_id = read_csv_by_docid(ORIGINAL_PROCESSED)
    clean_docids, clean_processed_by_id = read_csv_by_docid(CLEAN_PROCESSED)
    if len(original_docids) != 3172 or len(clean_docids) != 3165:
        raise ValueError("Unexpected original/cleaned processed training counts")
    if set(original_docids) - set(clean_docids) != set(EXCLUDED_DOCIDS):
        raise ValueError("Processed Clean FORCE V1 differs by more than the seven frozen exclusions")

    train_membership = read_membership(source_paths["original_train_membership"])
    dev_membership = read_membership(source_paths["original_dev_membership"])
    if len(train_membership) != 2855 or len(dev_membership) != 317:
        raise ValueError("Locked original SFT split counts are not 2855/317")
    if set(train_membership) & set(dev_membership):
        raise ValueError("Locked original SFT train/dev overlap detected")
    if set(train_membership) | set(dev_membership) != set(original_docids):
        raise ValueError("Locked original SFT membership does not cover original FORCE train")

    train_rows, train_stats = build_split(
        "train",
        read_jsonl(source_paths["original_train_chat"]),
        train_membership,
        original_processed_by_id,
        clean_processed_by_id,
    )
    dev_rows, dev_stats = build_split(
        "dev",
        read_jsonl(source_paths["original_dev_chat"]),
        dev_membership,
        original_processed_by_id,
        clean_processed_by_id,
    )

    clean_train_ids = [row["docid"] for row in train_rows]
    clean_dev_ids = [row["docid"] for row in dev_rows]
    if len(clean_train_ids) != 2849 or len(clean_dev_ids) != 316:
        raise ValueError("Expected cleaned SFT counts 2849/316")
    if set(clean_train_ids) | set(clean_dev_ids) != set(clean_docids):
        raise ValueError("Cleaned SFT membership does not exactly cover cleaned FORCE train")

    label_differences = []
    for docid in clean_docids:
        for field in FIELDS:
            before = original_processed_by_id[docid][field]
            after = clean_processed_by_id[docid][field]
            if before != after:
                label_differences.append({"docid": docid, "field": field, "old": before, "new": after})
    expected_label_differences = [
        {
            "docid": os.environ["FORCE_CASE_014"],
            "field": "product",
            "old": os.environ["FORCE_PRODUCT_ENCODED"],
            "new": os.environ["FORCE_PRODUCT_DECODED"],
        }
    ]
    if label_differences != expected_label_differences:
        raise ValueError(f"Unexpected cleaned annotation differences: {label_differences}")

    train_output = OUTPUT_DIR / "train_chat.jsonl"
    dev_output = OUTPUT_DIR / "dev_chat.jsonl"
    train_split_output = SPLIT_DIR / "sft_train_docids.csv"
    dev_split_output = SPLIT_DIR / "sft_dev_docids.csv"
    write_jsonl(train_output, train_rows)
    write_jsonl(dev_output, dev_rows)
    write_membership(train_split_output, clean_train_ids)
    write_membership(dev_split_output, clean_dev_ids)

    first_user = message_content(train_rows[0], "user")
    prompt_prefix, _, prompt_suffix = split_article(first_user)
    scaffold_bytes = (
        message_content(train_rows[0], "system") + "\n" + prompt_prefix + "{article_text}" + prompt_suffix
    ).encode("utf-8")
    output_paths = [train_output, dev_output, train_split_output, dev_split_output]
    summary = {
        "dataset": "FORCE direct JSON Clean V1",
        "purpose": "Model-specific cleaned SFT input for cleaning ablation; no new split was created.",
        "source_hashes_verified": {name: {"path": relative(path), "sha256": EXPECTED_HASHES[name]} for name, path in source_paths.items()},
        "original_sft_split": {"train": train_stats["original_count"], "dev": dev_stats["original_count"], "seed_recorded_by_original": 42},
        "cleaned_sft_split": {"train": train_stats["clean_count"], "dev": dev_stats["clean_count"]},
        "excluded_docids": EXCLUDED_DOCIDS,
        "excluded_by_split": {"train": train_stats["removed_docids_in_original_order"], "dev": dev_stats["removed_docids_in_original_order"]},
        "split_checks": {
            "train": train_stats,
            "dev": dev_stats,
            "retained_train_dev_disjoint": not bool(set(clean_train_ids) & set(clean_dev_ids)),
            "retained_union_equals_processed_clean_train": set(clean_train_ids) | set(clean_dev_ids) == set(clean_docids),
            "resplit_performed": False,
        },
        "template_checks": {
            "system_prompt_unchanged": True,
            "user_prompt_scaffold_byte_identical_for_all_retained_rows": True,
            "output_key_order_unchanged": FIELDS,
            "missing_value_handling_unchanged": "N/A",
            "prompt_scaffold_sha256": hashlib.sha256(scaffold_bytes).hexdigest(),
            "allowed_assistant_target_differences": label_differences,
            "unexpected_assistant_target_differences": 0,
        },
        "outputs": {relative(path): {"rows": len(train_rows) if "train" in path.name else len(dev_rows), "sha256": sha256(path)} for path in output_paths},
    }
    summary_path = OUTPUT_DIR / "sft_dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "summary": relative(summary_path), "clean_train": len(train_rows), "clean_dev": len(dev_rows)}, indent=2))


if __name__ == "__main__":
    main()
