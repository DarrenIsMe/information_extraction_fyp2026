"""Build MODEL M SFT data by filtering the locked original SFT records only."""

from __future__ import annotations

import os
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_SFT = PROJECT_ROOT / "data/sft/direct_json_v2"
CLEAN_SFT = PROJECT_ROOT / "data/sft/direct_json_clean_v1"
ORIGINAL_PROCESSED = PROJECT_ROOT / "data/processed/force_2025/train.csv"
OUTPUT_DIR = PROJECT_ROOT / "data/sft/direct_json_membership_clean_v1"
FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
EXCLUDED_DOCIDS = {os.environ["FORCE_CASE_008"], os.environ["FORCE_CASE_009"], os.environ["FORCE_CASE_010"], os.environ["FORCE_CASE_011"], os.environ["FORCE_CASE_012"], os.environ["FORCE_CASE_013"], os.environ["FORCE_CASE_007"]}
ARTICLE_START = 'Article:\n"""'
ARTICLE_END = '"""'
EXPECTED_SOURCE_HASHES = {
    "original_processed": "e5475e9bb066b2f497b55fbc23ed8f6072f265c01cae9184580f78ead5e6bfac",
    "original_train_jsonl": "527da5d857b18f5a1d5f8c4414e3dcea86fc8b8e4b0957fb3a4e83585ddd0f6c",
    "original_dev_jsonl": "1b1a12db35e4e22f36e50e4a92ba8895ac28325093a073401131a99c9c50c7cf",
    "original_train_membership": "a33840c893aeea5e097a9d18e5f7a700a2917ef9c00cf888514e4f6d1587fc99",
    "original_dev_membership": "46fe4c1d536787f3c1c2f91fa1f839400c7ef6fc88a697c29fcd54bb2f58bb9d",
    "clean_train_membership": "ba3e9d2405ac78f91cf29b6fbad7ac791d0fc7504dfd7c3cca4ab3c8d770a6d3",
    "clean_dev_membership": "2fe461c82c99731837fcdef9f64e79db112d9341addf39ef097819e91224c7a6",
}


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl_with_source_lines(path: Path) -> list[tuple[dict[str, Any], str]]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append((json.loads(line), line.rstrip("\r\n")))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {relative(path)}:{line_number}") from exc
    return rows


def message(row: dict[str, Any], role: str) -> str:
    values = [item.get("content") for item in row["messages"] if item.get("role") == role]
    if len(values) != 1 or not isinstance(values[0], str):
        raise ValueError(f"docid={row.get('docid')} must have one string {role} message")
    return values[0]


def article_from_prompt(user_prompt: str) -> tuple[str, str, str]:
    start = user_prompt.find(ARTICLE_START)
    if start < 0:
        raise ValueError("Locked article marker missing")
    article_start = start + len(ARTICLE_START)
    article_end = user_prompt.rfind(ARTICLE_END)
    if article_end < article_start:
        raise ValueError("Locked closing article marker missing")
    return user_prompt[:article_start], user_prompt[article_start:article_end], user_prompt[article_end:]


def write_source_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(line + "\n")


def write_membership(path: Path, docids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["docid"])
        writer.writerows([[docid] for docid in docids])


def build_split(
    split_name: str,
    jsonl_path: Path,
    membership_path: Path,
    original_by_id: dict[str, dict[str, str]],
    expected_clean_membership: list[str],
) -> tuple[list[str], list[str], dict[str, Any]]:
    source_rows = read_jsonl_with_source_lines(jsonl_path)
    source_membership = [row["docid"] for row in read_csv(membership_path)]
    jsonl_docids = [str(row["docid"]) for row, _ in source_rows]
    if jsonl_docids != source_membership:
        raise ValueError(f"Original {split_name} JSONL and membership order differ")

    retained_lines = []
    retained_docids = []
    excluded = []
    prompt_scaffold = None
    raw_text_trailing_strip_differences = 0
    for row, source_line in source_rows:
        docid = str(row["docid"])
        if docid in EXCLUDED_DOCIDS:
            excluded.append(docid)
            continue
        original = original_by_id[docid]
        prefix, article, suffix = article_from_prompt(message(row, "user"))
        if article != original["text"].strip():
            raise ValueError(f"docid={docid} SFT article is not the legacy original-processed text")
        raw_text_trailing_strip_differences += int(original["text"] != original["text"].strip())
        assistant = json.loads(message(row, "assistant"))
        expected_target = {field: original[field] for field in FIELDS}
        if assistant != expected_target or list(assistant) != FIELDS:
            raise ValueError(f"docid={docid} target is not the original processed annotation")
        current_scaffold = message(row, "system") + "\n" + prefix + "{article_text}" + suffix
        if prompt_scaffold is None:
            prompt_scaffold = current_scaffold
        elif current_scaffold != prompt_scaffold:
            raise ValueError(f"docid={docid} prompt scaffold differs from locked original baseline")
        retained_docids.append(docid)
        retained_lines.append(source_line)

    if retained_docids != expected_clean_membership:
        raise ValueError(f"MODEL M {split_name} membership does not match Cleaned FORCE V1 membership")
    return retained_lines, retained_docids, {
        "original_count": len(source_rows),
        "retained_count": len(retained_docids),
        "excluded_docids_in_original_order": excluded,
        "membership_matches_cleaned_force_v1": True,
        "all_serialized_records_copied_from_original_sft": True,
        "all_articles_equal_original_processed_after_legacy_sft_strip": True,
        "rows_where_raw_processed_text_had_outer_whitespace_removed_by_original_sft_builder": raw_text_trailing_strip_differences,
        "all_annotations_equal_original_processed": True,
        "prompt_scaffold_byte_identical": True,
        "prompt_scaffold_sha256": hashlib.sha256((prompt_scaffold or "").encode("utf-8")).hexdigest(),
    }


def main() -> None:
    source_paths = {
        "original_processed": ORIGINAL_PROCESSED,
        "original_train_jsonl": ORIGINAL_SFT / "train_chat.jsonl",
        "original_dev_jsonl": ORIGINAL_SFT / "dev_chat.jsonl",
        "original_train_membership": ORIGINAL_SFT / "splits/sft_train_docids.csv",
        "original_dev_membership": ORIGINAL_SFT / "splits/sft_dev_docids.csv",
        "clean_train_membership": CLEAN_SFT / "splits/sft_train_docids.csv",
        "clean_dev_membership": CLEAN_SFT / "splits/sft_dev_docids.csv",
    }
    for name, path in source_paths.items():
        actual = sha256(path)
        if actual != EXPECTED_SOURCE_HASHES[name]:
            raise ValueError(f"Locked source hash mismatch for {relative(path)}: {actual}")

    original_rows = read_csv(ORIGINAL_PROCESSED)
    original_by_id = {row["docid"]: row for row in original_rows}
    if len(original_rows) != 3172 or len(original_by_id) != 3172:
        raise ValueError("Original processed FORCE train must contain 3,172 unique docids")

    clean_train_ids = [row["docid"] for row in read_csv(source_paths["clean_train_membership"])]
    clean_dev_ids = [row["docid"] for row in read_csv(source_paths["clean_dev_membership"])]
    train_lines, train_ids, train_checks = build_split(
        "train",
        source_paths["original_train_jsonl"],
        source_paths["original_train_membership"],
        original_by_id,
        clean_train_ids,
    )
    dev_lines, dev_ids, dev_checks = build_split(
        "dev",
        source_paths["original_dev_jsonl"],
        source_paths["original_dev_membership"],
        original_by_id,
        clean_dev_ids,
    )
    if len(train_ids) != 2849 or len(dev_ids) != 316:
        raise ValueError("MODEL M counts must be 2,849 train and 316 dev")

    docref_014 = next(row for row, _ in read_jsonl_with_source_lines(source_paths["original_train_jsonl"]) if row["docid"] == os.environ["FORCE_CASE_014"])
    docref_014_product = json.loads(message(docref_014, "assistant"))["product"]
    if docref_014_product != os.environ["FORCE_PRODUCT_ENCODED"]:
        raise ValueError("MODEL M must retain docid ref_014's original encoded product annotation")

    outputs = {
        "train_jsonl": OUTPUT_DIR / "train_chat.jsonl",
        "dev_jsonl": OUTPUT_DIR / "dev_chat.jsonl",
        "train_membership": OUTPUT_DIR / "splits/sft_train_docids.csv",
        "dev_membership": OUTPUT_DIR / "splits/sft_dev_docids.csv",
    }
    write_source_lines(outputs["train_jsonl"], train_lines)
    write_source_lines(outputs["dev_jsonl"], dev_lines)
    write_membership(outputs["train_membership"], train_ids)
    write_membership(outputs["dev_membership"], dev_ids)

    summary = {
        "dataset": "FORCE direct JSON membership-clean V1",
        "variant": "C / MODEL M",
        "definition": "Original baseline SFT content with only the seven approved records removed.",
        "content_source": relative(ORIGINAL_PROCESSED),
        "serialized_record_source": relative(ORIGINAL_SFT),
        "cleaned_data_use": "Membership verification only; no text or annotation content sourced from cleaned data.",
        "source_hashes_verified": {
            name: {"path": relative(path), "sha256": EXPECTED_SOURCE_HASHES[name]}
            for name, path in source_paths.items()
        },
        "excluded_docids": sorted(EXCLUDED_DOCIDS, key=int),
        "excluded_by_split": {
            "train": train_checks["excluded_docids_in_original_order"],
            "dev": dev_checks["excluded_docids_in_original_order"],
        },
        "counts": {"train": len(train_ids), "dev": len(dev_ids)},
        "checks": {
            "train": train_checks,
            "dev": dev_checks,
            "no_resplit": True,
            "no_text_cleaning_applied": True,
            "no_html_decoding_applied": True,
            "no_whitespace_normalization_applied": True,
            "no_subscription_footer_removal_applied": True,
            "no_annotation_changes_applied": True,
            "case_original_product_annotation": docref_014_product,
        },
        "outputs": {
            name: {"path": relative(path), "sha256": sha256(path), "rows": len(train_ids) if "train" in name else len(dev_ids)}
            for name, path in outputs.items()
        },
    }
    summary_path = OUTPUT_DIR / "sft_dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "train": len(train_ids), "dev": len(dev_ids), "summary": relative(summary_path)}, indent=2))


if __name__ == "__main__":
    main()
