"""Build MODEL T data by changing only article text in the locked original SFT records."""

from __future__ import annotations

import os
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from clean_force_dataset import clean_article_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_SFT = PROJECT_ROOT / "data/sft/direct_json_v2"
ORIGINAL_PROCESSED = PROJECT_ROOT / "data/processed/force_2025/train.csv"
CLEANED_FORCE_TRAIN = PROJECT_ROOT / "data/cleaned/force_v1/train_clean.csv"
OUTPUT_DIR = PROJECT_ROOT / "data/sft/direct_json_text_clean_v1"
FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
ARTICLE_START = 'Article:\n"""'
ARTICLE_END = '"""'
SPECIAL_DOCIDS = {os.environ["FORCE_CASE_013"], os.environ["FORCE_CASE_007"]}
EXPECTED_SOURCE_HASHES = {
    "original_processed": "e5475e9bb066b2f497b55fbc23ed8f6072f265c01cae9184580f78ead5e6bfac",
    "original_train_jsonl": "527da5d857b18f5a1d5f8c4414e3dcea86fc8b8e4b0957fb3a4e83585ddd0f6c",
    "original_dev_jsonl": "1b1a12db35e4e22f36e50e4a92ba8895ac28325093a073401131a99c9c50c7cf",
    "original_train_membership": "a33840c893aeea5e097a9d18e5f7a700a2917ef9c00cf888514e4f6d1587fc99",
    "original_dev_membership": "46fe4c1d536787f3c1c2f91fa1f839400c7ef6fc88a697c29fcd54bb2f58bb9d",
    "cleaned_force_train": "f4728140736f2e40f223ff4f1f525ae249e6734cb4c49d9b858d3d60244bd954",
    "cleaning_implementation": "eaa9a4737f586a475b6a2008dde29f03432886b27e2253cb5a012506d95c8f82",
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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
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


def replace_user_message(row: dict[str, Any], new_user: str) -> dict[str, Any]:
    result = json.loads(json.dumps(row, ensure_ascii=False))
    matches = [item for item in result["messages"] if item.get("role") == "user"]
    if len(matches) != 1:
        raise ValueError(f"docid={row.get('docid')} must have one user message")
    matches[0]["content"] = new_user
    return result


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_split(
    split_name: str,
    original_rows: list[dict[str, Any]],
    membership: list[str],
    original_by_id: dict[str, dict[str, str]],
    comparable_clean_text: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    if [str(row["docid"]) for row in original_rows] != membership:
        raise ValueError(f"Original {split_name} JSONL and membership order differ")

    built_rows = []
    changed_from_model_o = 0
    raw_change_docids: dict[str, set[str]] = {}
    prompt_scaffold = None
    special_evidence: dict[str, dict[str, Any]] = {}

    for source_row_number, row in enumerate(original_rows, start=2):
        docid = str(row["docid"])
        original = original_by_id[docid]
        prefix, model_o_article, suffix = article_from_prompt(message(row, "user"))
        if model_o_article != original["text"].strip():
            raise ValueError(f"docid={docid} MODEL O article differs from original text after legacy strip")

        changes: list[dict[str, Any]] = []
        cleaned_article = clean_article_text(
            original["text"],
            docid=docid,
            split="train",
            source_row_number=source_row_number,
            changes=changes,
        )
        for change_type in {change["change_type"] for change in changes}:
            raw_change_docids.setdefault(change_type, set()).add(docid)
        changed_from_model_o += int(cleaned_article != model_o_article)

        assistant = message(row, "assistant")
        target = json.loads(assistant)
        expected_target = {field: original[field] for field in FIELDS}
        if target != expected_target or list(target) != FIELDS:
            raise ValueError(f"docid={docid} target is not the original baseline annotation")

        scaffold = message(row, "system") + "\n" + prefix + "{article_text}" + suffix
        if prompt_scaffold is None:
            prompt_scaffold = scaffold
        elif scaffold != prompt_scaffold:
            raise ValueError(f"docid={docid} prompt scaffold differs from original baseline")

        if docid in comparable_clean_text and cleaned_article != comparable_clean_text[docid]:
            raise ValueError(f"docid={docid} text differs from frozen FORCE Cleaned V1")

        built = replace_user_message(row, prefix + cleaned_article + suffix)
        if message(built, "system") != message(row, "system"):
            raise ValueError(f"docid={docid} system prompt changed")
        if message(built, "assistant") != assistant:
            raise ValueError(f"docid={docid} assistant target changed")
        if article_from_prompt(message(built, "user"))[::2] != (prefix, suffix):
            raise ValueError(f"docid={docid} user scaffold changed")
        built_rows.append(built)

        if docid in SPECIAL_DOCIDS:
            special_evidence[docid] = {
                "split": split_name,
                "retained": True,
                "original_article_text": model_o_article,
                "cleaned_article_text": cleaned_article,
                "cleaned_text_is_empty": cleaned_article == "",
                "annotation": target,
                "applied_change_types": [change["change_type"] for change in changes],
            }

    counts = Counter({name: len(docids) for name, docids in raw_change_docids.items()})
    return built_rows, {
        "count": len(built_rows),
        "membership_exactly_equals_original": [str(row["docid"]) for row in built_rows] == membership,
        "rows_excluded": 0,
        "articles_changed_relative_to_model_o": changed_from_model_o,
        "raw_source_transformation_document_counts": {
            "strip": counts["TEXT_STRIP"],
            "html_entity_decode": counts["TEXT_HTML_ENTITY_DECODE"],
            "line_ending_normalization": counts["TEXT_LINE_ENDING_NORMALIZATION"],
            "horizontal_whitespace_normalization": counts["TEXT_HORIZONTAL_WHITESPACE_NORMALIZATION"],
            "subscription_footer_removal": counts["SUBSCRIPTION_FOOTER_REMOVAL"],
        },
        "empty_articles_after_cleaning": sum(
            article_from_prompt(message(row, "user"))[1] == "" for row in built_rows
        ),
        "all_annotations_byte_identical_to_original_sft": True,
        "prompt_scaffold_byte_identical": True,
        "prompt_scaffold_sha256": hashlib.sha256((prompt_scaffold or "").encode("utf-8")).hexdigest(),
        "comparable_rows_equal_frozen_force_cleaned_v1": True,
    }, special_evidence


def main() -> None:
    source_paths = {
        "original_processed": ORIGINAL_PROCESSED,
        "original_train_jsonl": ORIGINAL_SFT / "train_chat.jsonl",
        "original_dev_jsonl": ORIGINAL_SFT / "dev_chat.jsonl",
        "original_train_membership": ORIGINAL_SFT / "splits/sft_train_docids.csv",
        "original_dev_membership": ORIGINAL_SFT / "splits/sft_dev_docids.csv",
        "cleaned_force_train": CLEANED_FORCE_TRAIN,
        "cleaning_implementation": PROJECT_ROOT / "scripts/data_cleaning/clean_force_dataset.py",
    }
    for name, path in source_paths.items():
        actual = sha256(path)
        if actual != EXPECTED_SOURCE_HASHES[name]:
            raise ValueError(f"Locked source hash mismatch for {relative(path)}: {actual}")

    original_source_rows = read_csv(ORIGINAL_PROCESSED)
    original_by_id = {row["docid"]: row for row in original_source_rows}
    if len(original_source_rows) != 3172 or len(original_by_id) != 3172:
        raise ValueError("Original processed FORCE train must contain 3,172 unique docids")

    frozen_clean_rows = read_csv(CLEANED_FORCE_TRAIN)
    comparable_clean_text = {row["docid"]: row["text_clean"] for row in frozen_clean_rows}
    train_membership = [row["docid"] for row in read_csv(source_paths["original_train_membership"])]
    dev_membership = [row["docid"] for row in read_csv(source_paths["original_dev_membership"])]
    train_rows, train_checks, train_special = build_split(
        "train", read_jsonl(source_paths["original_train_jsonl"]), train_membership,
        original_by_id, comparable_clean_text,
    )
    dev_rows, dev_checks, dev_special = build_split(
        "dev", read_jsonl(source_paths["original_dev_jsonl"]), dev_membership,
        original_by_id, comparable_clean_text,
    )
    if len(train_rows) != 2855 or len(dev_rows) != 317:
        raise ValueError("MODEL T counts must be 2,855 train and 317 dev")

    special_evidence = {**train_special, **dev_special}
    if set(special_evidence) != SPECIAL_DOCIDS:
        raise ValueError("Both docids ref_013 and ref_007 must be retained")
    if special_evidence[os.environ["FORCE_CASE_013"]]["cleaned_article_text"] != "":
        raise ValueError("Approved cleaner must produce empty text for docid ref_013")
    if special_evidence[os.environ["FORCE_CASE_007"]]["cleaned_article_text"] != "www.foodsafetynews.com":
        raise ValueError("docid ref_007 website-only text changed unexpectedly")

    all_built = train_rows + dev_rows
    docref_014 = next(row for row in all_built if str(row["docid"]) == os.environ["FORCE_CASE_014"])
    docref_014_product = json.loads(message(docref_014, "assistant"))["product"]
    if docref_014_product != os.environ["FORCE_PRODUCT_ENCODED"]:
        raise ValueError("MODEL T must retain docid ref_014's original encoded product annotation")

    outputs = {
        "train_jsonl": OUTPUT_DIR / "train_chat.jsonl",
        "dev_jsonl": OUTPUT_DIR / "dev_chat.jsonl",
        "train_membership": OUTPUT_DIR / "splits/sft_train_docids.csv",
        "dev_membership": OUTPUT_DIR / "splits/sft_dev_docids.csv",
    }
    write_jsonl(outputs["train_jsonl"], train_rows)
    write_jsonl(outputs["dev_jsonl"], dev_rows)
    outputs["train_membership"].parent.mkdir(parents=True, exist_ok=True)
    outputs["train_membership"].write_bytes(source_paths["original_train_membership"].read_bytes())
    outputs["dev_membership"].write_bytes(source_paths["original_dev_membership"].read_bytes())

    combined_transformation_counts = {
        key: train_checks["raw_source_transformation_document_counts"][key]
        + dev_checks["raw_source_transformation_document_counts"][key]
        for key in train_checks["raw_source_transformation_document_counts"]
    }
    summary = {
        "dataset": "FORCE direct JSON text-clean V1",
        "variant": "B / MODEL T",
        "definition": "Cleaned article text with original MODEL O membership and original annotations.",
        "source_hashes_verified": {
            name: {"path": relative(path), "sha256": EXPECTED_SOURCE_HASHES[name]}
            for name, path in source_paths.items()
        },
        "counts": {"train": len(train_rows), "dev": len(dev_rows), "total": len(all_built)},
        "article_text_changes": {
            "relative_to_model_o": train_checks["articles_changed_relative_to_model_o"]
            + dev_checks["articles_changed_relative_to_model_o"],
            "relative_to_raw_processed_source_by_transformation": combined_transformation_counts,
            "note": (
                "MODEL O already stripped article outer whitespace during its historical build. "
                "Raw-source strip counts therefore do not necessarily add an experimental difference."
            ),
        },
        "empty_articles_after_cleaning": train_checks["empty_articles_after_cleaning"]
        + dev_checks["empty_articles_after_cleaning"],
        "split_checks": {"train": train_checks, "dev": dev_checks},
        "special_cases": special_evidence,
        "checks": {
            "no_rows_excluded": True,
            "no_resplit": True,
            "membership_exactly_equals_model_o": True,
            "only_article_text_changed_relative_to_model_o": True,
            "all_annotations_byte_identical_to_model_o": True,
            "prompt_template_scaffold_identical_to_model_o": True,
            "comparable_text_equals_frozen_force_cleaned_v1": True,
            "case_original_product_annotation": docref_014_product,
            "case_retained_with_empty_text": True,
            "case_retained_with_website_only_text": True,
        },
        "outputs": {},
    }
    for name, path in outputs.items():
        summary["outputs"][name] = {
            "path": relative(path),
            "sha256": sha256(path),
            "rows": len(train_rows) if "train" in name else len(dev_rows),
        }
    summary_path = OUTPUT_DIR / "sft_dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "ok",
        "train": len(train_rows),
        "dev": len(dev_rows),
        "changed_relative_to_model_o": summary["article_text_changes"]["relative_to_model_o"],
        "empty": summary["empty_articles_after_cleaning"],
        "summary": relative(summary_path),
    }, indent=2))


if __name__ == "__main__":
    main()
