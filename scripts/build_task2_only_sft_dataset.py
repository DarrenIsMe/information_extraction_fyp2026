"""Build Task-2-only SFT data from the frozen direct_json_v2 split.

This script never creates or samples a split. It transforms the existing 2,855
train and 317 dev rows in their existing order and removes only Task 1 from the
prompt schema and assistant JSON target.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import statistics
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "data/sft/direct_json_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/sft/task2_only_v1"
EXPECTED_COUNTS = {"train": 2855, "dev": 317}
JOINT_FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
TASK2_FIELDS = JOINT_FIELDS[1:]
SYSTEM_MESSAGE = (
    "You are an information extraction system for food safety news monitoring. "
    "Return only valid JSON."
)
ARTICLE_MARKER = 'Article:\n"""'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {error}") from error
            rows.append(row)
    return rows


def read_split_docids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "docid" not in rows[0]:
        raise ValueError(f"Split file has no docid column: {path}")
    return [str(row["docid"]) for row in rows]


def one_message(messages: list[dict[str, Any]], role: str, source: str) -> str:
    matching = [message.get("content") for message in messages if message.get("role") == role]
    if len(matching) != 1 or not isinstance(matching[0], str):
        raise ValueError(f"{source} must contain exactly one string {role} message")
    return matching[0]


def extract_article(user_content: str, source: str) -> str:
    start = user_content.find(ARTICLE_MARKER)
    end = user_content.rfind('"""')
    if start < 0 or end <= start:
        raise ValueError(f"{source} does not contain the expected article block")
    article = user_content[start + len(ARTICLE_MARKER) : end]
    if not article.strip():
        raise ValueError(f"{source} has an empty article")
    return article


def build_user_prompt(article: str) -> str:
    schema = json.dumps({field: "" for field in TASK2_FIELDS}, indent=2, ensure_ascii=False)
    return f'''Read the article and extract the required food safety information.

Return only a valid JSON object with exactly these six keys and string values:
{schema}

Rules:
- Do not include markdown, explanations, or reasoning.
- Use "N/A" when the dataset gold label indicates no available value for a field. Every value must be a string. Do not use null, arrays, lists, dictionaries, or nested JSON.
- Keep values concise and directly supported by the article.

Article:
"""{article}"""
'''


def transform_rows(
    rows: list[dict[str, Any]], split: str, expected_docids: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if len(rows) != EXPECTED_COUNTS[split]:
        raise ValueError(
            f"Expected {EXPECTED_COUNTS[split]} {split} rows, found {len(rows)}"
        )
    source_docids = [str(row.get("docid", "")) for row in rows]
    if source_docids != expected_docids:
        raise ValueError(f"{split} JSONL docid order differs from the frozen split CSV")
    if len(set(source_docids)) != len(source_docids):
        raise ValueError(f"{split} contains duplicate docids")

    chat_rows = []
    prompt_completion_rows = []
    quality_rows = []
    for index, row in enumerate(rows):
        docid = source_docids[index]
        messages = row.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"{split} docid={docid} has invalid messages")
        source_name = f"{split} docid={docid}"
        system = one_message(messages, "system", source_name)
        user = one_message(messages, "user", source_name)
        assistant = one_message(messages, "assistant", source_name)
        if system != SYSTEM_MESSAGE:
            raise ValueError(f"{source_name} system message differs from the frozen baseline")
        article = extract_article(user, source_name)
        try:
            joint_target = json.loads(assistant)
        except json.JSONDecodeError as error:
            raise ValueError(f"{source_name} assistant target is invalid JSON: {error}") from error
        if not isinstance(joint_target, dict) or list(joint_target.keys()) != JOINT_FIELDS:
            raise ValueError(f"{source_name} does not contain the seven ordered joint fields")
        if not all(isinstance(joint_target[field], str) for field in JOINT_FIELDS):
            raise ValueError(f"{source_name} has a non-string joint target value")

        task2_target = {field: joint_target[field] for field in TASK2_FIELDS}
        if "food_safety_event" in task2_target or list(task2_target.keys()) != TASK2_FIELDS:
            raise RuntimeError(f"{source_name} Task-2 target schema construction failed")
        prompt = build_user_prompt(article)
        target_json = json.dumps(task2_target, indent=2, ensure_ascii=False)
        transformed_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": target_json},
        ]
        chat_rows.append({"docid": docid, "messages": transformed_messages})
        prompt_completion_rows.append(
            {"docid": docid, "prompt": prompt, "completion": target_json}
        )
        quality_rows.append(
            {
                "docid": docid,
                "split": split,
                "source_row_index": index,
                "article_char_len": len(article),
                "prompt_char_len": len(prompt),
                "target_json_char_len": len(target_json),
                "target_key_count": len(task2_target),
                "food_safety_event_absent": "food_safety_event" not in task2_target,
                **{
                    f"{field}_is_na": task2_target[field].strip() == "N/A"
                    for field in TASK2_FIELDS
                },
            }
        )
    return chat_rows, prompt_completion_rows, quality_rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def length_stats(values: list[int]) -> dict[str, float | int]:
    return {
        "min": min(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    split_output_dir = output_dir / "splits"
    output_files = [
        output_dir / "train_chat.jsonl",
        output_dir / "dev_chat.jsonl",
        output_dir / "train_prompt_completion.jsonl",
        output_dir / "dev_prompt_completion.jsonl",
        output_dir / "sft_dataset_summary.json",
        output_dir / "sft_data_quality_report.csv",
        output_dir / "sft_data_preview.csv",
        split_output_dir / "sft_train_docids.csv",
        split_output_dir / "sft_dev_docids.csv",
    ]
    existing = [path for path in output_files if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "Task-2 output already exists; use --overwrite only after review:\n"
            + "\n".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    split_output_dir.mkdir(parents=True, exist_ok=True)

    all_chat_rows: dict[str, list[dict[str, Any]]] = {}
    all_prompt_rows: dict[str, list[dict[str, Any]]] = {}
    all_quality_rows = []
    source_hashes = {}
    for split in ("train", "dev"):
        source_chat = SOURCE_DIR / f"{split}_chat.jsonl"
        source_split = SOURCE_DIR / "splits" / f"sft_{split}_docids.csv"
        source_hashes[str(source_chat.relative_to(PROJECT_ROOT))] = sha256(source_chat)
        source_hashes[str(source_split.relative_to(PROJECT_ROOT))] = sha256(source_split)
        rows = read_jsonl(source_chat)
        expected_docids = read_split_docids(source_split)
        chat_rows, prompt_rows, quality_rows = transform_rows(rows, split, expected_docids)
        all_chat_rows[split] = chat_rows
        all_prompt_rows[split] = prompt_rows
        all_quality_rows.extend(quality_rows)
        write_jsonl(output_dir / f"{split}_chat.jsonl", chat_rows)
        write_jsonl(output_dir / f"{split}_prompt_completion.jsonl", prompt_rows)
        shutil.copyfile(source_split, split_output_dir / source_split.name)

    train_ids = [row["docid"] for row in all_chat_rows["train"]]
    dev_ids = [row["docid"] for row in all_chat_rows["dev"]]
    overlap = sorted(set(train_ids) & set(dev_ids))
    if overlap:
        raise ValueError(f"Task-2 train/dev overlap detected: {overlap[:10]}")

    write_csv(output_dir / "sft_data_quality_report.csv", all_quality_rows)
    preview_rows = [*all_quality_rows[:2], *all_quality_rows[EXPECTED_COUNTS["train"] : EXPECTED_COUNTS["train"] + 1]]
    write_csv(output_dir / "sft_data_preview.csv", preview_rows)

    na_counts = {
        split: {
            field: sum(
                json.loads(
                    one_message(row["messages"], "assistant", f"{split} docid={row['docid']}")
                )[field].strip()
                == "N/A"
                for row in all_chat_rows[split]
            )
            for field in TASK2_FIELDS
        }
        for split in ("train", "dev")
    }
    output_hashes = {
        str(path.relative_to(PROJECT_ROOT)): sha256(path)
        for path in output_files
        if path.exists() and path.name != "sft_dataset_summary.json"
    }
    summary = {
        "dataset_name": "task2_only_v1",
        "construction": "deterministic transformation of frozen direct_json_v2 train/dev rows; no resplitting",
        "source_directory": str(SOURCE_DIR.relative_to(PROJECT_ROOT)),
        "output_directory": str(output_dir.relative_to(PROJECT_ROOT)),
        "task2_fields": TASK2_FIELDS,
        "food_safety_event_absent": True,
        "counts": {"train": len(train_ids), "dev": len(dev_ids)},
        "unique_docids": {"train": len(set(train_ids)), "dev": len(set(dev_ids))},
        "train_dev_overlap_count": len(overlap),
        "docid_membership_and_order_match_source": {"train": True, "dev": True},
        "na_counts": na_counts,
        "character_length_statistics": {
            split: {
                "prompt": length_stats([len(row["prompt"]) for row in all_prompt_rows[split]]),
                "target": length_stats([len(row["completion"]) for row in all_prompt_rows[split]]),
            }
            for split in ("train", "dev")
        },
        "source_sha256": source_hashes,
        "output_sha256": output_hashes,
        "tokenization_audit": "pending exact TC1 tokenizer audit",
    }
    (output_dir / "sft_dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
