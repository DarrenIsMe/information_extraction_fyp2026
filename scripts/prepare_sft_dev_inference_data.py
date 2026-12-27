"""Create the processed CSV view of the fixed 317-example SFT dev split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


EVAL_FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/sft/direct_json_v2/dev_chat.jsonl")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def article_text_from_messages(messages: list[dict[str, str]]) -> str:
    user_messages = [message for message in messages if message.get("role") == "user"]
    if len(user_messages) != 1:
        raise ValueError(f"Expected exactly one user message, found {len(user_messages)}")
    content = user_messages[0].get("content", "")
    marker = 'Article:\n"""'
    start = content.find(marker)
    end = content.rfind('"""')
    if start < 0 or end <= start:
        raise ValueError("Could not locate the article block in the SFT user message")
    return content[start + len(marker) : end]


def main() -> None:
    args = parse_args()
    source = Path(args.source)
    output_dir = Path(args.output_dir)
    rows = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            messages = record["messages"]
            assistants = [message for message in messages if message.get("role") == "assistant"]
            if len(assistants) != 1:
                raise ValueError(f"{source}:{line_number} does not have exactly one assistant message")
            labels = json.loads(assistants[0].get("content", ""))
            if list(labels) != EVAL_FIELDS:
                raise ValueError(f"{source}:{line_number} assistant JSON has the wrong schema")
            if not all(isinstance(labels[field], str) for field in EVAL_FIELDS):
                raise ValueError(f"{source}:{line_number} assistant JSON values must all be strings")
            row = {
                "docid": str(record["docid"]),
                "text": article_text_from_messages(messages),
            }
            row.update({field: labels[field] for field in EVAL_FIELDS})
            rows.append(row)

    if len(rows) != 317 or len({row["docid"] for row in rows}) != 317:
        raise RuntimeError(
            f"Expected 317 unique SFT dev rows, found rows={len(rows)} "
            f"unique_docids={len({row['docid'] for row in rows})}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    labelled_columns = ["docid", "text", *EVAL_FIELDS]
    test_columns = ["docid", "text"]
    for filename in ("train.csv", "validation.csv"):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=labelled_columns)
            writer.writeheader()
            writer.writerows(rows)
    with (output_dir / "test_unlabelled.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=test_columns)
        writer.writeheader()
        writer.writerows(
            {column: row[column] for column in test_columns}
            for row in rows
        )
    print(f"Wrote the fixed 317-example SFT dev view to {output_dir}")


if __name__ == "__main__":
    main()
