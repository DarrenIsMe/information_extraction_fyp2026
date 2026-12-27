"""Create a fixed three-shot config from explicitly approved candidate docids."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_CANDIDATES = Path(
    "outputs/llama3_1_8b_lora_sft_eval/fewshot_3shot_dev_v1/"
    "candidate_selection/fewshot_candidates_top10_per_class.json"
)
DEFAULT_OUTPUT = Path(
    "configs/fewshot/llama3_1_8b_lora_sft_fixed_3shot_v1.json"
)
EXPECTED_CLASSES = ["Food Recall", "Foodborne Disease Outbreak", "Neither"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lock three human-approved TRAIN candidates into a fixed prompt config."
    )
    parser.add_argument("--recall_docid", required=True)
    parser.add_argument("--outbreak_docid", required=True)
    parser.add_argument("--neither_docid", required=True)
    parser.add_argument("--candidates_json", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing fixed demonstration config: {args.output}"
        )

    with args.candidates_json.open("r", encoding="utf-8") as handle:
        candidate_report = json.load(handle)
    if candidate_report.get("sft_dev_used") is not False:
        raise ValueError("Candidate report does not confirm that SFT DEV was excluded.")
    if candidate_report.get("official_validation_used") is not False:
        raise ValueError("Candidate report does not confirm that official validation was excluded.")

    candidates = {
        str(candidate["docid"]): candidate
        for candidate in candidate_report.get("candidates", [])
    }
    selected_docids = [
        str(args.recall_docid),
        str(args.outbreak_docid),
        str(args.neither_docid),
    ]
    if len(set(selected_docids)) != 3:
        raise ValueError("The three approved docids must be distinct.")

    examples = []
    for expected_class, docid in zip(EXPECTED_CLASSES, selected_docids):
        if docid not in candidates:
            raise ValueError(f"Approved docid {docid} is not in the reviewed top candidates.")
        candidate = candidates[docid]
        if candidate["event_class"] != expected_class:
            raise ValueError(
                f"Docid {docid} is {candidate['event_class']}, expected {expected_class}."
            )
        examples.append(
            {
                "docid": docid,
                "source_row_index": candidate["source_row_index"],
                "event_class": candidate["event_class"],
                "article": candidate["article"],
                "assistant_json": candidate["assistant_json"],
            }
        )

    payload = {
        "version": "fixed_3shot_v1",
        "status": "human_approved_fixed_demonstrations",
        "source_file": candidate_report["source_file"],
        "source_split": "train",
        "sft_dev_used": False,
        "official_validation_used": False,
        "example_order": EXPECTED_CLASSES,
        "examples": examples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(f"Saved fixed three-shot config to: {args.output}")
    print(f"Fixed TRAIN docids: {selected_docids}")


if __name__ == "__main__":
    main()
