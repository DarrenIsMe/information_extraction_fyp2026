"""TC1 cached-tokenizer-only audit of gold joint JSON output budgets. No inference."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.revised_force import joint_entity_target_common as joint
from scripts.revised_force.analyze_joint_entity_target_lengths_tc1 import length_stats


def output_stats(values: list[int]) -> dict[str, Any]:
    stats = length_stats(values)
    del stats["number_over_3072"], stats["number_over_4096"]
    stats.update({f"number_over_{cap}": sum(value > cap for value in values) for cap in (256, 512, 768, 1024)})
    return stats


def final_answer_end(content: str) -> int:
    """Parse the top-level member, not a regex match inside a candidate string."""
    joint.validate_assistant_json(content)
    decoder = __import__("json").JSONDecoder()
    index = content.index("{") + 1
    for expected in ("entity_candidates", "final_answer"):
        index = re.compile(r"\s*").match(content, index).end()
        key, index = decoder.raw_decode(content, index)
        joint.require(key == expected, "Unexpected key order")
        index = re.compile(r"\s*:\s*").match(content, index).end()
        _, index = decoder.raw_decode(content, index)
        if expected == "final_answer":
            return index
        index = re.compile(r"\s*,\s*").match(content, index).end()
    raise ValueError("Missing final_answer")


def measure_assistant(tokenizer: Any, content: str) -> dict[str, int]:
    end = final_answer_end(content)
    encoded = tokenizer(content, add_special_tokens=False, return_offsets_mapping=True)
    # One-based number of output tokens needed to reach the final_answer closing }.
    position = next((i + 1 for i, (_, stop) in enumerate(encoded["offset_mapping"]) if stop >= end), None)
    joint.require(position is not None, "Could not locate final_answer end in exact tokens")
    # EOT is a separate special token. Count it explicitly, rather than estimating +1.
    through_eot = tokenizer(content + "<|eot_id|>", add_special_tokens=False)["input_ids"]
    return {
        "assistant_json_tokens": len(encoded["input_ids"]),
        "final_answer_complete_token_position": position,
        "complete_json_and_eot_tokens": len(through_eot),
    }


def audit_assistant(tokenizer: Any, input_dir: Path, output_dir: Path) -> dict[str, Any]:
    splits = joint.read_splits(input_dir)
    rows = []
    for split, records in splits.items():
        for record in records:
            rows.append({"docid": str(record["docid"]), "split": split, **measure_assistant(tokenizer, record["messages"][2]["content"])})
    metrics = ("assistant_json_tokens", "final_answer_complete_token_position", "complete_json_and_eot_tokens")
    summary = {
        "audit_type": "exact_gold_assistant_output_tokens_no_inference",
        "tokenizer_fingerprint": joint.tokenizer_fingerprint(tokenizer),
        "input_sha256": joint.dataset_hashes(input_dir),
        "definition": "JSON text tokenized with add_special_tokens=False; final_answer position is the one-based token reaching its closing brace in the full JSON tokenization (not the outer JSON brace). EOT budget is counted separately. No assistant role header is generated in these output-only counts.",
        "caveat": "Gold-target lengths are not measured model-output lengths. Complete outer JSON and EOT, not only final_answer, are needed for normal parsing/stopping.",
        "all_records": {metric: output_stats([row[metric] for row in rows]) for metric in metrics},
        "by_split": {split: {metric: output_stats([row[metric] for row in rows if row["split"] == split]) for metric in metrics} for split in joint.COUNTS},
        "max_new_tokens_changed": False,
    }
    maximum = max(row["complete_json_and_eot_tokens"] for row in rows)
    summary["recommendation_not_applied"] = {
        "smallest_tested_cap_covering_all_gold_json_and_eot": next((cap for cap in (256, 512, 768, 1024) if cap >= maximum), None),
        "minimum_cap_covering_all_gold_json_and_eot": maximum,
        "decision": "Review coverage and context limits before approving a generation cap; no decoding settings changed.",
    }
    joint.write_csv(output_dir / "assistant_lengths.csv", rows, ["docid", "split", *metrics])
    joint.write_json(output_dir / "assistant_length_summary.json", summary)
    print(__import__("json").dumps(summary["all_records"], indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=joint.DATA / "length_safe")
    parser.add_argument("--output-dir", type=Path, default=joint.DATA / "length_safe/assistant_length_audit")
    args = parser.parse_args()
    audit_assistant(joint.load_tokenizer(), args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
