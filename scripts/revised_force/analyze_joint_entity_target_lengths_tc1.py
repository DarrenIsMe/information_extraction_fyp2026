"""Measure exact joint-SFT sequence lengths on TC1 using the locked tokenizer.

This is tokenizer-only preprocessing. It does not load model weights, require a
GPU, run inference, train, or submit a job. Run it inside the existing TC1
``research`` Conda environment after syncing the prepared repository files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_lora_sft import LLAMA3_TRAINING_CHAT_TEMPLATE
from scripts.revised_force import joint_entity_target_common as joint


EXPECTED_COUNTS = {"train": 2_855, "dev": 317}
ENTITY_FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
FINAL_FIELDS = ["food_safety_event", *ENTITY_FIELDS]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[int], probability: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def length_stats(values: list[int]) -> dict[str, int | float]:
    if not values:
        raise ValueError("Cannot summarize an empty length list")
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "p90": round(percentile(values, 0.90), 4),
        "p95": round(percentile(values, 0.95), 4),
        "p99": round(percentile(values, 0.99), 4),
        "max": max(values),
        "number_over_3072": sum(value > 3072 for value in values),
        "number_over_4096": sum(value > 4096 for value in values),
    }


def validate_and_get_candidate_counts(record: dict[str, Any]) -> dict[str, int]:
    target = joint.validate_record(record)
    candidates = target["entity_candidates"]
    return {field: len(candidates[field]) for field in ENTITY_FIELDS}


def load_locked_settings(config_path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required and should already be available in the research environment."
        ) from exc
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    expected = {
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "training_chat_template": "llama3",
        "max_seq_length": 4096,
        "response_only_loss": True,
        "response_only_loss_method": "assistant_only",
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(
                f"Locked baseline {key}={config.get(key)!r}; expected {value!r}"
            )
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "data/revised_force/sft/joint_entity_target_v1/uncapped"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/revised_force/sft/joint_entity_target_v1/token_length_audit"
        ),
    )
    parser.add_argument(
        "--baseline-config",
        type=Path,
        default=Path(
            "configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
        ),
    )
    return parser.parse_args()


def audit_dataset(tokenizer: Any, input_dir: Path, output_dir: Path, baseline_config: Path = joint.BASELINE_CONFIG) -> dict[str, Any]:
    baseline = load_locked_settings(baseline_config)
    model_name = baseline["model_name"]
    joint.require(tokenizer.chat_template == LLAMA3_TRAINING_CHAT_TEMPLATE, "Incorrect training template")

    all_lengths: list[int] = []
    lengths_by_split: dict[str, list[int]] = {"train": [], "dev": []}
    over_4096_rows: list[dict[str, Any]] = []
    per_record_rows: list[dict[str, Any]] = []
    seen_docids: set[str] = set()
    input_paths = {
        split: input_dir / f"{split}_chat.jsonl" for split in ["train", "dev"]
    }

    for split, path in input_paths.items():
        records, _ = joint.read_lines(path)
        if len(records) != EXPECTED_COUNTS[split]:
            raise ValueError(
                f"{split} rows={len(records)}; expected {EXPECTED_COUNTS[split]}"
            )
        for record in records:
            docid = str(record["docid"])
            if docid in seen_docids:
                raise ValueError(f"Duplicate/cross-split docid: {docid}")
            seen_docids.add(docid)
            candidate_counts = validate_and_get_candidate_counts(record)
            token_ids = tokenizer.apply_chat_template(
                record["messages"],
                tokenize=True,
                add_generation_prompt=False,
            )
            rendered_length = len(token_ids)
            all_lengths.append(rendered_length)
            lengths_by_split[split].append(rendered_length)
            per_record_rows.append({
                "docid": docid, "split": split, "rendered_token_length": rendered_length,
                **{f"{field}_candidate_count": candidate_counts[field] for field in ENTITY_FIELDS},
            })
            if rendered_length > 4096:
                over_4096_rows.append(
                    {
                        "docid": docid,
                        "split": split,
                        "rendered_token_length": rendered_length,
                        **{
                            f"{field}_candidate_count": candidate_counts[field]
                            for field in ENTITY_FIELDS
                        },
                    }
                )

    if len(seen_docids) != 3_172:
        raise ValueError(f"Expected 3,172 unique docids, found {len(seen_docids)}")

    summary = {
        "audit_type": "exact_tokenizer_only_tc1",
        "tokenizer_fingerprint": joint.tokenizer_fingerprint(tokenizer),
        "gpu_required": False,
        "model_weights_loaded": False,
        "model_name": model_name,
        "tokenizer_source": model_name,
        "chat_template_source": "scripts/train_lora_sft.py::LLAMA3_TRAINING_CHAT_TEMPLATE",
        "training_chat_template": baseline["training_chat_template"],
        "max_seq_length": baseline["max_seq_length"],
        "percentile_method": "linear interpolation at (n-1)*p",
        "all_records": length_stats(all_lengths),
        "train": length_stats(lengths_by_split["train"]),
        "dev": length_stats(lengths_by_split["dev"]),
        "input_sha256": {
            split: sha256_file(path) for split, path in input_paths.items()
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "token_length_summary.json"
    over_path = output_dir / "over_4096_examples.csv"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    columns = [
        "docid",
        "split",
        "rendered_token_length",
        *[f"{field}_candidate_count" for field in ENTITY_FIELDS],
    ]
    with over_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sorted(over_4096_rows, key=lambda row: (-row["rendered_token_length"], row["docid"])))

    joint.write_csv(output_dir / "all_sequence_lengths.csv", per_record_rows, columns)
    summary["all_sequence_lengths_sha256"] = joint.sha256_file(output_dir / "all_sequence_lengths.csv")
    joint.write_json(summary_path, summary)

    print(json.dumps(summary["all_records"], indent=2))
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {over_path}")
    return summary


def main() -> None:
    args = parse_args()
    tokenizer = joint.load_tokenizer()
    audit_dataset(tokenizer, args.input_dir, args.output_dir, args.baseline_config)


if __name__ == "__main__":
    main()
