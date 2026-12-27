"""Aggregate the five fresh Llama 3.1 8B seed runs on official FORCE validation.

The historical seed-42 result is emitted as a separate reference and is never
included in the new five-run mean or sample standard deviation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
TASK2_FIELDS = FIELDS[1:]
METRIC_COLUMNS = [
    *(f"{field}_exact_f1" for field in FIELDS),
    "task1_exact_f1",
    "task2_average_exact_f1",
    "seven_field_average_exact_f1",
]
DEFAULT_MANIFEST = Path("configs/llama3_1_8b_lora_sft_multiseed_manifest.json")
DEFAULT_OUTPUT_DIR = Path(
    "outputs/llama3_1_8b_lora_sft_eval/"
    "direct_json_v2_response_only_full_1epoch_multiseed/aggregate"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate five fresh Llama multi-seed official-validation evaluations."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_single_csv_row(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected exactly one row in {path}, found {len(rows)}")
    return rows[0]


def read_per_field_f1(path: Path) -> dict[str, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Required per-field evaluation not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_field: dict[str, float] = {}
    for row in rows:
        field = row.get("field", "")
        if field in by_field:
            raise ValueError(f"Duplicate field {field!r} in {path}")
        if field:
            by_field[field] = float(row["exact_f1"])
    if set(by_field) != set(FIELDS):
        raise ValueError(
            f"Expected exactly the seven FORCE fields in {path}; found {sorted(by_field)}"
        )
    return by_field


def normalized_path(value: str | Path) -> str:
    return Path(value).as_posix()


def validate_training_artifacts(seed_entry: dict[str, Any], manifest: dict[str, Any]) -> None:
    seed = int(seed_entry["seed"])
    output_dir = Path(seed_entry["training_output"])
    run_summary = load_json(output_dir / "run_summary.json")
    resolved_config = load_json(output_dir / "training_config_resolved.json")

    expected_values = {
        "model_name": manifest["base_model"],
        "train_file": manifest["train_file"],
        "dev_file": manifest["dev_file"],
        "output_dir": seed_entry["training_output"],
        "seed": seed,
        "num_train_epochs": 1,
        "max_seq_length": 4096,
    }
    wrong = {
        key: (resolved_config.get(key), expected)
        for key, expected in expected_values.items()
        if resolved_config.get(key) != expected
    }
    if wrong:
        raise ValueError(f"Seed {seed} resolved training config mismatch: {wrong}")
    if resolved_config.get("initial_adapter_path") not in (None, ""):
        raise ValueError(f"Seed {seed} did not start as a fresh base-model run.")
    if int(run_summary.get("seed", -1)) != seed:
        raise ValueError(f"Seed {seed} run summary contains a different seed.")
    if not run_summary.get("seed_initialized_before_model_loading"):
        raise ValueError(f"Seed {seed} does not confirm explicit pre-model seed initialization.")
    if run_summary.get("initial_adapter_loaded"):
        raise ValueError(f"Seed {seed} reports loading an initial adapter.")
    if int(run_summary.get("train_rows", -1)) != manifest["expected_counts"]["train"]:
        raise ValueError(f"Seed {seed} training row count differs from the manifest.")
    if int(run_summary.get("dev_rows", -1)) != manifest["expected_counts"]["dev"]:
        raise ValueError(f"Seed {seed} dev row count differs from the manifest.")


def validate_evaluation_controls(
    seed_entry: dict[str, Any], manifest: dict[str, Any]
) -> tuple[Path, Path]:
    seed = int(seed_entry["seed"])
    output_dir = Path(seed_entry["evaluation_output"])
    run_name = seed_entry["run_name"]
    run_summary = load_json(output_dir / "run_summary.json")
    controls = manifest["evaluation_controls"]
    expected_adapter = Path(seed_entry["training_output"]) / "final_adapter"
    expected = {
        "base_model": manifest["base_model"],
        "adapter_path": normalized_path(expected_adapter),
        "split": controls["split"],
        "processed_dir": controls["processed_dir"],
        "n_selected_rows": controls["n_examples"],
        "do_sample": controls["do_sample"],
        "max_new_tokens": controls["max_new_tokens"],
        "max_input_tokens": controls["max_input_tokens"],
        "prompt_mode": controls["prompt_mode"],
        "fewshot_example_count": controls["fewshot_example_count"],
        "missing_value": controls["missing_value"],
    }
    actual = dict(run_summary)
    actual["adapter_path"] = normalized_path(actual.get("adapter_path", ""))
    actual["processed_dir"] = normalized_path(actual.get("processed_dir", ""))
    wrong = {
        key: (actual.get(key), expected_value)
        for key, expected_value in expected.items()
        if actual.get(key) != expected_value
    }
    if wrong:
        raise ValueError(f"Seed {seed} evaluation control mismatch: {wrong}")
    if run_summary.get("max_samples") is not None:
        raise ValueError(f"Seed {seed} evaluation used max_samples; expected all 357 rows.")
    if run_summary.get("fewshot_examples_json") is not None:
        raise ValueError(f"Seed {seed} evaluation used demonstrations; expected zero-shot.")
    if int(run_summary.get("n_gold_examples", -1)) != controls["n_examples"]:
        raise ValueError(f"Seed {seed} did not load all official validation gold rows.")
    if int(run_summary.get("n_evaluated_examples", -1)) != controls["n_examples"]:
        raise ValueError(f"Seed {seed} did not evaluate all official validation rows.")

    evaluation_path = output_dir / f"{run_name}_evaluation.csv"
    summary_path = output_dir / f"{run_name}_evaluation_summary.csv"
    return evaluation_path, summary_path


def build_seed_record(seed_entry: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    seed = int(seed_entry["seed"])
    validate_training_artifacts(seed_entry, manifest)
    evaluation_path, summary_path = validate_evaluation_controls(seed_entry, manifest)
    per_field = read_per_field_f1(evaluation_path)
    summary = read_single_csv_row(summary_path)

    task1 = per_field["food_safety_event"]
    task2 = statistics.fmean(per_field[field] for field in TASK2_FIELDS)
    seven_field = statistics.fmean(per_field[field] for field in FIELDS)
    recorded_seven_field = float(summary["average_exact_f1"])
    if abs(seven_field - recorded_seven_field) > 1e-12:
        raise ValueError(
            f"Seed {seed} seven-field average differs from evaluator summary: "
            f"{seven_field} vs {recorded_seven_field}"
        )

    record: dict[str, Any] = {
        "result_type": "new_seed_run",
        "seed": seed,
        "included_in_new_five_seed_statistics": True,
    }
    record.update({f"{field}_exact_f1": per_field[field] for field in FIELDS})
    record.update(
        {
            "task1_exact_f1": task1,
            "task2_average_exact_f1": task2,
            "seven_field_average_exact_f1": seven_field,
        }
    )
    return record


def validate_historical_sources_if_present(historical: dict[str, Any]) -> str:
    evaluation_path = Path(historical["source_evaluation"])
    summary_path = Path(historical["source_summary"])
    if not evaluation_path.is_file() or not summary_path.is_file():
        return "recorded_manifest_metrics; historical source files were not present"

    per_field = read_per_field_f1(evaluation_path)
    summary = read_single_csv_row(summary_path)
    expected = historical["metrics"]
    for field in FIELDS:
        key = f"{field}_exact_f1"
        if abs(per_field[field] - float(expected[key])) > 1e-12:
            raise ValueError(f"Historical source mismatch for {key}")
    if abs(float(summary["average_exact_f1"]) - float(expected["seven_field_average_exact_f1"])) > 1e-12:
        raise ValueError("Historical source mismatch for seven-field average exact F1")
    return "verified_against_historical_source_files"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "result_type",
        "seed",
        "included_in_new_five_seed_statistics",
        *METRIC_COLUMNS,
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    seed_entries = manifest.get("seeds")
    if not isinstance(seed_entries, list) or [entry.get("seed") for entry in seed_entries] != [42, 123, 456, 789, 2026]:
        raise ValueError("Manifest must list exactly the fresh seeds 42, 123, 456, 789, 2026 in order.")

    validation_path = Path(manifest["official_validation_file"])
    if not validation_path.is_file():
        raise FileNotFoundError(f"Official validation file not found: {validation_path}")
    actual_validation_hash = sha256(validation_path)
    expected_validation_hash = manifest["sha256"]["official_validation"]
    if actual_validation_hash != expected_validation_hash:
        raise ValueError(
            "Official validation hash mismatch: "
            f"{actual_validation_hash} != {expected_validation_hash}"
        )

    new_seed_records = [build_seed_record(entry, manifest) for entry in seed_entries]
    mean_record: dict[str, Any] = {
        "result_type": "new_five_seed_mean",
        "seed": "mean",
        "included_in_new_five_seed_statistics": True,
    }
    std_record: dict[str, Any] = {
        "result_type": "new_five_seed_sample_std_ddof1",
        "seed": "sample_std_ddof1",
        "included_in_new_five_seed_statistics": True,
    }
    for metric in METRIC_COLUMNS:
        values = [float(record[metric]) for record in new_seed_records]
        mean_record[metric] = statistics.fmean(values)
        std_record[metric] = statistics.stdev(values)

    historical = manifest["historical_baseline"]
    historical_source_status = validate_historical_sources_if_present(historical)
    historical_record: dict[str, Any] = {
        "result_type": "historical_baseline",
        "seed": "historical_seed42",
        "included_in_new_five_seed_statistics": False,
        **historical["metrics"],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "multiseed_validation_scores.csv"
    json_path = args.output_dir / "multiseed_validation_summary.json"
    rows = [*new_seed_records, mean_record, std_record, historical_record]
    write_csv(csv_path, rows)

    payload = {
        "experiment": manifest["experiment"],
        "manifest": str(args.manifest),
        "official_validation_sha256": actual_validation_hash,
        "statistics_definition": {
            "mean": "arithmetic mean over the five fresh runs only",
            "standard_deviation": "sample standard deviation over the five fresh runs; ddof=1",
            "historical_baseline_included": False,
        },
        "new_seed_runs": new_seed_records,
        "new_five_seed_mean": {metric: mean_record[metric] for metric in METRIC_COLUMNS},
        "new_five_seed_sample_std_ddof1": {metric: std_record[metric] for metric in METRIC_COLUMNS},
        "historical_baseline": {
            **historical_record,
            "source_status": historical_source_status,
            "source_evaluation": historical["source_evaluation"],
            "source_summary": historical["source_summary"],
        },
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    print("Fresh five-seed results (historical baseline excluded from statistics):")
    for record in new_seed_records:
        print(
            f"seed={record['seed']} "
            f"Task1={record['task1_exact_f1']:.10f} "
            f"Task2={record['task2_average_exact_f1']:.10f} "
            f"7-field={record['seven_field_average_exact_f1']:.10f}"
        )
    print(
        "mean "
        f"Task1={mean_record['task1_exact_f1']:.10f} "
        f"Task2={mean_record['task2_average_exact_f1']:.10f} "
        f"7-field={mean_record['seven_field_average_exact_f1']:.10f}"
    )
    print(
        "sample_std_ddof1 "
        f"Task1={std_record['task1_exact_f1']:.10f} "
        f"Task2={std_record['task2_average_exact_f1']:.10f} "
        f"7-field={std_record['seven_field_average_exact_f1']:.10f}"
    )
    print("Historical baseline was emitted separately and excluded from the above statistics.")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
