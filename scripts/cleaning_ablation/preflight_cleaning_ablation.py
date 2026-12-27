"""Run inexpensive integrity checks for the controlled FORCE cleaning ablation."""

from __future__ import annotations

import os
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
MODEL_O_CONFIG = PROJECT_ROOT / "configs/cleaning_ablation_v1/llama3_1_8b_lora_sft_direct_json_v2_model_o_new.yaml"
MODEL_C_CONFIG = PROJECT_ROOT / "configs/cleaning_ablation_v1/llama3_1_8b_lora_sft_direct_json_clean_v1_response_only_full_1epoch.yaml"
MODEL_M_CONFIG = PROJECT_ROOT / "configs/cleaning_ablation_v1/llama3_1_8b_lora_sft_direct_json_membership_clean_v1.yaml"
MODEL_T_CONFIG = PROJECT_ROOT / "configs/cleaning_ablation_v1/llama3_1_8b_lora_sft_direct_json_text_clean_v1.yaml"
CONDITIONS_PATH = PROJECT_ROOT / "outputs/cleaning_ablation_v1/config/conditions.json"
REPORT_PATH = PROJECT_ROOT / "outputs/cleaning_ablation_v1/config/preflight_report.json"

PINNED_IMPLEMENTATIONS = {
    "training": (
        PROJECT_ROOT / "scripts/train_lora_sft.py",
        "4d5a2e77f2de13ea8195db2b2b0656062e9399e147d8514561321432086a6371",
    ),
    "prediction": (
        PROJECT_ROOT / "scripts/predict_lora_sft.py",
        "1bbabfd13ff3ae566e5fbc4ea5a272f76efe1a131ca62342a03a3fbdcbb6f5af",
    ),
    "evaluation": (
        PROJECT_ROOT / "src/evaluate.py",
        "8d031a1c7350042eb12e81844f0472d7d3807df06aaa4d022e12d5a9bb9c0a23",
    ),
    "data_loader": (
        PROJECT_ROOT / "src/data_loader.py",
        "add70b6e93e083924a99df34604c73b8dfee680b2592ea0aa0e83538d7b72ffa",
    ),
}
FROZEN_SCRIPTS = {
    "training_wrapper": PROJECT_ROOT / "scripts/cleaning_ablation/frozen/train_lora_sft_ablation.py",
    "prediction_wrapper": PROJECT_ROOT / "scripts/cleaning_ablation/frozen/predict_lora_sft_ablation.py",
    "evaluation_wrapper": PROJECT_ROOT / "scripts/cleaning_ablation/frozen/evaluate_ablation_base.py",
    "runtime_recorder": PROJECT_ROOT / "scripts/cleaning_ablation/frozen/record_runtime_ablation.py",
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


def normalized_config_lines(path: Path, variable_keys: set[str]) -> list[str]:
    normalized = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key = stripped.split(":", 1)[0]
        if key in variable_keys and not raw_line.startswith((" ", "\t")):
            normalized.append(f"{key}: <ABLATED_PATH>")
        else:
            normalized.append(raw_line.rstrip())
    return normalized


def top_level_yaml_values(path: Path) -> dict[str, str]:
    values = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if raw_line.startswith((" ", "\t")) or ":" not in raw_line:
            continue
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, value = stripped.split(":", 1)
        values[key] = value.strip().strip('"')
    return values


def normalized_training_job(path: Path) -> list[str]:
    normalized = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("CONFIG_PATH="):
            normalized.append('CONFIG_PATH="<MODEL_CONFIG>"')
        elif stripped.startswith("RUNTIME_OUTPUT="):
            normalized.append('RUNTIME_OUTPUT="<MODEL_OUTPUT>/runtime_environment.json"')
        elif stripped.startswith('echo "MODEL ') and stripped.endswith('training completed at $(date)"'):
            normalized.append('echo "MODEL <MODEL> training completed at $(date)"')
        else:
            normalized.append(raw_line.rstrip())
    return normalized


def historical_files() -> dict[str, Path]:
    directory = PROJECT_ROOT / "outputs/lora_sft_eval/direct_json_v2_response_only_full_1epoch_maxnew256"
    prefix = "lora_sft_direct_json_v2_response_only_full_1epoch_validation"
    return {
        "predictions": directory / f"{prefix}_predictions.csv",
        "per_field": directory / f"{prefix}_evaluation.csv",
        "overall": directory / f"{prefix}_evaluation_summary.csv",
        "per_sample": directory / f"{prefix}_per_sample_evaluation.csv",
        "run_summary": directory / "run_summary.json",
    }


def main() -> None:
    original_validation_path = PROJECT_ROOT / "data/processed/force_2025/validation.csv"
    clean_validation_path = PROJECT_ROOT / "data/processed_clean/force_v1/validation.csv"
    original_validation = read_csv(original_validation_path)
    clean_validation = read_csv(clean_validation_path)
    original_ids = [row["docid"] for row in original_validation]
    clean_ids = [row["docid"] for row in clean_validation]
    gold_differences = [
        {"docid": original_row["docid"], "field": field, "original": original_row[field], "clean": clean_row[field]}
        for original_row, clean_row in zip(original_validation, clean_validation)
        for field in FIELDS
        if original_row[field] != clean_row[field]
    ]
    text_difference_count = sum(
        original_row["text"] != clean_row["text"]
        for original_row, clean_row in zip(original_validation, clean_validation)
    )

    allowed_config_differences = {"train_file", "dev_file", "output_dir"}
    model_o_lines = normalized_config_lines(MODEL_O_CONFIG, allowed_config_differences)
    model_c_lines = normalized_config_lines(MODEL_C_CONFIG, allowed_config_differences)
    model_m_lines = normalized_config_lines(MODEL_M_CONFIG, allowed_config_differences)
    model_t_lines = normalized_config_lines(MODEL_T_CONFIG, allowed_config_differences)
    unexpected_config_differences = [] if model_o_lines == model_c_lines == model_m_lines == model_t_lines else [
        {
            "model_o_normalized_lines": model_o_lines,
            "model_c_normalized_lines": model_c_lines,
            "model_m_normalized_lines": model_m_lines,
            "model_t_normalized_lines": model_t_lines,
        }
    ]
    model_o_values = top_level_yaml_values(MODEL_O_CONFIG)
    model_c_values = top_level_yaml_values(MODEL_C_CONFIG)
    model_m_values = top_level_yaml_values(MODEL_M_CONFIG)
    model_t_values = top_level_yaml_values(MODEL_T_CONFIG)
    path_differences = {
        key: {
            "model_o_new": model_o_values[key],
            "model_c": model_c_values[key],
            "model_m": model_m_values[key],
            "model_t": model_t_values[key],
        }
        for key in sorted(allowed_config_differences)
    }

    original_train_membership = read_csv(PROJECT_ROOT / "data/sft/direct_json_v2/splits/sft_train_docids.csv")
    original_dev_membership = read_csv(PROJECT_ROOT / "data/sft/direct_json_v2/splits/sft_dev_docids.csv")
    clean_train_membership = read_csv(PROJECT_ROOT / "data/sft/direct_json_clean_v1/splits/sft_train_docids.csv")
    clean_dev_membership = read_csv(PROJECT_ROOT / "data/sft/direct_json_clean_v1/splits/sft_dev_docids.csv")
    model_m_train_membership = read_csv(PROJECT_ROOT / "data/sft/direct_json_membership_clean_v1/splits/sft_train_docids.csv")
    model_m_dev_membership = read_csv(PROJECT_ROOT / "data/sft/direct_json_membership_clean_v1/splits/sft_dev_docids.csv")
    model_t_train_membership = read_csv(PROJECT_ROOT / "data/sft/direct_json_text_clean_v1/splits/sft_train_docids.csv")
    model_t_dev_membership = read_csv(PROJECT_ROOT / "data/sft/direct_json_text_clean_v1/splits/sft_dev_docids.csv")
    clean_summary = json.loads(
        (PROJECT_ROOT / "data/sft/direct_json_clean_v1/sft_dataset_summary.json").read_text(encoding="utf-8")
    )
    model_m_summary = json.loads(
        (PROJECT_ROOT / "data/sft/direct_json_membership_clean_v1/sft_dataset_summary.json").read_text(encoding="utf-8")
    )
    model_t_summary = json.loads(
        (PROJECT_ROOT / "data/sft/direct_json_text_clean_v1/sft_dataset_summary.json").read_text(encoding="utf-8")
    )

    pinned_status = {
        name: {
            "path": relative(path),
            "expected_sha256": expected,
            "actual_sha256": sha256(path),
            "matches": sha256(path) == expected,
        }
        for name, (path, expected) in PINNED_IMPLEMENTATIONS.items()
    }
    frozen_hashes = {
        name: {"path": relative(path), "sha256": sha256(path)} for name, path in FROZEN_SCRIPTS.items()
    }

    model_o_job = PROJECT_ROOT / "scripts/cleaning_ablation/run_model_o_new_training_tc1.sh"
    model_c_job = PROJECT_ROOT / "scripts/cleaning_ablation/run_model_c_training_tc1.sh"
    model_m_job = PROJECT_ROOT / "scripts/cleaning_ablation/run_model_m_training_tc1.sh"
    model_t_job = PROJECT_ROOT / "scripts/cleaning_ablation/run_model_t_training_tc1.sh"
    jobs_identical = (
        normalized_training_job(model_o_job)
        == normalized_training_job(model_c_job)
        == normalized_training_job(model_m_job)
        == normalized_training_job(model_t_job)
    )
    conditions = json.loads(CONDITIONS_PATH.read_text(encoding="utf-8"))
    primary_has_historical_fallback = any(
        "historical_prediction_fallback" in condition for condition in conditions["conditions"].values()
    )

    old_files = historical_files()
    old_summary = json.loads(old_files["run_summary"].read_text(encoding="utf-8"))
    checks = {
        "validation_row_counts_are_357": len(original_validation) == len(clean_validation) == 357,
        "validation_docids_and_order_identical": original_ids == clean_ids,
        "validation_gold_identical": not gold_differences,
        "only_validation_text_differs": not gold_differences and text_difference_count == 357,
        "all_four_configs_differ_only_in_train_dev_output_paths": not unexpected_config_differences,
        "original_sft_counts_are_2855_317": len(original_train_membership) == 2855 and len(original_dev_membership) == 317,
        "clean_sft_counts_are_2849_316": len(clean_train_membership) == 2849 and len(clean_dev_membership) == 316,
        "model_m_sft_counts_are_2849_316": len(model_m_train_membership) == 2849 and len(model_m_dev_membership) == 316,
        "model_m_membership_matches_full_clean_membership": (
            model_m_train_membership == clean_train_membership and model_m_dev_membership == clean_dev_membership
        ),
        "model_t_sft_counts_are_2855_317": len(model_t_train_membership) == 2855 and len(model_t_dev_membership) == 317,
        "model_t_membership_matches_original_exactly": (
            model_t_train_membership == original_train_membership
            and model_t_dev_membership == original_dev_membership
        ),
        "model_t_changes_only_article_text": bool(
            model_t_summary["checks"]["no_rows_excluded"]
            and model_t_summary["checks"]["only_article_text_changed_relative_to_model_o"]
            and model_t_summary["checks"]["all_annotations_byte_identical_to_model_o"]
            and model_t_summary["checks"]["prompt_template_scaffold_identical_to_model_o"]
            and model_t_summary["checks"]["comparable_text_equals_frozen_force_cleaned_v1"]
        ),
        "model_t_special_cases_retained": bool(
            model_t_summary["checks"]["case_retained_with_empty_text"]
            and model_t_summary["checks"]["case_retained_with_website_only_text"]
            and model_t_summary["checks"]["case_original_product_annotation"]
            == os.environ["FORCE_PRODUCT_ENCODED"]
        ),
        "model_m_uses_original_content_only": bool(
            model_m_summary["checks"]["no_text_cleaning_applied"]
            and model_m_summary["checks"]["no_annotation_changes_applied"]
            and model_m_summary["checks"]["case_original_product_annotation"]
            == os.environ["FORCE_PRODUCT_ENCODED"]
        ),
        "clean_split_was_not_reshuffled": bool(
            clean_summary["split_checks"]["train"]["retained_membership_and_order_preserved"]
            and clean_summary["split_checks"]["dev"]["retained_membership_and_order_preserved"]
            and not clean_summary["split_checks"]["resplit_performed"]
        ),
        "all_pinned_implementations_match": all(item["matches"] for item in pinned_status.values()),
        "training_jobs_identical_except_model_paths_and_names": jobs_identical,
        "primary_conditions_have_no_historical_fallback": not primary_has_historical_fallback,
        "historical_c0_marked_reference_only": conditions["historical_c0"]["reference_only"] is True,
        "historical_c0_files_intact": all(path.exists() for path in old_files.values()),
        "historical_c0_average_exact_f1_verified": old_summary.get("average_exact_f1") == 0.7678148308124447,
    }
    hard_ok = all(checks.values())

    dataset_paths = {
        "original_processed_train": PROJECT_ROOT / "data/processed/force_2025/train.csv",
        "clean_processed_train": PROJECT_ROOT / "data/processed_clean/force_v1/train.csv",
        "original_validation": original_validation_path,
        "clean_validation": clean_validation_path,
        "original_sft_train": PROJECT_ROOT / "data/sft/direct_json_v2/train_chat.jsonl",
        "original_sft_dev": PROJECT_ROOT / "data/sft/direct_json_v2/dev_chat.jsonl",
        "clean_sft_train": PROJECT_ROOT / "data/sft/direct_json_clean_v1/train_chat.jsonl",
        "clean_sft_dev": PROJECT_ROOT / "data/sft/direct_json_clean_v1/dev_chat.jsonl",
        "model_m_sft_train": PROJECT_ROOT / "data/sft/direct_json_membership_clean_v1/train_chat.jsonl",
        "model_m_sft_dev": PROJECT_ROOT / "data/sft/direct_json_membership_clean_v1/dev_chat.jsonl",
        "model_t_sft_train": PROJECT_ROOT / "data/sft/direct_json_text_clean_v1/train_chat.jsonl",
        "model_t_sft_dev": PROJECT_ROOT / "data/sft/direct_json_text_clean_v1/dev_chat.jsonl",
    }
    report: dict[str, Any] = {
        "status": "ready_for_complete_2x2_component_training_including_model_t" if hard_ok else "failed",
        "checks": checks,
        "shared_script_diff_assessment": {
            "training": {
                "working_tree_modified": True,
                "summary": "Adds Mistral-specific formatting/truncation, optional continued-adapter training, and parameter reporting.",
                "llama_fresh_training_effect": "No intended algorithm change when initial_adapter_path is absent and training_chat_template is llama3; unconditional imports add a possible dependency-compatibility/startup difference.",
                "control": "Both models use the same hash-pinned current training implementation."
            },
            "prediction": {
                "working_tree_modified": True,
                "summary": "Adds a Mistral-only tokenizer-template branch.",
                "llama_inference_effect": "None: the branch is not taken for meta-llama/Llama-3.1-8B-Instruct.",
                "control": "All four conditions use the same hash-pinned current prediction implementation."
            },
            "evaluation": {
                "working_tree_modified": False,
                "summary": "No git diff from HEAD.",
                "control": "Prediction and analysis both pin the unchanged evaluation implementation."
            },
        },
        "frozen_script_hashes": frozen_hashes,
        "pinned_implementation_hashes": pinned_status,
        "training_config_comparison": {
            "model_o_new": relative(MODEL_O_CONFIG),
            "model_c": relative(MODEL_C_CONFIG),
            "model_m": relative(MODEL_M_CONFIG),
            "model_t": relative(MODEL_T_CONFIG),
            "allowed_differences": sorted(allowed_config_differences),
            "path_differences": path_differences,
            "unexpected_differences": unexpected_config_differences,
            "optimizer_note": "All four use the same hash-pinned training code and its installed-Transformers TrainingArguments default.",
        },
        "split_counts": {
            "model_o_new": {"train": len(original_train_membership), "dev": len(original_dev_membership)},
            "model_c": {"train": len(clean_train_membership), "dev": len(clean_dev_membership)},
            "model_m": {"train": len(model_m_train_membership), "dev": len(model_m_dev_membership)},
            "model_t": {"train": len(model_t_train_membership), "dev": len(model_t_dev_membership)},
        },
        "validation": {
            "rows": len(original_validation),
            "text_difference_count": text_difference_count,
            "gold_difference_count": len(gold_differences),
            "gold_differences": gold_differences,
        },
        "dataset_hashes": {
            name: {"path": relative(path), "sha256": sha256(path)} for name, path in dataset_paths.items()
        },
        "config_hashes": {
            "model_o_new": sha256(MODEL_O_CONFIG),
            "model_c": sha256(MODEL_C_CONFIG),
            "model_m": sha256(MODEL_M_CONFIG),
            "model_t": sha256(MODEL_T_CONFIG),
        },
        "training_jobs": {
            "same_resources_environment_cache_and_frozen_script": jobs_identical,
            "model_o_new": relative(model_o_job),
            "model_c": relative(model_c_job),
            "model_m": relative(model_m_job),
            "model_t": relative(model_t_job),
            "conda_environment": "caller environment",
            "huggingface_cache": "caller default or HF_HOME",
            "hub_offline": True,
        },
        "expected_outputs": {
            "model_o_new": "outputs/cleaning_ablation_v1/models/model_o_new/final_adapter",
            "model_c": "outputs/cleaning_ablation_v1/models/model_c/final_adapter",
            "model_m": "outputs/cleaning_ablation_v1/models/model_m/final_adapter",
            "model_t": "outputs/cleaning_ablation_v1/models/model_t/final_adapter",
            "predictions": "outputs/cleaning_ablation_v1/predictions/{C0,C1,C2,C3}",
            "component_predictions": "outputs/cleaning_ablation_v1/predictions/{M0,M2,T0,T2}",
            "component_ablation": "outputs/cleaning_ablation_v1/component_ablation",
            "metrics": "outputs/cleaning_ablation_v1/metrics",
            "analysis": "outputs/cleaning_ablation_v1/analysis",
        },
        "historical_c0": {
            "reference_only": True,
            "average_exact_f1": old_summary["average_exact_f1"],
            "files": {name: {"path": relative(path), "sha256": sha256(path)} for name, path in old_files.items()},
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": relative(REPORT_PATH)}, indent=2))
    if not hard_ok:
        failed = [name for name, passed in checks.items() if not passed]
        raise SystemExit(f"Preflight failed: {failed}")


if __name__ == "__main__":
    main()
