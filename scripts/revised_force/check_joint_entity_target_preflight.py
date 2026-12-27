"""Read-only joint-v1 checks, including exact TC1 CPU tokenization. No model loading."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_lora_sft as locked
from scripts.revised_force import joint_entity_target_common as joint

SMOKE_OVERRIDES = {"max_train_samples": 16, "max_eval_samples": 8, "max_steps": 2, "logging_steps": 1, "eval_steps": 1, "save_steps": 2}
OUTPUT_BASE = ROOT / "outputs/revised_force/llama3_1_8b/joint_entity_target_v1"
SMOKE_OUTPUT = OUTPUT_BASE / "smoke_v3"


def validate_response_only_settings(settings: dict[str, Any], completion_collator_instantiated: bool = False) -> str:
    """Accept either locked response-only path; never accept conversation loss."""
    joint.require(settings.get("full_conversation_loss_used") is False, "Full-conversation loss is prohibited")
    if settings.get("assistant_only_loss_used") is True:
        mechanism = "assistant_only"
    elif (settings.get("completion_collator_loss_used") is True
          and settings.get("use_completion_collator") is True
          and completion_collator_instantiated):
        mechanism = "completion_collator"
    else:
        raise ValueError("No valid response-only mechanism: native assistant_only or an instantiated completion collator is required")
    joint.require(settings.get("response_only_loss_method") == mechanism, "Reported response-only method does not match active mechanism")
    return mechanism


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_config(config_path: Path, smoke: bool) -> locked.TrainConfig:
    baseline = asdict(locked.TrainConfig(**locked.load_yaml_config(joint.BASELINE_CONFIG)))
    config = locked.TrainConfig(**locked.load_yaml_config(config_path))
    expected = dict(baseline)
    expected.update({
        "train_file": "data/revised_force/sft/joint_entity_target_v1/length_safe_v2/train_chat.jsonl",
        "dev_file": "data/revised_force/sft/joint_entity_target_v1/length_safe_v2/dev_chat.jsonl",
        "output_dir": "outputs/revised_force/llama3_1_8b/joint_entity_target_v1/" + ("smoke_v3" if smoke else "training"),
    })
    if smoke:
        expected.update(SMOKE_OVERRIDES)
    actual = asdict(config)
    differences = {key: {"expected": value, "actual": actual[key]} for key, value in expected.items() if actual[key] != value}
    joint.require(not differences, f"Config differs from locked baseline + approved path/smoke changes: {differences}")
    joint.require(config.model_name == joint.MODEL and config.max_seq_length == 4096 and config.training_chat_template == "llama3", "Locked Llama settings required")
    joint.require(config.response_only_loss and config.response_only_loss_method == "assistant_only" and not config.packing, "Locked response-only request and unpacked training required (runtime may select completion_collator)")
    joint.require(config.initial_adapter_path is None and config.resume_from_checkpoint is None and not config.validate_only, "Only fresh joint training is supported")
    return config


def verify_data() -> tuple[dict[str, Any], dict[str, Any]]:
    original = joint.verify_uncapped_lineage()
    directory = joint.LENGTH_SAFE
    rows = joint.read_splits(directory)
    build = joint.strict_json((directory / "build_summary.json").read_text(encoding="utf-8"))
    audit = joint.strict_json((directory / "trainer_path_token_length_summary.json").read_text(encoding="utf-8"))
    hashes = joint.dataset_hashes(directory)
    joint.require(build["variant"] == "length_safe_v2" and build["status"] == "exact_audits_passed", "Trainer-path length-safe v2 finalization not complete")
    joint.require(build["input_sha256"] == joint.dataset_hashes(joint.DATA / "uncapped"), "Length-safe source hashes stale")
    joint.require(build["uncapped_build_summary_sha256"] == joint.sha256_file(joint.DATA / "build_summary.json"), "Uncapped lineage summary changed")
    joint.require(build["output_sha256"] == hashes == audit["input_sha256"], "Length-safe/audit hash mismatch")
    joint.require(build["candidate_caps_applied"] is False and build["candidate_mentions_removed"] == build["rows_removed"] == 0, "Caps/removals prohibited")
    joint.require(audit["audit_type"] == "exact_actual_trainer_path_tc1" and audit["model_name"] == joint.MODEL and audit["training_chat_template"] == "llama3", "Wrong exact audit path/model/template")
    joint.require(audit["tokenizer_fingerprint"] == build["tokenizer_fingerprint"], "Audit/build tokenizers differ")
    joint.require(audit["tokenizer_fingerprint"]["chat_template_sha256"] == joint.template_hash(), "Training template changed since audit")
    joint.require(audit["all_records"]["count"] == 3172 and audit["all_records"]["number_over_4096"] == 0 and audit["all_records"]["max"] <= 4096, "Hard exact-length audit requirement failed")
    for split, count in joint.COUNTS.items():
        joint.require(audit[split]["count"] == count and audit[split]["number_over_4096"] == 0, f"Invalid {split} token audit")
    joint.require(joint.sha256_file(directory / "trainer_path_sequence_lengths.csv") == audit["all_sequence_lengths_sha256"], "Per-record trainer-path audit changed")
    lengths = read_csv(directory / "trainer_path_sequence_lengths.csv")
    length_map = {(row["split"], row["docid"]): row for row in lengths}
    joint.require(len(length_map) == len(lengths) == 3172, "Invalid per-record token audit IDs")
    joint.require(build["trainer_path_contract"] == audit["trainer_path_contract"], "Build/audit tokenizer contracts differ")
    contract = build["trainer_path_contract"]
    joint.verify_trainer_contract(contract)
    joint.require(joint.sha256_file(joint.DIAGNOSTIC) == build["diagnostic_sha256"], "Diagnostic certificate changed")
    diagnosis = joint.strict_json(joint.DIAGNOSTIC.read_text(encoding="utf-8"))
    joint.require(diagnosis["status"] == "verified" and diagnosis["contract"] == contract, "Verified diagnostic required")
    joint.require(joint.dataset_hashes(joint.DATA / "length_safe") == build["length_safe_v1_sha256"], "Preserved v1 data changed")
    joint.require(joint.sha256_file(joint.DATA / "length_safe/build_summary.json") == build["length_safe_v1_build_summary_sha256"], "Preserved v1 provenance changed")
    previous = joint.read_splits(joint.DATA / "length_safe")
    v1_by_id = {str(row["docid"]): row for records in previous.values() for row in records}
    tokenizer = joint.load_tokenizer()
    joint.require(joint.tokenizer_fingerprint(tokenizer) == build["tokenizer_fingerprint"], "Current tokenizer differs from v2 build")
    joint.require(joint.sha256_file(directory / "truncation_audit.csv") == build["truncation_audit_sha256"], "Truncation audit changed")
    truncation = read_csv(directory / "truncation_audit.csv")
    trunc_map = {(row["split"], row["docid"]): row for row in truncation}
    joint.require(len(trunc_map) == len(truncation), "Duplicate truncation audit row")
    changed_keys = set()
    for split, records in rows.items():
        joint.require([row["docid"] for row in records] == [row["docid"] for row in original[split]], f"{split} membership/order changed")
        _, raw_original = joint.read_lines(joint.DATA / "uncapped" / f"{split}_chat.jsonl")
        _, raw_final = joint.read_lines(directory / f"{split}_chat.jsonl")
        for index, (before, after) in enumerate(zip(original[split], records)):
            key = (split, str(after["docid"]))
            joint.require(key in length_map, f"Missing exact length: {key}")
            length = int(length_map[key]["rendered_token_length"])
            joint.require(0 < length <= 4096, f"Invalid length: {key}")
            joint.require(joint.trainer_path_length(tokenizer, after, contract) == length, f"Actual trainer-path length drift: {key}")
            joint.require(before["messages"][0] == after["messages"][0] and before["messages"][2] == after["messages"][2], f"System/assistant modified: {key}")
            before_parts = joint.split_article(before["messages"][1]["content"])
            after_parts = joint.split_article(after["messages"][1]["content"])
            joint.require(before_parts[0] == after_parts[0] and before_parts[2] == after_parts[2], f"Instructions/delimiters modified: {key}")
            candidates = joint.validate_record(after)["entity_candidates"]
            for field in joint.ENTITY_FIELDS:
                joint.require(int(length_map[key][f"{field}_candidate_count"]) == len(candidates[field]), f"Candidate count audit mismatch: {key}/{field}")
            if before == after:
                joint.require(raw_original[index] == raw_final[index], f"Short record bytes modified: {key}")
                joint.require(key not in trunc_map, f"Unnecessary truncation audit row: {key}")
                continue
            changed_keys.add(key)
            joint.require(key in trunc_map, f"Unlogged article change: {key}")
            item = trunc_map[key]
            retained = int(item["retained_article_characters"])
            joint.require(0 <= retained < len(before_parts[1]), f"Invalid retained prefix: {key}")
            joint.require(after_parts[1] == before_parts[1][:retained] + joint.TRUNCATION_MARKER, f"Not article-prefix-only truncation: {key}")
            joint.require(int(item["original_article_characters"]) == len(before_parts[1]), f"Original size mismatch: {key}")
            joint.require(int(item["original_rendered_tokens"]) > 4096 and int(item["final_rendered_tokens"]) == length, f"Unnecessary/incorrect truncation: {key}")
            joint.require(joint.trainer_path_length(tokenizer, before, contract) == int(item["original_uncapped_trainer_tokens"]) == int(item["original_rendered_tokens"]), f"Original trainer length mismatch: {key}")
            prior = v1_by_id[key[1]]
            joint.require(len(joint.rendered_ids(tokenizer, prior)) == int(item["length_safe_v1_chat_tokens"]), f"v1 chat length mismatch: {key}")
            joint.require(joint.trainer_path_length(tokenizer, prior, contract) == int(item["length_safe_v1_trainer_tokens"]), f"v1 trainer length mismatch: {key}")
            joint.require(item["assistant_bytes_preserved"] == item["candidate_lists_unchanged"] == "True", f"Target preservation failure: {key}")
            joint.require(item["complete_assistant_json_survived"] == item["final_answer_unchanged"] == "True" and int(item["candidate_mentions_removed"]) == 0, f"Incomplete targets: {key}")
            joint.require(item["assistant_content_utf8_sha256"] == joint.text_hash(after["messages"][2]["content"]), f"Assistant byte hash mismatch: {key}")
            for field in joint.ENTITY_FIELDS:
                joint.require(int(item[f"{field}_candidate_count"]) == len(candidates[field]), f"Truncation candidate count mismatch: {key}")
    joint.require(changed_keys == set(trunc_map), "Truncation audit does not equal changed records")
    joint.require(len(changed_keys) == build["truncated_record_count"] and {docid for _, docid in changed_keys} == set(build["truncated_docids"]), "Truncation summary mismatch")
    observed = {row["docid"]: int(row["original_rendered_tokens"]) for row in truncation}
    joint.require(observed == build["re_rendered_long_records"], "Re-rendered long-record summary mismatch")
    if set(observed) != set(joint.REPORTED_LONG):
        print(f"NOTICE: exact trainer-path measurement requires a different long-record set: {sorted(observed)}")
    print("response_only_mechanism = completion_collator")
    print(f"max actual trainer-path tokens = {max(int(row['rendered_token_length']) for row in lengths)}")
    print("number_over_4096 = 0")
    return rows, build


def code_fingerprint() -> dict[str, str]:
    paths = [
        "scripts/train_lora_sft.py", "scripts/revised_force/train_joint_entity_target_sft.py",
        "scripts/revised_force/joint_entity_target_common.py", "scripts/revised_force/check_joint_entity_target_preflight.py",
    ]
    # Normalize checkout line endings only; code changes still invalidate smoke.
    return {path: joint.text_hash((ROOT / path).read_text(encoding="utf-8")) for path in paths}


def verify_smoke(build: dict[str, Any]) -> None:
    output = SMOKE_OUTPUT
    report = joint.strict_json((output / "smoke_success.json").read_text(encoding="utf-8"))
    joint.require(report["status"] == "passed", "Smoke has not passed")
    joint.require(report["mode"] == "smoke" and report["global_step"] == 2, "Not a completed two-step smoke")
    joint.require(report["actual_train_rows_used"] == 16 and report["actual_dev_rows_used"] == 8, "Incorrect smoke size")
    validate_response_only_settings(report, report.get("completion_collator_instantiated") is True)
    joint.require(report["prompt_supervised_tokens"] == 0 and report["complete_assistant_json_supervised"] is True, "Smoke prompt/JSON masking failed")
    joint.require(report["all_3172_raw_sequences_checked"] is True and report["actual_collator_labels_checked"] == 24, "Smoke supervision audit incomplete")
    joint.require(report["minimum_supervised_assistant_tokens"] > 0 and report["maximum_sequence_tokens"] <= 4096, "Invalid smoke supervised-token/length checks")
    joint.require(report["raw_losses_checked_for_finiteness"] is True, "Raw losses were not checked")
    joint.require(set(build["truncated_docids"]).issubset(report["selected_docids"]["train"]), "Smoke did not cover all truncated records")
    joint.require(report["dataset_sha256"] == build["output_sha256"], "Smoke used different data")
    joint.require(report["tokenizer_fingerprint"] == build["tokenizer_fingerprint"], "Smoke used different tokenizer/template")
    joint.require(report["trainer_path_contract"] == build["trainer_path_contract"], "Smoke used different trainer tokenization")
    joint.require(report["code_fingerprint"] == code_fingerprint(), "Trainer/check code changed since smoke")
    joint.require(report["full_config_sha256"] == joint.text_hash(joint.FULL_CONFIG.read_text(encoding="utf-8")), "Full config changed since smoke")
    for metric in ("train_loss", "eval_loss"):
        joint.require(isinstance(report[metric], (int, float)) and math.isfinite(report[metric]), f"Non-finite smoke {metric}")
    for path, digest in report["adapter_sha256"].items():
        joint.require(joint.sha256_file(output / "final_adapter" / path) == digest, "Smoke adapter missing/changed")
    joint.require(report["adapter_sha256"], "No saved smoke adapter")
    joint.require("adapter_config.json" in report["adapter_sha256"] and any(name.startswith("adapter_model.") for name in report["adapter_sha256"]), "Smoke adapter files incomplete")


def preflight(config_path: Path, smoke: bool) -> tuple[locked.TrainConfig, dict[str, Any], dict[str, Any]]:
    config = verify_config(config_path, smoke)
    rows, build = verify_data()
    if not smoke:
        verify_smoke(build)
    output = ROOT / config.output_dir
    joint.require(not output.exists() or not any(output.iterdir()), f"Refusing to overwrite a non-empty run directory: {output}")
    return config, rows, build


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=joint.FULL_CONFIG)
    parser.add_argument("--smoke", action="store_true", help="Validate the dedicated smoke config without requiring prior smoke success")
    args = parser.parse_args()
    config, rows, build = preflight(args.config, args.smoke)
    print(json.dumps({"status": "preflight_passed", "train": len(rows["train"]), "dev": len(rows["dev"]), "truncated_docids": build["truncated_docids"], "output": config.output_dir}, indent=2))


if __name__ == "__main__":
    main()
