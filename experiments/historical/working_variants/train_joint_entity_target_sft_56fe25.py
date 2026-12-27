"""Isolated joint-schema TC1 trainer, reusing locked training helpers unchanged.

Prepared only: invoking main trains and requires TC1 CUDA. Full training is
blocked until the dedicated two-step smoke report passes against current hashes.
No monkey-patching or edits to the baseline module are used. A local trainer
instance loss wrapper only checks finiteness; it returns the original loss.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_lora_sft as locked
from scripts.revised_force import joint_entity_target_common as joint
from scripts.revised_force.check_joint_entity_target_preflight import code_fingerprint, preflight, read_csv


def validate_dataset_rows(rows: list[dict[str, Any]], split_name: str) -> None:
    joint.require(bool(rows), f"Empty {split_name}")
    for row in rows:
        try:
            joint.validate_record(row)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{split_name} docid={row.get('docid')}: {exc}") from exc


def validate_label_arrays(input_ids: list[int], labels: list[int], expected_ids: list[int], assistant_mask: list[int]) -> int:
    """Assert actual post-TRL/collator labels implement exactly the locked mask."""
    joint.require(input_ids == expected_ids, "TRL input IDs differ from audited full sequence (truncation or special-token drift)")
    joint.require(len(input_ids) == len(labels) == len(assistant_mask) <= 4096, "Length/label/mask mismatch")
    expected_labels = [token if mask else -100 for token, mask in zip(expected_ids, assistant_mask)]
    joint.require(labels == expected_labels, "Actual labels differ from assistant-only mask; refusing full-conversation or incomplete-response loss")
    supervised = sum(label != -100 for label in labels)
    joint.require(0 < supervised < len(labels), "Zero assistant tokens or full-conversation supervision")
    return supervised


def audit_raw_tokens(tokenizer: Any, splits: dict[str, Any], build: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Before model loading: exact lengths, intact targets, and all-row masks."""
    joint.require(tokenizer.chat_template == locked.LLAMA3_TRAINING_CHAT_TEMPLATE, "Training template drift")
    joint.require(joint.tokenizer_fingerprint(tokenizer) == build["tokenizer_fingerprint"], "Current TC1 tokenizer/runtime differs from finalization audit")
    exact = read_csv(joint.DATA / "length_safe/token_length_audit/all_sequence_lengths.csv")
    lengths = {(row["split"], row["docid"]): int(row["rendered_token_length"]) for row in exact}
    expected = {split: [] for split in joint.COUNTS}
    boundary = "<|start_header_id|>assistant<|end_header_id|>"
    for split, rows in splits.items():
        for row in rows:
            encoded = locked.get_assistant_mask_from_chat_template(tokenizer, row["messages"])
            ids, mask = encoded["input_ids"], encoded["assistant_mask"]
            joint.require(len(ids) == lengths[(split, str(row["docid"]))] <= 4096, f"Re-tokenized length drift: {row['docid']}")
            rendered = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
            start = rendered.rfind(boundary)
            end = rendered.rfind("<|eot_id|>") + len("<|eot_id|>")
            joint.require(start >= 0 and end > start, "Assistant boundary/EOT missing")
            with_offsets = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
            joint.require(with_offsets["input_ids"] == ids, "Template tokenization differs from rendered text")
            # The locked template includes the assistant role header in its
            # generation block; preserve that behavior, not a new mask policy.
            wanted = [int(stop > start and begin < end) for begin, stop in with_offsets["offset_mapping"]]
            joint.require(mask == wanted, f"Assistant mask does not match complete header/JSON/EOT: {row['docid']}")
            validate_label_arrays(ids, [token if flag else -100 for token, flag in zip(ids, mask)], ids, mask)
            expected[split].append(encoded)
    # Also re-render the changed originals to verify they truly needed truncation.
    original = joint.read_splits(joint.DATA / "uncapped")
    for split, rows in original.items():
        for row in rows:
            docid = str(row["docid"])
            if docid in build["re_rendered_long_records"]:
                joint.require(len(joint.rendered_ids(tokenizer, row)) == build["re_rendered_long_records"][docid] > 4096, f"Original overlength audit drift: {docid}")
    return expected


def smoke_indices(rows: list[dict[str, Any]], count: int, truncated_docids: list[str]) -> list[int]:
    """Include all truncated train cases plus earliest other rows; preserve order."""
    selected = {index for index, row in enumerate(rows) if str(row["docid"]) in truncated_docids}
    joint.require(len(selected) <= count, "Smoke sample too small for all truncation cases")
    for index in range(len(rows)):
        if len(selected) == count:
            break
        selected.add(index)
    return sorted(selected)


def audit_trainer_labels(trainer: Any, selected: dict[str, Any], expected: dict[str, Any]) -> list[dict[str, Any]]:
    """Check the real prepared datasets and collator, with no model forward pass."""
    result = []
    for split, dataset in (("train", trainer.train_dataset), ("dev", trainer.eval_dataset)):
        joint.require(len(dataset) == len(selected[split]), "TRL dropped/duplicated rows")
        for index, raw_row in enumerate(selected[split]):
            prepared = dataset[index]
            joint.require("input_ids" in prepared, "TRL did not prepare tokenized input_ids")
            # Use the trainer's own collator unchanged, then inspect labels.
            batch = trainer.data_collator([prepared])
            ids = batch["input_ids"].tolist()[0]
            labels = batch["labels"].tolist()[0]
            if "attention_mask" in batch:
                active = batch["attention_mask"].tolist()[0]
                ids = [value for value, keep in zip(ids, active) if keep]
                labels = [value for value, keep in zip(labels, active) if keep]
            reference = expected[split][index]
            count = validate_label_arrays(ids, labels, reference["input_ids"], reference["assistant_mask"])
            result.append({"docid": str(raw_row["docid"]), "split": split, "rendered_tokens": len(ids), "supervised_assistant_tokens": count, "prompt_tokens_supervised": 0, "complete_response_preserved": True})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=joint.FULL_CONFIG)
    parser.add_argument("--smoke", action="store_true", help="Use dedicated smoke configuration; this STILL TRAINS when executed on TC1")
    args = parser.parse_args()
    config, splits, build = preflight(args.config, args.smoke)
    for split, rows in splits.items():
        validate_dataset_rows(rows, split)
    deps = locked.import_training_dependencies()
    torch = deps["torch"]
    joint.require(torch.cuda.is_available(), "TC1 CUDA required; refusing local/CPU training")
    package_versions = {name: __import__(name).__version__ for name in ("transformers", "trl", "peft", "torch")}
    if not args.smoke:
        smoke = joint.strict_json((ROOT / "outputs/revised_force/llama3_1_8b/joint_entity_target_v1/smoke/smoke_success.json").read_text(encoding="utf-8"))
        joint.require(package_versions == smoke["package_versions"], "TC1 runtime packages changed since smoke; rerun/review smoke before full training")
    tokenizer = joint.load_tokenizer()
    expected_all = audit_raw_tokens(tokenizer, splits, build)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    applied = locked.apply_training_chat_template(tokenizer, config)
    indices = {split: list(range(len(rows))) for split, rows in splits.items()}
    if args.smoke:
        indices["train"] = smoke_indices(splits["train"], config.max_train_samples, build["truncated_docids"])
        indices["dev"] = list(range(config.max_eval_samples))
    selected = {split: [splits[split][index] for index in indexes] for split, indexes in indices.items()}
    expected = {split: [expected_all[split][index] for index in indexes] for split, indexes in indices.items()}
    raw = deps["load_dataset"]("json", data_files={"train": str(ROOT / config.train_file), "validation": str(ROOT / config.dev_file)})
    raw["train"] = raw["train"].select(indices["train"])
    raw["validation"] = raw["validation"].select(indices["dev"])
    loss_settings = locked.resolve_response_loss_settings(config, deps, raw["train"].column_names)
    joint.require(loss_settings["assistant_only_loss_used"] and loss_settings["use_raw_chat_dataset"] and not loss_settings["full_conversation_loss_used"], "Locked assistant_only_loss unavailable; stop for runtime review, no silent fallback")
    output = ROOT / config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    joint.write_json(output / "training_config_resolved.json", asdict(config))
    shutil.copy2(args.config, output / args.config.name)
    compute_dtype = locked.choose_compute_dtype(config, torch)
    quantization = deps["BitsAndBytesConfig"](
        load_in_4bit=True,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = deps["AutoModelForCausalLM"].from_pretrained(
        config.model_name, trust_remote_code=True, local_files_only=True,
        torch_dtype=compute_dtype, quantization_config=quantization, device_map="auto",
    )
    if config.gradient_checkpointing:
        model.config.use_cache = False
    lora_config = deps["LoraConfig"](
        r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
        target_modules="all-linear" if config.use_all_linear else config.target_modules,
        task_type="CAUSAL_LM",
    )
    training_args = locked.build_training_arguments(config, output, torch, deps["TrainingArguments"])
    trainer = locked.make_sft_trainer(
        config=config, deps=deps, model=model, tokenizer=tokenizer, lora_config=lora_config,
        training_args=training_args, train_dataset=raw["train"], eval_dataset=raw["validation"],
        response_loss_settings=loss_settings, dataset_text_field=None,
    )
    joint.require(getattr(trainer.args, "assistant_only_loss", False), "Trainer disabled assistant-only loss")
    label_audit = audit_trainer_labels(trainer, selected, expected)
    joint.write_csv(output / "supervision_audit.csv", label_audit, list(label_audit[0]))
    # Check raw per-batch loss before Transformers' logging_nan_inf_filter could
    # hide NaN/Inf in averaged logs. The forward/loss implementation is unchanged.
    original_compute_loss = trainer.compute_loss

    def checked_compute_loss(*loss_args: Any, **loss_kwargs: Any) -> Any:
        result = original_compute_loss(*loss_args, **loss_kwargs)
        loss = result[0] if isinstance(result, tuple) else result
        if not bool(torch.isfinite(loss.detach()).all()):
            raise RuntimeError("Non-finite raw training/dev loss; smoke/full run failed")
        return result

    trainer.compute_loss = checked_compute_loss
    train_result = trainer.train(resume_from_checkpoint=None)
    train_metrics = dict(train_result.metrics)
    eval_metrics = trainer.evaluate()
    for name, metrics in (("train_loss", train_metrics), ("eval_loss", eval_metrics)):
        joint.require(isinstance(metrics.get(name), (int, float)) and math.isfinite(metrics[name]), f"Missing/non-finite {name}")
    joint.write_json(output / "training_metrics.json", train_metrics)
    joint.write_json(output / "eval_metrics.json", eval_metrics)
    adapter = output / "final_adapter"
    trainer.save_model(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    joint.require((adapter / "adapter_config.json").is_file(), "Adapter config was not saved")
    weights = [path for path in adapter.glob("adapter_model.*") if path.is_file() and path.stat().st_size > 0]
    joint.require(bool(weights), "Adapter weights were not saved")
    report = {
        "status": "passed", "mode": "smoke" if args.smoke else "full",
        "dataset_sha256": build["output_sha256"], "tokenizer_fingerprint": build["tokenizer_fingerprint"],
        "code_fingerprint": code_fingerprint(),
        "full_config_sha256": joint.text_hash(joint.FULL_CONFIG.read_text(encoding="utf-8")),
        "actual_train_rows_used": len(selected["train"]), "actual_dev_rows_used": len(selected["dev"]),
        "selected_docids": {split: [str(row["docid"]) for row in rows] for split, rows in selected.items()},
        "global_step": trainer.state.global_step,
        "train_loss": train_metrics["train_loss"], "eval_loss": eval_metrics["eval_loss"],
        "raw_losses_checked_for_finiteness": True,
        "assistant_only_loss_used": True, "full_conversation_loss_used": False,
        "all_3172_raw_sequences_checked": True, "actual_collator_labels_checked": len(label_audit),
        "minimum_supervised_assistant_tokens": min(row["supervised_assistant_tokens"] for row in label_audit),
        "maximum_sequence_tokens": max(len(row["input_ids"]) for rows in expected_all.values() for row in rows),
        "training_chat_template": applied,
        "adapter_sha256": {path.name: joint.sha256_file(path) for path in [adapter / "adapter_config.json", *weights]},
        "package_versions": package_versions,
    }
    if args.smoke:
        joint.require(trainer.state.global_step == config.max_steps == 2, "Smoke did not complete exactly two optimizer steps")
    joint.write_json(output / "run_summary.json", report)
    if args.smoke:
        # The full launcher checks this success marker, only written last.
        joint.write_json(output / "smoke_success.json", report)
    print(json.dumps({"status": "passed", "output": str(output), "train_loss": report["train_loss"], "eval_loss": report["eval_loss"]}, indent=2))


if __name__ == "__main__":
    main()
