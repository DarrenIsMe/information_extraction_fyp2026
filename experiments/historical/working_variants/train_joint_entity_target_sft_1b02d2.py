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
from scripts.revised_force.check_joint_entity_target_preflight import (
    SMOKE_OUTPUT, code_fingerprint, preflight, read_csv, validate_response_only_settings,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=joint.FULL_CONFIG)
    parser.add_argument("--smoke", action="store_true", help="Use dedicated smoke configuration; this STILL TRAINS when executed on TC1")
    parser.add_argument("--resume-from-checkpoint", type=Path, default=None)
    return parser


def validate_resume_checkpoint(checkpoint: Path | None, smoke: bool) -> None:
    """Fail before runtime/model setup if requested resume state is incomplete."""
    joint.require(not (smoke and checkpoint is not None), "--resume-from-checkpoint cannot be used together with --smoke")
    if checkpoint is None:
        return
    joint.require(checkpoint.is_dir(), f"Resume checkpoint directory does not exist: {checkpoint}")
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
    for filename in required:
        joint.require((checkpoint / filename).is_file(), f"Incomplete resume checkpoint; missing {filename}: {checkpoint}")
    adapter_weights = [path for path in checkpoint.glob("adapter_model.*") if path.is_file()]
    joint.require(bool(adapter_weights), f"Incomplete resume checkpoint; missing adapter_model.*: {checkpoint}")


def train_with_optional_resume(trainer: Any, checkpoint: Path | None) -> Any:
    return trainer.train(
        resume_from_checkpoint=(str(checkpoint) if checkpoint is not None else None)
    )


def validate_dataset_rows(rows: list[dict[str, Any]], split_name: str) -> None:
    joint.require(bool(rows), f"Empty {split_name}")
    for row in rows:
        try:
            joint.validate_record(row)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{split_name} docid={row.get('docid')}: {exc}") from exc


def validate_label_arrays(input_ids: list[int], labels: list[int], expected_ids: list[int], assistant_mask: list[int]) -> int:
    """Audit real labels against the selected baseline mechanism; never set them."""
    joint.require(input_ids == expected_ids, "TRL input IDs differ from audited full sequence (truncation or special-token drift)")
    joint.require(len(input_ids) == len(labels) == len(assistant_mask) <= 4096, "Length/label/mask mismatch")
    expected_labels = [token if mask else -100 for token, mask in zip(expected_ids, assistant_mask)]
    joint.require(labels == expected_labels, "Actual labels differ from the selected response-only mask; refusing full-conversation or incomplete-response loss")
    supervised = sum(label != -100 for label in labels)
    joint.require(0 < supervised < len(labels), "Zero assistant tokens or full-conversation supervision")
    return supervised


def prepare_response_only_dataset(raw: Any, tokenizer: Any, config: Any, deps: dict[str, Any]) -> tuple[Any, dict[str, Any], str | None, Any, str]:
    """Follow the locked baseline main's raw-chat vs formatted-text branches."""
    settings = locked.resolve_response_loss_settings(config, deps, raw["train"].column_names)
    applied = locked.apply_training_chat_template(tokenizer, config)
    data_collator = None
    if settings["use_completion_collator"]:
        collator_class = deps.get("DataCollatorForCompletionOnlyLM")
        joint.require(collator_class is not None, "Completion collator selected but unavailable")
        joint.require(bool(config.response_template), "Completion collator requires the locked response template")
        data_collator = collator_class(response_template=config.response_template, tokenizer=tokenizer)
    instantiated = data_collator is not None and isinstance(data_collator, deps["DataCollatorForCompletionOnlyLM"])
    mechanism = validate_response_only_settings(settings, instantiated)
    if mechanism == "assistant_only":
        joint.require(settings["use_raw_chat_dataset"], "Native assistant loss requires raw chat messages")
        return raw, settings, None, None, applied

    def format_batch(batch: dict[str, Any]) -> dict[str, Any]:
        return {"text": [locked.format_messages(messages, tokenizer) for messages in batch["messages"]]}

    formatted = raw.map(
        format_batch, batched=True, remove_columns=raw["train"].column_names,
        desc="Formatting chat messages",
    )
    return formatted, settings, "text", data_collator, applied


def completion_mask_reference(input_ids: list[int], response_ids: list[int], pad_token_id: int | None, json_positions: list[int]) -> dict[str, Any]:
    """Independent audit reference only. The actual TRL collator creates labels.

    CompletionOnlyLM masks the prompt INCLUDING the response header. Its parent
    language-modeling collator also masks pad IDs (possibly EOS). Permit that
    established special-token behavior, but never a masked token inside JSON.
    """
    boundary = locked.find_subsequence(input_ids, response_ids)
    joint.require(boundary >= 0, "Configured response template cannot be found in tokenized text")
    start = boundary + len(response_ids)
    joint.require(locked.find_subsequence(input_ids[start:], response_ids) < 0, "Ambiguous repeated assistant response template")
    mask = [int(index >= start and token != pad_token_id) for index, token in enumerate(input_ids)]
    joint.require(bool(json_positions) and all(start <= index < len(mask) and mask[index] for index in json_positions), "Complete nested assistant JSON would not be supervised")
    joint.require(sum(mask) > 0, "Completion collator reference has zero supervised assistant tokens")
    return {"input_ids": input_ids, "assistant_mask": mask, "response_start": start, "json_positions": json_positions}


def assistant_json_positions(rendered: str, row: dict[str, Any], offsets: list[tuple[int, int]], response_template: str) -> list[int]:
    joint.require(bool(response_template) and response_template in rendered, "Missing configured response template in rendered text")
    start = rendered.rfind(response_template) + len(response_template)
    content = row["messages"][2]["content"].strip()
    end = start + len(content)
    joint.require(rendered[start:end] == content, "Rendered nested assistant JSON is incomplete or changed")
    positions = [index for index, (begin, stop) in enumerate(offsets) if stop > start and begin < end]
    joint.require(bool(positions) and offsets[positions[0]][0] <= start and offsets[positions[-1]][1] >= end, "Token offsets do not cover the complete assistant JSON")
    return positions


def audit_raw_tokens(tokenizer: Any, splits: dict[str, Any], build: dict[str, Any], mechanism: str, config: Any, data_collator: Any) -> dict[str, list[dict[str, Any]]]:
    """Before model loading: exact lengths, intact targets, and all-row masks."""
    joint.require(tokenizer.chat_template == locked.LLAMA3_TRAINING_CHAT_TEMPLATE, "Training template drift")
    contract = build["trainer_path_contract"]
    joint.require(mechanism == contract["mechanism"], "Runtime loss mechanism differs from finalized tokenization path")
    joint.verify_trainer_contract(contract)
    exact = read_csv(joint.LENGTH_SAFE / "trainer_path_sequence_lengths.csv")
    lengths = {(row["split"], row["docid"]): int(row["rendered_token_length"]) for row in exact}
    expected = {split: [] for split in joint.COUNTS}
    boundary = "<|start_header_id|>assistant<|end_header_id|>"
    for split, rows in splits.items():
        for row in rows:
            tokenized = joint.training_tokenization(tokenizer, row, contract, offsets=mechanism == "completion_collator")
            joint.require(len(tokenized["input_ids"]) == lengths[(split, str(row["docid"]))] <= 4096, f"Actual trainer-path length drift: {row['docid']}")
            rendered = tokenized["text"]
            if mechanism == "completion_collator":
                # Match the baseline text-dataset tokenizer behavior. Check the
                # untruncated result; never compensate by cutting a JSON target.
                text_tokens = tokenized
                json_positions = assistant_json_positions(rendered, row, text_tokens["offset_mapping"], config.response_template)
                reference = completion_mask_reference(
                    text_tokens["input_ids"], list(data_collator.response_token_ids),
                    tokenizer.pad_token_id, json_positions,
                )
                joint.require(len(reference["input_ids"]) <= 4096, f"Baseline text tokenization exceeds 4096 for {row['docid']}; inspect special-token behavior without changing data")
                expected[split].append(reference)
                continue
            encoded = locked.get_assistant_mask_from_chat_template(tokenizer, row["messages"])
            ids, mask = encoded["input_ids"], encoded["assistant_mask"]
            joint.require(ids == tokenized["input_ids"], "Native mask token IDs differ from rendered chat")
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
            encoded["response_start"] = next(index for index, flag in enumerate(mask) if flag)
            encoded["json_positions"] = assistant_json_positions(rendered, row, with_offsets["offset_mapping"], config.response_template)
            expected[split].append(encoded)
    # Also re-render the changed originals to verify they truly needed truncation.
    original = joint.read_splits(joint.DATA / "uncapped")
    for split, rows in original.items():
        for row in rows:
            docid = str(row["docid"])
            if docid in build["re_rendered_long_records"]:
                joint.require(joint.trainer_path_length(tokenizer, row, contract) == build["re_rendered_long_records"][docid] > 4096, f"Original overlength audit drift: {docid}")
    print(f"response_only_mechanism = {mechanism}")
    print(f"max actual trainer-path tokens = {max(len(row['input_ids']) for rows in expected.values() for row in rows)}")
    print("number_over_4096 = 0")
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


def audit_trainer_labels(trainer: Any, selected: dict[str, Any], expected: dict[str, Any], mechanism: str) -> list[dict[str, Any]]:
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
            prompt_count = sum(label != -100 for label in labels[:reference["response_start"]])
            joint.require(prompt_count == 0, "System/user/article tokens were supervised")
            joint.require(all(labels[i] == ids[i] for i in reference["json_positions"]), "Complete nested assistant JSON is not supervised")
            joint.require(math.isfinite(count) and count > 0, "Non-finite or zero assistant supervision")
            result.append({"docid": str(raw_row["docid"]), "split": split, "response_only_mechanism": mechanism, "rendered_tokens": len(ids), "supervised_assistant_tokens": count, "assistant_json_supervised_tokens": len(reference["json_positions"]), "prompt_tokens_supervised": prompt_count, "complete_response_preserved": True})
    print(f"response_only_mechanism: {mechanism}")
    print(f"prompt_supervised_tokens: {sum(row['prompt_tokens_supervised'] for row in result)}")
    print(f"assistant_supervised_tokens: {sum(row['supervised_assistant_tokens'] for row in result)} (minimum per example: {min(row['supervised_assistant_tokens'] for row in result)})")
    print("full_conversation_loss: false")
    print(f"masking_examples_checked: {len(result)}")
    return result


def main() -> None:
    args = build_argument_parser().parse_args()
    validate_resume_checkpoint(args.resume_from_checkpoint, args.smoke)
    config, splits, build = preflight(args.config, args.smoke)
    for split, rows in splits.items():
        validate_dataset_rows(rows, split)
    deps = locked.import_training_dependencies()
    torch = deps["torch"]
    joint.require(torch.cuda.is_available(), "TC1 CUDA required; refusing local/CPU training")
    package_versions = {name: __import__(name).__version__ for name in ("transformers", "trl", "peft", "torch")}
    if not args.smoke:
        smoke = joint.strict_json((SMOKE_OUTPUT / "smoke_success.json").read_text(encoding="utf-8"))
        joint.require(package_versions == smoke["package_versions"], "TC1 runtime packages changed since smoke; rerun/review smoke before full training")
    tokenizer = joint.load_tokenizer()
    joint.require(joint.tokenizer_fingerprint(tokenizer) == build["tokenizer_fingerprint"], "Current TC1 tokenizer/runtime differs from finalization audit")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    indices = {split: list(range(len(rows))) for split, rows in splits.items()}
    if args.smoke:
        indices["train"] = smoke_indices(splits["train"], config.max_train_samples, build["truncated_docids"])
        indices["dev"] = list(range(config.max_eval_samples))
    selected = {split: [splits[split][index] for index in indexes] for split, indexes in indices.items()}
    raw = deps["load_dataset"]("json", data_files={"train": str(ROOT / config.train_file), "validation": str(ROOT / config.dev_file)})
    raw["train"] = raw["train"].select(indices["train"])
    raw["validation"] = raw["validation"].select(indices["dev"])
    trainer_dataset, loss_settings, dataset_text_field, data_collator, applied = prepare_response_only_dataset(raw, tokenizer, config, deps)
    collator_instantiated = data_collator is not None and isinstance(data_collator, deps["DataCollatorForCompletionOnlyLM"])
    mechanism = validate_response_only_settings(loss_settings, collator_instantiated)
    expected_all = audit_raw_tokens(tokenizer, splits, build, mechanism, config, data_collator)
    expected = {split: [expected_all[split][index] for index in indexes] for split, indexes in indices.items()}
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
        training_args=training_args, train_dataset=trainer_dataset["train"], eval_dataset=trainer_dataset["validation"],
        response_loss_settings=loss_settings, dataset_text_field=dataset_text_field, data_collator=data_collator,
    )
    if mechanism == "assistant_only":
        joint.require(getattr(trainer.args, "assistant_only_loss", False), "Trainer disabled native assistant-only loss")
    else:
        joint.require(trainer.data_collator is data_collator, "SFTTrainer did not retain the instantiated completion collator")
    label_audit = audit_trainer_labels(trainer, selected, expected, mechanism)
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
    train_result = train_with_optional_resume(trainer, args.resume_from_checkpoint)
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
        "trainer_path_contract": build["trainer_path_contract"],
        "code_fingerprint": code_fingerprint(),
        "full_config_sha256": joint.text_hash(joint.FULL_CONFIG.read_text(encoding="utf-8")),
        "actual_train_rows_used": len(selected["train"]), "actual_dev_rows_used": len(selected["dev"]),
        "selected_docids": {split: [str(row["docid"]) for row in rows] for split, rows in selected.items()},
        "global_step": trainer.state.global_step,
        "train_loss": train_metrics["train_loss"], "eval_loss": eval_metrics["eval_loss"],
        "raw_losses_checked_for_finiteness": True,
        "response_only_loss_method": mechanism,
        "assistant_only_loss_used": loss_settings["assistant_only_loss_used"],
        "completion_collator_loss_used": loss_settings["completion_collator_loss_used"],
        "use_completion_collator": loss_settings["use_completion_collator"],
        "completion_collator_instantiated": collator_instantiated,
        "full_conversation_loss_used": loss_settings["full_conversation_loss_used"],
        "dataset_text_field": dataset_text_field,
        "data_collator": type(trainer.data_collator).__name__,
        "response_template": config.response_template,
        "prompt_supervised_tokens": sum(row["prompt_tokens_supervised"] for row in label_audit),
        "complete_assistant_json_supervised": True,
        "all_3172_raw_sequences_checked": True, "actual_collator_labels_checked": len(label_audit),
        "minimum_supervised_assistant_tokens": min(row["supervised_assistant_tokens"] for row in label_audit),
        "maximum_sequence_tokens": max(len(row["input_ids"]) for rows in expected_all.values() for row in rows),
        "training_chat_template": applied,
        "adapter_sha256": {path.name: joint.sha256_file(path) for path in [adapter / "adapter_config.json", *weights]},
        "package_versions": package_versions,
    }
    if args.smoke:
        joint.require(trainer.state.global_step == config.max_steps == 2, "Smoke did not complete exactly two optimizer steps")
    validate_response_only_settings(report, collator_instantiated)
    joint.write_json(output / "run_summary.json", report)
    if args.smoke:
        # The full launcher checks this success marker, only written last.
        joint.write_json(output / "smoke_success.json", report)
    print(json.dumps({"status": "passed", "output": str(output), "train_loss": report["train_loss"], "eval_loss": report["eval_loss"]}, indent=2))


if __name__ == "__main__":
    main()
