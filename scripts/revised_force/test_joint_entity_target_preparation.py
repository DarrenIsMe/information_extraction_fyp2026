"""Local preparation tests. No tokenizer/model/runtime imports or token estimates.

Prefix-search tests use artificial integer functions, never real article token
counts. Runtime correctness still requires the exact TC1 audits and smoke.
"""

from __future__ import annotations

import copy
import ast
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import train_lora_sft as locked
from scripts.revised_force import joint_entity_target_common as joint
from scripts.revised_force.analyze_joint_entity_target_assistant_lengths_tc1 import final_answer_end, output_stats
from scripts.revised_force.finalize_joint_entity_target_length_safe_tc1 import finalize_record, longest_fitting_prefix
from scripts.revised_force.diagnose_joint_entity_target_tokenization_tc1 import compare_ids, diagnostic_destination
from scripts.revised_force.train_joint_entity_target_sft import (
    audit_trainer_labels, build_argument_parser, completion_mask_reference,
    prepare_response_only_dataset, resume_provenance, select_training_preflight,
    smoke_indices, train_with_optional_resume, validate_dataset_rows,
    validate_label_arrays, validate_resume_checkpoint,
    validate_resume_masking_audit, validate_resume_smoke_metadata,
    validate_runtime_packages,
)
from scripts.revised_force.check_joint_entity_target_preflight import SMOKE_OUTPUT, validate_response_only_settings


def sample() -> dict:
    target = {"entity_candidates": {field: [] for field in joint.ENTITY_FIELDS}, "final_answer": {field: "N/A" for field in joint.FINAL_FIELDS}}
    return {"docid": "example", "messages": [
        {"role": "system", "content": "Fixed system"},
        {"role": "user", "content": 'Fixed instructions\nArticle:\n"""article text"""\n'},
        {"role": "assistant", "content": json.dumps(target, indent=2)},
    ]}


class SchemaTests(unittest.TestCase):
    def test_joint_schema_accepted_without_flat_validator(self):
        row = sample()
        validate_dataset_rows([row], "train")
        with self.assertRaises(ValueError):
            locked.validate_assistant_json(row["messages"][2]["content"])

    def test_original_flat_validator_unchanged(self):
        locked.validate_assistant_json(json.dumps({field: "N/A" for field in joint.FINAL_FIELDS}))
        self.assertEqual(locked.REQUIRED_FIELDS, joint.FINAL_FIELDS)

    def test_bad_nested_values_and_keys_rejected(self):
        valid = joint.validate_record(sample())
        bad = []
        value = copy.deepcopy(valid); value["entity_candidates"]["cause"] = [42]; bad.append(value)
        value = copy.deepcopy(valid); value["entity_candidates"]["cause"] = "N/A"; bad.append(value)
        value = copy.deepcopy(valid); value["final_answer"]["cause"] = ["cause"]; bad.append(value)
        value = copy.deepcopy(valid); value["final_answer"]["cause"] = None; bad.append(value)
        value = copy.deepcopy(valid); value["reasoning"] = "rationale"; bad.append(value)
        value = copy.deepcopy(valid); value["entity_candidates"]["relations"] = []; bad.append(value)
        value = copy.deepcopy(valid); del value["entity_candidates"]["cause"]; bad.append(value)
        value = copy.deepcopy(valid); value["final_answer"]["extra"] = "extra"; bad.append(value)
        value = copy.deepcopy(valid); value["final_answer"] = []; bad.append(value)
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                joint.validate_assistant_json(json.dumps(value))

    def test_duplicate_keys_and_non_json_constants_rejected(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                joint.strict_json(text)

    def test_wrong_order_flat_json_and_trailing_prose_rejected(self):
        target = joint.validate_record(sample())
        for text in (json.dumps(dict(reversed(list(target.items())))), json.dumps(target["final_answer"]), json.dumps(target) + " explanation"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                joint.validate_assistant_json(text)

    def test_invalid_message_structure_rejected(self):
        bad = []
        row = sample(); row["messages"].reverse(); bad.append(row)
        row = sample(); row["messages"][0]["content"] = 1; bad.append(row)
        row = sample(); row["messages"][2]["reasoning"] = "text"; bad.append(row)
        row = sample(); row["messages"].append(row["messages"][-1]); bad.append(row)
        row = sample(); row["docid"] = ""; bad.append(row)
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                joint.validate_record(row)

    def test_article_split_preserves_spaces_and_internal_quotes(self):
        article = '  leading\nquoted """ internal\n trailing  '
        user = 'Instructions\nArticle:\n"""' + article + '"""\n'
        prefix, actual, suffix = joint.split_article(user)
        self.assertEqual(actual, article)
        self.assertEqual(prefix + actual + suffix, user)

    def test_bad_article_delimiters_rejected(self):
        for text in ("no article", 'Article:\n"""unclosed', 'Article:\n"""text"""unexpected suffix'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                joint.split_article(text)


class PrefixAndPositionTests(unittest.TestCase):
    def test_longest_prefix_monotone_artificial_lengths(self):
        self.assertEqual(longest_fitting_prefix("abcdefghij", lambda size: size + 3, 8), (5, 8))

    def test_nonmonotone_later_fit_is_not_missed(self):
        values = [4, 5, 6, 7, 20, 21, 22, 23, 8, 30]
        self.assertEqual(longest_fitting_prefix("abcdefghij", values.__getitem__, 8), (8, 8))

    def test_fixed_target_too_large_fails(self):
        with self.assertRaises(ValueError):
            longest_fitting_prefix("abc", lambda size: 100 + size, 10)

    def test_search_does_not_modify_article_or_trim_prefix(self):
        article = "abc  xyz"
        size, _ = longest_fitting_prefix(article, lambda size: size, 5)
        self.assertEqual(article[:size], "abc  ")

    def test_empty_prefix_is_allowed_if_only_fit(self):
        self.assertEqual(longest_fitting_prefix("abc", lambda size: size + 10, 10), (0, 10))

    def test_final_answer_end_ignores_key_names_inside_strings(self):
        target = joint.validate_record(sample())
        target["entity_candidates"]["organization"] = ['"final_answer": {"fake":"}"}']
        target["final_answer"]["organization"] = 'quoted " and braces } {'
        content = json.dumps(target, indent=2)
        end = final_answer_end(content)
        self.assertEqual(content[end - 1], "}")
        self.assertEqual(content[end:].strip(), "}")
        self.assertEqual(joint.strict_json(content), target)

    def test_output_stats_strict_thresholds(self):
        stats = output_stats([256, 257, 512, 513, 768, 769, 1024, 1025])
        self.assertEqual([stats[f"number_over_{cap}"] for cap in (256, 512, 768, 1024)], [7, 5, 3, 1])
        self.assertEqual(stats["count"], 8)


class LabelTests(unittest.TestCase):
    def test_correct_actual_labels_accepted(self):
        self.assertEqual(validate_label_arrays([1, 2, 3], [-100, 2, 3], [1, 2, 3], [0, 1, 1]), 2)

    def test_zero_supervision_rejected(self):
        with self.assertRaises(ValueError):
            validate_label_arrays([1, 2], [-100, -100], [1, 2], [0, 0])

    def test_prompt_supervision_rejected(self):
        with self.assertRaises(ValueError):
            validate_label_arrays([1, 2, 3], [1, 2, 3], [1, 2, 3], [0, 1, 1])

    def test_full_conversation_mask_rejected(self):
        with self.assertRaises(ValueError):
            validate_label_arrays([1, 2], [1, 2], [1, 2], [1, 1])

    def test_response_truncation_rejected(self):
        with self.assertRaises(ValueError):
            validate_label_arrays([1, 2], [-100, 2], [1, 2, 3], [0, 1, 1])

    def test_eot_label_masked_rejected(self):
        with self.assertRaises(ValueError):
            validate_label_arrays([1, 2, 3], [-100, 2, -100], [1, 2, 3], [0, 1, 1])

    def test_special_token_drift_rejected(self):
        with self.assertRaises(ValueError):
            validate_label_arrays([0, 1, 2, 3], [-100, -100, 2, 3], [1, 2, 3], [0, 1, 1])

    def test_completion_masks_header_and_pad_eos_but_not_json(self):
        reference = completion_mask_reference([10, 20, 21, 30, 31, 99], [20, 21], 99, [3, 4])
        self.assertEqual(reference["assistant_mask"], [0, 0, 0, 1, 1, 0])
        self.assertEqual(validate_label_arrays(reference["input_ids"], [-100, -100, -100, 30, 31, -100], reference["input_ids"], reference["assistant_mask"]), 2)

    def test_completion_missing_response_template_rejected(self):
        with self.assertRaises(ValueError):
            completion_mask_reference([10, 30, 31], [20, 21], 99, [1, 2])

    def test_completion_repeated_response_template_rejected(self):
        with self.assertRaises(ValueError):
            completion_mask_reference([10, 20, 21, 30, 20, 21, 31], [20, 21], 99, [3, 6])

    def test_completion_masked_json_token_rejected(self):
        with self.assertRaises(ValueError):
            completion_mask_reference([10, 20, 21, 30, 99], [20, 21], 99, [3, 4])

    def test_completion_zero_actual_assistant_labels_rejected(self):
        reference = completion_mask_reference([10, 20, 21, 30], [20, 21], 99, [3])
        with self.assertRaises(ValueError):
            validate_label_arrays(reference["input_ids"], [-100] * 4, reference["input_ids"], reference["assistant_mask"])

    def test_completion_checks_all_16_train_and_8_dev_examples(self):
        # Artificial label arrays only: no tokenizer or model runtime is used.
        class Array:
            def __init__(self, values):
                self.values = values
            def tolist(self):
                return self.values
        reference = completion_mask_reference([10, 20, 21, 30, 31, 99], [20, 21], 99, [3, 4])
        prepared = {"input_ids": reference["input_ids"]}
        calls = []
        def collator(features):
            calls.append(features)
            return {"input_ids": Array([features[0]["input_ids"]]), "labels": Array([[-100, -100, -100, 30, 31, -100]]), "attention_mask": Array([[1] * 6])}
        trainer = SimpleNamespace(train_dataset=[prepared] * 16, eval_dataset=[prepared] * 8, data_collator=collator)
        selected = {split: [{"docid": f"{split}_{index}"} for index in range(size)] for split, size in (("train", 16), ("dev", 8))}
        expected = {split: [reference] * len(rows) for split, rows in selected.items()}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            audit = audit_trainer_labels(trainer, selected, expected, "completion_collator")
        self.assertEqual(len(calls), 24)
        self.assertEqual(len(audit), 24)
        self.assertTrue(all(row["prompt_tokens_supervised"] == 0 and row["supervised_assistant_tokens"] == 2 for row in audit))
        self.assertIn("response_only_mechanism: completion_collator", output.getvalue())
        self.assertIn("full_conversation_loss: false", output.getvalue())


class ResumeCheckpointTests(unittest.TestCase):
    def make_checkpoint(self, directory: Path, *, adapter=True, trainer_state=True,
                        optimizer=True, scheduler=True, state_override=None) -> Path:
        directory.mkdir()
        for enabled, filename in (
            (adapter, "adapter_model.safetensors"),
            (trainer_state, "trainer_state.json"),
            (optimizer, "optimizer.pt"),
            (scheduler, "scheduler.pt"),
        ):
            if enabled:
                if filename == "trainer_state.json":
                    state = {"global_step": 300, "max_steps": 356,
                             "epoch": 0.840630472854641}
                    state.update(state_override or {})
                    (directory / filename).write_text(json.dumps(state), encoding="utf-8")
                else:
                    (directory / filename).touch()
        return directory

    def smoke_fixture(self):
        trainer_path = "scripts/revised_force/train_joint_entity_target_sft.py"
        current_code = {
            "scripts/train_lora_sft.py": "locked",
            trainer_path: "current-resume-code",
            "scripts/revised_force/joint_entity_target_common.py": "common",
            "scripts/revised_force/check_joint_entity_target_preflight.py": "preflight",
        }
        build = {
            "output_sha256": {"train": "train-hash", "dev": "dev-hash"},
            "tokenizer_fingerprint": {"tokenizer": "same"},
            "trainer_path_contract": {"mechanism": "completion_collator"},
            "truncated_docids": ["sample-long"],
        }
        report = {
            "status": "passed", "mode": "smoke", "global_step": 2,
            "actual_train_rows_used": 16, "actual_dev_rows_used": 8,
            "full_conversation_loss_used": False,
            "assistant_only_loss_used": False,
            "completion_collator_loss_used": True,
            "use_completion_collator": True,
            "completion_collator_instantiated": True,
            "response_only_loss_method": "completion_collator",
            "prompt_supervised_tokens": 0,
            "complete_assistant_json_supervised": True,
            "all_3172_raw_sequences_checked": True,
            "actual_collator_labels_checked": 24,
            "minimum_supervised_assistant_tokens": 1,
            "maximum_sequence_tokens": 4096,
            "raw_losses_checked_for_finiteness": True,
            "selected_docids": {"train": ["sample-long"]},
            "dataset_sha256": build["output_sha256"],
            "tokenizer_fingerprint": build["tokenizer_fingerprint"],
            "trainer_path_contract": build["trainer_path_contract"],
            "full_config_sha256": "config-hash",
            "code_fingerprint": {**current_code, trainer_path: "pre-resume-code"},
            "train_loss": 1.0, "eval_loss": 1.1,
            "package_versions": {"trl": "same", "transformers": "same"},
        }
        return report, build, current_code

    def test_no_resume_argument_preserves_none_behavior(self):
        args = build_argument_parser().parse_args([])
        self.assertIsNone(args.resume_from_checkpoint)
        validate_resume_checkpoint(args.resume_from_checkpoint, args.smoke)
        trainer = unittest.mock.Mock()
        trainer.train.return_value = "result"
        self.assertEqual(train_with_optional_resume(trainer, None), "result")
        trainer.train.assert_called_once_with(resume_from_checkpoint=None)

    def test_valid_checkpoint_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "training"
            output.mkdir()
            checkpoint = self.make_checkpoint(output / "checkpoint-300")
            state = validate_resume_checkpoint(checkpoint, False, output)
            self.assertEqual((state["global_step"], state["max_steps"]), (300, 356))

    def test_missing_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "does not exist"):
                validate_resume_checkpoint(Path(temp) / "checkpoint-300", False)

    def test_incomplete_checkpoint_rejected(self):
        missing_cases = ("adapter", "trainer_state", "optimizer", "scheduler")
        for missing in missing_cases:
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as temp:
                flags = {name: name != missing for name in missing_cases}
                checkpoint = self.make_checkpoint(Path(temp) / "checkpoint-300", **flags)
                with self.assertRaisesRegex(ValueError, "Incomplete resume checkpoint"):
                    validate_resume_checkpoint(checkpoint, False)

    def test_smoke_and_resume_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = self.make_checkpoint(Path(temp) / "checkpoint-300")
            with self.assertRaisesRegex(ValueError, "cannot be used together"):
                validate_resume_checkpoint(checkpoint, True)

    def test_checkpoint_path_reaches_trainer_train(self):
        checkpoint = Path("outputs/revised_force/example/checkpoint-300")
        trainer = unittest.mock.Mock()
        trainer.train.return_value = "result"
        self.assertEqual(train_with_optional_resume(trainer, checkpoint), "result")
        trainer.train.assert_called_once_with(resume_from_checkpoint=str(checkpoint))

    def test_checkpoint_state_step_max_steps_and_epoch_are_locked(self):
        for change in ({"global_step": 299}, {"max_steps": 355}, {"epoch": 0.84}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                checkpoint = self.make_checkpoint(Path(temp) / "checkpoint-300",
                                                  state_override=change)
                with self.assertRaises(ValueError):
                    validate_resume_checkpoint(checkpoint, False)

    def test_checkpoint_must_belong_to_same_output_experiment(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = self.make_checkpoint(Path(temp) / "checkpoint-300")
            other_output = Path(temp) / "other-training"
            with self.assertRaisesRegex(ValueError, "output/training experiment"):
                validate_resume_checkpoint(checkpoint, False, other_output)

    def test_resume_allows_only_trainer_code_hash_mismatch(self):
        report, build, current = self.smoke_fixture()
        validate_resume_smoke_metadata(report, build, current, "config-hash")
        report["code_fingerprint"]["scripts/revised_force/joint_entity_target_common.py"] = "drift"
        with self.assertRaisesRegex(ValueError, "outside approved trainer plumbing"):
            validate_resume_smoke_metadata(report, build, current, "config-hash")

    def test_resume_rejects_dataset_config_tokenizer_and_contract_drift(self):
        mutations = {
            "dataset": lambda report: report.update(dataset_sha256={"changed": "hash"}),
            "config": lambda report: report.update(full_config_sha256="changed"),
            "tokenizer": lambda report: report.update(tokenizer_fingerprint={"changed": True}),
            "tokenization": lambda report: report.update(trainer_path_contract={"changed": True}),
        }
        for name, mutate in mutations.items():
            with self.subTest(drift=name):
                report, build, current = self.smoke_fixture()
                mutate(report)
                with self.assertRaises(ValueError):
                    validate_resume_smoke_metadata(report, build, current, "config-hash")

    def test_resume_rejects_package_mismatch(self):
        report, _, _ = self.smoke_fixture()
        with self.assertRaisesRegex(ValueError, "runtime packages changed"):
            validate_runtime_packages({"trl": "changed"}, report)

    def test_normal_full_route_still_uses_strict_preflight(self):
        module = "scripts.revised_force.train_joint_entity_target_sft"
        with patch(f"{module}.preflight", side_effect=ValueError("Trainer/check code changed since smoke")) as strict, patch(f"{module}.verify_config") as resume_config:
            with self.assertRaisesRegex(ValueError, "code changed since smoke"):
                select_training_preflight(Path("config.yaml"), False, None)
        strict.assert_called_once_with(Path("config.yaml"), False)
        resume_config.assert_not_called()

    def test_resume_route_keeps_substantive_preflight_without_strict_full_call(self):
        module = "scripts.revised_force.train_joint_entity_target_sft"
        config = SimpleNamespace(output_dir="outputs/example/training")
        checkpoint = Path("outputs/example/training/checkpoint-300")
        with patch(f"{module}.preflight") as strict, patch(f"{module}.verify_config", return_value=config) as config_check, patch(f"{module}.verify_data", return_value=({"train": [], "dev": []}, {"build": True})) as data_check, patch(f"{module}.load_and_validate_resume_smoke", return_value={"smoke": True}) as smoke_check, patch(f"{module}.validate_resume_checkpoint", return_value={"global_step": 300, "max_steps": 356}) as checkpoint_check:
            result = select_training_preflight(Path("config.yaml"), False, checkpoint)
        strict.assert_not_called()
        config_check.assert_called_once_with(Path("config.yaml"), False)
        data_check.assert_called_once_with()
        smoke_check.assert_called_once_with({"build": True})
        checkpoint_check.assert_called_once()
        self.assertEqual(result[3], {"smoke": True})

    def test_resume_masking_audit_requires_all_rows_and_response_only(self):
        valid = [{"response_only_mechanism": "completion_collator",
                  "prompt_tokens_supervised": 0,
                  "complete_response_preserved": True,
                  "supervised_assistant_tokens": 1}] * 3172
        validate_resume_masking_audit(valid, True)
        for bad in (valid[:-1], [{**valid[0], "prompt_tokens_supervised": 1}, *valid[1:]],
                    [{**valid[0], "response_only_mechanism": "assistant_only"}, *valid[1:]]):
            with self.assertRaises(ValueError):
                validate_resume_masking_audit(bad, True)

    def test_resume_provenance_is_recorded_for_run_summary(self):
        checkpoint = Path("outputs/revised_force/llama3_1_8b/joint_entity_target_v1/training/checkpoint-300")
        report, _, current = self.smoke_fixture()
        state = {"global_step": 300, "max_steps": 356}
        with patch("scripts.revised_force.train_joint_entity_target_sft.code_fingerprint",
                   return_value=current):
            provenance = resume_provenance(checkpoint, state, report)
        self.assertEqual(provenance["resumed_from_checkpoint"], str(checkpoint))
        self.assertEqual(provenance["resume_start_global_step"], 300)
        self.assertEqual(provenance["expected_total_steps"], 356)
        self.assertEqual(provenance["current_resume_trainer_code_fingerprint"], current)
        self.assertEqual(provenance["original_smoke_v3_code_fingerprint"], report["code_fingerprint"])
        self.assertTrue(provenance["trainer_hash_equality_waived"])
        self.assertIn("ONLY", provenance["trainer_hash_waiver_note"])


class ResponseOnlyCompatibilityTests(unittest.TestCase):
    class NativeSFTConfig:
        def __init__(self, assistant_only_loss=False):
            pass

    class LegacySFTConfig:
        def __init__(self):
            pass

    class RecordingCollator:
        def __init__(self, response_template, tokenizer):
            self.response_template = response_template
            self.tokenizer = tokenizer

    class RawDataset(dict):
        def __init__(self, messages):
            super().__init__(train=SimpleNamespace(column_names=["docid", "messages"]))
            self.messages = messages
            self.map_kwargs = None
        def map(self, function, **kwargs):
            self.map_kwargs = kwargs
            return function({"messages": self.messages})

    def settings(self, native=False, collator=True):
        config = locked.TrainConfig()
        deps = {"SFTConfig": self.NativeSFTConfig if native else self.LegacySFTConfig,
                "DataCollatorForCompletionOnlyLM": self.RecordingCollator if collator else None}
        with contextlib.redirect_stdout(io.StringIO()):
            result = locked.resolve_response_loss_settings(config, deps, ["messages"])
        return result

    def test_native_assistant_only_flags_accepted(self):
        self.assertEqual(validate_response_only_settings(self.settings(native=True)), "assistant_only")

    def test_completion_collator_flags_accepted_without_raw_chat(self):
        settings = self.settings()
        self.assertFalse(settings["use_raw_chat_dataset"])
        self.assertEqual(validate_response_only_settings(settings, True), "completion_collator")

    def test_full_conversation_rejected_in_both_modes(self):
        for native in (True, False):
            settings = self.settings(native=native)
            settings["full_conversation_loss_used"] = True
            with self.subTest(native=native), self.assertRaises(ValueError):
                validate_response_only_settings(settings, True)

    def test_missing_actual_collator_rejected(self):
        with self.assertRaises(ValueError):
            validate_response_only_settings(self.settings(), False)

    def test_no_active_response_only_path_rejected(self):
        settings = self.settings()
        settings["completion_collator_loss_used"] = False
        with self.assertRaises(ValueError):
            validate_response_only_settings(settings, True)

    def test_disabled_collator_use_rejected(self):
        settings = self.settings()
        settings["use_completion_collator"] = False
        with self.assertRaises(ValueError):
            validate_response_only_settings(settings, True)

    def test_smoke_method_must_match_actual_flags(self):
        settings = self.settings()
        settings["response_only_loss_method"] = "assistant_only"
        with self.assertRaises(ValueError):
            validate_response_only_settings(settings, True)

    def test_baseline_resolution_rejects_unavailable_mechanisms(self):
        with self.assertRaises(RuntimeError):
            self.settings(collator=False)

    def test_baseline_resolution_rejects_missing_response_template(self):
        config = locked.TrainConfig(response_template=None)
        deps = {"SFTConfig": self.LegacySFTConfig, "DataCollatorForCompletionOnlyLM": self.RecordingCollator}
        with self.assertRaises(RuntimeError):
            locked.resolve_response_loss_settings(config, deps, ["messages"])

    def test_completion_flow_formats_text_and_instantiates_configured_collator(self):
        messages = [sample()["messages"], sample()["messages"]]
        raw = self.RawDataset(messages)
        tokenizer = object()  # Constructor/formatting spy, not a tokenizer substitute.
        config = locked.TrainConfig(training_chat_template="llama3")
        deps = {"SFTConfig": self.LegacySFTConfig, "DataCollatorForCompletionOnlyLM": self.RecordingCollator}
        with patch.object(locked, "apply_training_chat_template", return_value="llama3") as apply_template, patch.object(locked, "format_messages", side_effect=["rendered one", "rendered two"]) as format_messages, contextlib.redirect_stdout(io.StringIO()):
            dataset, settings, text_field, collator, applied = prepare_response_only_dataset(raw, tokenizer, config, deps)
        self.assertEqual(dataset, {"text": ["rendered one", "rendered two"]})
        self.assertEqual(text_field, "text")
        self.assertIsInstance(collator, self.RecordingCollator)
        self.assertEqual(collator.response_template, config.response_template)
        self.assertIs(collator.tokenizer, tokenizer)
        self.assertEqual(raw.map_kwargs["remove_columns"], ["docid", "messages"])
        self.assertTrue(raw.map_kwargs["batched"])
        apply_template.assert_called_once_with(tokenizer, config)
        self.assertEqual(format_messages.call_count, 2)
        self.assertEqual(applied, "llama3")
        self.assertEqual(validate_response_only_settings(settings, True), "completion_collator")

    def test_native_flow_keeps_raw_messages_without_completion_collator(self):
        raw = self.RawDataset([sample()["messages"]])
        deps = {"SFTConfig": self.NativeSFTConfig, "DataCollatorForCompletionOnlyLM": self.RecordingCollator}
        with patch.object(locked, "apply_training_chat_template", return_value="llama3"), contextlib.redirect_stdout(io.StringIO()):
            dataset, settings, text_field, collator, _ = prepare_response_only_dataset(raw, object(), locked.TrainConfig(), deps)
        self.assertIs(dataset, raw)
        self.assertIsNone(text_field)
        self.assertIsNone(collator)
        self.assertIsNone(raw.map_kwargs)
        self.assertEqual(validate_response_only_settings(settings), "assistant_only")


class RepositoryTests(unittest.TestCase):
    def test_fresh_smoke_output_path(self):
        self.assertEqual(SMOKE_OUTPUT.name, "smoke_v3")
        config = (ROOT / "configs/revised_force/joint_entity_target_v1/llama3_1_8b_joint_entity_target_v1_smoke.yaml").read_text(encoding="utf-8")
        self.assertIn('output_dir: "outputs/revised_force/llama3_1_8b/joint_entity_target_v1/smoke_v3"', config)
    def test_real_3172_source_lineage_no_tokenizer(self):
        splits = joint.verify_uncapped_lineage()
        self.assertEqual({split: len(rows) for split, rows in splits.items()}, joint.COUNTS)

    def test_smoke_covers_all_five_long_train_cases(self):
        rows = joint.read_splits(joint.DATA / "uncapped")["train"]
        indices = smoke_indices(rows, 16, list(joint.REPORTED_LONG))
        self.assertEqual(len(indices), 16)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertTrue(set(joint.REPORTED_LONG).issubset({str(rows[index]["docid"]) for index in indices}))

    def test_resume_launcher_uses_portable_environment_and_internal_preflight(self):
        original_path = ROOT / "scripts/revised_force/run_llama3_1_8b_joint_entity_target_v1_tc1.sh"
        resume_path = ROOT / "scripts/revised_force/run_llama3_1_8b_joint_entity_target_v1_resume_tc1.sh"
        original = original_path.read_text(encoding="utf-8")
        resume = resume_path.read_text(encoding="utf-8")
        self.assertNotIn("#"+"SBATCH", original + resume)
        self.assertIn("PROJECT_DIR", resume)
        self.assertNotIn("check_joint_entity_target_preflight.py", resume)
        self.assertIn("--resume-from-checkpoint", resume)
        self.assertIn("outputs/revised_force/llama3_1_8b/joint_entity_target_v1/training/checkpoint-300", resume)

    def test_full_nonpath_config_lines_identical_to_locked(self):
        def lines(path):
            return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith(("#", "train_file:", "dev_file:", "output_dir:"))]
        self.assertEqual(lines(joint.FULL_CONFIG), lines(joint.BASELINE_CONFIG))

    def test_no_runtime_imported_by_local_tests(self):
        self.assertTrue(all(name not in sys.modules for name in ("transformers", "tokenizers", "torch", "peft", "trl")))


class TrainerPathTests(unittest.TestCase):
    """Synthetic contracts/IDs only; no real article lengths are estimated."""
    def contract(self, add_special_tokens=True):
        return {"mechanism": "completion_collator", "verified": True,
                "tokenizer_kwargs": {"add_special_tokens": add_special_tokens, "padding": False,
                                     "truncation": True, "max_length": 4096}}

    class CallRecorder:
        chat_template = locked.LLAMA3_TRAINING_CHAT_TEMPLATE
        def __init__(self):
            self.calls = []
        def __call__(self, text, **kwargs):
            self.calls.append((text, kwargs))
            return {"input_ids": [9, 8, 7]}

    def test_shared_helper_obeys_measured_special_token_setting(self):
        for add_special in (True, False):
            tokenizer = self.CallRecorder()
            with patch.object(locked, "format_messages", return_value="fixture"):
                count = joint.trainer_path_length(tokenizer, sample(), self.contract(add_special))
            self.assertEqual(count, 3)
            self.assertEqual(tokenizer.calls[0][1]["add_special_tokens"], add_special)
            self.assertFalse(tokenizer.calls[0][1]["truncation"])
            self.assertNotIn("max_length", tokenizer.calls[0][1])

    def test_native_path_stays_separate(self):
        tokenizer = self.CallRecorder()
        with patch.object(locked, "format_messages", return_value="fixture"), patch.object(joint, "rendered_ids", return_value=[4, 5]):
            self.assertEqual(joint.trainer_path_length(tokenizer, sample(), {"mechanism": "assistant_only"}), 2)
        self.assertEqual(tokenizer.calls, [])

    def test_unverified_contract_rejected(self):
        contract = self.contract(); contract["verified"] = False
        with self.assertRaises(ValueError):
            joint.training_tokenization(self.CallRecorder(), sample(), contract)

    def test_unknown_special_token_policy_rejected(self):
        contract = self.contract(); del contract["tokenizer_kwargs"]["add_special_tokens"]
        with self.assertRaises(ValueError):
            joint.training_tokenization(self.CallRecorder(), sample(), contract)

    def test_exact_actual_boundary_returns_record_unchanged(self):
        row = sample()
        with patch.object(joint, "trainer_path_length", return_value=4096) as measure:
            after, audit, before = finalize_record(row, object(), self.contract())
        self.assertIs(after, row)
        self.assertIsNone(audit)
        self.assertEqual(before, 4096)
        measure.assert_called_once()

    def test_chat_boundary_does_not_override_actual_overlength(self):
        row = sample()
        target = joint.validate_record(row)
        target["entity_candidates"]["organization"] = ["first", "second"]
        row["messages"][2]["content"] = json.dumps(target, indent=2)
        original_bytes = row["messages"][2]["content"].encode("utf-8")
        class FixtureRenderer:
            def apply_chat_template(self, messages, tokenize=False, **kwargs):
                if tokenize:
                    return [1] * 4096  # Artificial chat counter, not dataset tokenization.
                return messages[0]["content"] + messages[1]["content"] + "<|start_header_id|>assistant<|end_header_id|>" + messages[2]["content"] + "<|eot_id|>"
            def __call__(self, text, **kwargs):
                return {"input_ids": [1]}  # Standalone fixture metadata is not used for fitting.
        def actual_length(tokenizer, record, contract):
            article = joint.split_article(record["messages"][1]["content"])[1]
            return 4090 + len(article.removesuffix(joint.TRUNCATION_MARKER))
        with patch.object(joint, "trainer_path_length", side_effect=actual_length), contextlib.redirect_stdout(io.StringIO()):
            after, audit, before = finalize_record(row, FixtureRenderer(), self.contract())
        self.assertGreater(before, 4096)
        self.assertEqual(audit["original_uncapped_chat_tokens"], 4096)
        self.assertEqual(audit["final_trainer_tokens"], 4096)
        self.assertEqual(after["messages"][2]["content"].encode("utf-8"), original_bytes)
        self.assertEqual(joint.validate_record(after), target)
        self.assertEqual(audit["candidate_mentions_removed"], 0)
        self.assertEqual(audit["retained_article_characters"], 6)

    def test_consumers_reference_shared_tokenization(self):
        expectations = {
            "finalize_joint_entity_target_length_safe_tc1.py": "trainer_path_length",
            "check_joint_entity_target_preflight.py": "trainer_path_length",
            "train_joint_entity_target_sft.py": "training_tokenization",
        }
        for filename, method in expectations.items():
            tree = ast.parse((ROOT / "scripts/revised_force" / filename).read_text(encoding="utf-8"))
            calls = [node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "joint"]
            self.assertIn(method, calls, filename)

    def test_diagnostic_measures_multiple_added_special_tokens(self):
        tokenizer = SimpleNamespace(all_special_ids=[90, 91], convert_ids_to_tokens=lambda ids: str(ids))
        result = compare_ids(tokenizer, [90, 1, 2, 91], [90, 90, 1, 2, 91, 91])
        self.assertEqual(result["delta_B_minus_A"], 2)
        self.assertTrue(result["difference_explained_by_special_tokens"])

    def test_diagnostic_flags_unexplained_text_changes(self):
        tokenizer = SimpleNamespace(all_special_ids=[90], convert_ids_to_tokens=lambda ids: str(ids))
        result = compare_ids(tokenizer, [90, 1, 2], [90, 1, 3])
        self.assertFalse(result["difference_explained_by_special_tokens"])

    def test_configs_use_new_variant_not_v1(self):
        for path in (ROOT / "configs/revised_force/joint_entity_target_v1").glob("*.yaml"):
            content = path.read_text(encoding="utf-8")
            self.assertIn("length_safe_v2/train_chat.jsonl", content)
            self.assertIn("length_safe_v2/dev_chat.jsonl", content)
            self.assertNotIn("/length_safe/", content)


class RuntimeProbeTests(unittest.TestCase):
    """Signature/call spies with synthetic IDs, not a local Llama substitute."""
    class DatasetFixture:
        def __init__(self, text):
            self.text = text
        def __len__(self):
            return len(self.text)
        def __getitem__(self, key):
            if key == "text":
                return self.text
            raise KeyError(key)
        @classmethod
        def from_dict(cls, values):
            return cls(values["text"])

    class TokenizerSpy:
        chat_template = locked.LLAMA3_TRAINING_CHAT_TEMPLATE
        truncation_side = "right"
        def __init__(self):
            self.calls = []
        def __call__(self, text, **kwargs):
            self.calls.append((text, kwargs))
            ids = [90] + [7] * 4097  # Synthetic raw output deliberately over 4096.
            if kwargs.get("truncation"):
                ids = ids[:kwargs["max_length"]]
            return {"input_ids": [ids for _ in text] if isinstance(text, list) else ids}

    class ProcessingClassTrainer:
        def __init__(self, num_of_sequences=1024, chars_per_token=3.6):
            raise AssertionError("Must never initialize a trainer")
        def _prepare_dataset(self, dataset, processing_class, packing, dataset_text_field,
                             max_seq_length, formatting_func, num_of_sequences, chars_per_token):
            if packing:
                raise AssertionError("Packing must be false")
            return self._prepare_non_packed_dataloader(processing_class, dataset, dataset_text_field,
                                                       max_seq_length, formatting_func)
        def _prepare_non_packed_dataloader(self, processing_class, dataset, dataset_text_field,
                                            max_seq_length, formatting_func=None, add_special_tokens=True):
            outputs = processing_class(dataset[dataset_text_field], add_special_tokens=add_special_tokens,
                                       truncation=True, padding=False, max_length=max_seq_length,
                                       return_overflowing_tokens=False, return_length=False)
            return [{"input_ids": ids} for ids in outputs["input_ids"]]

    class TokenizerTrainer(ProcessingClassTrainer):
        def _prepare_dataset(self, dataset, tokenizer, packing, dataset_text_field,
                             max_seq_length, formatting_func, num_of_sequences, chars_per_token):
            if packing:
                raise AssertionError("Packing must be false")
            return self._prepare_non_packed_dataloader(tokenizer, dataset, dataset_text_field,
                                                       max_seq_length, formatting_func)
        def _prepare_non_packed_dataloader(self, tokenizer, dataset, dataset_text_field,
                                            max_seq_length, formatting_func=None, add_special_tokens=True):
            return RuntimeProbeTests.ProcessingClassTrainer._prepare_non_packed_dataloader(
                self, tokenizer, dataset, dataset_text_field, max_seq_length, formatting_func, add_special_tokens)

    def test_processing_class_dispatch_observed_at_4096(self):
        spy = self.TokenizerSpy()
        observed, prepared = joint.probe_non_packed_dispatch(self.ProcessingClassTrainer, spy, self.DatasetFixture(["fixture"]))
        self.assertEqual(observed["processor_parameter"], "processing_class")
        self.assertEqual(observed["non_packed_processor_parameter"], "processing_class")
        self.assertTrue(observed["non_packed_path_observed"])
        self.assertFalse(observed["packing"])
        self.assertEqual(observed["max_seq_length"], 4096)
        self.assertEqual(observed["dataset_text_field"], "text")
        self.assertTrue(observed["tokenizer_kwargs"]["add_special_tokens"])
        self.assertEqual(spy.calls[0][1]["max_length"], 4096)
        self.assertEqual(len(prepared[0]["input_ids"]), 4096)

    def test_genuine_older_tokenizer_signature_supported(self):
        observed, _ = joint.probe_non_packed_dispatch(self.TokenizerTrainer, self.TokenizerSpy(), self.DatasetFixture(["fixture"]))
        self.assertEqual(observed["processor_parameter"], "tokenizer")
        self.assertEqual(observed["non_packed_processor_parameter"], "tokenizer")

    def test_unknown_processor_name_rejected(self):
        class Unknown(self.ProcessingClassTrainer):
            def _prepare_dataset(self, dataset, processor, packing, dataset_text_field, max_seq_length, formatting_func):
                raise AssertionError("Unknown API must not be called")
        with self.assertRaisesRegex(ValueError, "processing_class or tokenizer"):
            joint.probe_non_packed_dispatch(Unknown, self.TokenizerSpy(), self.DatasetFixture(["fixture"]))

    def test_missing_packing_control_rejected(self):
        class Missing(self.ProcessingClassTrainer):
            def _prepare_dataset(self, dataset, processing_class, dataset_text_field, max_seq_length, formatting_func):
                raise AssertionError("Unknown API must not be called")
        with self.assertRaisesRegex(ValueError, "controls are missing"):
            joint.probe_non_packed_dispatch(Missing, self.TokenizerSpy(), self.DatasetFixture(["fixture"]))

    def test_non_packed_dispatch_bypass_rejected(self):
        class Bypass(self.ProcessingClassTrainer):
            def _prepare_dataset(self, dataset, processing_class, packing, dataset_text_field, max_seq_length, formatting_func):
                return []
        with self.assertRaisesRegex(ValueError, "non-packed dataset dispatch"):
            joint.probe_non_packed_dispatch(Bypass, self.TokenizerSpy(), self.DatasetFixture(["fixture"]))

    def test_wrong_text_field_or_max_length_rejected(self):
        for field, limit in (("messages", 4096), ("text", 4095)):
            class Drift(self.ProcessingClassTrainer):
                def _prepare_dataset(self, dataset, processing_class, packing, dataset_text_field, max_seq_length, formatting_func):
                    return self._prepare_non_packed_dataloader(processing_class, dataset, field, limit, formatting_func)
            with self.subTest(field=field, limit=limit), self.assertRaises(ValueError):
                joint.probe_non_packed_dispatch(Drift, self.TokenizerSpy(), self.DatasetFixture(["fixture"]))

    def test_drift_in_observed_tokenizer_call_rejected(self):
        for kwargs_change in ({"add_special_tokens": False}, {"max_length": 4095}, {"padding": True}, {"truncation": False}):
            class Drift(self.ProcessingClassTrainer):
                def _prepare_non_packed_dataloader(self, processing_class, dataset, dataset_text_field,
                                                    max_seq_length, formatting_func=None, add_special_tokens=True):
                    kwargs = {"add_special_tokens": True, "truncation": True, "padding": False,
                              "max_length": max_seq_length, **kwargs_change}
                    outputs = processing_class(dataset[dataset_text_field], **kwargs)
                    return [{"input_ids": ids} for ids in outputs["input_ids"]]
            with self.subTest(change=kwargs_change), self.assertRaises(ValueError):
                joint.probe_non_packed_dispatch(Drift, self.TokenizerSpy(), self.DatasetFixture(["fixture"]))

    def test_full_probe_reports_raw_not_clipped_ids(self):
        spy = self.TokenizerSpy()
        modules = {"datasets": SimpleNamespace(Dataset=self.DatasetFixture),
                   "trl": SimpleNamespace(DataCollatorForCompletionOnlyLM=object, SFTConfig=object)}
        settings = {"completion_collator_loss_used": True, "full_conversation_loss_used": False}
        with patch.dict(sys.modules, modules), patch.object(joint, "installed_trainer_sources", return_value=(self.ProcessingClassTrainer, {}, {})), patch.object(locked, "load_yaml_config", return_value={}), patch.object(locked, "resolve_response_loss_settings", return_value=settings), patch.object(locked, "format_messages", return_value="fixture"):
            contract, raw_ids, _ = joint.probe_completion_tokenization(spy, [sample()])
        self.assertEqual(len(raw_ids[0]), 4098)
        self.assertEqual(contract["trainer_clipped_probe_lengths"], [4096])
        self.assertTrue(spy.calls[0][1]["truncation"])
        self.assertEqual(len(spy.calls), 4)
        for _, kwargs in spy.calls[1:3]:
            self.assertFalse(kwargs["truncation"])
            self.assertFalse(kwargs["padding"])
            self.assertTrue(kwargs["add_special_tokens"])
            self.assertNotIn("max_length", kwargs)
        self.assertTrue(spy.calls[3][1]["truncation"])
        self.assertEqual(spy.calls[3][1]["max_length"], 4096)

    def test_probe_does_not_assume_clipping_is_raw_id_slicing(self):
        class TerminalSpecialSpy(self.TokenizerSpy):
            def __call__(self, text, **kwargs):
                self.calls.append((text, kwargs))
                ids = [90] + [7] * 4097 + [91]
                if kwargs.get("truncation"):
                    ids = ids[:kwargs["max_length"] - 1] + [91]
                return {"input_ids": [ids for _ in text] if isinstance(text, list) else ids}
        spy = TerminalSpecialSpy()
        modules = {"datasets": SimpleNamespace(Dataset=self.DatasetFixture),
                   "trl": SimpleNamespace(DataCollatorForCompletionOnlyLM=object, SFTConfig=object)}
        settings = {"completion_collator_loss_used": True, "full_conversation_loss_used": False}
        with patch.dict(sys.modules, modules), patch.object(joint, "installed_trainer_sources", return_value=(self.ProcessingClassTrainer, {}, {})), patch.object(locked, "load_yaml_config", return_value={}), patch.object(locked, "resolve_response_loss_settings", return_value=settings), patch.object(locked, "format_messages", return_value="fixture"):
            contract, raw_ids, _ = joint.probe_completion_tokenization(spy, [sample()])
        self.assertEqual(len(raw_ids[0]), 4099)
        self.assertEqual(raw_ids[0][-1], 91)
        self.assertEqual(contract["trainer_clipped_probe_lengths"], [4096])

    def test_special_token_endpoints_include_ids_tokens_and_bos_eos(self):
        tokenizer = SimpleNamespace(all_special_ids=[90, 91], bos_token_id=90, eos_token_id=91,
                                    convert_ids_to_tokens=lambda ids: str(ids))
        result = compare_ids(tokenizer, [90, 1, 91], [90, 90, 1, 91, 91])
        self.assertEqual(result["trainer_first_special_tokens"][0],
                         {"position": 0, "id": 90, "token": "90", "is_bos": True, "is_eos": False})
        self.assertTrue(result["trainer_last_special_tokens"][-1]["is_eos"])
        self.assertEqual(result["delta_B_minus_A"], 2)

    def test_diagnostic_existing_output_preserved(self):
        with self.assertRaisesRegex(ValueError, "fresh --output-dir"):
            diagnostic_destination(ROOT / "scripts/revised_force")
        with patch.object(Path, "exists", return_value=False):
            path = diagnostic_destination(ROOT / "diagnostic-test-not-created")
        self.assertEqual(path.name, "diagnosis.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
