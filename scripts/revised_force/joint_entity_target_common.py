"""Strict joint-v1 schema/lineage helpers. Importing this module loads no runtime."""

from __future__ import annotations

import os
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model_loading import pretrained_options
from scripts.train_lora_sft import LLAMA3_TRAINING_CHAT_TEMPLATE
from scripts import train_lora_sft as locked

DATA = ROOT / "data/revised_force/sft/joint_entity_target_v1"
LENGTH_SAFE = DATA / "length_safe_v2"
DIAGNOSTIC = DATA / "trainer_path_diagnostic/diagnosis.json"
BASELINE_CONFIG = ROOT / "configs/llama3_1_8b_lora_sft_direct_json_v2_response_only_full_1epoch.yaml"
FULL_CONFIG = ROOT / "configs/revised_force/joint_entity_target_v1/llama3_1_8b_joint_entity_target_v1_response_only_1epoch.yaml"
MODEL = "meta-llama/Llama-3.1-8B-Instruct"
MAX_LENGTH = 4096
COUNTS = {"train": 2855, "dev": 317}
ENTITY_FIELDS = ["organization", "product", "cause", "disease", "number_of_people_affected", "location"]
FINAL_FIELDS = ["food_safety_event", *ENTITY_FIELDS]
ARTICLE_MARKER = 'Article:\n"""'
TRUNCATION_MARKER = "\n\n[ARTICLE TRUNCATED TO FIT CONTEXT WINDOW]"
REPORTED_LONG = __import__("json").loads(os.environ["FORCE_LENGTH_MAP"])


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def template_hash() -> str:
    return text_hash(LLAMA3_TRAINING_CHAT_TEMPLATE)


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(content: str) -> Any:
    def invalid_constant(value: str) -> None:
        raise ValueError(f"Non-JSON constant: {value}")
    return json.loads(content, object_pairs_hook=unique_object, parse_constant=invalid_constant)


def validate_assistant_json(content: str) -> dict[str, Any]:
    target = strict_json(content)
    require(isinstance(target, dict), "Joint target must be an object")
    require(list(target) == ["entity_candidates", "final_answer"], "Expected candidates first, then final_answer, with no extra keys")
    for section, fields in (("entity_candidates", ENTITY_FIELDS), ("final_answer", FINAL_FIELDS)):
        values = target[section]
        require(isinstance(values, dict) and set(values) == set(fields), f"Invalid {section} keys")
        for field in fields:
            value = values[field]
            if section == "entity_candidates":
                require(isinstance(value, list) and all(isinstance(item, str) for item in value), f"{field} must be list[str]")
            else:
                require(isinstance(value, str), f"final_answer.{field} must be str")
    return target


def validate_record(record: dict[str, Any]) -> dict[str, Any]:
    require(isinstance(record, dict) and set(record) == {"docid", "messages"}, "Invalid record keys")
    require(isinstance(record["docid"], (str, int)) and not isinstance(record["docid"], bool), "Invalid docid")
    require(str(record["docid"]).strip() != "", "Empty docid")
    messages = record["messages"]
    require(isinstance(messages, list) and len(messages) == 3, "Expected exactly three messages")
    for message, role in zip(messages, ("system", "user", "assistant")):
        require(isinstance(message, dict) and set(message) == {"role", "content"}, "Invalid message keys")
        require(message["role"] == role and isinstance(message["content"], str), f"Invalid {role} message")
    split_article(messages[1]["content"])
    return validate_assistant_json(messages[2]["content"])


def split_article(user: str) -> tuple[str, str, str]:
    start = user.find(ARTICLE_MARKER)
    require(start >= 0, "Missing article opening delimiter")
    start += len(ARTICLE_MARKER)
    end = user.rfind('"""')
    require(end >= start and user[end + 3:].strip() == "", "Invalid article closing delimiter")
    return user[:start], user[start:end], user[end:]


def read_lines(path: Path) -> tuple[list[dict[str, Any]], list[bytes]]:
    lines = path.read_bytes().splitlines(keepends=True)
    require(all(line.strip() for line in lines), f"Blank JSONL row: {path}")
    return [strict_json(line.decode("utf-8")) for line in lines], lines


def read_splits(directory: Path) -> dict[str, list[dict[str, Any]]]:
    splits = {}
    seen = set()
    for split, count in COUNTS.items():
        rows, _ = read_lines(directory / f"{split}_chat.jsonl")
        require(len(rows) == count, f"{split}: expected {count} rows, got {len(rows)}")
        for row in rows:
            validate_record(row)
            docid = str(row["docid"])
            require(docid not in seen, f"Duplicate/cross-split docid: {docid}")
            seen.add(docid)
        splits[split] = rows
    return splits


def dataset_hashes(directory: Path) -> dict[str, str]:
    return {split: sha256_file(directory / f"{split}_chat.jsonl") for split in COUNTS}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_uncapped_lineage() -> dict[str, list[dict[str, Any]]]:
    """Recheck source hashes AND values; never rely only on prior success booleans."""
    build = strict_json((DATA / "build_summary.json").read_text(encoding="utf-8"))
    require(build["candidate_caps_applied"] is False and build["variant"] == "uncapped", "Uncapped build required")
    sources = {
        "force_train": ROOT / "data/processed/force_2025/train.csv",
        "revised_entity_only": ROOT / "data/revised_force/entity_only_v1/revised_entity_only.csv",
        "direct_train": ROOT / "data/sft/direct_json_v2/train_chat.jsonl",
        "direct_dev": ROOT / "data/sft/direct_json_v2/dev_chat.jsonl",
    }
    for key, path in sources.items():
        require(sha256_file(path) == build["source_sha256"][key], f"Source changed: {path}")
    for split, digest in dataset_hashes(DATA / "uncapped").items():
        require(digest == build["output_sha256"][f"{split}_chat"], f"Uncapped {split} hash mismatch")
    def csv_index(path: Path) -> dict[str, dict[str, str]]:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        result = {row["docid"]: row for row in rows}
        require(len(rows) == len(result) == 3172, f"Invalid source docids: {path}")
        return result
    force = csv_index(sources["force_train"])
    revised = csv_index(sources["revised_entity_only"])
    require(set(force) == set(revised), "Source docids differ")
    splits = read_splits(DATA / "uncapped")
    seen = set()
    for split, rows in splits.items():
        direct, _ = read_lines(sources[f"direct_{split}"])
        require([str(row["docid"]) for row in rows] == [str(row["docid"]) for row in direct], f"{split} membership/order changed")
        for row, reference in zip(rows, direct):
            docid = str(row["docid"])
            seen.add(docid)
            target = validate_record(row)
            final = {field: force[docid][field] for field in FINAL_FIELDS}
            require(target["final_answer"] == final == strict_json(reference["messages"][2]["content"]), f"FORCE target changed: {docid}")
            require(split_article(row["messages"][1]["content"])[1] == split_article(reference["messages"][1]["content"])[1], f"Uncapped article changed: {docid}")
            for field in ENTITY_FIELDS:
                mentions = strict_json(revised[docid][f"{field}_mentions"])
                require(isinstance(mentions, list) and all(isinstance(m, str) and m.strip() for m in mentions), f"Invalid source mentions: {docid}/{field}")
                expected = list(dict.fromkeys(m.strip() for m in mentions))
                require(target["entity_candidates"][field] == expected, f"Candidates changed: {docid}/{field}")
    require(seen == set(force), "FORCE docid union mismatch")
    return splits


def load_tokenizer() -> Any:
    """TC1 only: cached tokenizer, no weights, no network fallback or installation."""
    from scripts.revised_force.analyze_joint_entity_target_lengths_tc1 import load_locked_settings
    settings = load_locked_settings(BASELINE_CONFIG)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, **pretrained_options(model_revision=settings.get("model_revision")),
    )
    require(bool(tokenizer.bos_token) and tokenizer.is_fast, "Expected cached fast Llama tokenizer")
    tokenizer.chat_template = LLAMA3_TRAINING_CHAT_TEMPLATE
    return tokenizer


def rendered_ids(tokenizer: Any, row: dict[str, Any]) -> list[int]:
    return tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False)


def tokenizer_fingerprint(tokenizer: Any) -> dict[str, Any]:
    import transformers
    return {
        "model_name": MODEL,
        "training_chat_template": "llama3",
        "chat_template_sha256": template_hash(),
        "tokenizer_backend_sha256": text_hash(tokenizer.backend_tokenizer.to_str()),
        "transformers_version": transformers.__version__,
        "local_files_only": True,
        "gpu_required": False,
        "model_weights_loaded": False,
    }


def training_tokenization(tokenizer: Any, row: dict[str, Any], contract: dict[str, Any], *, offsets: bool = False) -> dict[str, Any]:
    """One untruncated length definition; actual trainer labels are checked later.

    Structural tokenizer options are observed from installed TRL, not assumed.
    Disabling truncation measures the whole sequence so finalization can enforce
    the real 4096 limit without relying on SFTTrainer to cut a response.
    """
    require(tokenizer.chat_template == LLAMA3_TRAINING_CHAT_TEMPLATE, "Training template drift")
    if contract["mechanism"] == "assistant_only":
        require(not offsets, "Native offsets use the separate native mask audit")
        return {"text": locked.format_messages(row["messages"], tokenizer), "input_ids": rendered_ids(tokenizer, row)}
    require(contract["mechanism"] == "completion_collator" and contract.get("verified") is True, "Verified completion-collator contract required")
    kwargs = dict(contract["tokenizer_kwargs"])
    require(isinstance(kwargs.get("add_special_tokens"), bool), "Unknown trainer special-token behavior")
    require(kwargs.get("padding") is False, "Unsupported baseline padding policy")
    # max_length belongs to the trainer's clipping call, not raw measurement.
    # Keeping truncation=False explicitly protects the complete assistant JSON.
    kwargs.pop("max_length", None)
    kwargs["truncation"] = False
    if offsets:
        kwargs["return_offsets_mapping"] = True
    text = locked.format_messages(row["messages"], tokenizer)
    return {"text": text, **tokenizer(text, **kwargs)}


def trainer_path_length(tokenizer: Any, row: dict[str, Any], contract: dict[str, Any]) -> int:
    return len(training_tokenization(tokenizer, row, contract)["input_ids"])


def installed_trainer_sources() -> tuple[Any, dict[str, str], dict[str, str]]:
    """TC1 CPU import only; never instantiate a model or SFTTrainer."""
    import inspect
    import trl
    import transformers
    from trl import SFTTrainer
    names = ("__init__", "_prepare_dataset", "_prepare_non_packed_dataloader")
    require(all(hasattr(SFTTrainer, name) for name in names), "Unsupported installed TRL preprocessing API: stop and inspect its source; no tokenization settings are assumed")
    sources = {name: inspect.getsource(getattr(SFTTrainer, name)) for name in names}
    sources["locked.format_messages"] = inspect.getsource(locked.format_messages)
    sources["locked.make_sft_trainer"] = inspect.getsource(locked.make_sft_trainer)
    sources["locked.build_sft_config"] = inspect.getsource(locked.build_sft_config)
    return SFTTrainer, sources, {"trl": trl.__version__, "transformers": transformers.__version__}


def probe_non_packed_dispatch(trainer_class: Any, tokenizer: Any, dataset: Any) -> tuple[dict[str, Any], Any]:
    """Observe installed preprocessing at 4096 without initializing a trainer.

    Supports the inspected processing_class API and the older tokenizer API.
    Records the non-packed dispatch, exact text inputs and actual tokenizer call.
    """
    import inspect
    from types import SimpleNamespace
    calls: list[dict[str, Any]] = []
    seen_texts: list[str] = []

    class RecordingTokenizer:
        def __getattr__(self, name: str) -> Any:
            return getattr(tokenizer, name)
        def __call__(self, texts: Any, **kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            seen_texts.extend([texts] if isinstance(texts, str) else texts)
            return tokenizer(texts, **kwargs)

    method = trainer_class._prepare_dataset
    signature = inspect.signature(method)
    required = {"dataset", "packing", "dataset_text_field", "max_seq_length", "formatting_func"}
    require(required.issubset(signature.parameters), "Unrecognized TRL dispatch signature; required non-packed text/length controls are missing")

    def processor_parameter(parameters: Any) -> str:
        names = [name for name in ("processing_class", "tokenizer") if name in parameters]
        require(len(names) == 1, "Expected one explicit processing_class or tokenizer parameter; refusing an unknown/ambiguous TRL API")
        return names[0]

    processor_name = processor_parameter(signature.parameters)
    recorder = RecordingTokenizer()
    supplied = {"dataset": dataset, processor_name: recorder, "packing": False,
                "dataset_text_field": "text", "max_seq_length": MAX_LENGTH, "formatting_func": None}
    kwargs = {}
    init_parameters = inspect.signature(trainer_class.__init__).parameters
    for name, parameter in signature.parameters.items():
        if name == "self":
            continue
        if name in supplied:
            kwargs[name] = supplied[name]
        elif parameter.default is inspect.Parameter.empty and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            inherited = init_parameters.get(name)
            require(inherited is not None and inherited.default is not inspect.Parameter.empty, f"Unknown required TRL preprocessing argument {name}; refusing to guess")
            kwargs[name] = inherited.default
    # Only preprocessing state is provided; no model, optimizer or device setup.
    state = SimpleNamespace(dataset_num_proc=None, dataset_batch_size=1000)
    non_packed = trainer_class._prepare_non_packed_dataloader.__get__(state)
    non_packed_signature = inspect.signature(non_packed)
    non_packed_processor = processor_parameter(non_packed_signature.parameters)
    non_packed_calls = []

    def observed_non_packed(*args: Any, **call_kwargs: Any) -> Any:
        bound = non_packed_signature.bind(*args, **call_kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        require(arguments[non_packed_processor] is recorder, "Non-packed path replaced the tokenizer")
        require(arguments.get("dataset") is dataset, "Non-packed path replaced the text dataset")
        require(arguments.get("dataset_text_field") == "text", "Non-packed path ignored dataset_text_field=text")
        require(arguments.get("formatting_func") is None, "Preformatted text must not be formatted again")
        require(arguments.get("max_seq_length") == MAX_LENGTH, "Non-packed max_seq_length must remain 4096")
        non_packed_calls.append(True)
        return non_packed(*args, **call_kwargs)

    state._prepare_non_packed_dataloader = observed_non_packed
    prepared = method(state, **kwargs)
    require(len(non_packed_calls) == 1, "Expected exactly one non-packed dataset dispatch")
    require(bool(calls), "Installed trainer probe did not invoke tokenizer")
    require(seen_texts == list(dataset["text"]), "Trainer tokenizer did not receive the original formatted text in order")
    observed = calls[0]
    require(all(call == observed for call in calls), "Trainer probe used differing tokenizer settings")
    if "add_special_tokens" not in observed:
        default = inspect.signature(tokenizer.__call__).parameters["add_special_tokens"].default
        require(isinstance(default, bool), "Cannot determine tokenizer add_special_tokens default")
        observed = {**observed, "add_special_tokens": default}
    require(observed.get("padding") is False and observed.get("truncation") is True, "Unexpected trainer padding/truncation call; inspect before finalization")
    require(observed.get("max_length") == MAX_LENGTH, "Trainer tokenizer max_length must be 4096")
    require(observed.get("add_special_tokens") is True, "Installed special-token behavior differs from the supplied TC1 source; stop and inspect")
    require(observed.get("return_overflowing_tokens", False) is False and observed.get("return_length", False) is False, "Unexpected trainer overflow/length options")
    require(len(prepared) == len(dataset), "Trainer preprocessing changed probe row count")
    return {"tokenizer_kwargs": observed, "processor_parameter": processor_name,
            "non_packed_processor_parameter": non_packed_processor, "packing": False,
            "dataset_text_field": "text", "max_seq_length": MAX_LENGTH,
            "non_packed_path_observed": True}, prepared


def probe_completion_tokenization(tokenizer: Any, records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[list[int]], dict[str, str]]:
    """Verify the installed clipping call, then measure the same path RAW.

    Clipped IDs only verify runtime behavior; they are NEVER length measurements.
    """
    from datasets import Dataset
    from trl import DataCollatorForCompletionOnlyLM, SFTConfig
    trainer_class, sources, versions = installed_trainer_sources()
    config = locked.TrainConfig(**locked.load_yaml_config(BASELINE_CONFIG))
    require(config.max_seq_length == MAX_LENGTH and config.packing is False, "Locked non-packed 4096 configuration required")
    settings = locked.resolve_response_loss_settings(config, {
        "SFTConfig": SFTConfig, "DataCollatorForCompletionOnlyLM": DataCollatorForCompletionOnlyLM,
    }, ["messages"])
    require(settings["completion_collator_loss_used"] and not settings["full_conversation_loss_used"], "This diagnostic requires the reported TC1 completion-collator runtime")
    texts = [locked.format_messages(row["messages"], tokenizer) for row in records]
    observed, prepared = probe_non_packed_dispatch(trainer_class, tokenizer, Dataset.from_dict({"text": texts}))
    contract = {
        "mechanism": "completion_collator", "verified": True,
        **observed,
        "runtime_versions": versions,
        "source_sha256": {name: text_hash(source) for name, source in sources.items()},
        "probe": "actual non-packed SFTTrainer dispatch at 4096; same call measured raw with truncation=False; no trainer/model initialization",
    }
    raw_ids = []
    require(tokenizer.truncation_side == "right", "Unexpected trainer truncation side; stop and inspect")
    for index, (row, text) in enumerate(zip(records, texts)):
        ids = training_tokenization(tokenizer, row, contract)["input_ids"]
        # Independent explicit B call also proves ancillary kwargs do not alter IDs.
        explicit_b = tokenizer(text, add_special_tokens=True, truncation=False, padding=False)["input_ids"]
        require(ids == explicit_b, f"Shared helper disagrees with exact raw B path: {row['docid']}")
        # Replay the observed clipping call instead of slicing raw IDs: a
        # tokenizer post-processor may preserve/add terminal special tokens.
        clipped = tokenizer(text, **contract["tokenizer_kwargs"])["input_ids"]
        actual = list(prepared[index]["input_ids"])
        require(actual == clipped and len(actual) <= MAX_LENGTH, f"Installed trainer clipping differs from its recorded call: {row['docid']}")
        if len(ids) <= MAX_LENGTH:
            require(actual == ids, f"Trainer truncation is not a no-op for an in-limit raw sequence: {row['docid']}")
        raw_ids.append(ids)
    contract["trainer_clipped_probe_lengths"] = [len(prepared[index]["input_ids"]) for index in range(len(prepared))]
    return contract, raw_ids, sources


def verify_trainer_contract(contract: dict[str, Any]) -> None:
    require(contract.get("verified") is True and contract["mechanism"] == "completion_collator", "Verified TC1 trainer-path contract required")
    _, sources, versions = installed_trainer_sources()
    require(versions == contract["runtime_versions"], "TC1 runtime changed after diagnostic")
    require({name: text_hash(source) for name, source in sources.items()} == contract["source_sha256"], "Trainer preprocessing source changed after diagnostic")


def audit_trainer_path(tokenizer: Any, splits: dict[str, Any], contract: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from scripts.revised_force.analyze_joint_entity_target_lengths_tc1 import length_stats
    rows = []
    for split, records in splits.items():
        for row in records:
            target = validate_record(row)
            rows.append({"docid": str(row["docid"]), "split": split,
                         "rendered_token_length": trainer_path_length(tokenizer, row, contract),
                         **{f"{field}_candidate_count": len(target["entity_candidates"][field]) for field in ENTITY_FIELDS}})
    summary = {"all_records": length_stats([row["rendered_token_length"] for row in rows]),
               **{split: length_stats([row["rendered_token_length"] for row in rows if row["split"] == split]) for split in COUNTS}}
    return summary, rows
