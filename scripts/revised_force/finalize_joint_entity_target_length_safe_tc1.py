"""Build length_safe_v2 on TC1 CPU using the verified ACTUAL trainer token path.

Only an article character prefix may change. No training, inference, caps, row
dropping, target edits, model weights, package installation, or network fallback.
The uncapped directory is read-only. Existing finalized files are never replaced.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.revised_force import joint_entity_target_common as joint
from scripts.revised_force.analyze_joint_entity_target_lengths_tc1 import audit_dataset, length_stats
from scripts.revised_force.analyze_joint_entity_target_assistant_lengths_tc1 import audit_assistant


def longest_fitting_prefix(article: str, length_at: Callable[[int], int], limit: int) -> tuple[int, int]:
    """Binary-search seed plus exhaustive longer-prefix check (BPE is nonmonotone).

    All counts are exact full rendered-sequence counts. The descending check is
    intentionally conservative: binary search alone cannot prove maximality for
    BPE. Only the five reported long records incur this additional CPU work.
    """
    cache: dict[int, int] = {}

    def measure(size: int) -> int:
        if size not in cache:
            cache[size] = length_at(size)
            if len(cache) % 2000 == 0:
                print(f"  verified {len(cache)} exact prefix lengths", flush=True)
        return cache[size]

    joint.require(measure(0) <= limit, "Instructions + complete assistant + marker cannot fit even with an empty article; refusing target truncation")
    low, high, best = 0, len(article) - 1, 0
    while low <= high:
        middle = (low + high) // 2
        if measure(middle) <= limit:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    for size in range(len(article) - 1, best, -1):
        if measure(size) <= limit:
            return size, measure(size)
    return best, measure(best)


def finalize_record(record: dict[str, Any], tokenizer: Any, contract: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None, int]:
    target = joint.validate_record(record)
    original_length = joint.trainer_path_length(tokenizer, record, contract)
    if original_length <= joint.MAX_LENGTH:
        return record, None, original_length
    prefix, article, suffix = joint.split_article(record["messages"][1]["content"])
    changed = copy.deepcopy(record)

    def with_prefix(size: int) -> dict[str, Any]:
        changed["messages"][1]["content"] = prefix + article[:size] + joint.TRUNCATION_MARKER + suffix
        return changed

    print(f"Exact article-prefix search: docid={record['docid']}, original_tokens={original_length}", flush=True)
    retained, final_length = longest_fitting_prefix(article, lambda size: joint.trainer_path_length(tokenizer, with_prefix(size), contract), joint.MAX_LENGTH)
    changed = with_prefix(retained)
    joint.require(joint.validate_record(changed) == target, "Assistant JSON changed")
    joint.require(changed["messages"][0] == record["messages"][0], "System message changed")
    joint.require(changed["messages"][2] == record["messages"][2], "Assistant message bytes changed")
    before_render = tokenizer.apply_chat_template(record["messages"], tokenize=False, add_generation_prompt=False)
    after_render = tokenizer.apply_chat_template(changed["messages"], tokenize=False, add_generation_prompt=False)
    boundary = "<|start_header_id|>assistant<|end_header_id|>"
    joint.require(boundary in before_render and boundary in after_render, "Missing assistant boundary")
    joint.require(before_render[before_render.rfind(boundary):] == after_render[after_render.rfind(boundary):], "Assistant boundary/JSON/EOT changed")
    joint.require(after_render.rstrip().endswith("<|eot_id|>"), "Missing assistant EOT")
    joint.require(joint.trainer_path_length(tokenizer, changed, contract) == final_length <= joint.MAX_LENGTH, "Final actual trainer-path length invalid")
    audit = {
        "docid": str(record["docid"]),
        "original_rendered_tokens": original_length,
        "final_rendered_tokens": final_length,
        "original_uncapped_trainer_tokens": original_length,
        "original_uncapped_chat_tokens": len(joint.rendered_ids(tokenizer, record)),
        "final_trainer_tokens": final_length,
        "original_article_characters": len(article),
        "retained_article_characters": retained,
        "original_article_tokens": len(tokenizer(article, add_special_tokens=False)["input_ids"]),
        "retained_article_tokens": len(tokenizer(article[:retained], add_special_tokens=False)["input_ids"]),
        "complete_assistant_json_survived": True,
        "assistant_content_utf8_sha256": joint.text_hash(record["messages"][2]["content"]),
        "final_answer_unchanged": True,
        "candidate_mentions_removed": 0,
        "assistant_bytes_preserved": True,
        "candidate_lists_unchanged": True,
        **{f"{field}_candidate_count": len(target["entity_candidates"][field]) for field in joint.ENTITY_FIELDS},
    }
    print(f"  docid={record['docid']}: {original_length} -> {final_length}; retained {retained}/{len(article)} characters", flush=True)
    return changed, audit, original_length


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = joint.LENGTH_SAFE
    joint.require(not output.exists(), f"Refusing to overwrite existing variant: {output}")
    splits = joint.verify_uncapped_lineage()
    input_hashes = joint.dataset_hashes(joint.DATA / "uncapped")
    tokenizer = joint.load_tokenizer()
    diagnosis = joint.strict_json(joint.DIAGNOSTIC.read_text(encoding="utf-8"))
    joint.require(diagnosis["status"] == "verified", "Run and inspect the trainer-path diagnostic before building v2")
    joint.require(diagnosis["tokenizer_fingerprint"] == joint.tokenizer_fingerprint(tokenizer), "Tokenizer changed since diagnostic")
    joint.require(diagnosis["uncapped_sha256"] == input_hashes, "Diagnostic uncapped inputs changed")
    v1 = joint.read_splits(joint.DATA / "length_safe")
    v1_hashes = joint.dataset_hashes(joint.DATA / "length_safe")
    joint.require(diagnosis["input_sha256"] == v1_hashes, "v1 changed after diagnostic")
    joint.require(diagnosis["v1_build_summary_sha256"] == joint.sha256_file(joint.DATA / "length_safe/build_summary.json"), "v1 provenance changed after diagnostic")
    contract = diagnosis["contract"]
    joint.verify_trainer_contract(contract)
    v1_by_id = {str(row["docid"]): row for records in v1.values() for row in records}
    buffers, audit_rows, original_lengths = {}, [], []
    for split, records in splits.items():
        _, original_lines = joint.read_lines(joint.DATA / "uncapped" / f"{split}_chat.jsonl")
        buffers[split] = []
        for record, raw in zip(records, original_lines):
            prior = v1_by_id[str(record["docid"])]
            joint.require(prior["messages"][2] == record["messages"][2], "v1 assistant does not match uncapped source")
            changed, audit, original_length = finalize_record(record, tokenizer, contract)
            original_lengths.append(original_length)
            if audit is None:
                buffers[split].append(raw)  # byte-for-byte preservation of every short JSONL row
            else:
                audit["length_safe_v1_chat_tokens"] = len(joint.rendered_ids(tokenizer, prior))
                audit["length_safe_v1_trainer_tokens"] = joint.trainer_path_length(tokenizer, prior, contract)
                audit_rows.append({"split": split, **audit})
                buffers[split].append((json.dumps(changed, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    observed = {row["docid"]: row["original_rendered_tokens"] for row in audit_rows}
    if set(observed) != set(joint.REPORTED_LONG):
        print("WARNING: actual trainer-path measurement changes the expected long-record set:", observed, flush=True)
    joint.require(input_hashes == joint.dataset_hashes(joint.DATA / "uncapped"), "Uncapped files changed during finalization")
    output.mkdir(parents=True)
    for split, lines in buffers.items():
        (output / f"{split}_chat.jsonl").write_bytes(b"".join(lines))
    columns = list(audit_rows[0])
    joint.write_csv(output / "truncation_audit.csv", audit_rows, columns)
    # Independent full audit re-reads all saved records; no reuse of search counts.
    exact_audit = audit_dataset(tokenizer, output, output / "token_length_audit")
    saved = joint.read_splits(output)
    trainer_audit, trainer_rows = joint.audit_trainer_path(tokenizer, saved, contract)
    joint.require(trainer_audit["all_records"]["number_over_4096"] == 0, "Hard ACTUAL TRAINER-PATH length requirement failed")
    joint.write_csv(output / "trainer_path_sequence_lengths.csv", trainer_rows, list(trainer_rows[0]))
    trainer_audit.update({
        "audit_type": "exact_actual_trainer_path_tc1", "model_name": joint.MODEL,
        "training_chat_template": "llama3", "max_seq_length": 4096,
        "trainer_path_contract": contract, "tokenizer_fingerprint": joint.tokenizer_fingerprint(tokenizer),
        "input_sha256": joint.dataset_hashes(output),
        "all_sequence_lengths_sha256": joint.sha256_file(output / "trainer_path_sequence_lengths.csv"),
    })
    joint.write_json(output / "trainer_path_token_length_summary.json", trainer_audit)
    for split, rows in saved.items():
        joint.require([row["docid"] for row in rows] == [row["docid"] for row in splits[split]], "Membership changed")
        for original, final in zip(splits[split], rows):
            joint.require(original["messages"][2] == final["messages"][2], "Saved assistant content changed")
    assistant_audit = audit_assistant(tokenizer, output, output / "assistant_length_audit")
    summary = {
        "experiment": "joint_entity_target_v1", "variant": "length_safe_v2", "status": "exact_audits_passed",
        "counts": joint.COUNTS, "max_seq_length": joint.MAX_LENGTH,
        "tokenizer_fingerprint": joint.tokenizer_fingerprint(tokenizer),
        "trainer_path_contract": contract,
        "diagnostic_sha256": joint.sha256_file(joint.DIAGNOSTIC),
        "length_safe_v1_sha256": v1_hashes,
        "length_safe_v1_build_summary_sha256": diagnosis["v1_build_summary_sha256"],
        "supersedes_reason": "length_safe v1 used chat-template counts but failed actual completion-collator text-tokenization at smoke job 63580; v1 and jobs 63578/63580 are preserved",
        "input_sha256": input_hashes, "output_sha256": joint.dataset_hashes(output),
        "uncapped_build_summary_sha256": joint.sha256_file(joint.DATA / "build_summary.json"),
        "truncation_audit_sha256": joint.sha256_file(output / "truncation_audit.csv"),
        "candidate_caps_applied": False, "candidate_mentions_removed": 0, "rows_removed": 0,
        "all_assistant_content_utf8_identical": True, "all_final_answers_identical": True,
        "original_force_event_labels_used": True, "revised_event_labels_used": False,
        "truncated_docids": [row["docid"] for row in audit_rows],
        "truncated_record_count": len(audit_rows), "unchanged_record_count": 3172 - len(audit_rows),
        "user_supplied_long_records": joint.REPORTED_LONG,
        "matches_user_supplied_long_docids": set(observed) == set(joint.REPORTED_LONG),
        "re_rendered_long_records": observed,
        "original_sequence_lengths": length_stats(original_lengths),
        "final_sequence_lengths": trainer_audit["all_records"],
        "secondary_chat_template_lengths": exact_audit["all_records"],
        "assistant_length_summary": assistant_audit["all_records"],
        "truncation_policy": "Longest exact-fitting Unicode character prefix using the verified actual trainer path and limit 4096; binary search then exhaustive larger-prefix verification; no safety margin; visible marker; no other message content changed.",
        "article_token_counts": "Standalone exact article tokens without special tokens, not additive estimates of sequence length.",
        "training_performed": False, "inference_performed": False,
    }
    # Success marker is written last, only after both exact on-disk audits pass.
    joint.write_json(output / "build_summary.json", summary)
    print(json.dumps({"output": str(output), "truncated_docids": summary["truncated_docids"], "number_over_4096": 0}, indent=2))


if __name__ == "__main__":
    main()
