"""Build length_safe on TC1 CPU using the cached Llama tokenizer, then re-audit.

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


def finalize_record(record: dict[str, Any], tokenizer: Any) -> tuple[dict[str, Any], dict[str, Any] | None, int]:
    target = joint.validate_record(record)
    original_length = len(joint.rendered_ids(tokenizer, record))
    if original_length <= joint.MAX_LENGTH:
        return record, None, original_length
    prefix, article, suffix = joint.split_article(record["messages"][1]["content"])
    changed = copy.deepcopy(record)

    def with_prefix(size: int) -> dict[str, Any]:
        changed["messages"][1]["content"] = prefix + article[:size] + joint.TRUNCATION_MARKER + suffix
        return changed

    print(f"Exact article-prefix search: docid={record['docid']}, original_tokens={original_length}", flush=True)
    retained, final_length = longest_fitting_prefix(article, lambda size: len(joint.rendered_ids(tokenizer, with_prefix(size))), joint.MAX_LENGTH)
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
    joint.require(len(joint.rendered_ids(tokenizer, changed)) == final_length <= joint.MAX_LENGTH, "Final exact length invalid")
    audit = {
        "docid": str(record["docid"]),
        "original_rendered_tokens": original_length,
        "final_rendered_tokens": final_length,
        "original_article_characters": len(article),
        "retained_article_characters": retained,
        "original_article_tokens": len(tokenizer(article, add_special_tokens=False)["input_ids"]),
        "retained_article_tokens": len(tokenizer(article[:retained], add_special_tokens=False)["input_ids"]),
        "complete_assistant_json_survived": True,
        "assistant_content_utf8_sha256": joint.text_hash(record["messages"][2]["content"]),
        "final_answer_unchanged": True,
        "candidate_mentions_removed": 0,
        **{f"{field}_candidate_count": len(target["entity_candidates"][field]) for field in joint.ENTITY_FIELDS},
    }
    print(f"  docid={record['docid']}: {original_length} -> {final_length}; retained {retained}/{len(article)} characters", flush=True)
    return changed, audit, original_length


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = joint.DATA / "length_safe"
    joint.require(not output.exists(), f"Refusing to overwrite existing variant: {output}")
    splits = joint.verify_uncapped_lineage()
    input_hashes = joint.dataset_hashes(joint.DATA / "uncapped")
    tokenizer = joint.load_tokenizer()
    buffers, audit_rows, original_lengths = {}, [], []
    for split, records in splits.items():
        _, original_lines = joint.read_lines(joint.DATA / "uncapped" / f"{split}_chat.jsonl")
        buffers[split] = []
        for record, raw in zip(records, original_lines):
            changed, audit, original_length = finalize_record(record, tokenizer)
            original_lengths.append(original_length)
            if audit is None:
                buffers[split].append(raw)  # byte-for-byte preservation of every short JSONL row
            else:
                audit_rows.append({"split": split, **audit})
                buffers[split].append((json.dumps(changed, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    observed = {row["docid"]: row["original_rendered_tokens"] for row in audit_rows}
    if observed != joint.REPORTED_LONG:
        print("WARNING: exact re-rendering differs from user-supplied five-record audit:", observed, flush=True)
    joint.require(input_hashes == joint.dataset_hashes(joint.DATA / "uncapped"), "Uncapped files changed during finalization")
    output.mkdir(parents=True)
    for split, lines in buffers.items():
        (output / f"{split}_chat.jsonl").write_bytes(b"".join(lines))
    columns = ["split", "docid", "original_rendered_tokens", "final_rendered_tokens", "original_article_characters", "retained_article_characters", "original_article_tokens", "retained_article_tokens", "complete_assistant_json_survived", "assistant_content_utf8_sha256", "final_answer_unchanged", "candidate_mentions_removed", *[f"{field}_candidate_count" for field in joint.ENTITY_FIELDS]]
    joint.write_csv(output / "truncation_audit.csv", audit_rows, columns)
    # Independent full audit re-reads all saved records; no reuse of search counts.
    exact_audit = audit_dataset(tokenizer, output, output / "token_length_audit")
    joint.require(exact_audit["all_records"]["number_over_4096"] == 0, "Hard length requirement failed")
    saved = joint.read_splits(output)
    for split, rows in saved.items():
        joint.require([row["docid"] for row in rows] == [row["docid"] for row in splits[split]], "Membership changed")
        for original, final in zip(splits[split], rows):
            joint.require(original["messages"][2] == final["messages"][2], "Saved assistant content changed")
    assistant_audit = audit_assistant(tokenizer, output, output / "assistant_length_audit")
    summary = {
        "experiment": "joint_entity_target_v1", "variant": "length_safe", "status": "exact_audits_passed",
        "counts": joint.COUNTS, "max_seq_length": joint.MAX_LENGTH,
        "tokenizer_fingerprint": joint.tokenizer_fingerprint(tokenizer),
        "input_sha256": input_hashes, "output_sha256": joint.dataset_hashes(output),
        "uncapped_build_summary_sha256": joint.sha256_file(joint.DATA / "build_summary.json"),
        "truncation_audit_sha256": joint.sha256_file(output / "truncation_audit.csv"),
        "candidate_caps_applied": False, "candidate_mentions_removed": 0, "rows_removed": 0,
        "all_assistant_content_utf8_identical": True, "all_final_answers_identical": True,
        "original_force_event_labels_used": True, "revised_event_labels_used": False,
        "truncated_docids": [row["docid"] for row in audit_rows],
        "truncated_record_count": len(audit_rows), "unchanged_record_count": 3172 - len(audit_rows),
        "user_supplied_long_records": joint.REPORTED_LONG,
        "matches_user_supplied_long_records": observed == joint.REPORTED_LONG,
        "re_rendered_long_records": observed,
        "original_sequence_lengths": length_stats(original_lengths),
        "final_sequence_lengths": exact_audit["all_records"],
        "assistant_length_summary": assistant_audit["all_records"],
        "truncation_policy": "Longest exact-fitting Unicode character prefix; binary search then exhaustive larger-prefix verification; visible marker; no other message content changed.",
        "article_token_counts": "Standalone exact article tokens without special tokens, not additive estimates of sequence length.",
        "training_performed": False, "inference_performed": False,
    }
    # Success marker is written last, only after both exact on-disk audits pass.
    joint.write_json(output / "build_summary.json", summary)
    print(json.dumps({"output": str(output), "truncated_docids": summary["truncated_docids"], "number_over_4096": 0}, indent=2))


if __name__ == "__main__":
    main()
