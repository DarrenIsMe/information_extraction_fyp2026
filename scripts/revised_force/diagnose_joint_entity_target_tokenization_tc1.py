"""Observe actual TC1 SFTTrainer preprocessing on five v1 long rows + a control.

CPU/tokenizer-only: imports installed TRL but never initializes a model/trainer,
loads weights, takes gradients, runs inference, installs packages or submits jobs.
No dataset is changed. The diagnostic certificate gates length_safe_v2 creation.
"""

from __future__ import annotations

import os
import argparse
import difflib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.revised_force import joint_entity_target_common as joint

LONG_DOCIDS = [os.environ["FORCE_CASE_001"], os.environ["FORCE_CASE_002"], os.environ["FORCE_CASE_003"], os.environ["FORCE_CASE_004"], os.environ["FORCE_CASE_005"]]


def compare_ids(tokenizer: Any, chat: list[int], trainer: list[int]) -> dict[str, Any]:
    specials = set(tokenizer.all_special_ids)
    changes = []
    for kind, a0, a1, b0, b1 in difflib.SequenceMatcher(a=chat, b=trainer, autojunk=False).get_opcodes():
        if kind == "equal":
            continue
        removed, added = chat[a0:a1], trainer[b0:b1]
        changes.append({"operation": kind, "chat_span": [a0, a1], "trainer_span": [b0, b1],
                        "removed_ids": removed, "added_ids": added,
                        "removed_tokens": tokenizer.convert_ids_to_tokens(removed),
                        "added_tokens": tokenizer.convert_ids_to_tokens(added),
                        "special_tokens_only": all(token in specials for token in removed + added)})
    def counts(ids: list[int]) -> dict[str, int]:
        return {str(tokenizer.convert_ids_to_tokens(token)): count for token, count in Counter(ids).items() if token in specials}

    def special_positions(ids: list[int]) -> list[dict[str, Any]]:
        return [{"position": position, "id": token, "token": tokenizer.convert_ids_to_tokens(token),
                 "is_bos": token == getattr(tokenizer, "bos_token_id", None),
                 "is_eos": token == getattr(tokenizer, "eos_token_id", None)}
                for position, token in enumerate(ids) if token in specials]

    chat_specials, trainer_specials = special_positions(chat), special_positions(trainer)
    only_special_edits = all(change["special_tokens_only"] for change in changes)
    if not changes:
        explanation = "Identical IDs: no extra BOS/EOS/special token and no length difference."
    elif only_special_edits:
        explanation = "All differences are special-token edits; exact IDs/tokens and insertion/deletion positions are recorded below."
    else:
        explanation = "Special-token edits do not fully explain the difference; manual inspection required."
    return {"delta_B_minus_A": len(trainer) - len(chat), "edits": changes,
            "difference_explained_by_special_tokens": only_special_edits,
            "special_token_explanation": explanation,
            "chat_special_token_counts": counts(chat), "trainer_special_token_counts": counts(trainer),
            "chat_first_ids": chat[:12], "trainer_first_ids": trainer[:12],
            "chat_last_ids": chat[-12:], "trainer_last_ids": trainer[-12:],
            "chat_first_tokens": tokenizer.convert_ids_to_tokens(chat[:12]),
            "trainer_first_tokens": tokenizer.convert_ids_to_tokens(trainer[:12]),
            "chat_last_tokens": tokenizer.convert_ids_to_tokens(chat[-12:]),
            "trainer_last_tokens": tokenizer.convert_ids_to_tokens(trainer[-12:]),
            "chat_first_special_tokens": chat_specials[:12], "chat_last_special_tokens": chat_specials[-12:],
            "trainer_first_special_tokens": trainer_specials[:12], "trainer_last_special_tokens": trainer_specials[-12:]}


def diagnostic_destination(output: Path) -> Path:
    output = output.resolve()
    joint.require(not output.exists(), f"Diagnostic already exists; preserve it and use a fresh --output-dir: {output}")
    return output / "diagnosis.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=joint.DIAGNOSTIC.parent,
                        help="Fresh diagnostic directory; never overwrites a previous failed/successful report. Does not change the finalizer's certificate path.")
    args = parser.parse_args()
    diagnosis_path = diagnostic_destination(args.output_dir)
    output = diagnosis_path.parent
    original = joint.verify_uncapped_lineage()
    previous = joint.read_splits(joint.DATA / "length_safe")
    v1_build = joint.strict_json((joint.DATA / "length_safe/build_summary.json").read_text(encoding="utf-8"))
    joint.require(v1_build["output_sha256"] == joint.dataset_hashes(joint.DATA / "length_safe"), "v1 build hashes changed")
    by_id = {str(row["docid"]): (split, row) for split, records in previous.items() for row in records}
    original_ids = {str(row["docid"]): row for records in original.values() for row in records}
    control = next(str(row["docid"]) for row in previous["train"] if str(row["docid"]) not in LONG_DOCIDS and row == original_ids[str(row["docid"])])
    selected = [by_id[docid][1] for docid in [*LONG_DOCIDS, control]]
    tokenizer = joint.load_tokenizer()
    joint.require(v1_build["tokenizer_fingerprint"] == joint.tokenizer_fingerprint(tokenizer), "Tokenizer changed since v1 audit; investigate drift before changing data")
    try:
        contract, actual, sources = joint.probe_completion_tokenization(tokenizer, selected)
    except Exception as exc:
        # Preserve evidence of an unsupported runtime instead of suggesting an
        # environment upgrade or manufacturing token counts.
        import inspect
        from trl import SFTTrainer
        sources = {name: inspect.getsource(getattr(SFTTrainer, name)) for name in
                   ("__init__", "_prepare_dataset", "_prepare_non_packed_dataloader") if hasattr(SFTTrainer, name)}
        joint.write_json(diagnosis_path, {
            "status": "needs_manual_review_do_not_build", "dataset_changed": False,
            "error": f"{type(exc).__name__}: {exc}", "installed_source": sources,
        })
        raise RuntimeError(f"Runtime probe failed. Inspect/transfer {diagnosis_path}; data is unchanged.") from exc
    details, table = [], []
    for row, trainer_ids in zip(selected, actual):
        chat_ids = joint.rendered_ids(tokenizer, row)
        rendered = joint.locked.format_messages(row["messages"], tokenizer)
        no_special_ids = tokenizer(rendered, add_special_tokens=False, truncation=False, padding=False)["input_ids"]
        difference = compare_ids(tokenizer, chat_ids, trainer_ids)
        docid = str(row["docid"])
        values = {"docid": docid, "split": by_id[docid][0], "control": docid == control,
                  "A_chat_template_tokens": len(chat_ids), "B_actual_trainer_tokens": len(trainer_ids),
                  "text_without_added_special_tokens": len(no_special_ids),
                  "actual_add_special_tokens": contract["tokenizer_kwargs"]["add_special_tokens"],
                  "delta_B_minus_A": difference["delta_B_minus_A"]}
        table.append(values)
        details.append({**values, **difference, "chat_equals_text_without_added_special_tokens": chat_ids == no_special_ids})
        print(json.dumps(values), flush=True)
    explained = all(item["difference_explained_by_special_tokens"] and item["chat_equals_text_without_added_special_tokens"] for item in details)
    report = {
        "status": "verified" if explained else "needs_manual_review_do_not_build",
        "dataset_changed": False, "model_loaded": False, "training_performed": False,
        "contract": contract, "tokenizer_fingerprint": joint.tokenizer_fingerprint(tokenizer),
        "input_sha256": joint.dataset_hashes(joint.DATA / "length_safe"),
        "uncapped_sha256": joint.dataset_hashes(joint.DATA / "uncapped"),
        "v1_build_summary_sha256": joint.sha256_file(joint.DATA / "length_safe/build_summary.json"),
        "failed_jobs": [63578, 63580], "control_docid": control, "records": details,
        "explanation": "Exact added/removed special-token IDs and positions are recorded per row; no constant token delta or safety margin is assumed.",
        "tokenizer_special_tokens_map": tokenizer.special_tokens_map,
        "tokenizer_backend_post_processor": json.loads(tokenizer.backend_tokenizer.to_str()).get("post_processor"),
        "installed_source": sources,
    }
    joint.write_csv(output / "tokenization_comparison.csv", table, list(table[0]))
    joint.write_json(diagnosis_path, report)
    joint.require(explained, "Difference is not fully explained by special-token handling; inspect diagnosis.json before any data changes")
    print(f"Verified actual TRL call and shared RAW helper. Wrote {diagnosis_path}")


if __name__ == "__main__":
    main()
