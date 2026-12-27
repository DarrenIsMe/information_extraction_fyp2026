"""Run the existing LoRA trainer with strict R2-A auxiliary-target validation.

The shared trainer remains unchanged. This wrapper replaces only its in-process
assistant JSON validator so R2-A can supervise mention arrays and typed relation
objects instead of the standard seven-string FORCE target.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import train_lora_sft


AUX_KEYS = [
    "cause_mentions",
    "disease_mentions",
    "number_affected_mentions",
    "location_mentions",
    "relationships",
]
RELATION_SPECS = {
    "disease-cause": ("disease_mentions", "cause_mentions", "developed from"),
    "disease-number_affected": ("disease_mentions", "number_affected_mentions", "affected"),
    "cause-location": ("cause_mentions", "location_mentions", "occurred in"),
    "number_affected-location": ("number_affected_mentions", "location_mentions", "in"),
}


def validate_r2_aux_assistant_json(content: str) -> None:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"R2-A assistant content is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict) or list(parsed) != AUX_KEYS:
        actual = list(parsed) if isinstance(parsed, dict) else type(parsed).__name__
        raise ValueError(f"R2-A assistant schema mismatch: {actual}")

    for key in AUX_KEYS[:-1]:
        values = parsed[key]
        if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
            raise ValueError(f"R2-A {key} must be a list of strings")
        if len(values) != len(set(values)):
            raise ValueError(f"R2-A {key} contains duplicate strings")

    relationships = parsed["relationships"]
    if not isinstance(relationships, list):
        raise ValueError("R2-A relationships must be a list")
    for relation in relationships:
        validate_relationship(relation, parsed)


def validate_relationship(relation: Any, parsed: dict[str, Any]) -> None:
    if not isinstance(relation, dict) or list(relation) != ["type", "head", "tail"]:
        raise ValueError(f"Malformed R2-A relationship: {relation}")
    if not all(isinstance(relation[key], str) for key in relation):
        raise ValueError(f"R2-A relationship values must be strings: {relation}")

    relation_type = relation["type"]
    if relation_type not in RELATION_SPECS:
        raise ValueError(f"Unsupported R2-A relationship type: {relation_type}")
    head_key, tail_key, _ = RELATION_SPECS[relation_type]
    if relation["head"] not in parsed[head_key]:
        raise ValueError(f"R2-A relationship head is missing from {head_key}: {relation}")
    if relation["tail"] not in parsed[tail_key]:
        raise ValueError(f"R2-A relationship tail is missing from {tail_key}: {relation}")


def main() -> None:
    train_lora_sft.validate_assistant_json = validate_r2_aux_assistant_json
    train_lora_sft.main()


if __name__ == "__main__":
    main()
