"""Save Task 1, Task 2, and seven-field summaries from an evaluation CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


FIELDS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]
TASK2_FIELDS = FIELDS[1:]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation_csv", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluation = pd.read_csv(args.evaluation_csv)
    if evaluation["field"].tolist() != FIELDS:
        raise RuntimeError(
            f"Expected the seven ordered FORCE fields, found {evaluation['field'].tolist()}"
        )
    by_field = evaluation.set_index("field")
    summary = {
        "task1_food_safety_event_exact_f1": float(
            by_field.loc["food_safety_event", "exact_f1"]
        ),
        "task2_six_field_average_exact_f1": float(
            by_field.loc[TASK2_FIELDS, "exact_f1"].mean()
        ),
        "seven_field_average_exact_f1": float(evaluation["exact_f1"].mean()),
        "task2_six_field_average_token_f1": float(
            by_field.loc[TASK2_FIELDS, "token_f1"].mean()
        ),
        "seven_field_average_token_f1": float(evaluation["token_f1"].mean()),
        "task2_six_field_average_jaccard_similarity": float(
            by_field.loc[TASK2_FIELDS, "jaccard_similarity"].mean()
        ),
        "seven_field_average_jaccard_similarity": float(
            evaluation["jaccard_similarity"].mean()
        ),
        "per_field_exact_f1": {
            field: float(by_field.loc[field, "exact_f1"]) for field in FIELDS
        },
    }
    output_json = Path(args.output_json)
    output_csv = Path(args.output_csv)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([{key: value for key, value in summary.items() if not isinstance(value, dict)}]).to_csv(
        output_csv,
        index=False,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
