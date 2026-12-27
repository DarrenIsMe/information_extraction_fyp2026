"""Score a complete seven-field prediction CSV against a labelled split."""

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.document_ids import read_document_csv, require_columns, validate_docids
from src.evaluate import EVAL_FIELDS, evaluate_predictions


def score(predictions, gold):
    """Apply strict input checks before calling the historical evaluator."""
    for name, frame in (("predictions", predictions), ("gold", gold)):
        require_columns(frame, ["docid"], name)
        validate_docids(frame["docid"], name)
    if set(predictions["docid"]) != set(gold["docid"]):
        raise ValueError("Predictions and gold must cover the same documents")
    require_columns(predictions, EVAL_FIELDS, "predictions")
    require_columns(gold, EVAL_FIELDS, "gold")

    result = evaluate_predictions(predictions, gold)
    f1 = result["per_field"].set_index("field")["exact_f1"]
    return {
        "task1_exact_f1": float(f1["food_safety_event"]),
        "task2_average_exact_f1": float(f1.loc[EVAL_FIELDS[1:]].mean()),
        **result["overall"],
        "per_field": result["per_field"].to_dict(orient="records"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="One prediction per document")
    parser.add_argument("--gold", type=Path, required=True, help="Labelled CSV with matching document IDs")
    args = parser.parse_args()
    try:
        frames = [read_document_csv(path) for path in (args.predictions, args.gold)]
        print(json.dumps(score(*frames), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
