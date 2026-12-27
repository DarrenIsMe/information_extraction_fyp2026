"""Combine three candidate CSV files with the historical field-level vote."""
import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_llama_qwen_mistral_majority_vote import choose_majority_value
from src.document_ids import read_document_csv, require_columns, validate_docids
from src.evaluate import EVAL_FIELDS


def indexed(path):
    frame = read_document_csv(path)
    require_columns(frame, ["docid", *EVAL_FIELDS], "prediction CSV")
    validate_docids(frame["docid"], "prediction CSV")
    return frame.set_index("docid")


def combine(llama, qwen, mistral):
    """Vote on frames indexed by document ID, including direct Python inputs."""
    for model, frame in (("Llama", llama), ("Qwen", qwen), ("Mistral", mistral)):
        require_columns(frame, EVAL_FIELDS, model)
        if "docid" in frame.columns or (
            isinstance(frame.index, pd.RangeIndex) and frame.index.name != "docid"
        ):
            raise ValueError(f"Index {model} predictions by docid before combining")
        validate_docids(frame.index, model)
    if set(llama.index) != set(qwen.index) or set(llama.index) != set(mistral.index):
        raise ValueError("The model prediction files have different document sets")
    rows = []
    for docid in llama.index:
        row = {"docid": docid}
        for field in EVAL_FIELDS:
            choice = choose_majority_value(llama.at[docid, field], qwen.at[docid, field], mistral.at[docid, field])
            row[field] = choice["selected_value"]
        rows.append(row)
    return pd.DataFrame(rows, columns=["docid", *EVAL_FIELDS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("llama", "qwen", "mistral", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Choose a new output file outside the extracted project.")
    try:
        result = combine(indexed(args.llama), indexed(args.qwen), indexed(args.mistral))
    except ValueError as exc:
        parser.error(str(exc))
    with output.open("x", encoding="utf-8", newline="") as handle:
        result.to_csv(handle, index=False)
    print(f"Saved {len(result)} voted records")


if __name__ == "__main__":
    main()
