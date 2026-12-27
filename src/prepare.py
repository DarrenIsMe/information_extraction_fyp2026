"""Prepare FORCE workbooks with the joins and missing values used in notebook 01."""

import argparse
from pathlib import Path
import sys
import warnings

import pandas as pd

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import LABEL_COLUMNS, TEST_COLUMNS, TRAIN_VALID_COLUMNS
from src.document_ids import require_columns, validate_docids


JOIN_KEYS = ["docid", "text"]


def _strip_headers(frame):
    return frame.rename(columns=lambda name: name.strip() if isinstance(name, str) else name)


def _read_sheet(book, sheet):
    # Validate the first row before pandas can rename a second docid to docid.1.
    header = pd.read_excel(
        book, sheet_name=sheet, header=None, nrows=1, dtype=object, keep_default_na=False,
    )
    if header.empty:
        raise ValueError(f"{sheet} is empty")
    names = [name.strip() if isinstance(name, str) else name for name in header.iloc[0]]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate column names in {sheet}")

    frame = _strip_headers(pd.read_excel(book, sheet_name=sheet))
    require_columns(frame, ["docid"], sheet)
    # Keep pandas' historical missing-value handling for the text and labels.
    # Read just the key again so text IDs such as "001" and "NA" survive Excel inference.
    keys = pd.read_excel(
        book, sheet_name=sheet, usecols=[frame.columns.get_loc("docid")],
        dtype=object, keep_default_na=False,
    )
    frame["docid"] = keys.iloc[:, 0]
    return frame


def _check_join_keys(events, extractions, split):
    """Detect expansion before constructing a potentially large Cartesian product."""
    repeated = []
    for frame in (events, extractions):
        keys = pd.MultiIndex.from_frame(frame[JOIN_KEYS])
        repeated.append(keys[keys.duplicated()])
    if len(repeated[0].intersection(repeated[1])):
        raise ValueError(f"{split} has duplicate join keys on both sheets causing many-to-many expansion")
    for sheet, keys, frame in zip(("subtask_1", "subtask_2"), repeated, (events, extractions)):
        if len(keys):
            raise ValueError(f"{split} {sheet} has duplicate join keys (docid, text)")
        validate_docids(frame["docid"], f"{split} {sheet}")


def merge_labelled(events, extractions, *, strict=False, split="Labelled data"):
    """Use the historical inner join and report losses without exposing any article."""
    events = _strip_headers(events)
    extractions = _strip_headers(extractions)
    require_columns(events, [*JOIN_KEYS, "Subtask1_Label"], f"{split} subtask_1")
    require_columns(extractions, [*JOIN_KEYS, *LABEL_COLUMNS[1:]], f"{split} subtask_2")
    _check_join_keys(events, extractions, split)

    events = events.rename(columns={"Subtask1_Label": "food_safety_event"})
    joined = events.merge(extractions, on=JOIN_KEYS, how="inner", validate="one_to_one")
    if len(joined) != len(events) or len(joined) != len(extractions):
        # With unique IDs, every common ID lost in the join has different text.
        shared_ids = events["docid"].isin(extractions["docid"]).sum()
        message = (
            f"{split} row count changed from {len(events)} event and {len(extractions)} "
            f"extraction rows to {len(joined)} joined rows. "
            f"Unmatched event records = {len(events) - len(joined)}, "
            f"unmatched extraction records = {len(extractions) - len(joined)}, "
            f"text mismatches for shared IDs = {shared_ids - len(joined)}. "
            "Check that both sheets use the same release and exact article text."
        )
        if strict or joined.empty:
            raise ValueError(message)
        warnings.warn(message, stacklevel=2)
    return joined[TRAIN_VALID_COLUMNS].fillna("N/A")


def prepare(raw_dir, output_dir, *, strict=False):
    """Write all three files to a local directory without replacing earlier exports."""
    names = {"Train": "train.csv", "Validation": "validation.csv", "Test": "test_unlabelled.csv"}
    outputs = {}
    for split, name in names.items():
        source = raw_dir / f"SMM4H-2025-Task5-{split}.xlsx"
        target = output_dir / name
        if target.exists():
            raise FileExistsError(f"{name} already exists. Choose a fresh output directory.")
        if not source.is_file():
            raise FileNotFoundError(f"Missing {source.name}. See data/README.md.")
        with pd.ExcelFile(source) as book:
            if split == "Test":
                frame = _read_sheet(book, "Sheet1")
                require_columns(frame, TEST_COLUMNS, "Test Sheet1")
                validate_docids(frame["docid"], "Test Sheet1")
                outputs[target] = frame[TEST_COLUMNS].fillna("N/A")
            else:
                events = _read_sheet(book, "subtask_1")
                extractions = _read_sheet(book, "subtask_2")
                outputs[target] = merge_labelled(events, extractions, strict=strict, split=split)

    output_dir.mkdir(parents=True, exist_ok=True)
    for path, frame in outputs.items():
        frame.to_csv(path, mode="x", index=False)
        print(f"{path.name}  {len(frame)} articles")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory of authorised FORCE files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Private directory for processed CSVs")
    parser.add_argument("--strict", action="store_true", help="Reject partial joins instead of warning")
    args = parser.parse_args()
    try:
        prepare(args.raw_dir, args.output_dir, strict=args.strict)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
