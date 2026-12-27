"""Schema and identifier checks shared by the public CSV and workbook commands."""

import csv
from pathlib import Path

import pandas as pd

from src.data_loader import DEFAULT_PROCESSED_DIR, TEST_COLUMNS, TRAIN_VALID_COLUMNS


def read_document_csv(path):
    """Read strings literally, including 'NA', without guessing headers or an index."""
    # An over-wide first record can otherwise become an implicit pandas index,
    # moving a different column into docid. Count logical records, not lines.
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader, [])
            if not header:
                raise ValueError("Missing fields in document CSV")
            if len(set(header)) != len(header):
                raise ValueError("Duplicate column names in document CSV")
            rows = []
            for row in reader:
                if not row:
                    raise ValueError("Document CSV contains a missing or blank docid")
                if len(row) != len(header):
                    raise ValueError("Document CSV row width does not match the header")
                rows.append(row)
        except csv.Error:
            raise ValueError("Cannot parse document CSV records") from None
    return pd.DataFrame(rows, columns=header, dtype=str)


def require_columns(frame, required, source):
    """Report only known schema names, never the values or unexpected headers."""
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing fields in {source} ({', '.join(missing)})")
    if not frame.columns.is_unique:
        raise ValueError(f"Duplicate column names in {source}")


def validate_docids(ids, source):
    """Check IDs and their CSV representations without replacing the raw keys."""
    if isinstance(ids, pd.MultiIndex):
        raise ValueError(f"{source} requires a single document ID per row")
    if len(ids) == 0:
        problem = "empty input"
    elif ids.isna().any() or any(not str(value).strip() for value in ids):
        problem = "missing or blank docid"
    elif ids.duplicated().any():
        problem = "duplicate docid"
    elif len({str(value) for value in ids}) != len(ids):
        # A numeric 1 and text "1" are distinct in Excel but collide on export.
        problem = "duplicate docid after CSV export"
    else:
        return
    raise ValueError(f"{source} requires unique, populated document IDs ({problem})")


def read_prediction_split(split, processed_dir=None):
    """Check the complete requested split before sampling or loading a model."""
    names = {"train": "train.csv", "validation": "validation.csv", "test": "test_unlabelled.csv"}
    if split not in names:
        raise ValueError(f"Unsupported split: {split}")
    folder = DEFAULT_PROCESSED_DIR if processed_dir is None else Path(processed_dir)
    frame = read_document_csv(folder / names[split])
    columns = TEST_COLUMNS if split == "test" else TRAIN_VALID_COLUMNS
    require_columns(frame, columns, split)
    validate_docids(frame["docid"], split)
    return frame[columns].copy()


def read_checkpoint(path, required_fields, selected_docids=None):
    """Allow a partial checkpoint only for unique IDs from the current selection."""
    if not path.exists():
        return pd.DataFrame()
    frame = read_document_csv(path)
    require_columns(frame, ["docid", *required_fields], "resume CSV")
    validate_docids(frame["docid"], "resume CSV")
    if selected_docids is not None and not frame["docid"].isin(selected_docids).all():
        raise ValueError("Resume CSV contains document IDs outside the selected split or sample")
    return frame


def completed_rows(frame, completed_docids):
    """Keep complete pairs only. An interrupted write may leave one side ahead."""
    if not completed_docids:
        return []
    return frame.loc[frame["docid"].isin(completed_docids)].to_dict("records")


def order_by_docid(frame, selected_docids, required_fields):
    """Validate both ID sets before ordering outputs. Never discard a duplicate."""
    require_columns(frame, ["docid", *required_fields], "prediction output")
    validate_docids(frame["docid"], "prediction output")
    validate_docids(pd.Index(selected_docids), "selected split")
    if set(frame["docid"]) != set(selected_docids):
        raise ValueError("Prediction output and selected split have different document sets")
    return frame.set_index("docid").reindex(selected_docids).reset_index()
