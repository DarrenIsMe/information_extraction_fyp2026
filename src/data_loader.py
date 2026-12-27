"""
Data loading utilities for the FORCE / SMM4H 2025 Task 5 dataset.

This file loads the processed CSV files created by notebooks/01_data_exploration.ipynb.
It does not read from or modify data/raw/force_2025/.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import pandas as pd


# This assumes this file is located at: project_root/src/data_loader.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Default folder containing processed CSV files
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "force_2025"


LABEL_COLUMNS = [
    "food_safety_event",
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]


TRAIN_VALID_COLUMNS = [
    "docid",
    "text",
] + LABEL_COLUMNS


TEST_COLUMNS = [
    "docid",
    "text",
]


def _check_file_exists(file_path: Path) -> None:
    """
    Check whether a required file exists.

    We raise a clear error message instead of letting pandas fail later.
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing file: {file_path}\n"
            "Please run notebooks/01_data_exploration.ipynb first."
        )


def _check_columns(df: pd.DataFrame, expected_columns: list[str], file_name: str) -> None:
    """
    Check whether a dataframe contains all required columns.
    """
    missing_columns = [col for col in expected_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"{file_name} is missing columns: {missing_columns}\n"
            f"Expected columns: {expected_columns}\n"
            f"Actual columns: {list(df.columns)}"
        )


def load_processed_data(
    processed_dir: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load processed train, validation, and test data.

    Args:
        processed_dir:
            Optional path to the processed FORCE folder.
            If not given, it uses data/processed/force_2025/.

    Returns:
        train: labelled training dataframe
        valid: labelled validation dataframe
        test: unlabelled test dataframe
    """
    if processed_dir is None:
        processed_dir = DEFAULT_PROCESSED_DIR
    else:
        processed_dir = Path(processed_dir)

    train_path = processed_dir / "train.csv"
    valid_path = processed_dir / "validation.csv"
    test_path = processed_dir / "test_unlabelled.csv"

    # 1. Make sure the files exist
    _check_file_exists(train_path)
    _check_file_exists(valid_path)
    _check_file_exists(test_path)

    # 2. Load CSV files
    # dtype=str keeps every column as text, which is safer for extraction labels.
    # keep_default_na=False prevents empty cells from becoming NaN.
    train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    valid = pd.read_csv(valid_path, dtype=str, keep_default_na=False)
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False)

    # 3. Check expected columns
    _check_columns(train, TRAIN_VALID_COLUMNS, "train.csv")
    _check_columns(valid, TRAIN_VALID_COLUMNS, "validation.csv")
    _check_columns(test, TEST_COLUMNS, "test_unlabelled.csv")

    # 4. Return columns in a fixed order
    train = train[TRAIN_VALID_COLUMNS].copy()
    valid = valid[TRAIN_VALID_COLUMNS].copy()
    test = test[TEST_COLUMNS].copy()

    return train, valid, test


if __name__ == "__main__":
    train_df, valid_df, test_df = load_processed_data()

    print("Processed FORCE data loaded successfully.")
    print(f"Train shape:      {train_df.shape}")
    print(f"Validation shape: {valid_df.shape}")
    print(f"Test shape:       {test_df.shape}")