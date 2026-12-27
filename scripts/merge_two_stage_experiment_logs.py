from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
TWO_STAGE_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "two_stage_extraction"
MASTER_LOG_PATH = TWO_STAGE_OUTPUT_ROOT / "experiment_log.csv"

if __name__ == "__main__":
    log_files = []

    # Include the master log if it already exists.
    if MASTER_LOG_PATH.exists():
        log_files.append(MASTER_LOG_PATH)

    # Include any per-version experiment log files.
    version_log_paths = sorted(TWO_STAGE_OUTPUT_ROOT.glob("*/experiment_log.csv"))
    log_files.extend(path for path in version_log_paths if path not in log_files)

    print(f"Found {len(log_files)} log file(s) to merge.")

    if not log_files:
        print("No two-stage experiment log files found.")
        raise SystemExit(1)

    dataframes = []
    for path in log_files:
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            df["_source_file"] = str(path)
            dataframes.append(df)
            print(f"Loaded {len(df)} rows from {path}")
        except Exception as exc:
            print(f"Warning: Failed to load {path}: {exc}")

    if not dataframes:
        print("No valid log data could be loaded.")
        raise SystemExit(1)

    merged_df = pd.concat(dataframes, ignore_index=True, sort=False)

    if "timestamp" in merged_df.columns:
        merged_df["_timestamp_parsed"] = pd.to_datetime(
            merged_df["timestamp"], errors="coerce", utc=True
        )
        merged_df = merged_df.sort_values([
            "run_name", "_timestamp_parsed"
        ], ascending=[True, False], na_position="last")
        deduped_df = merged_df.drop_duplicates(subset=["run_name"], keep="first")
        deduped_df = deduped_df.drop(columns=["_timestamp_parsed"])
    else:
        deduped_df = merged_df.drop_duplicates(subset=["run_name"], keep="last")

    if "timestamp" in deduped_df.columns:
        deduped_df = deduped_df.sort_values(
            by=["timestamp"], ascending=True, na_position="last"
        )

    deduped_df.to_csv(MASTER_LOG_PATH, index=False, encoding="utf-8")

    print(f"Merged {len(dataframes)} file(s) into {len(merged_df)} total rows.")
    print(f"Deduplicated to {len(deduped_df)} unique run_name rows.")
    print(f"Master two-stage experiment log saved to: {MASTER_LOG_PATH}")
