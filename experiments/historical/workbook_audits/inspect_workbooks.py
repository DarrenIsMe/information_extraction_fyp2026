import json
import math
import re
from pathlib import Path

import pandas as pd


FILES = {
    "training": Path("data/raw/Training_Dataset_ver3.xlsx"),
    "manual": Path("data/raw/Manual_Training_Dataset.xlsx"),
}


def clean_scalar(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        value = value.item()
    text = str(value)
    return text if len(text) <= 240 else text[:237] + "..."


def likely_categorical(series):
    nonnull = series.dropna()
    if nonnull.empty:
        return True
    nunique = nonnull.astype(str).nunique()
    return nunique <= min(100, max(20, len(nonnull) * 0.2))


def inspect_sheet(df):
    columns = []
    for col in df.columns:
        s = df[col]
        nonnull = s.dropna()
        texts = nonnull.astype(str)
        entry = {
            "name": str(col),
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "nonmissing": int(s.notna().sum()),
            "unique_nonmissing": int(texts.nunique()),
            "avg_text_length": round(float(texts.str.len().mean()), 2) if len(texts) else None,
            "max_text_length": int(texts.str.len().max()) if len(texts) else None,
            "leading_trailing_whitespace": int(texts.str.match(r"^\s|.*\s$").sum()) if len(texts) else 0,
        }
        if likely_categorical(s):
            vc = texts.value_counts(dropna=False).head(100)
            entry["value_counts"] = {clean_scalar(k): int(v) for k, v in vc.items()}
        columns.append(entry)

    short_df = df.copy()
    samples = []
    if len(short_df):
        indices = sorted(set([0, len(short_df) // 2, len(short_df) - 1]))
        for idx in indices:
            samples.append({str(k): clean_scalar(v) for k, v in short_df.iloc[idx].items()})

    normalized = df.copy()
    for col in normalized.columns:
        normalized[col] = normalized[col].map(lambda x: "<NA>" if pd.isna(x) else str(x).strip())

    sentinel_counts = {}
    sentinel_re = re.compile(r"^(?:n/?a|none|null|unknown|nil|-)$", re.I)
    for col in df.columns:
        vals = df[col].dropna().astype(str).str.strip()
        matches = vals[vals.str.match(sentinel_re)]
        if len(matches):
            sentinel_counts[str(col)] = matches.str.lower().value_counts().to_dict()

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "duplicate_rows_exact": int(df.duplicated().sum()),
        "duplicate_rows_normalized": int(normalized.duplicated().sum()),
        "sentinel_missing_formats": sentinel_counts,
        "column_profiles": columns,
        "samples": samples,
    }


def main():
    out = {}
    for name, path in FILES.items():
        excel = pd.ExcelFile(path)
        out[name] = {"path": str(path), "sheet_names": excel.sheet_names, "sheets": {}}
        for sheet in excel.sheet_names:
            df = pd.read_excel(path, sheet_name=sheet)
            out[name]["sheets"][sheet] = inspect_sheet(df)
    output = Path("work/workbook_profile.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
