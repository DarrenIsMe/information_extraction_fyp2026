import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd


ROOT = Path(".")
NEW = ROOT / "data/raw/Training_Dataset_ver3.xlsx"
MANUAL = ROOT / "data/raw/Manual_Training_Dataset.xlsx"
PROCESSED = {
    "train": ROOT / "data/processed/force_2025/train.csv",
    "validation": ROOT / "data/processed/force_2025/validation.csv",
    "test": ROOT / "data/processed/force_2025/test_unlabelled.csv",
}
RAW = {
    "raw_train": ROOT / "data/raw/force_2025/SMM4H-2025-Task5-Train.xlsx",
    "raw_validation": ROOT / "data/raw/force_2025/SMM4H-2025-Task5-Validation.xlsx",
    "raw_test": ROOT / "data/raw/force_2025/SMM4H-2025-Task5-Test.xlsx",
}
SFT = {
    "v2_train_ids": ROOT / "data/sft/direct_json_v2/splits/sft_train_docids.csv",
    "v2_dev_ids": ROOT / "data/sft/direct_json_v2/splits/sft_dev_docids.csv",
    "v2_train_chat": ROOT / "data/sft/direct_json_v2/train_chat.jsonl",
    "v2_dev_chat": ROOT / "data/sft/direct_json_v2/dev_chat.jsonl",
    "v1_train_ids": ROOT / "data/sft/direct_json_v1/splits/sft_train_docids.csv",
    "v1_dev_ids": ROOT / "data/sft/direct_json_v1/splits/sft_dev_docids.csv",
    "stage2_chat": ROOT / "data/sft/stage2_targeted_v1/stage2_train_chat.jsonl",
}
LABELS = [
    "food_safety_event", "organization", "product", "cause", "disease",
    "number_of_people_affected", "location",
]


def sid(value):
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") and text[:-2].isdigit() else text


def base_text(value):
    return "" if pd.isna(value) else str(value)


def ws(value):
    return re.sub(r"\s+", " ", base_text(value)).strip()


def html_unicode(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", html.unescape(base_text(value)))).strip()


def quotes(value):
    text = html_unicode(value)
    text = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "`": "'"}))
    return re.sub(r'''["']''', "'", text)


def label_norm(value):
    text = html_unicode(value).casefold()
    return "" if text in {"", "n/a", "na", "none", "null", "nan"} else text


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def article_from_chat(row):
    user = next(m["content"] for m in row["messages"] if m["role"] == "user")
    marker = 'Article:\n"""'
    return user.split(marker, 1)[1].rsplit('"""', 1)[0]


def assistant_labels(row):
    assistant = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
    return json.loads(assistant)


def frame_profile(path, excel=False):
    if excel:
        book = pd.ExcelFile(path)
        frames = {s: pd.read_excel(path, sheet_name=s, dtype=str) for s in book.sheet_names}
    else:
        frames = {"CSV": pd.read_csv(path, dtype=str, keep_default_na=False)}
    sheets = {}
    for name, df in frames.items():
        id_col = next((c for c in df.columns if str(c).casefold() in {"docid", "document_id", "id"}), None)
        text_col = next((c for c in df.columns if str(c).casefold() in {"text", "article", "content", "article_text"}), None)
        sheets[name] = {
            "rows": len(df), "columns": list(df.columns), "id_column": id_col,
            "text_column": text_col,
            "label_columns": [c for c in df.columns if c not in {id_col, text_col}],
            "unique_ids": int(df[id_col].map(sid).nunique()) if id_col else None,
            "duplicate_id_rows": int(df[id_col].map(sid).duplicated(keep=False).sum()) if id_col else None,
        }
    return sheets


def compare_split(new, other, split_name):
    a, b = new.copy(), other.copy()
    a["_id"] = a["docid"].map(sid)
    b["_id"] = b["docid"].map(sid)
    aids, bids = set(a["_id"]), set(b["_id"])
    merged = a.merge(b, on="_id", suffixes=("_new", "_existing"))
    text_counts = Counter()
    for r in merged.itertuples():
        x, y = getattr(r, "text_new"), getattr(r, "text_existing")
        if base_text(x) == base_text(y): text_counts["exact"] += 1
        elif ws(x) == ws(y): text_counts["whitespace_only"] += 1
        elif html_unicode(x) == html_unicode(y): text_counts["html_unicode"] += 1
        elif quotes(x) == quotes(y): text_counts["quote_normalized"] += 1
        else: text_counts["material_or_other"] += 1

    label_diffs = {}
    if split_name != "test":
        for old_field in LABELS:
            new_field = "event_type" if old_field == "food_safety_event" else old_field
            new_col = f"{new_field}_new" if f"{new_field}_new" in merged.columns else new_field
            old_col = f"{old_field}_existing" if f"{old_field}_existing" in merged.columns else old_field
            changed = merged[new_col].map(label_norm) != merged[old_col].map(label_norm)
            label_diffs[old_field] = {
                "changed": int(changed.sum()),
                "examples": [
                    {
                        "docid": row["_id"],
                        "new": base_text(row[new_col]),
                        "existing": base_text(row[old_col]),
                    }
                    for _, row in merged[changed].head(5).iterrows()
                ],
            }
    return {
        "existing_rows": len(b), "existing_unique_ids": len(bids), "new_rows": len(a),
        "matching_docids": len(aids & bids),
        "percent_existing_overlap": round(100 * len(aids & bids) / len(bids), 4) if bids else None,
        "existing_only": len(bids - aids), "new_only": len(aids - bids),
        "existing_duplicate_id_rows": int(b["_id"].duplicated(keep=False).sum()),
        "new_duplicate_id_rows": int(a["_id"].duplicated(keep=False).sum()),
        "text_categories": dict(text_counts), "label_differences": label_diffs,
    }


def main():
    new = pd.read_excel(NEW, dtype=str)
    manual = pd.read_excel(MANUAL, dtype=str)
    result = {"schemas": {}, "overlaps": {}, "sft": {}}
    for name, path in PROCESSED.items():
        result["schemas"][name] = frame_profile(path)
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        result["overlaps"][name] = compare_split(new, df, name)

    # Cross-ID duplicate-content check to catch leakage hidden by different docids.
    result["cross_split_content_overlap"] = {}
    new_text_to_ids = {}
    for row in new.itertuples():
        new_text_to_ids.setdefault(quotes(row.text), []).append(sid(row.docid))
    for name in ["validation", "test"]:
        df = pd.read_csv(PROCESSED[name], dtype=str, keep_default_na=False)
        matches = []
        for row in df.itertuples():
            key = quotes(row.text)
            if key in new_text_to_ids:
                matches.append({"existing_docid": sid(row.docid), "new_docids": new_text_to_ids[key]})
        result["cross_split_content_overlap"][name] = {"normalized_text_matches": len(matches), "matches": matches}

    # Detail the revised event labels and residual article edits within FORCE train.
    old_train = pd.read_csv(PROCESSED["train"], dtype=str, keep_default_na=False)
    event_merge = new.merge(old_train, on="docid", suffixes=("_new", "_old"))
    transition = Counter(zip(event_merge["food_safety_event"], event_merge["event_type"]))
    changed_ids = set(event_merge.loc[event_merge["food_safety_event"] != event_merge["event_type"], "docid"].map(sid))
    result["event_revision"] = {
        "transition_matrix": {f"{a} -> {b}": n for (a, b), n in transition.items()},
        "changed_rows": len(changed_ids),
        "changed_rows_in_manual_subset": len(changed_ids & set(manual["docid"].map(sid))),
    }
    residual_ratios = []
    strong_equal = 0
    for row in event_merge.itertuples():
        a, b = quotes(row.text_new), quotes(row.text_old)
        if a == b:
            strong_equal += 1
        else:
            residual_ratios.append(SequenceMatcher(None, a, b).ratio())
    result["train_text_revision"] = {
        "equal_after_html_unicode_whitespace_quote_normalization": strong_equal,
        "residual_minor_differences": len(residual_ratios),
        "minimum_similarity_among_residuals": round(min(residual_ratios), 6) if residual_ratios else None,
        "median_similarity_among_residuals": round(float(pd.Series(residual_ratios).median()), 6) if residual_ratios else None,
    }
    for name, path in RAW.items():
        result["schemas"][name] = frame_profile(path, excel=True)

    new_ids, manual_ids = set(new["docid"].map(sid)), set(manual["docid"].map(sid))
    train_ids = set(pd.read_csv(SFT["v2_train_ids"], dtype=str)["docid"].map(sid))
    dev_ids = set(pd.read_csv(SFT["v2_dev_ids"], dtype=str)["docid"].map(sid))
    v1_train = set(pd.read_csv(SFT["v1_train_ids"], dtype=str)["docid"].map(sid))
    v1_dev = set(pd.read_csv(SFT["v1_dev_ids"], dtype=str)["docid"].map(sid))
    train_chat, dev_chat = read_jsonl(SFT["v2_train_chat"]), read_jsonl(SFT["v2_dev_chat"])
    train_chat_ids = [sid(r["docid"]) for r in train_chat]
    dev_chat_ids = [sid(r["docid"]) for r in dev_chat]

    result["sft"]["direct_json_v2"] = {
        "train_rows": len(train_chat), "train_unique_docids": len(set(train_chat_ids)),
        "train_duplicate_docid_rows": len(train_chat_ids) - len(set(train_chat_ids)),
        "train_ids_match_split_csv": set(train_chat_ids) == train_ids,
        "dev_rows": len(dev_chat), "dev_unique_docids": len(set(dev_chat_ids)),
        "dev_duplicate_docid_rows": len(dev_chat_ids) - len(set(dev_chat_ids)),
        "dev_ids_match_split_csv": set(dev_chat_ids) == dev_ids,
        "train_dev_overlap": len(set(train_chat_ids) & set(dev_chat_ids)),
        "train_overlap_new": len(train_ids & new_ids), "train_overlap_manual": len(train_ids & manual_ids),
        "dev_overlap_new": len(dev_ids & new_ids), "dev_overlap_manual": len(dev_ids & manual_ids),
        "combined_unique_docids": len(train_ids | dev_ids),
        "combined_equals_processed_train": (train_ids | dev_ids) == set(pd.read_csv(PROCESSED["train"], dtype=str)["docid"].map(sid)),
    }
    result["sft"]["direct_json_v1_split_identity"] = {
        "train_same_as_v2": v1_train == train_ids, "dev_same_as_v2": v1_dev == dev_ids,
        "v1_train_count": len(v1_train), "v1_dev_count": len(v1_dev),
    }

    # Verify that JSONL contents correspond to the processed train labels/text.
    processed_train = pd.read_csv(PROCESSED["train"], dtype=str, keep_default_na=False).set_index("docid")
    chat_text_mismatches = 0
    chat_label_mismatches = Counter()
    for row in train_chat + dev_chat:
        docid = sid(row["docid"])
        source = processed_train.loc[docid]
        if quotes(article_from_chat(row)) != quotes(source["text"]):
            chat_text_mismatches += 1
        labels = assistant_labels(row)
        for field in LABELS:
            if label_norm(labels[field]) != label_norm(source[field]):
                chat_label_mismatches[field] += 1
    result["sft"]["chat_source_validation"] = {
        "rows_checked": len(train_chat) + len(dev_chat),
        "text_mismatches_after_normalization": chat_text_mismatches,
        "label_mismatches": dict(chat_label_mismatches),
    }

    # Stage 2 has corrupted sequential docids, so identify records by message content hashes.
    stage2 = read_jsonl(SFT["stage2_chat"])
    def content_hash(row):
        payload = json.dumps(row["messages"], sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    direct_hashes = Counter(content_hash(r) for r in train_chat)
    stage2_hashes = Counter(content_hash(r) for r in stage2)
    stage2_ids = [sid(r["docid"]) for r in stage2]
    result["sft"]["stage2_targeted_v1"] = {
        "rows": len(stage2), "reported_unique_docids": len(set(stage2_ids)),
        "reported_id_min": min(map(int, stage2_ids)), "reported_id_max": max(map(int, stage2_ids)),
        "message_content_multiset_equals_direct_v2_train": stage2_hashes == direct_hashes,
        "message_content_overlap_rows": sum((stage2_hashes & direct_hashes).values()),
        "actual_source_unique_docids": len(train_ids),
        "actual_source_overlap_new": len(train_ids & new_ids),
        "actual_source_overlap_manual": len(train_ids & manual_ids),
    }

    out = Path("work/force_overlap_audit.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    main()
