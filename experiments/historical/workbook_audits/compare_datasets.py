import json
import html
import re
import unicodedata
from difflib import SequenceMatcher
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


FULL_PATH = Path("data/raw/Training_Dataset_ver3.xlsx")
MANUAL_PATH = Path("data/raw/Manual_Training_Dataset.xlsx")
FIELDS = [
    "event_type", "organization", "product", "cause", "disease",
    "number_of_people_affected", "location",
]


def missing(value):
    return pd.isna(value) or str(value).strip() == ""


def norm(value):
    if missing(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def norm_loose(value):
    return norm(value).casefold()


def norm_article(value):
    text = html.unescape(str(value) if not missing(value) else "")
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def norm_article_quote_agnostic(value):
    text = norm_article(value)
    return re.sub(r'''["']''', "'", text)


def canonical_jsonish(value):
    if isinstance(value, dict):
        return {k: canonical_jsonish(v) for k, v in value.items()}
    if isinstance(value, list):
        return [canonical_jsonish(v) for v in value]
    if isinstance(value, str):
        return norm_article(value)
    return value


def short(value, n=180):
    text = norm(value)
    return text if len(text) <= n else text[: n - 3] + "..."


def parse_payload(value):
    result = {"ok": False, "tags": [], "reasoning": {}, "entities": None, "relationships": None, "event": None}
    try:
        root = ET.fromstring(str(value))
        result["ok"] = True
        result["tags"] = [elem.tag for elem in root.iter()]
        for section in ["NER", "RE", "ED"]:
            node = root.find(section)
            if node is not None:
                reasoning = node.find("reasoning")
                if reasoning is not None and reasoning.text is not None:
                    result["reasoning"][section] = reasoning.text
        for tag, key in [("NER/entities", "entities"), ("RE/relationships", "relationships"), ("ED/event", "event")]:
            node = root.find(tag)
            if node is not None and node.text:
                try:
                    result[key] = json.loads(node.text)
                except json.JSONDecodeError:
                    result[key] = {"_unparsed": node.text}
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def examples_for_changes(merged, field, mask, limit=5):
    rows = []
    for _, row in merged[mask].head(limit).iterrows():
        rows.append({
            "docid": int(row["docid"]),
            "text_context": short(row["text_full"], 220),
            "full": short(row[f"{field}_full"], 240),
            "manual": short(row[f"{field}_manual"], 240),
        })
    return rows


def main():
    full = pd.read_excel(FULL_PATH)
    manual = pd.read_excel(MANUAL_PATH)
    report = {"full_rows": len(full), "manual_rows": len(manual)}

    report["id_analysis"] = {}
    for name, df in [("full", full), ("manual", manual)]:
        dup = df[df.duplicated("docid", keep=False)].sort_values("docid")
        text_dup = df[df.duplicated("text", keep=False)].sort_values("text")
        normalized_text = df["text"].map(norm)
        report["id_analysis"][name] = {
            "unique_docids": int(df["docid"].nunique()),
            "duplicate_docid_rows": int(len(dup)),
            "duplicate_docids": sorted(dup["docid"].unique().tolist()),
            "exact_duplicate_text_rows": int(len(text_dup)),
            "exact_duplicate_text_groups": int(df.loc[df.duplicated("text", keep=False), "text"].nunique()),
            "normalized_duplicate_text_rows": int(normalized_text.duplicated(keep=False).sum()),
        }

    full_ids = set(full["docid"])
    manual_ids = set(manual["docid"])
    report["matching"] = {
        "manual_ids_in_full": len(manual_ids & full_ids),
        "manual_ids_missing_from_full": len(manual_ids - full_ids),
        "missing_manual_docids": sorted(manual_ids - full_ids),
        "full_ids_not_manual": len(full_ids - manual_ids),
    }

    merged = full.merge(manual, on="docid", how="inner", suffixes=("_full", "_manual"), validate="one_to_one")
    exact_text = merged["text_full"].fillna("") == merged["text_manual"].fillna("")
    strip_text = merged["text_full"].map(norm) == merged["text_manual"].map(norm)
    canonical_text = merged["text_full"].map(norm_article) == merged["text_manual"].map(norm_article)
    quote_agnostic_text = merged["text_full"].map(norm_article_quote_agnostic) == merged["text_manual"].map(norm_article_quote_agnostic)
    report["matching"].update({
        "matched_rows": len(merged),
        "text_exact_matches": int(exact_text.sum()),
        "text_whitespace_normalized_matches": int(strip_text.sum()),
        "text_html_unicode_whitespace_normalized_matches": int(canonical_text.sum()),
        "text_quote_agnostic_html_unicode_whitespace_matches": int(quote_agnostic_text.sum()),
        "text_content_mismatches_after_whitespace_normalization": int((~strip_text).sum()),
        "text_mismatch_examples": [
            {"docid": int(r.docid), "full": short(r.text_full, 250), "manual": short(r.text_manual, 250)}
            for r in merged[~strip_text].head(10).itertuples()
        ],
        "title_column_present": False,
        "quote_agnostic_content_mismatch_docids": merged.loc[~quote_agnostic_text, "docid"].astype(int).tolist(),
    })
    ratios = [SequenceMatcher(None, norm_article(a), norm_article(b)).ratio() for a, b in zip(merged["text_full"], merged["text_manual"])]
    report["matching"]["canonical_text_similarity"] = {
        "mean": round(float(pd.Series(ratios).mean()), 6),
        "median": round(float(pd.Series(ratios).median()), 6),
        "minimum": round(min(ratios), 6),
        "at_least_0_999": sum(r >= 0.999 for r in ratios),
        "at_least_0_99": sum(r >= 0.99 for r in ratios),
        "below_0_99": sum(r < 0.99 for r in ratios),
    }

    change_summary = {}
    any_change = pd.Series(False, index=merged.index)
    for field in FIELDS:
        before = merged[f"{field}_full"]
        after = merged[f"{field}_manual"]
        changed = before.map(norm) != after.map(norm)
        loose_changed = before.map(norm_loose) != after.map(norm_loose)
        any_change |= changed
        add = changed & before.map(missing) & ~after.map(missing)
        delete = changed & ~before.map(missing) & after.map(missing)
        modify = changed & ~before.map(missing) & ~after.map(missing)
        case_ws_only = changed & ~loose_changed
        change_summary[field] = {
            "changed": int(changed.sum()),
            "changed_pct": round(float(changed.mean() * 100), 3),
            "added_to_missing": int(add.sum()),
            "deleted_to_missing": int(delete.sum()),
            "modified_nonmissing": int(modify.sum()),
            "case_or_whitespace_only": int(case_ws_only.sum()),
            "examples": examples_for_changes(merged, field, changed, 6),
        }
    report["annotation_changes"] = {
        "no_top_level_annotation_changes": int((~any_change).sum()),
        "at_least_one_top_level_annotation_change": int(any_change.sum()),
        "at_least_one_change_pct": round(float(any_change.mean() * 100), 3),
        "by_field": change_summary,
        "changed_field_count_distribution": Counter(
            sum(norm(row[f"{f}_full"]) != norm(row[f"{f}_manual"]) for f in FIELDS)
            for _, row in merged.iterrows()
        ),
    }

    report["event_counts"] = {
        "full": full["event_type"].value_counts(dropna=False).to_dict(),
        "manual": manual["event_type"].value_counts(dropna=False).to_dict(),
        "matched_full_before": merged["event_type_full"].value_counts(dropna=False).to_dict(),
        "matched_manual_after": merged["event_type_manual"].value_counts(dropna=False).to_dict(),
        "transition_matrix": defaultdict(Counter),
    }
    for row in merged.itertuples():
        report["event_counts"]["transition_matrix"][str(row.event_type_full)][str(row.event_type_manual)] += 1
    report["event_counts"]["transition_matrix"] = {
        k: dict(v) for k, v in report["event_counts"]["transition_matrix"].items()
    }

    parsed = {}
    for name, df in [("full", full), ("manual", manual)]:
        payloads = [parse_payload(v) for v in df["xml_output"]]
        parsed[name] = payloads
        tagsets = Counter(tuple(p["tags"]) for p in payloads if p["ok"])
        reasoning_stats = {}
        for section in ["NER", "RE", "ED"]:
            vals = [p["reasoning"].get(section, "") for p in payloads]
            lengths = [len(v) for v in vals if v]
            words = [len(v.split()) for v in vals if v]
            reasoning_stats[section] = {
                "present": sum(bool(v) for v in vals),
                "avg_chars": round(sum(lengths) / len(lengths), 2) if lengths else None,
                "median_chars": int(pd.Series(lengths).median()) if lengths else None,
                "max_chars": max(lengths) if lengths else None,
                "avg_words": round(sum(words) / len(words), 2) if words else None,
                "explicit_label_term_mentions": {
                    label: sum(label.casefold() in v.casefold() for v in vals)
                    for label in ["organization", "product", "cause", "disease", "number", "location", "event", "Food Recall", "Foodborne Disease Outbreak", "Neither"]
                },
            }
        entity_keys = Counter()
        relationship_keys = Counter()
        event_keys = Counter()
        unparsed_json = Counter()
        for p in payloads:
            if isinstance(p["entities"], dict):
                entity_keys.update(p["entities"].keys())
                if "_unparsed" in p["entities"]: unparsed_json["entities"] += 1
            if isinstance(p["relationships"], dict):
                relationship_keys.update(p["relationships"].keys())
                if "_unparsed" in p["relationships"]: unparsed_json["relationships"] += 1
            if isinstance(p["event"], dict):
                event_keys.update(p["event"].keys())
                if "_unparsed" in p["event"]: unparsed_json["event"] += 1
        report.setdefault("xml_analysis", {})[name] = {
            "parse_success": sum(p["ok"] for p in payloads),
            "parse_failures": sum(not p["ok"] for p in payloads),
            "tag_sequences": {" > ".join(k): v for k, v in tagsets.items()},
            "reasoning": reasoning_stats,
            "entity_keys_presence": dict(entity_keys),
            "relationship_keys_presence": dict(relationship_keys),
            "event_keys_presence": dict(event_keys),
            "unparsed_json": dict(unparsed_json),
        }

    # Compare full/manual embedded XML components for matched docids.
    full_payload_by_id = dict(zip(full["docid"], parsed["full"]))
    manual_payload_by_id = dict(zip(manual["docid"], parsed["manual"]))
    component_diffs = Counter()
    component_canonical_diffs = Counter()
    reasoning_diffs = Counter()
    component_examples = defaultdict(list)
    for docid in sorted(manual_ids & full_ids):
        a, b = full_payload_by_id[docid], manual_payload_by_id[docid]
        for key in ["entities", "relationships", "event"]:
            is_diff = a[key] != b[key]
            is_canonical_diff = canonical_jsonish(a[key]) != canonical_jsonish(b[key])
            component_diffs[key] += is_diff
            component_canonical_diffs[key] += is_canonical_diff
            if is_canonical_diff and len(component_examples[key]) < 10:
                component_examples[key].append({"docid": int(docid), "full": a[key], "manual": b[key]})
        for section in ["NER", "RE", "ED"]:
            reasoning_diffs[section] += norm(a["reasoning"].get(section)) != norm(b["reasoning"].get(section))
    report["xml_analysis"]["matched_component_differences"] = dict(component_diffs)
    report["xml_analysis"]["matched_component_differences_after_html_unicode_normalization"] = dict(component_canonical_diffs)
    report["xml_analysis"]["matched_component_difference_examples"] = dict(component_examples)
    report["xml_analysis"]["matched_reasoning_differences"] = dict(reasoning_diffs)
    report["xml_analysis"]["exact_xml_output_matches"] = int(
        (merged["xml_output_full"] == merged["xml_output_manual"]).sum()
    )

    entity_delta = defaultdict(lambda: Counter())
    entity_delta_examples = defaultdict(list)
    for docid in sorted(manual_ids & full_ids):
        a = full_payload_by_id[docid].get("entities")
        b = manual_payload_by_id[docid].get("entities")
        if not isinstance(a, dict) or not isinstance(b, dict) or "_unparsed" in a or "_unparsed" in b:
            continue
        for key in sorted(set(a) | set(b)):
            ca = Counter(norm_article(v) for v in a.get(key, []))
            cb = Counter(norm_article(v) for v in b.get(key, []))
            added = list((cb - ca).elements())
            deleted = list((ca - cb).elements())
            if added or deleted:
                entity_delta[key]["rows_changed"] += 1
                entity_delta[key]["items_added"] += len(added)
                entity_delta[key]["items_deleted"] += len(deleted)
                if len(entity_delta_examples[key]) < 5:
                    entity_delta_examples[key].append({"docid": int(docid), "added": added, "deleted": deleted})
    report["xml_analysis"]["embedded_entity_delta_by_key"] = {k: dict(v) for k, v in entity_delta.items()}
    report["xml_analysis"]["embedded_entity_delta_examples"] = dict(entity_delta_examples)

    # Top-level versus embedded payload consistency, using exact list membership after loose normalization.
    consistency = {}
    map_key = {
        "organization": "organization", "product": "product", "cause": "cause",
        "disease": "disease", "number_of_people_affected": "number_of_people_affected",
        "location": "location",
    }
    for name, df in [("full", full), ("manual", manual)]:
        stats = {}
        payloads = parsed[name]
        for field, key in map_key.items():
            present_top = 0
            exact_member = 0
            for top, payload in zip(df[field], payloads):
                if missing(top):
                    continue
                present_top += 1
                values = (payload.get("entities") or {}).get(key, []) if isinstance(payload.get("entities"), dict) else []
                if norm_loose(top) in {norm_loose(v) for v in values}:
                    exact_member += 1
            stats[field] = {"top_nonmissing": present_top, "exact_single_member_match": exact_member}
        event_match = 0
        for top, payload in zip(df["event_type"], payloads):
            event_value = (payload.get("event") or {}).get("event_type") if isinstance(payload.get("event"), dict) else None
            event_match += norm(top) == norm(event_value)
        stats["event_type"] = {"matches_embedded_event": event_match, "rows": len(df)}
        consistency[name] = stats
    report["xml_analysis"]["top_level_embedded_consistency"] = consistency

    # Formatting / separator indicators for label columns.
    quality = {}
    for name, df in [("full", full), ("manual", manual)]:
        per_field = {}
        for field in FIELDS:
            vals = df[field].dropna().astype(str)
            per_field[field] = {
                "unique_exact": int(vals.nunique()),
                "unique_casefolded_trimmed": int(vals.map(norm_loose).nunique()),
                "semicolon_cells": int(vals.str.contains(";", regex=False).sum()),
                "pipe_cells": int(vals.str.contains("|", regex=False).sum()),
                "newline_cells": int(vals.str.contains(r"\r|\n", regex=True).sum()),
                "comma_cells": int(vals.str.contains(",", regex=False).sum()),
                "leading_or_trailing_whitespace": int(vals.str.match(r"^\s|.*\s$").sum()),
            }
        quality[name] = per_field
    report["quality_indicators"] = quality

    embedded_duplicates = {}
    for name, payloads in parsed.items():
        by_key = Counter()
        for payload in payloads:
            entities = payload.get("entities")
            if not isinstance(entities, dict) or "_unparsed" in entities:
                continue
            for key, values in entities.items():
                normalized = [norm_article(v) for v in values]
                if len(normalized) != len(set(normalized)):
                    by_key[key] += 1
        embedded_duplicates[name] = dict(by_key)
    report["xml_analysis"]["rows_with_duplicate_embedded_entity_mentions"] = embedded_duplicates

    output = Path("work/dataset_comparison.json")
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
