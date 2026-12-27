"""Analyze revised FORCE XML supervision without creating training data.

Outputs are written only to data/revised_force/analysis/. The source workbooks,
processed FORCE data, SFT artifacts, evaluator, and frozen outputs are read-only.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REVISED_WORKBOOK = PROJECT_ROOT / "data" / "raw" / "Training_Dataset_ver3.xlsx"
MANUAL_WORKBOOK = PROJECT_ROOT / "data" / "raw" / "Manual_Training_Dataset.xlsx"
ORIGINAL_TRAIN = PROJECT_ROOT / "data" / "processed" / "force_2025" / "train.csv"
ANALYSIS_DIR = PROJECT_ROOT / "data" / "revised_force" / "analysis"

FIELDS = [
    "organization",
    "product",
    "cause",
    "disease",
    "number_of_people_affected",
    "location",
]

RELATION_KEYS_BY_FIELD = {
    "organization": ["product-organization"],
    "product": ["product-organization", "cause-product"],
    "cause": ["cause-product", "disease-cause", "cause-location"],
    "disease": ["disease-cause", "disease-number_affected"],
    "number_of_people_affected": ["disease-number_affected", "number_affected-location"],
    "location": ["cause-location", "number_affected-location"],
}

CATEGORY_DESCRIPTIONS = {
    "A": "XML contains effectively the same information as the flat label.",
    "B": "XML has multiple/segmented mentions, while the flat label already captures the intended answer.",
    "C": "XML contains a conservative candidate addition/correction that may improve the flat target after review.",
    "D": "XML-to-flat mapping is ambiguous or cannot safely be automated.",
    "E": "XML reasoning/relations may help select the existing primary flat answer among several mentions.",
}


def text_value(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def normalized(value: Any) -> str:
    text = html.unescape(text_value(value))
    text = unicodedata.normalize("NFKC", text).casefold()
    if text in {"", "n/a", "na", "none", "null", "nan", "unknown"}:
        return ""
    text = text.replace("&", " and ")
    text = re.sub(r"[’'`]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def unique_mentions(values: list[Any]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        raw = text_value(value)
        key = normalized(raw)
        if key and key not in seen:
            seen.add(key)
            result.append(raw)
    return result


def parse_xml(payload: Any) -> dict[str, Any]:
    root = ET.fromstring(text_value(payload))
    result: dict[str, Any] = {"reasoning": {}}
    for section in ["NER", "RE", "ED"]:
        node = root.find(section)
        reasoning = node.find("reasoning") if node is not None else None
        result["reasoning"][section] = text_value(reasoning.text if reasoning is not None else "")
    for path, name in [
        ("NER/entities", "entities"),
        ("RE/relationships", "relationships"),
        ("ED/event", "event"),
    ]:
        node = root.find(path)
        result[name] = json.loads(node.text) if node is not None and node.text else {}
    return result


def relation_degree(mention: str, field: str, relationships: dict[str, Any]) -> int:
    target = normalized(mention)
    degree = 0
    for relation_key in RELATION_KEYS_BY_FIELD[field]:
        for triple in relationships.get(relation_key, []):
            if any(normalized(item) == target for item in triple):
                degree += 1
    return degree


def mention_match_features(flat: str, mentions: list[str]) -> dict[str, Any]:
    flat_norm = normalized(flat)
    mention_norms = [normalized(item) for item in mentions]
    exact_indexes = [index for index, item in enumerate(mention_norms) if item == flat_norm and flat_norm]
    containment_indexes = [
        index
        for index, item in enumerate(mention_norms)
        if flat_norm and item and (flat_norm in item or item in flat_norm)
    ]
    all_mentions_covered = bool(mention_norms) and bool(flat_norm) and all(item in flat_norm for item in mention_norms)
    return {
        "exact_indexes": exact_indexes,
        "containment_indexes": containment_indexes,
        "all_mentions_covered": all_mentions_covered,
    }


def classify_record_field(
    flat: str,
    mentions: list[str],
    article: str,
    relationships: dict[str, Any],
    ner_reasoning: str,
    re_reasoning: str,
    field: str,
) -> tuple[str, str, dict[str, Any]]:
    flat_norm = normalized(flat)
    article_norm = normalized(article)
    unique = unique_mentions(mentions)
    features = mention_match_features(flat, unique)
    exact_indexes = features["exact_indexes"]
    containment_indexes = features["containment_indexes"]
    degrees = [relation_degree(item, field, relationships) for item in unique]
    flat_in_article = bool(flat_norm) and flat_norm in article_norm
    mention_in_article = [normalized(item) in article_norm for item in unique]
    reasoning_norm = normalized(ner_reasoning + " " + re_reasoning)
    reasoning_names_flat = bool(flat_norm) and flat_norm in reasoning_norm
    matched_degrees = [degrees[index] for index in exact_indexes]
    flat_relation_degree = max(matched_degrees, default=0)
    other_degrees = [degree for index, degree in enumerate(degrees) if index not in exact_indexes]
    relationship_selects_flat = (
        len(unique) > 1
        and bool(exact_indexes)
        and flat_relation_degree > 0
        and (not other_degrees or flat_relation_degree > max(other_degrees))
    )

    if not flat_norm and not unique:
        category, reason = "A", "Both the flat label and XML entity list are empty."
    elif flat_norm and len(unique) == 1 and exact_indexes:
        category, reason = "A", "The only unique XML mention exactly matches the flat label after normalization."
    elif flat_norm and len(unique) > 1 and exact_indexes:
        if relationship_selects_flat or reasoning_names_flat:
            category, reason = "E", "The flat label is one of several XML mentions, and XML reasoning/relations provide selection evidence."
        else:
            category, reason = "B", "The flat label is one of several XML mentions, but no unique primary-selection signal was detected."
    elif flat_norm and unique and (features["all_mentions_covered"] or containment_indexes):
        category, reason = "B", "The flat label is a combined, normalized, or summary form of XML mention(s)."
    elif not flat_norm and len(unique) == 1 and mention_in_article[0] and degrees[0] > 0:
        category, reason = "C", "The flat label is empty, while XML supplies one article-supported, relation-linked candidate."
    elif flat_norm and not flat_in_article and len(unique) == 1 and mention_in_article[0] and degrees[0] > 0:
        category, reason = "C", "The flat label is not verbatim in the article; XML supplies one supported, relation-linked alternative."
    else:
        category, reason = "D", "The mapping has missing, multiple, or conflicting candidates and is unsafe to automate."

    diagnostics = {
        "flat_in_article": flat_in_article,
        "unique_mention_count": len(unique),
        "flat_exact_xml_match": bool(exact_indexes),
        "flat_containment_xml_match": bool(containment_indexes),
        "flat_covers_all_xml_mentions": features["all_mentions_covered"],
        "xml_mentions_in_article_count": sum(mention_in_article),
        "xml_mentions_with_relations_count": sum(degree > 0 for degree in degrees),
        "reasoning_names_flat": reasoning_names_flat,
        "flat_relation_degree": flat_relation_degree,
        "relationship_selects_flat_among_multiple": relationship_selects_flat,
        "relation_degrees": degrees,
    }
    return category, reason, diagnostics


def relevant_excerpt(article: str, terms: list[str], limit: int = 460) -> str:
    clean = re.sub(r"\s+", " ", text_value(article)).strip()
    lower = clean.casefold()
    positions = [lower.find(text_value(term).casefold()) for term in terms if text_value(term)]
    positions = [position for position in positions if position >= 0]
    center = min(positions) if positions else 0
    start = max(0, center - 120)
    end = min(len(clean), start + limit)
    excerpt = clean[start:end]
    if start:
        excerpt = "..." + excerpt
    if end < len(clean):
        excerpt += "..."
    return excerpt


def shorten(value: Any, limit: int = 300) -> str:
    clean = re.sub(r"\s+", " ", text_value(value)).strip()
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def build_markdown_report(
    summary: dict[str, Any],
    examples: dict[str, dict[str, list[dict[str, Any]]]],
    event_summary: dict[str, Any],
) -> str:
    lines = [
        "# Revised FORCE XML Supervision Analysis",
        "",
        "Generated: 2026-08-22",
        "",
        "This report is an inspection artifact, not a revised training dataset. Categories A-E are conservative, reproducible heuristics and are not claims of human verification.",
        "",
        "## XML structure",
        "",
        "NER entity types: `organization`, `product`, `cause`, `disease`, `number_of_people_affected`, `location`, and `event_trigger`.",
        "",
        "RE relationship types: `product-organization`, `cause-product`, `disease-cause`, `disease-number_affected`, `cause-location`, and `number_affected-location`.",
        "",
        "ED contains `event_type`. NER, RE, and ED each contain a reasoning field.",
        "",
        "### XML inventory counts",
        "",
        "| Entity type | Non-empty rows | Total mentions | Unique normalized mentions | Multi-mention rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for entity_type, stats in summary["xml_inventory"]["entities"].items():
        lines.append(
            f"| `{entity_type}` | {stats['nonempty_rows']} | {stats['total_mentions']} | "
            f"{stats['unique_normalized_mentions']} | {stats['multiple_unique_mention_rows']} |"
        )
    lines.extend(["", "| Relationship type | Non-empty rows | Total triples |", "|---|---:|---:|"])
    for relation_type, stats in summary["xml_inventory"]["relationships"].items():
        lines.append(f"| `{relation_type}` | {stats['nonempty_rows']} | {stats['total_triples']} |")
    lines.extend(["", "Reasoning coverage and typical size:", ""])
    for section, stats in summary["xml_inventory"]["reasoning"].items():
        lines.append(
            f"- `{section}`: {stats['present_rows']} rows; median {stats['median_words']} words; "
            f"mean {stats['mean_words']} words; maximum {stats['max_words']} words."
        )
    trigger_top = summary["xml_inventory"]["entities"]["event_trigger"]["top_mentions"][:10]
    lines.extend([
        "",
        "Most frequent normalized event triggers: "
        + ", ".join(f"`{item['mention']}` ({item['count']})" for item in trigger_top)
        + ".",
        "",
        "## A-E category definitions",
        "",
    ])
    for key, description in CATEGORY_DESCRIPTIONS.items():
        lines.append(f"- **{key}:** {description}")
    lines.extend(["", "## Category counts", "", "| Field | A | B | C | D | E |", "|---|---:|---:|---:|---:|---:|"])
    for field in FIELDS:
        counts = summary["fields"][field]["category_counts"]
        lines.append(f"| `{field}` | {counts.get('A', 0)} | {counts.get('B', 0)} | {counts.get('C', 0)} | {counts.get('D', 0)} | {counts.get('E', 0)} |")

    lines.extend(["", "## Flat-target and XML diagnostics", ""])
    for field in FIELDS:
        stats = summary["fields"][field]
        lines.extend([
            f"### {field}",
            "",
            f"- Flat target non-empty: {stats['flat_nonempty']:,}",
            f"- Flat target appears verbatim after normalization: {stats['flat_in_article']:,}",
            f"- Exactly one unique XML mention: {stats['one_unique_xml_mention']:,}",
            f"- Multiple unique XML mentions: {stats['multiple_unique_xml_mentions']:,}",
            f"- Flat target exactly matches an XML mention: {stats['flat_exact_xml_match']:,}",
            f"- Flat target is a summary/containment match: {stats['flat_summary_or_containment_match']:,}",
            f"- Flat target absent from XML matching: {stats['flat_absent_from_xml_matching']:,}",
            f"- Non-empty flat target not verbatim in article: {stats['flat_not_verbatim_in_article']:,}",
            f"- XML mentions with relevant RE links: {stats['rows_with_relation_linked_mentions']:,}",
            f"- RE links uniquely favor the flat answer among multiple candidates: {stats['relation_uniquely_selects_flat']:,}",
            f"- Multi-candidate rows where reasoning explicitly names the flat answer: {stats['multi_candidate_reasoning_names_flat']:,}",
            "",
        ])

    lines.extend(["## Representative cases", ""])
    for field in FIELDS:
        lines.extend([f"### {field}", ""])
        for category in ["A", "B", "C", "D", "E"]:
            category_examples = examples[field].get(category, [])
            if not category_examples:
                continue
            lines.append(f"**Category {category}**")
            lines.append("")
            for item in category_examples:
                lines.append(
                    f"- `docid={item['docid']}` — flat: `{shorten(item['flat'], 100) or '<empty>'}`; "
                    f"XML: `{shorten(', '.join(item['xml_mentions']), 150) or '<empty>'}`. "
                    f"{item['reason']} Excerpt: “{shorten(item['excerpt'], 220)}”"
                )
            lines.append("")

    lines.extend([
        "## Event-label revisions",
        "",
        f"The revised event label differs from the original FORCE label for **{event_summary['changed_rows']}** records. The full row-level audit is in `revised_event_label_changes.csv`.",
        "",
        "| Original → revised | Count |",
        "|---|---:|",
    ])
    for transition, count in event_summary["transition_counts"].items():
        lines.append(f"| {transition} | {count} |")

    lines.extend([
        "",
        "## Interpretation and safe-use boundary",
        "",
        "The XML is a richer mention-and-relation layer, but it does not encode an explicit, verified primary entity for every flat field. Repeated mentions, multiple incidents, secondary organizations, historical counts, and broad location lists make automatic replacement unsafe for Category D records. Category C records are review candidates, not approved corrected labels.",
        "",
        "The most defensible immediate supervision change is the verified 233-record event-label revision. XML should initially be used as auxiliary analysis/evidence, not automatically collapsed into replacement seven-field labels.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    revised = pd.read_excel(REVISED_WORKBOOK, dtype=str)
    original = pd.read_csv(ORIGINAL_TRAIN, dtype=str, keep_default_na=False)
    manual_ids = set(pd.read_excel(MANUAL_WORKBOOK, usecols=["docid"], dtype=str)["docid"])

    merged = original.merge(revised, on="docid", suffixes=("_original", "_revised"), validate="one_to_one")
    parsed_by_id: dict[str, dict[str, Any]] = {}
    parse_errors: list[dict[str, str]] = []
    for row in revised.itertuples():
        try:
            parsed_by_id[str(row.docid)] = parse_xml(row.xml_output)
        except Exception as exc:
            parse_errors.append({"docid": str(row.docid), "error": f"{type(exc).__name__}: {exc}"})

    record_rows: list[dict[str, Any]] = []
    examples: dict[str, dict[str, list[dict[str, Any]]]] = {
        field: defaultdict(list) for field in FIELDS
    }
    field_counters: dict[str, Counter[str]] = {field: Counter() for field in FIELDS}

    for row in merged.itertuples():
        docid = str(row.docid)
        payload = parsed_by_id.get(docid)
        for field in FIELDS:
            flat = text_value(getattr(row, field + "_original"))
            if payload is None:
                category, reason = "D", "The XML payload could not be parsed."
                mentions: list[str] = []
                relationships: dict[str, Any] = {}
                ner_reasoning = ""
                re_reasoning = ""
                diagnostics = {
                    "flat_in_article": normalized(flat) in normalized(row.text_original) if normalized(flat) else False,
                    "unique_mention_count": 0,
                    "flat_exact_xml_match": False,
                    "flat_containment_xml_match": False,
                    "flat_covers_all_xml_mentions": False,
                    "xml_mentions_in_article_count": 0,
                    "xml_mentions_with_relations_count": 0,
                    "reasoning_names_flat": False,
                    "flat_relation_degree": 0,
                    "relationship_selects_flat_among_multiple": False,
                    "relation_degrees": [],
                }
            else:
                mentions = unique_mentions(payload["entities"].get(field, []))
                relationships = payload["relationships"]
                ner_reasoning = payload["reasoning"]["NER"]
                re_reasoning = payload["reasoning"]["RE"]
                category, reason, diagnostics = classify_record_field(
                    flat,
                    mentions,
                    row.text_original,
                    relationships,
                    ner_reasoning,
                    re_reasoning,
                    field,
                )

            counters = field_counters[field]
            counters[f"category_{category}"] += 1
            counters["flat_nonempty"] += bool(normalized(flat))
            counters["flat_in_article"] += diagnostics["flat_in_article"]
            counters["one_unique_xml_mention"] += diagnostics["unique_mention_count"] == 1
            counters["multiple_unique_xml_mentions"] += diagnostics["unique_mention_count"] > 1
            counters["flat_exact_xml_match"] += diagnostics["flat_exact_xml_match"]
            summary_match = (
                not diagnostics["flat_exact_xml_match"]
                and (diagnostics["flat_containment_xml_match"] or diagnostics["flat_covers_all_xml_mentions"])
            )
            counters["flat_summary_or_containment_match"] += summary_match
            counters["flat_absent_from_xml_matching"] += bool(normalized(flat)) and not (
                diagnostics["flat_exact_xml_match"] or summary_match
            )
            counters["flat_not_verbatim_in_article"] += bool(normalized(flat)) and not diagnostics["flat_in_article"]
            counters["rows_with_relation_linked_mentions"] += diagnostics["xml_mentions_with_relations_count"] > 0
            counters["relation_uniquely_selects_flat"] += diagnostics["relationship_selects_flat_among_multiple"]
            counters["multi_candidate_reasoning_names_flat"] += (
                diagnostics["unique_mention_count"] > 1 and diagnostics["reasoning_names_flat"]
            )

            relevant_relationships = {
                key: relationships.get(key, []) for key in RELATION_KEYS_BY_FIELD[field]
            }
            excerpt = relevant_excerpt(row.text_original, [flat] + mentions)
            record = {
                "docid": docid,
                "field": field,
                "category": category,
                "category_reason": reason,
                "flat_label": flat,
                "xml_mentions": json_cell(mentions),
                "unique_xml_mention_count": diagnostics["unique_mention_count"],
                "flat_in_article": diagnostics["flat_in_article"],
                "flat_exact_xml_match": diagnostics["flat_exact_xml_match"],
                "flat_summary_or_containment_match": summary_match,
                "xml_mentions_in_article_count": diagnostics["xml_mentions_in_article_count"],
                "xml_mentions_with_relations_count": diagnostics["xml_mentions_with_relations_count"],
                "relation_degrees": json_cell(diagnostics["relation_degrees"]),
                "reasoning_names_flat": diagnostics["reasoning_names_flat"],
                "flat_relation_degree": diagnostics["flat_relation_degree"],
                "relationship_selects_flat_among_multiple": diagnostics["relationship_selects_flat_among_multiple"],
                "relevant_relationships": json_cell(relevant_relationships),
                "article_excerpt": excerpt,
                "ner_reasoning_excerpt": shorten(ner_reasoning, 320),
                "re_reasoning_excerpt": shorten(re_reasoning, 320),
            }
            record_rows.append(record)
            if len(examples[field][category]) < 3:
                examples[field][category].append({
                    "docid": docid,
                    "flat": flat,
                    "xml_mentions": mentions,
                    "reason": reason,
                    "excerpt": excerpt,
                })

    record_df = pd.DataFrame(record_rows)
    record_df.to_csv(ANALYSIS_DIR / "xml_field_record_analysis.csv", index=False, encoding="utf-8-sig")

    summary: dict[str, Any] = {
        "source_workbook": str(REVISED_WORKBOOK),
        "original_force_train": str(ORIGINAL_TRAIN),
        "rows": len(revised),
        "xml_parse_success": len(parsed_by_id),
        "xml_parse_errors": parse_errors,
        "category_descriptions": CATEGORY_DESCRIPTIONS,
        "method_note": "A-E assignments are deterministic screening heuristics, not human-verified corrections.",
        "entity_types": sorted(next(iter(parsed_by_id.values()))["entities"].keys()),
        "relationship_types": sorted(next(iter(parsed_by_id.values()))["relationships"].keys()),
        "fields": {},
    }

    entity_inventory: dict[str, Any] = {}
    entity_types = sorted({key for payload in parsed_by_id.values() for key in payload["entities"]})
    for entity_type in entity_types:
        mention_counter: Counter[str] = Counter()
        nonempty_rows = 0
        multiple_rows = 0
        duplicate_rows = 0
        total_mentions = 0
        for payload in parsed_by_id.values():
            raw_mentions = [
                text_value(value)
                for value in payload["entities"].get(entity_type, [])
                if normalized(value)
            ]
            unique = unique_mentions(raw_mentions)
            nonempty_rows += bool(raw_mentions)
            multiple_rows += len(unique) > 1
            duplicate_rows += len(raw_mentions) > len(unique)
            total_mentions += len(raw_mentions)
            mention_counter.update(normalized(value) for value in raw_mentions)
        entity_inventory[entity_type] = {
            "nonempty_rows": nonempty_rows,
            "total_mentions": total_mentions,
            "unique_normalized_mentions": len(mention_counter),
            "multiple_unique_mention_rows": multiple_rows,
            "rows_with_duplicate_mentions": duplicate_rows,
            "top_mentions": [
                {"mention": mention, "count": count}
                for mention, count in mention_counter.most_common(30)
            ],
        }

    relationship_inventory: dict[str, Any] = {}
    relationship_types = sorted({key for payload in parsed_by_id.values() for key in payload["relationships"]})
    for relationship_type in relationship_types:
        total_triples = 0
        nonempty_rows = 0
        predicate_counts: Counter[str] = Counter()
        examples_for_type: list[list[str]] = []
        for payload in parsed_by_id.values():
            triples = payload["relationships"].get(relationship_type, [])
            nonempty_rows += bool(triples)
            total_triples += len(triples)
            for triple in triples:
                if len(triple) >= 3:
                    predicate_counts[text_value(triple[1])] += 1
                    if len(examples_for_type) < 5:
                        examples_for_type.append([text_value(item) for item in triple])
        relationship_inventory[relationship_type] = {
            "nonempty_rows": nonempty_rows,
            "total_triples": total_triples,
            "predicate_counts": dict(predicate_counts),
            "examples": examples_for_type,
        }

    reasoning_inventory: dict[str, Any] = {}
    for section in ["NER", "RE", "ED"]:
        word_lengths = [
            len(payload["reasoning"][section].split())
            for payload in parsed_by_id.values()
            if payload["reasoning"][section]
        ]
        reasoning_inventory[section] = {
            "present_rows": len(word_lengths),
            "mean_words": round(sum(word_lengths) / len(word_lengths), 2),
            "median_words": int(pd.Series(word_lengths).median()),
            "max_words": max(word_lengths),
        }

    embedded_event_counts = Counter(
        text_value(payload["event"].get("event_type"))
        for payload in parsed_by_id.values()
    )
    summary["xml_inventory"] = {
        "entities": entity_inventory,
        "relationships": relationship_inventory,
        "reasoning": reasoning_inventory,
        "embedded_event_counts": dict(embedded_event_counts),
        "embedded_event_matches_revised_column": sum(
            text_value(parsed_by_id[str(row.docid)]["event"].get("event_type")) == text_value(row.event_type)
            for row in revised.itertuples()
        ),
    }

    for field in FIELDS:
        counters = field_counters[field]
        summary["fields"][field] = {
            "category_counts": {key: counters[f"category_{key}"] for key in CATEGORY_DESCRIPTIONS},
            "flat_nonempty": counters["flat_nonempty"],
            "flat_in_article": counters["flat_in_article"],
            "one_unique_xml_mention": counters["one_unique_xml_mention"],
            "multiple_unique_xml_mentions": counters["multiple_unique_xml_mentions"],
            "flat_exact_xml_match": counters["flat_exact_xml_match"],
            "flat_summary_or_containment_match": counters["flat_summary_or_containment_match"],
            "flat_absent_from_xml_matching": counters["flat_absent_from_xml_matching"],
            "flat_not_verbatim_in_article": counters["flat_not_verbatim_in_article"],
            "rows_with_relation_linked_mentions": counters["rows_with_relation_linked_mentions"],
            "relation_uniquely_selects_flat": counters["relation_uniquely_selects_flat"],
            "multi_candidate_reasoning_names_flat": counters["multi_candidate_reasoning_names_flat"],
        }

    event_rows: list[dict[str, Any]] = []
    transition_counts: Counter[str] = Counter()
    for row in merged.itertuples():
        original_event = text_value(row.food_safety_event)
        revised_event = text_value(row.event_type)
        if original_event == revised_event:
            continue
        payload = parsed_by_id[str(row.docid)]
        triggers = unique_mentions(payload["entities"].get("event_trigger", []))
        transition = f"{original_event} -> {revised_event}"
        transition_counts[transition] += 1
        event_rows.append({
            "docid": str(row.docid),
            "original_force_event_label": original_event,
            "revised_event_label": revised_event,
            "in_manual_reference_subset": str(row.docid) in manual_ids,
            "article_excerpt": relevant_excerpt(row.text_original, triggers, 650),
            "ed_reasoning": payload["reasoning"]["ED"],
            "event_triggers": json_cell(triggers),
        })

    event_df = pd.DataFrame(event_rows).sort_values("docid", key=lambda series: series.astype(int))
    event_df.to_csv(ANALYSIS_DIR / "revised_event_label_changes.csv", index=False, encoding="utf-8-sig")
    with (ANALYSIS_DIR / "revised_event_label_changes.jsonl").open("w", encoding="utf-8") as handle:
        for record in event_df.to_dict(orient="records"):
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    event_summary = {
        "changed_rows": len(event_df),
        "changed_rows_in_manual_reference_subset": int(event_df["in_manual_reference_subset"].sum()),
        "transition_counts": dict(transition_counts),
    }
    (ANALYSIS_DIR / "xml_field_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (ANALYSIS_DIR / "event_label_change_summary.json").write_text(
        json.dumps(event_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = build_markdown_report(summary, examples, event_summary)
    (ANALYSIS_DIR / "xml_supervision_analysis.md").write_text(report, encoding="utf-8")

    print(json.dumps({
        "record_analysis_rows": len(record_df),
        "event_change_rows": len(event_df),
        "xml_parse_errors": len(parse_errors),
        "analysis_dir": str(ANALYSIS_DIR),
    }, indent=2))


if __name__ == "__main__":
    main()
