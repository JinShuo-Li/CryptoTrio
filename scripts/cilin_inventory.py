"""Clean a local Cilin export and discover review-only replacement candidates."""

import argparse
import csv
import hashlib
import itertools
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from app.services.watermark.lexicon import GROUPS, WORD_TO_GROUP  # noqa: E402
from watermark_vocabulary_inventory import load_originals  # noqa: E402

VERSION = "cilin-discovery-v1"
ATOMIC = re.compile(r"[A-L][a-z]\d{2}[A-Z]\d{2}[=#@]")
HEADER = re.compile(r"[A-L](?:[a-z](?:\d{2}[A-Z]?)?)?")
HAN_WORD = re.compile(r"[\u4e00-\u9fff]{2,6}")


def sm3(data):
    return hashlib.new("sm3", data).hexdigest()


def route_for(code):
    """Route semantic classes for review; these are not POS annotations."""
    if code[:2] in ("Kb", "Kc"):
        return "function_context_review"
    if code.startswith("K"):
        return "other_K_context_review"
    if code.startswith("L"):
        return "register_context_review"
    return "content_phrase_review"


def clean_cilin(data, encoding="gbk"):
    """Preserve senses and quarantine conflicting codes instead of merging them."""
    text = data.decode(encoding, errors="strict")
    records, headers, quarantine = [], [], []
    removed_duplicates = normalized_words = 0
    for number, raw in enumerate(text.splitlines(), 1):
        fields = raw.split()
        if not fields:
            continue
        code = unicodedata.normalize("NFKC", fields[0])
        words = [unicodedata.normalize("NFKC", word) for word in fields[1:]]
        normalized_words += sum(a != b for a, b in zip(fields[1:], words))
        unique = list(dict.fromkeys(words))
        removed_duplicates += len(words) - len(unique)
        row = {"entry_id": f"L{number:06d}", "line": number, "code": code,
               "words": unique, "raw_line": raw}
        if not words or not (ATOMIC.fullmatch(code) or HEADER.fullmatch(code)):
            quarantine.append({**row, "reason": "malformed_record"})
        elif ATOMIC.fullmatch(code):
            records.append({**row, "relation": code[-1], "route": route_for(code)})
        else:
            headers.append(row)

    grouped = defaultdict(list)
    for row in records + headers:
        grouped[row["code"]].append(row)
    conflicting = {code for code, rows in grouped.items()
                   if len({tuple(sorted(row["words"])) for row in rows}) > 1}
    cleaned, clean_headers, exact_duplicates = [], [], []
    for code, rows in sorted(grouped.items()):
        if code in conflicting:
            quarantine.extend({**row, "reason": "conflicting_code"} for row in rows)
            continue
        if ATOMIC.fullmatch(code) and any(code.startswith(parent) for parent in conflicting):
            quarantine.extend({**row, "reason": "conflicting_ancestor_code"} for row in rows)
            continue
        row = {**rows[0], "source_lines": [item["line"] for item in rows]}
        if len(rows) > 1:
            exact_duplicates.extend({**item, "reason": "duplicate_record",
                                     "retained_entry_id": row["entry_id"]} for item in rows[1:])
        (cleaned if ATOMIC.fullmatch(code) else clean_headers).append(row)

    # Include quarantined senses in ambiguity counts: cleaning must not turn
    # a known polysemous word into an apparently unambiguous word.
    senses = defaultdict(list)
    seen_senses = set()
    for row in records:
        signature = (row["code"], tuple(sorted(row["words"])))
        if signature in seen_senses:
            continue
        seen_senses.add(signature)
        for word in row["words"]:
            senses[word].append({"entry_id": row["entry_id"], "code": row["code"],
                                 "quarantined": row["code"] in conflicting or any(
                                     row["code"].startswith(parent) for parent in conflicting)})
    stats = {
        "source_lines": len(text.splitlines()), "raw_atomic_records": len(records),
        "raw_relations": dict(Counter(row["relation"] for row in records)),
        "clean_atomic_records": len(cleaned),
        "clean_relations": dict(Counter(row["relation"] for row in cleaned)),
        "clean_synonym_routes": dict(Counter(row["route"] for row in cleaned if row["relation"] == "=")),
        "conflicting_codes": sorted(conflicting), "quarantined_records": len(quarantine),
        "exact_duplicate_records": len(exact_duplicates),
        "removed_duplicate_words": removed_duplicates, "normalized_word_tokens": normalized_words,
        "unique_atomic_words": len(senses),
        "words_in_multiple_atomic_records": sum(len(rows) > 1 for rows in senses.values()),
    }
    return {"entries": cleaned, "headers": clean_headers, "quarantine": quarantine,
            "duplicate_records": exact_duplicates, "word_senses": dict(sorted(senses.items())),
            "statistics": stats}


def word_observations(entries, articles):
    """Count literal dictionary matches, without claiming word segmentation."""
    vocabulary = {word for row in entries if row["relation"] == "="
                  for word in row["words"] if HAN_WORD.fullmatch(word)}
    observations = {}
    for word in sorted(vocabulary):
        docs, count, examples = set(), 0, []
        for article in articles:
            occurrences = article["text"].count(word)
            if not occurrences:
                continue
            docs.add(article["id"])
            count += occurrences
            if len(examples) < 2:
                start = article["text"].find(word)
                examples.append({"document": article["id"], "context": article["text"][
                    max(0, start - 24):start + len(word) + 32]})
        if count:
            observations[word] = {"occurrences": count, "document_ids": sorted(docs),
                                  "documents": len(docs), "examples": examples}
    return observations


def pair_candidates(cleaned, observations, min_documents=2, limit=2000):
    candidates = {}
    existing = {frozenset(group.alternatives): group.group_id for group in GROUPS}
    for row in cleaned["entries"]:
        if row["relation"] != "=":
            continue
        words = sorted(word for word in row["words"] if HAN_WORD.fullmatch(word))
        for source, target in itertools.combinations(words, 2):
            docs = set(observations.get(source, {}).get("document_ids", []))
            docs.update(observations.get(target, {}).get("document_ids", []))
            if len(docs) < min_documents:
                continue
            key = (row["route"], source, target)
            if key in candidates:
                candidates[key]["sense_entry_ids"].append(row["entry_id"])
                continue
            flags = ["not_semantically_validated", "substring_counts_not_segmented"]
            if source in target or target in source:
                flags.append("nested_forms")
            if source in WORD_TO_GROUP or target in WORD_TO_GROUP:
                flags.append("existing_lexicon_overlap")
            if len(cleaned["word_senses"][source]) > 1 or len(cleaned["word_senses"][target]) > 1:
                flags.append("multiple_dictionary_senses")
            candidates[key] = {
                "source": source, "target": target, "route": row["route"],
                "sense_entry_ids": [row["entry_id"]], "first_code": row["code"],
                "documents": len(docs),
                "source_documents": observations.get(source, {}).get("documents", 0),
                "target_documents": observations.get(target, {}).get("documents", 0),
                "source_occurrences": observations.get(source, {}).get("occurrences", 0),
                "target_occurrences": observations.get(target, {}).get("occurrences", 0),
                "source_senses": len(cleaned["word_senses"][source]),
                "target_senses": len(cleaned["word_senses"][target]),
                "existing_pair": existing.get(frozenset((source, target))),
                "flags": flags, "status": "review_only",
            }
    # Preserve review opportunities in every route rather than allowing the
    # content classes to crowd all function-word candidates out of the export.
    ordered = sorted(candidates.values(), key=lambda row: (
        -row["documents"], -min(row["source_documents"], row["target_documents"]),
        row["source_senses"] + row["target_senses"], row["source"], row["target"]))
    selected = []
    counts = Counter()
    for row in ordered:
        if counts[row["route"]] < limit:
            selected.append(row)
            counts[row["route"]] += 1
    return selected, {"eligible_pairs_before_limit": len(ordered),
                      "exported_pairs": len(selected), "limit_per_route": limit,
                      "exported_routes": dict(counts)}


def phrase_windows(pairs, articles, min_documents=2, limit=2000):
    """Mine shared literal context, not parsed phrases or approved paraphrases."""
    content = [row for row in pairs if row["route"] == "content_phrase_review"]
    vocabulary = sorted({row[key] for row in content for key in ("source", "target")})
    windows = defaultdict(lambda: defaultdict(set))
    examples = {}
    for word in vocabulary:
        for article in articles:
            for match in re.finditer(re.escape(word), article["text"]):
                start, end = match.span()
                for side in ("left", "right"):
                    for width in range(2, 5):
                        fixed = (article["text"][max(0, start - width):start] if side == "left"
                                 else article["text"][end:end + width])
                        if len(fixed) != width or not re.fullmatch(r"[\u4e00-\u9fff]+", fixed):
                            continue
                        key = (side, fixed)
                        windows[word][key].add(article["id"])
                        examples.setdefault((word, key), {"document": article["id"],
                            "context": article["text"][max(0, start - 18):end + 24]})
    result = []
    for pair in content:
        source, target = pair["source"], pair["target"]
        for key in sorted(set(windows[source]) | set(windows[target])):
            a, b = windows[source].get(key, set()), windows[target].get(key, set())
            if len(a | b) < min_documents:
                continue
            side, fixed = key
            source_phrase = fixed + source if side == "left" else source + fixed
            target_phrase = fixed + target if side == "left" else target + fixed
            result.append({"source_phrase": source_phrase, "target_phrase": target_phrase,
                "source_core": source, "target_core": target,
                "side": side, "fixed_context": fixed, "sense_entry_ids": pair["sense_entry_ids"],
                "documents": len(a | b), "source_documents": len(a), "target_documents": len(b),
                "both_forms_attested": bool(a and b),
                "source_example": examples.get((source, key)), "target_example": examples.get((target, key)),
                "flags": pair["flags"] + ["unsegmented_context_window", "phrase_boundaries_unverified"],
                "status": "review_only"})
    result.sort(key=lambda row: (-int(row["both_forms_attested"]), -row["documents"],
                                row["source_phrase"], row["target_phrase"]))
    return result[:limit], {"eligible_windows_before_limit": len(result),
        "both_forms_attested_before_limit": sum(row["both_forms_attested"] for row in result),
        "exported_windows": min(len(result), limit), "limit": limit}


def hypothesis_checks(entries):
    """Store concrete counterexamples; these are authored review probes."""
    probes = (
        ("如果", "只要", "如果密钥泄露，就需要更换。", "只要密钥泄露，就需要更换。",
         "Condition framing changes; equivalence requires full logical context."),
        ("所以", "之所以", "因为密钥泄露，所以需要更换。", "因为密钥泄露，之所以需要更换。",
         "The replacement breaks the causal construction."),
        ("或者", "还是", "可以选择文件或者目录。", "可以选择文件还是目录。",
         "Declarative alternatives and alternative questions have different syntax."),
        ("虽然", "尽管", "虽然成本较高，但是仍可实施。", "尽管成本较高，但是仍可实施。",
         "A plausible concessive pair; also inspect the imperative sense of 尽管."),
        ("解决", "化解", "这个方程很难解决。", "这个方程很难化解。",
         "The object restricts the verb sense; adding context does not guarantee equivalence."),
        ("保护", "维护", "应当保护个人隐私。", "应当维护个人隐私。",
         "A phrase candidate for review, not an approved equivalent."),
    )
    result = []
    for a, b, original, edited, reason in probes:
        supporting = [row["entry_id"] for row in entries
                      if row["relation"] == "=" and a in row["words"] and b in row["words"]]
        result.append({"source": a, "target": b, "same_synonym_entries": supporting,
                       "original": original, "edited": edited, "review_note": reason,
                       "provenance": "authored_diagnostic_not_corpus_observation"})
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict))
                             else value for key, value in row.items() if key in fields})


def render_report(cleaned, manifest, phrase_stats, checks):
    stats = cleaned["statistics"]
    lines = ["# Cilin cleaning and replacement discovery", "",
        "All exports are development data. No candidate is enabled for watermarking. "
        "Dictionary synonymy, frequency, and co-attestation do not prove contextual equivalence.", "",
        "## Cleaning", "",
        f"- Strict input decoding: {manifest['encoding']}; output: UTF-8.",
        f"- Raw atomic records: {stats['raw_atomic_records']}; relations: {stats['raw_relations']}.",
        f"- Clean atomic records: {stats['clean_atomic_records']}; relations: {stats['clean_relations']}.",
        f"- Conflicting codes: {len(stats['conflicting_codes'])}; quarantined records: {stats['quarantined_records']}.",
        f"- Removed duplicate word tokens: {stats['removed_duplicate_words']}.",
        f"- Exact duplicate records removed: {stats['exact_duplicate_records']}.",
        "- Conflicting records are isolated, never overwritten or merged. Original lines are retained.",
        "- Related (#) and standalone (@) entries are retained separately, excluded from pair discovery.",
        "- Multi-sense indexing includes quarantined records; class codes are not POS tags.", "",
        "## Routes", "", "| Route | Clean synonym groups |", "| --- | ---: |"]
    for route, count in sorted(stats["clean_synonym_routes"].items()):
        lines.append(f"| {route} | {count} |")
    lines += ["", "Content classes A-J require phrase/object/context review. Kb/Kc are a "
        "function-expression review queue, not a safe-substitution list. Other K classes include "
        "adverbs, particles, interjections and sound imitation. L requires register review.", "",
        "## Corpus discovery", "",
        f"Unique original articles: {manifest['corpus'].get('unique_natural_articles', 0)}. "
        "Inputs are lexicon-development material, not held-out evaluation.",
        "Counts are literal substring matches, not segmented word frequencies. Candidate pairs "
        "require a shared clean '=' record and sufficient union document coverage. Pair exports "
        "are capped per route; they are not an exhaustive dictionary pairing.",
        f"Pair statistics: {manifest['pair_statistics']}",
        f"Phrase-window statistics: {phrase_stats}", "",
        "Phrase windows attach 2-4 adjacent Han characters to a content word. These windows "
        "are not parsed phrases; partial words and invalid constructions remain possible. "
        "Both observed forms are ranked first, but co-attestation is not semantic approval. "
        "Unobserved counterparts are explicit proposals, never counted as observed.", "",
        "## Function-word hypothesis checks", "",
        "The following examples are authored diagnostics, not measured corpus replacements.", "",
        "| Pair | Shared clean entries | Original | Proposed replacement | Review note |",
        "| --- | --- | --- | --- | --- |"]
    for row in checks:
        lines.append(f"| {row['source']} / {row['target']} | {', '.join(row['same_synonym_entries'])} | "
                     f"{row['original']} | {row['edited']} | {row['review_note']} |")
    lines += ["", "## Next review steps", "",
        "1. Prefer recurring, complete phrases; check the core sense, argument structure, "
        "negation, modality, register and technical compounds in both directions.",
        "2. Review function expressions within their full construction; do not auto-enable all K entries.",
        "3. Resolve existing-lexicon overlaps and polysemous ownership before enabling pairs. "
        "Retain deterministic eligibility and canonical anchors for blind detection.",
        "4. Measure incremental deduplicated detector evidence, semantic quality, false positives "
        "and robustness on separate calibration/evaluation corpora; version the lexicon.",
        "5. Check upstream data permissions before redistribution; no license was inferred from availability.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--encoding", default="gbk")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-corpus", type=Path, nargs="+", default=[])
    parser.add_argument("--min-documents", type=int, default=2)
    parser.add_argument("--pair-limit-per-route", type=int, default=2000)
    parser.add_argument("--phrase-limit", type=int, default=2000)
    args = parser.parse_args(argv)
    try:
        if min(args.min_documents, args.pair_limit_per_route, args.phrase_limit) < 1:
            raise ValueError("document minimum and export limits must be positive")
        if args.output_dir.exists():
            raise ValueError("output directory already exists; choose a new run directory")
        data = args.source.read_bytes()
        cleaned = clean_cilin(data, args.encoding)
        if not cleaned["entries"]:
            raise ValueError("no usable atomic entries found")
        articles, corpus_manifest = load_originals(args.input_corpus) if args.input_corpus else ([], {})
        observations = word_observations(cleaned["entries"], articles)
        pairs, pair_stats = pair_candidates(cleaned, observations, args.min_documents, args.pair_limit_per_route)
        phrases, phrase_stats = phrase_windows(pairs, articles, args.min_documents, args.phrase_limit)
        checks = hypothesis_checks(cleaned["entries"])
        manifest = {"analysis_version": VERSION, "source": str(args.source.resolve()),
            "source_sm3": sm3(data), "encoding": args.encoding,
            "script_sm3": sm3(Path(__file__).read_bytes()),
            "corpus_loader_sm3": sm3((ROOT / "scripts/watermark_vocabulary_inventory.py").read_bytes()),
            "existing_lexicon": [(group.group_id, group.alternatives) for group in GROUPS],
            "corpus": corpus_manifest, "min_documents": args.min_documents,
            "pair_statistics": pair_stats, "phrase_statistics": phrase_stats,
            "candidate_status": "review_only", "runtime_lexicon_modified": False}
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, rows in (("cleaned_entries", cleaned["entries"]), ("headers", cleaned["headers"]),
                           ("quarantine", cleaned["quarantine"]),
                           ("duplicate_records", cleaned["duplicate_records"]),
                           ("synonyms", [row for row in cleaned["entries"] if row["relation"] == "="]),
                           ("related", [row for row in cleaned["entries"] if row["relation"] == "#"]),
                           ("standalone", [row for row in cleaned["entries"] if row["relation"] == "@"]),
                           ("pair_candidates", pairs), ("phrase_windows", phrases)):
            write_jsonl(args.output_dir / f"{name}.jsonl", rows)
        for name, value in (("manifest", manifest), ("statistics", cleaned["statistics"]),
                            ("word_senses", cleaned["word_senses"]),
                            ("word_observations", observations), ("hypothesis_checks", checks)):
            write_json(args.output_dir / f"{name}.json", value)
        write_csv(args.output_dir / "pair_candidates.csv", pairs,
            ("source", "target", "route", "first_code", "sense_entry_ids", "documents",
             "source_documents", "target_documents", "source_senses", "target_senses",
             "existing_pair", "flags", "status"))
        write_csv(args.output_dir / "phrase_windows.csv", phrases,
            ("source_phrase", "target_phrase", "source_core", "target_core", "side", "fixed_context",
             "documents", "source_documents", "target_documents", "both_forms_attested",
             "sense_entry_ids", "source_example", "target_example", "flags", "status"))
        (args.output_dir / "report.md").write_text(
            render_report(cleaned, manifest, phrase_stats, checks), encoding="utf-8")
        print(json.dumps({"statistics": cleaned["statistics"], "pairs": pair_stats,
                          "phrases": phrase_stats, "report": str(args.output_dir / "report.md")},
                         ensure_ascii=False, indent=2))
        return 0
    except (OSError, UnicodeError, ValueError, LookupError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
