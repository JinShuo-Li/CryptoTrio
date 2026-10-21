"""Import Cilin candidates, audit ambiguity, and trial explicit experimental lexicons."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from app.services.watermark.catalog import (  # noqa: E402
    ExperimentalLexicon, catalog_document, group_for_pair,
)
from app.services.watermark.features import IndependentFeatureWatermarker  # noqa: E402
from app.services.watermark.lexicon import GROUPS, WORD_TO_GROUP  # noqa: E402
from cilin_inventory import HAN_WORD, sm3, write_csv, write_json, write_jsonl  # noqa: E402
from cilin_review_rules import REVIEW_VERSION, REJECT_PAIRS, review_proposals  # noqa: E402
from watermark_vocabulary_inventory import load_originals  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def audit_import(entries, senses):
    """Import every clean group, but never treat structural checks as semantic review."""
    audits, provisional = [], []
    denied = {frozenset((a, b)): reason for a, b, reason in REJECT_PAIRS}
    for row in entries:
        removed, eligible = [], []
        for word in row["words"]:
            reasons = []
            if not HAN_WORD.fullmatch(word):
                reasons.append("unsupported_length_or_script")
            if len(senses[word]) != 1:
                reasons.append("multiple_dictionary_senses")
            if any(word in old or old in word for old in WORD_TO_GROUP):
                reasons.append("base_lexicon_overlap")
            if reasons:
                removed.append({"word": word, "reasons": reasons})
            else:
                eligible.append(word)
        reasons = []
        if row["relation"] != "=":
            reasons.append("not_synonyms")
        if row["route"] not in ("content_phrase_review", "function_context_review"):
            reasons.append("register_or_other_K_requires_special_review")
        # Do not invent a binary partition by arbitrarily choosing among a
        # larger word family, even when some of its alternatives were removed.
        if len(row["words"]) != 2:
            reasons.append("nonbinary_original_group")
        if len(eligible) != 2:
            reasons.append("not_two_eligible_alternatives")
        elif len(eligible[0]) != len(eligible[1]):
            reasons.append("unequal_length_requires_context_review")
        if any(pair <= set(row["words"]) for pair in denied):
            reasons.append("semantic_rejection")
        status = "rejected_or_deferred" if reasons else "rule_screened_not_semantically_approved"
        audit = {"entry_id": row["entry_id"], "code": row["code"], "words": row["words"],
                       "removed_words": removed, "eligible_words": eligible,
                       "reasons": reasons, "status": status}
        audits.append(audit)
        if not reasons:
            provisional.append((group_for_pair(*eligible), audit))
    # Whole-expression nesting is excluded in the broad trial to keep a
    # dictionary extension from changing its own match boundaries.
    groups, used = [], set(WORD_TO_GROUP)
    for group, audit in sorted(provisional, key=lambda item: item[0].group_id):
        if any(a in b or b in a for a in group.alternatives for b in used):
            audit["reasons"].append("nested_experimental_expressions")
            audit["status"] = "rejected_or_deferred"
            continue
        groups.append(group)
        used.update(group.alternatives)
    return audits, groups


def reviewed_groups(entries):
    pairs = defaultdict(list)
    for row in entries:
        if row["relation"] == "=":
            for proposal in review_proposals():
                if proposal["source_core"] in row["words"] and proposal["target_core"] in row["words"]:
                    pairs[(proposal["source_core"], proposal["target_core"])].append(row["entry_id"])
    approved, reviews, used = [], [], set(WORD_TO_GROUP)
    for proposal in review_proposals():
        row = {**proposal, "dictionary_entries": sorted(set(pairs.get((
            proposal["source_core"], proposal["target_core"]), [])))}
        if not row["dictionary_entries"]:
            row.update(status="rejected", reason="core_pair_not_in_shared_clean_synonym_group")
        elif proposal["source"] in used or proposal["target"] in used:
            row.update(status="rejected", reason="expression_already_owned")
        elif any(a in b or b in a for a in (proposal["source"], proposal["target"])
                 for group in approved for b in group.alternatives):
            row.update(status="deferred", reason="nested_reviewed_expressions")
        else:
            group = group_for_pair(proposal["source"], proposal["target"])
            approved.append(group)
            used.update(group.alternatives)
            row.update(status="accepted_experimental", reason=proposal["review_note"], group_id=group.group_id)
        reviews.append(row)
    return approved, reviews


def evaluate_catalogs(catalogs, articles, trials=4):
    """Development-only paired recount with public keys and no threshold tuning."""
    summaries, records, edit_examples = {}, [], defaultdict(list)
    for name, catalog in catalogs.items():
        counters = Counter()
        for trial in range(trials):
            key = bytes.fromhex(sm3(f"public-cilin-development-key-v1:{trial}".encode()))
            marker = IndependentFeatureWatermarker(key, lexicon=catalog)
            for article in articles:
                original = marker.detect(article["text"])
                embedded = marker.embed(article["text"])
                detected = marker.detect(embedded.text)
                second = marker.embed(embedded.text)
                if second.text != embedded.text:
                    raise ValueError(f"Non-idempotent experimental embedding: {name}/{article['id']}")
                counters.update({"samples": 1, "plain_positive": original.verdict == "watermark_supported",
                    "marked_positive": detected.verdict == "watermark_supported",
                    "insufficient": detected.verdict == "insufficient_evidence",
                    "evidence": detected.evidence_count, "edits": embedded.applied_edits,
                    "canonical_rejections": len(embedded.review_errors)})
                records.append({"profile": name, "trial": trial, "article": article["id"],
                    "original_detection": asdict(original), "marked_detection": asdict(detected),
                    "embedding": asdict(embedded)})
                if name == "reviewed":
                    for edit in embedded.edits:
                        if not edit.group_id.startswith("cx"):
                            continue
                        counters["new_pair_edits"] += 1
                        if len(edit_examples[edit.group_id]) < 3:
                            edit_examples[edit.group_id].append({"article": article["id"], "trial": trial,
                                "source": edit.source, "target": edit.target,
                                "context": article["text"][max(0, edit.start - 30):edit.end + 40]})
        count = counters["samples"]
        summaries[name] = {**dict(counters), "mean_evidence": counters["evidence"] / count if count else None,
            "mean_edits": counters["edits"] / count if count else None,
            "total_groups": len(GROUPS) if catalog is None else len(catalog.GROUPS),
            "calibrated": False, "purpose": "lexicon_development_not_held_out_evaluation"}
    return summaries, records, dict(edit_examples)


def render_report(stats, summaries, reviews):
    lines = ["# Cilin experimental lexicon expansion", "",
        "Every cleaned synonym group was imported into an audit pool. The default 66-group "
        "lexicon is unchanged. The two JSON lexicons require explicit selection.", "",
        f"Imported synonym groups: {stats['imported_groups']}. "
        f"Broad rule-screened extra pairs: {stats['rule_screened_extra_pairs']}. "
        f"Agent-reviewed extra pairs: {stats['reviewed_extra_pairs']}.", "",
        "## Audit", "",
        "The broad profile excludes known multiple-sense words, non-Han/short forms, "
        "overlaps with the base lexicon, nonbinary families, unequal-length forms, "
        "register-sensitive classes and explicit semantic rejects. It is NOT semantically approved. "
        "Single dictionary membership does not prove lack of ambiguity.", "",
        "The reviewed profile uses authored phrase/construction constraints, checks both cores "
        "belong to a shared cleaned synonym entry, and enforces unique expression ownership. "
        "Known polysemous cores can be rescued only as a reviewed full construction. "
        "This is agent review, not human validation or a guarantee in unseen contexts.", "",
        "## Development trial", "",
        "Same 60-source collection where available, four public-key trials by default, "
        "threshold 0.8 and minimum evidence 20. Each profile re-embeds the same originals. "
        "Catalog versions enter the keyed target, so preferred variants also change. "
        "Samples across keys are repeated observations of the same articles, not independent documents.", "",
        "| Profile | Groups | Marked positives / samples | Plain positives | Insufficient | Mean evidence | Mean edits |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for name, row in summaries.items():
        lines.append(f"| {name} | {row['total_groups']} | {row.get('marked_positive', 0)}/{row.get('samples', 0)} | "
                     f"{row.get('plain_positive', 0)} | {row.get('insufficient', 0)} | "
                     f"{row['mean_evidence'] or 0:.2f} | {row['mean_edits'] or 0:.2f} |")
    lines += ["", "Coverage gains are descriptive. These are cryptography/security development "
        "articles, not a new-domain benchmark. No detection improvement or false-positive control "
        "is established outside this sample. Uncalibrated p-values are not source probabilities.", "",
        "## Reviewed pairs", "", "| Source | Target | Status | Reason |", "| --- | --- | --- | --- |"]
    for row in reviews:
        lines.append(f"| {row['source']} | {row['target']} | {row['status']} | {row['reason']} |")
    lines += ["", "Review actual edits in reviewed_edit_examples.json and trial_records.jsonl before "
        "promoting any profile. Unobserved constructions have dictionary support and agent review "
        "but no empirical naturalness result. Additional corpus domains, human review and separate "
        "calibration/evaluation are required for a generalization claim.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        if args.output_dir.exists():
            raise ValueError("Output directory already exists; choose a new directory")
        if args.trials < 1:
            raise ValueError("Trials must be positive")
        entries = read_jsonl(args.inventory_dir / "synonyms.jsonl")
        if any(row["relation"] != "=" for row in entries):
            raise ValueError("Synonym import contains a non-synonym record")
        senses = json.loads((args.inventory_dir / "word_senses.json").read_text())
        prior = json.loads((args.inventory_dir / "manifest.json").read_text())
        paths = []
        for source in prior["corpus"].get("sources", []):
            path = Path(source["path"])
            if sm3(path.read_bytes()) != source["sm3"]:
                raise ValueError(f"Corpus changed since inventory: {path}")
            paths.append(path)
        articles, corpus_manifest = load_originals(paths) if paths else ([], {})
        audits, broad = audit_import(entries, senses)
        reviewed, reviews = reviewed_groups(entries)
        if not reviewed:
            raise ValueError("No reviewed pairs have dictionary support")
        documents = {"rule_screened": catalog_document(broad, review_status="rules_only_unapproved"),
                     "reviewed": catalog_document(reviewed, review_status="agent_reviewed_experimental")}
        catalogs = {"baseline": None, "rule_screened": ExperimentalLexicon(broad),
                    "reviewed": ExperimentalLexicon(reviewed)}
        summaries, records, examples = evaluate_catalogs(catalogs, articles, args.trials)
        stats = {"imported_groups": len(entries), "rule_screened_extra_pairs": len(broad),
                 "reviewed_extra_pairs": len(reviewed),
                 "reviewed_pairs_with_trial_edits": len(examples),
                 "reviewed_pairs_without_trial_edits": len(reviewed) - len(examples),
                 "audit_statuses": dict(Counter(row["status"] for row in audits)),
                 "audit_reasons": dict(Counter(reason for row in audits for reason in row["reasons"])),
                 "removed_word_reasons": dict(Counter(reason for row in audits
                     for item in row["removed_words"] for reason in item["reasons"])),
                 "review_statuses": dict(Counter(row["status"] for row in reviews)),
                 "unique_articles": len(articles), "trials": args.trials}
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_jsonl(args.output_dir / "imported_groups.jsonl", entries)
        write_jsonl(args.output_dir / "group_audit.jsonl", audits)
        write_jsonl(args.output_dir / "trial_records.jsonl", records)
        write_json(args.output_dir / "reviewed_edit_examples.json", examples)
        write_json(args.output_dir / "semantic_rejections.json", [
            {"source": a, "target": b, "reason": reason} for a, b, reason in REJECT_PAIRS])
        write_json(args.output_dir / "statistics.json", stats)
        write_json(args.output_dir / "comparison.json", summaries)
        write_json(args.output_dir / "pair_review.json", reviews)
        write_csv(args.output_dir / "pair_review.csv", reviews,
            ("source", "target", "source_core", "target_core", "status", "reason", "dictionary_entries"))
        for name, document in documents.items():
            write_json(args.output_dir / f"{name}.lexicon.json", document)
        write_json(args.output_dir / "manifest.json", {
            "review_version": REVIEW_VERSION, "corpus": corpus_manifest,
            "trials": args.trials, "threshold": 0.8, "min_evidence": 20,
            "public_key_derivation": "SM3(public-cilin-development-key-v1:{zero_based_trial})",
            "runtime_base_lexicon_modified": False,
            "input_digests": {name: sm3((args.inventory_dir / name).read_bytes()) for name in (
                "synonyms.jsonl", "word_senses.json", "manifest.json")},
            "code_digests": {str(path.relative_to(ROOT)): sm3(path.read_bytes()) for path in (
                Path(__file__), ROOT / "scripts/cilin_review_rules.py",
                ROOT / "backend/app/services/watermark/catalog.py",
                ROOT / "backend/app/services/watermark/core.py",
                ROOT / "backend/app/services/watermark/lexicon.py",
                ROOT / "backend/app/services/watermark/features.py")}})
        (args.output_dir / "report.md").write_text(render_report(stats, summaries, reviews), encoding="utf-8")
        print(json.dumps({"statistics": stats, "comparison": summaries,
                          "report": str(args.output_dir / "report.md")}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
