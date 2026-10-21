"""Inventory original corpus vocabulary without registering new carriers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.corpus.discovery import _EDGE_STOP, discover_vocabulary  # noqa: E402
from app.services.corpus.generator import _group_evidence_counts  # noqa: E402
from app.services.watermark.features import IndependentFeatureWatermarker  # noqa: E402
from app.services.watermark.lexicon import GROUPS, LEXICON_VERSION, WORD_TO_GROUP  # noqa: E402


# These are proposals for sentence-level review, not authorized substitutions.
REVIEW_PAIRS = (
    ("如果", "假如", "conditional", "Use in conditional clauses; inspect fixed compounds."),
    ("即使", "即便", "conditional", "Preserve concessive clause structure."),
    ("无论", "不论", "conditional", "Preserve the scope and following alternatives."),
    ("不一定", "未必", "conditional", "Preserve negation scope and modality."),
    ("此时", "这时", "conditional", "Require the same temporal or scenario reference."),
    ("接着", "随后", "conditional", "Require temporal sequencing, not a literal verb."),
    ("之后", "此后", "conditional", "Preserve the time reference and grammatical role."),
    ("最后", "最终", "conditional", "Distinguish list ordering from an eventual outcome."),
    ("生成", "产生", "contextual", "Exclude formal names such as key-generation algorithms; review technical meaning and verb arguments."),
    ("说明", "解释", "contextual", "Use only as an explanatory verb; exclude documentation nouns and formal names."),
    ("说明", "表明", "contextual", "Use only for an evidential conclusion such as this indicates; exclude explaining a concept and documentation nouns."),
    ("确认", "核实", "contextual", "Require a factual checking action; exclude confirmation messages and protocol operations."),
    ("检查", "核查", "contextual", "Review object and technical terminology; not every automated check is a manual audit."),
    ("核对", "比对", "contextual", "Require a comparison against the same reference, not a changed verification requirement."),
    ("确保", "保证", "contextual", "Preserve certainty, prerequisites, and who provides the assurance."),
    ("保持", "维持", "contextual", "Require the same retained state and natural grammatical construction."),
    ("修改", "更改", "contextual", "Exclude identifiers, quoted commands, and fixed interface labels."),
    ("获取", "取得", "contextual", "Preserve whether acquisition is permitted and what object is acquired."),
    ("传输", "传送", "contextual", "Use for sending data; preserve formal protocol and operation names."),
    ("接收者", "接收方", "contextual", "Refer to the same recipient role; retain explicit actor definitions."),
    ("发送者", "发送方", "contextual", "Refer to the same sender role; retain explicit actor definitions."),
    ("攻击者", "攻击方", "contextual", "Preserve the same threat-model actor and capabilities."),
    ("服务器", "服务端", "contextual", "A machine and a software endpoint can differ; review the full clause."),
    ("浏览器", "网页浏览器", "contextual", "Expand only when the source refers to a web browser."),
    ("也就是说", "换句话说", "existing_group_extension", "Extend the existing expression family rather than adding an overlapping group."),
    ("简单来说", "简要地说", "existing_group_extension", "Review discourse function and extend the existing group without overlap."),
    ("总体而言", "整体来看", "existing_group_extension", "Review summary scope and extend the existing group without overlap."),
)
_HAN_RUN = re.compile(r"[\u4e00-\u9fff]+")


def _sm3(data: bytes) -> str:
    return hashlib.new("sm3", data).hexdigest()


def load_originals(paths: list[Path]) -> tuple[list[dict], dict]:
    unique: dict[str, dict] = {}
    sources = []
    controlled = []
    for path in sorted(paths):
        data = path.read_bytes()
        rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        source_rows = 0
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                raise ValueError(f"invalid text record: {path}:{index}")
            provenance = {"path": str(path.resolve()), "id": str(row.get("id", index))}
            if "target_groups" in row:
                controlled.append({**provenance, "characters": len(row["text"])})
                continue
            source_rows += 1
            digest = _sm3(row["text"].encode("utf-8"))
            if digest not in unique:
                unique[digest] = {
                    "id": f"article-{len(unique) + 1:03d}", "text": row["text"],
                    "sm3": digest, "sources": [],
                }
            unique[digest]["sources"].append(provenance)
        sources.append({"path": str(path.resolve()), "sm3": _sm3(data),
                        "records": len(rows), "natural_records": source_rows})
    if not unique:
        raise ValueError("no original natural articles found")
    return list(unique.values()), {
        "sources": sources, "natural_source_records": sum(item["natural_records"] for item in sources),
        "unique_natural_articles": len(unique), "excluded_controlled_articles": controlled,
        "deduplication": "exact UTF-8 text SM3; attacks, watermarked copies, and nested snapshots are not input corpora",
    }


def _examples(articles: list[dict], terms: tuple[str, ...], limit: int = 3) -> list[dict]:
    examples = []
    for article in articles:
        for term in terms:
            start = article["text"].find(term)
            if start >= 0:
                examples.append({"id": article["id"], "term": term,
                                 "context": article["text"][max(0, start - 30):start + len(term) + 45]})
                break
        if len(examples) == limit:
            break
    return examples


def count_substrings(articles: list[dict], min_occurrences: int = 3, min_documents: int = 2) -> list[dict]:
    occurrences, documents = Counter(), Counter()
    for article in articles:
        local = Counter()
        for run in _HAN_RUN.findall(article["text"]):
            for length in range(1, 9):
                local.update(run[index:index + length] for index in range(len(run) - length + 1))
        occurrences.update(local)
        documents.update(local.keys())
    rows = [{"text": text, "characters": len(text), "occurrences": count,
             "documents": documents[text], "document_fraction": documents[text] / len(articles),
             "edge_filter_pass": len(text) > 1 and text[0] not in _EDGE_STOP and text[-1] not in _EDGE_STOP,
             "existing_exact_group": WORD_TO_GROUP[text].group_id if text in WORD_TO_GROUP else None}
            for text, count in occurrences.items()
            if count >= min_occurrences and documents[text] >= min_documents]
    return sorted(rows, key=lambda row: (-row["documents"], -row["occurrences"], row["text"]))


def review_candidates(articles: list[dict]) -> list[dict]:
    rows = []
    for source, target, category, constraint in REVIEW_PAIRS:
        pattern = re.compile("|".join(re.escape(word) for word in sorted((source, target), key=len, reverse=True)))
        local_counts = [Counter(match.group() for match in pattern.finditer(article["text"])) for article in articles]
        counts = {word: sum(local[word] for local in local_counts) for word in (source, target)}
        documents = sum(bool(local) for local in local_counts)
        if not documents:
            continue
        rows.append({"source": source, "alternative": target, "category": category,
                     "occurrences": sum(counts.values()), "documents": documents,
                     "document_fraction": documents / len(articles), "form_counts": counts,
                     "status": "proposal only; requires bidirectional sentence review",
                     "existing_form_groups": sorted({WORD_TO_GROUP[word].group_id
                                                      for word in (source, target) if word in WORD_TO_GROUP}),
                     "constraint": constraint, "examples": _examples(articles, (source, target))})
    return sorted(rows, key=lambda row: (-row["documents"], -row["occurrences"], row["source"]))


def build_inventory(articles: list[dict]) -> dict:
    samples = [(article["id"], article["text"]) for article in articles]
    discovery = discover_vocabulary(samples)
    counts = [_group_evidence_counts(text) for _, text in samples]
    group_totals = Counter()
    for local in counts:
        group_totals.update(local)
    unowned = [{"group_id": group.group_id, "alternatives": group.alternatives,
                "selected_contexts": group_totals[group.group_id]}
               for group in GROUPS if group_totals[group.group_id]
               and IndependentFeatureWatermarker.channel_for_group(group.group_id) is None]
    return {
        "analysis_version": "cross-corpus-vocabulary-inventory-v1", "lexicon_version": LEXICON_VERSION,
        "documents": len(articles), "total_characters": sum(len(article["text"]) for article in articles),
        "review_candidates": review_candidates(articles), "existing_groups": discovery["existing_groups"],
        "reference_terms": discovery["reference_terms"], "discovered_substrings": discovery["discovered_substrings"],
        "coverage_summary": discovery["coverage_summary"], "coverage": discovery["coverage"],
        "registered_but_unowned": unowned,
        "all_registered_context_diagnostic": {
            "mean_contexts": sum(sum(local.values()) for local in counts) / len(articles),
            "documents_at_least_20": sum(sum(local.values()) >= 20 for local in counts),
            "note": "Public context-count diagnostic only; not a new embedding/detection result.",
        },
        "articles": [{key: value for key, value in article.items() if key != "text"} for article in articles],
    }


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, tuple))
                             else value for key, value in row.items()})


def write_report(output: Path, report: dict, substrings: list[dict], manifest: dict) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("analysis.json", report), ("manifest.json", manifest)):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _csv(output / "frequent_substrings.csv", substrings)
    _csv(output / "review_candidates.csv", report["review_candidates"])
    _csv(output / "existing_groups.csv", report["existing_groups"])
    _csv(output / "technical_terms.csv", report["reference_terms"])
    lines = ["# Cross-corpus vocabulary inventory", "",
             f"Original natural articles: {report['documents']}; characters: {report['total_characters']}.",
             f"Controlled generation records excluded from natural-frequency ranking: {len(manifest['excluded_controlled_articles'])}.", "",
             "Counts are descriptive substring matches, not Chinese word segmentation. Nested terms overlap. "
             "The full CSV includes frequent 1-8 character Han substrings; the table below uses a heuristic edge filter. "
             "High frequency does not establish synonymy, safety, independence, or detection performance.", "",
             "## Current carrier coverage", "",
             f"Mean independent evidence: {report['coverage_summary']['mean_independent_evidence']:.2f}; "
             f"articles with >=20 items: {report['coverage_summary']['documents_meeting_20_evidence']}/{report['documents']}.", "",
             "### Registered pairs not assigned to an independent channel", "",
             "| Group | Alternatives | Selected contexts |", "| --- | --- | ---: |"]
    for row in report["registered_but_unowned"]:
        lines.append(f"| {row['group_id']} | {' / '.join(row['alternatives'])} | {row['selected_contexts']} |")
    diagnostic = report["all_registered_context_diagnostic"]
    lines += ["", f"Counting all registered pairs gives {diagnostic['mean_contexts']:.2f} contexts/article "
              f"and {diagnostic['documents_at_least_20']}/{report['documents']} articles with >=20 contexts. "
              "This is a coverage diagnostic, not measured performance after any algorithm change.", "",
              "## Frequent observed phrases", "",
              "| Phrase | Occurrences | Articles |", "| --- | ---: | ---: |"]
    for row in [row for row in substrings if row["edge_filter_pass"]][:80]:
        lines.append(f"| {row['text']} | {row['occurrences']} | {row['documents']} |")
    lines += ["", "## Proposed replacement families for review", "",
              "These families are not registered or enabled. Some alternatives have never appeared "
              "in the corpus. Fixed technical compounds, grammar, scope, and both replacement directions "
              "must be reviewed. Family counts use longest non-overlapping matches of both forms, "
              "but can still include occurrences inside larger words. Different proposed families "
              "can share a source and must not be added together as independent evidence.", "",
              "| Family | Occurrences | Articles | Review category | Constraint |",
              "| --- | ---: | ---: | --- | --- |"]
    for row in report["review_candidates"]:
        lines.append(f"| {row['source']} / {row['alternative']} | {row['occurrences']} | {row['documents']} | "
                     f"{row['category']} | {row['constraint']} |")
    lines += ["", "## Candidate examples", ""]
    for row in report["review_candidates"][:20]:
        lines.append(f"### {row['source']} / {row['alternative']}")
        lines.append("")
        for example in row["examples"]:
            lines.append(f"- {example['id']}: {example['context'].replace(chr(10), ' ')}")
        lines.append("")
    lines += ["## Limits and next steps", "",
              "Prefer auditing unassigned existing pairs, then testing common discourse expressions "
              "and contextual verbs. Preserve technical role distinctions such as public/private keys "
              "and encryption/signing. General words such as content, data, and security have no "
              "universal interchangeable alternative. Review complete phrases rather than replacing every frequent substring.", "",
              "This corpus was used for lexicon development. Any coverage gain needs new-version "
              "embedding, held-out naturalness checks, false-positive calibration, and paired robustness "
              "evaluation. Unchanged copies and attack variants are excluded from discovery.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-corpus", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        paths = args.input_corpus or sorted((ROOT / "outputs").glob("*/corpus.jsonl"))
        articles, manifest = load_originals(paths)
        report = build_inventory(articles)
        substrings = count_substrings(articles)
        manifest.update({"analysis_version": report["analysis_version"], "frequent_substrings": len(substrings),
                         "counting": "1-8 character Han substrings; >=3 occurrences in >=2 unique original articles",
                         "script_sm3": _sm3(Path(__file__).read_bytes())})
        write_report(args.output_dir, report, substrings, manifest)
        print(f"已统计 {report['documents']} 篇自然文章，{report['total_characters']} 字符；"
              f"输出 {len(substrings)} 条高频片段和 {len(report['review_candidates'])} 组待审查替换候选。")
        print(f"报告：{args.output_dir / 'report.md'}")
        return 0
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
