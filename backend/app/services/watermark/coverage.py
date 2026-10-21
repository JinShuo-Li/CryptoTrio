"""Corpus loading and carrier-coverage reports for feature experiments."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from .core import Watermarker
from .features import INDEPENDENT_CHANNEL_GROUPS, INDEPENDENT_FEATURE_CHANNELS, INDEPENDENT_FEATURE_VERSION
from .lexicon import (
    CARRIER_POLICY_VERSION,
    DOMAINS,
    EXPRESSION_PATTERN,
    GROUPS,
    LEXICON_VERSION,
    SENTENCE_PATTERN,
    WORD_TO_GROUP,
    carrier_context,
    is_safe_carrier,
    is_selected_carrier,
)


def load_samples(filename: str) -> list[tuple[str, str]]:
    """Load the shared ``{id, text}`` JSONL format with strict validation."""
    samples = []
    seen = set()
    with Path(filename).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise ValueError(f"Line {line_number} must contain a text string.")
            sample_id = item.get("id", str(line_number))
            if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                raise ValueError(f"Line {line_number} must have a unique, non-empty string id.")
            Watermarker._validate_text(item["text"])
            seen.add(sample_id)
            samples.append((sample_id, item["text"]))
    if not samples:
        raise ValueError("The evaluation corpus must contain at least one sample.")
    return samples


def analyze_text_coverage(text: str, min_evidence: int = 20) -> dict[str, object]:
    """Count raw occurrences and deduplicated evidence for each owner channel.

    Coverage does not use a secret key.  It measures whether a document has
    enough publicly recognized carriers before expensive embedding or review.
    """
    Watermarker._validate_text(text)
    if type(min_evidence) is not int or min_evidence < 1:
        raise ValueError("min_evidence must be a positive integer.")

    all_occurrences = Counter()
    all_groups: set[str] = set()
    channel_occurrences = Counter()
    domain_raw = Counter()
    domain_safe = Counter()
    domain_selected = Counter()
    channel_groups: dict[str, set[str]] = {
        channel: set() for channel in INDEPENDENT_FEATURE_CHANNELS
    }
    channel_evidence: dict[str, set[tuple[str, str]]] = {
        channel: set() for channel in INDEPENDENT_FEATURE_CHANNELS
    }
    sentence_count = 0
    for sentence_match in SENTENCE_PATTERN.finditer(text):
        sentence_count += 1
        sentence = sentence_match.group()
        sentence_groups: set[str] = set()
        for match in EXPRESSION_PATTERN.finditer(sentence):
            group = WORD_TO_GROUP[match.group()]
            group_id = group.group_id
            all_occurrences[group_id] += 1
            all_groups.add(group_id)
            domain_raw[group.domain] += 1
            if is_safe_carrier(sentence, match.start(), match.end()):
                domain_safe[group.domain] += 1
            if not is_selected_carrier(sentence, match.start(), match.end()):
                continue
            domain_selected[group.domain] += 1
            context = carrier_context(sentence, match.start(), match.end())
            for channel, group_ids in INDEPENDENT_CHANNEL_GROUPS.items():
                if group_id not in group_ids:
                    continue
                channel_occurrences[channel] += 1
                channel_groups[channel].add(group_id)
                if group_id in sentence_groups:
                    continue
                sentence_groups.add(group_id)
                channel_evidence[channel].add((context, group_id))

    channels = {
        channel: {
            "candidate_occurrences": channel_occurrences[channel],
            "evidence_count": len(channel_evidence[channel]),
            "unique_group_count": len(channel_groups[channel]),
            "group_occurrences": {
                group_id: all_occurrences[group_id]
                for group_id in sorted(channel_groups[channel])
            },
            "meets_min_evidence": len(channel_evidence[channel]) >= min_evidence,
        }
        for channel in INDEPENDENT_FEATURE_CHANNELS
    }
    group_domains = {group.group_id: group.domain for group in GROUPS}
    domain_evidence = Counter(
        group_domains[group_id]
        for evidence in channel_evidence.values() for _, group_id in evidence
    )
    return {
        "characters": len(text),
        "sentence_count": sentence_count,
        "candidate_occurrences": sum(all_occurrences.values()),
        "candidate_group_count": len(all_groups),
        "carrier_occurrences": sum(channel_occurrences.values()),
        "carrier_evidence_count": sum(
            len(channel_evidence[channel]) for channel in INDEPENDENT_FEATURE_CHANNELS
        ),
        "channels": channels,
        "domains": {
            domain: {
                "raw_occurrences": domain_raw[domain],
                "safe_occurrences": domain_safe[domain],
                "selected_occurrences": domain_selected[domain],
                "evidence_count": domain_evidence[domain],
            }
            for domain in DOMAINS
        },
    }


def coverage_report(
    samples: list[tuple[str, str]], min_evidence: int = 20
) -> dict[str, object]:
    """Build document-level and aggregate coverage statistics."""
    if not samples:
        raise ValueError("The coverage corpus must contain at least one sample.")
    analyses = [
        {"id": sample_id, **analyze_text_coverage(text, min_evidence)}
        for sample_id, text in samples
    ]
    channels = {}
    for channel in INDEPENDENT_FEATURE_CHANNELS:
        entries = [item["channels"][channel] for item in analyses]
        channels[channel] = {
            "documents": len(entries),
            "documents_meeting_min_evidence": sum(
                item["meets_min_evidence"] for item in entries
            ),
            "total_candidate_occurrences": sum(
                item["candidate_occurrences"] for item in entries
            ),
            "total_evidence_count": sum(item["evidence_count"] for item in entries),
            "mean_evidence_count": sum(item["evidence_count"] for item in entries)
            / len(entries),
            "mean_unique_group_count": sum(
                item["unique_group_count"] for item in entries
            )
            / len(entries),
        }
    return {
        "coverage_version": INDEPENDENT_FEATURE_VERSION,
        "lexicon_version": LEXICON_VERSION,
        "carrier_policy_version": CARRIER_POLICY_VERSION,
        "documents": len(analyses),
        "min_evidence": min_evidence,
        "corpus_sm3": hashlib.new(
            "sm3",
            json.dumps(samples, ensure_ascii=False, separators=(",", ":")).encode(),
        ).hexdigest(),
        "channels": channels,
        "samples": analyses,
    }
