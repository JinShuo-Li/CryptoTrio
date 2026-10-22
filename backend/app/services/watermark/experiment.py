"""Deterministic edits and statistics shared by folder-based experiments."""

import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict


PROTOCOL_VERSION = "txt-study-edits-v1"
LEVELS = (0.1, 0.3, 0.5)
HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002ebef\U00030000-\U000323af]")
ENDS = re.compile(r"[。！？!?]+[”’\"』」）)]*")
BOUNDARIES = re.compile(r"[。！？!?\r\n]")
FACTS = re.compile(r"\d+(?:\.\d+)?(?:[%％]|千瓦时|摄氏度|小时|分钟|公里|元|件|天|本|年)?|[A-Za-z][A-Za-z0-9_-]*")
NEGATIONS = re.compile(r"不是|不能|不会|不得|不要|不可|没有|禁止|未必|必须")


def sm3(data):
    return hashlib.new("sm3", data).hexdigest()


def stable_seed(*parts):
    return int(sm3(json.dumps(parts, ensure_ascii=False).encode())[:16], 16)


def sentence_spans(text):
    """Partition exact text; decimals do not create sentence boundaries."""
    spans, start = [], 0
    for match in ENDS.finditer(text):
        if text[start:match.end()].strip():
            spans.append((start, match.end()))
            start = match.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    elif spans:
        spans[-1] = (spans[-1][0], len(text))
    return spans


def rounded_count(n, fraction):
    return min(n, max(1, math.floor(n * fraction + 0.5))) if n else 0


def attack_plan(text, seed):
    n = len(sentence_spans(text))
    deletion = list(range(n))
    wording = list(range(n))
    random.Random(stable_seed(seed, "delete")).shuffle(deletion)
    random.Random(stable_seed(seed, "wording")).shuffle(wording)
    cells = []
    for rate in LEVELS:
        delete_count = min(max(0, n - 1), rounded_count(n, rate))
        keep = min(n, max(1, math.ceil(n * (1 - rate)))) if n else 0
        left = (n - keep) // 2
        cells.append({"severity": rate, "delete_indices": sorted(deletion[:delete_count]),
            "wording_indices": sorted(wording[:rounded_count(n, rate)]),
            "excerpt_indices": list(range(left, left + keep))})
    return {"protocol_version": PROTOCOL_VERSION, "sentence_count": n, "seed": seed, "cells": cells}


def select_sentences(text, indices):
    spans = sentence_spans(text)
    return "".join(text[spans[i][0]:spans[i][1]] for i in sorted(indices))


def levenshtein(left, right):
    """Exact Unicode edit distance with common affixes removed first."""
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    left, right = left[start:], right[start:]
    end = 0
    while end < min(len(left), len(right)) and left[-end - 1] == right[-end - 1]:
        end += 1
    if end:
        left, right = left[:-end], right[:-end]
    if len(left) > len(right):
        left, right = right, left
    if not left:
        return len(right)
    # Myers' bit-vector recurrence keeps long-article comparisons practical.
    matches = {}
    for index, char in enumerate(left):
        matches[char] = matches.get(char, 0) | (1 << index)
    mask = (1 << len(left)) - 1
    high, positive, negative, score = 1 << (len(left) - 1), mask, 0, len(left)
    for char in right:
        equal = matches.get(char, 0)
        vertical = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        score += bool(plus & high) - bool(minus & high)
        plus, minus = (plus << 1) | 1, minus << 1
        positive = (minus | ~(vertical | plus)) & mask
        negative = (plus & vertical) & mask
    return score


def change_metrics(before, after):
    distance = levenshtein(before, after)
    return {"before_characters": len(before), "after_characters": len(after),
        "before_han": len(HAN.findall(before)), "after_han": len(HAN.findall(after)),
        "levenshtein_distance": distance,
        "character_edit_rate": distance / max(1, len(before), len(after)),
        "character_retention_rate": len(after) / max(1, len(before)),
        "number_identifier_tokens_preserved": Counter(FACTS.findall(before)) == Counter(FACTS.findall(after)),
        "semantic_preservation": "requires_human_review"}


def unique_object(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("Duplicate JSON field: " + k)
        obj[k] = v
    return obj


def validate_patch(sentence, response, sentence_index):
    """Validate a single explicit sentence-local span, including repetitions."""
    obj = json.loads(response, object_pairs_hook=unique_object)
    if not isinstance(obj, dict) or set(obj) != {"sentence_id", "edit"}:
        raise ValueError("Expected exactly sentence_id and edit")
    if obj["sentence_id"] != f"s{sentence_index + 1:04d}":
        raise ValueError("Wrong planned sentence ID")
    edit = obj["edit"]
    if edit is None:
        return None
    if not isinstance(edit, dict) or set(edit) != {"start", "end", "source", "target"}:
        raise ValueError("Expected one start/end/source/target object")
    start, end, source, target = (edit[k] for k in ("start", "end", "source", "target"))
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(sentence):
        raise ValueError("Invalid Unicode offsets")
    if not isinstance(source, str) or not isinstance(target, str) or sentence[start:end] != source:
        raise ValueError("Source mismatch at the planned offsets")
    if not target.strip() or source == target or max(len(source), len(target)) > 12:
        raise ValueError("Unchanged, empty, or oversized patch")
    if max(len(source), len(target)) / max(1, len(sentence)) > 0.2:
        raise ValueError("Patch exceeds 20% of the sentence")
    if BOUNDARIES.search(source + target):
        raise ValueError("Patch changes sentence boundaries")
    after = sentence[:start] + target + sentence[end:]
    if len(sentence_spans(after)) != len(sentence_spans(sentence)):
        raise ValueError("Patch changes sentence count")
    if Counter(FACTS.findall(sentence)) != Counter(FACTS.findall(after)):
        raise ValueError("Patch changes numbers, units, or identifiers")
    if Counter(NEGATIONS.findall(sentence)) != Counter(NEGATIONS.findall(after)):
        raise ValueError("Patch changes protected negation or obligation")
    return edit


def apply_patches(text, patches):
    spans, edits = sentence_spans(text), []
    for index, patch in patches.items():
        if patch:
            start, end = spans[index]
            sentence = text[start:end]
            if sentence[patch["start"]:patch["end"]] != patch["source"]:
                raise ValueError("Patch no longer matches sentence")
            edits.append((start + patch["start"], start + patch["end"], patch["target"]))
    result, cursor = [], 0
    for start, end, target in sorted(edits):
        if start < cursor:
            raise ValueError("Overlapping patches")
        result.extend((text[cursor:start], target))
        cursor = end
    result.append(text[cursor:])
    return "".join(result)


def empirical_p(score, controls):
    if not controls:
        raise ValueError("Empty calibration scores")
    if score is None:
        return 1.0
    return (1 + sum(value >= score for value in controls)) / (len(controls) + 1)


def combined_p(values):
    if not values or any(v is None for v in values):
        return None
    return min(1.0, len(values) * min(values))


def auc(positive, negative):
    if not positive or not negative:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in positive for n in negative) / (len(positive) * len(negative))


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"count": 0, "median": None, "q1": None, "q3": None, "mean": None}
    def quantile(q):
        index = (len(values) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)
    return {"count": len(values), "median": quantile(0.5), "q1": quantile(0.25),
        "q3": quantile(0.75), "mean": statistics.fmean(values)}


def cluster_interval(rows, field, repeats, seed):
    clusters = defaultdict(list)
    for row in rows:
        if row.get(field) is not None:
            clusters[row["topic_family_id"]].append(float(row[field]))
    if len(clusters) < 2 or repeats < 1:
        return None
    groups = list(clusters.values())
    rng = random.Random(seed)
    estimates = []
    for _ in range(repeats):
        sample = [rng.choice(groups) for _ in groups]
        estimates.append(sum(sum(g) for g in sample) / sum(len(g) for g in sample))
    estimates.sort()
    return [estimates[math.floor((repeats - 1) * 0.025)], estimates[math.ceil((repeats - 1) * 0.975)]]


def aggregate(rows, *, bootstrap=2000, seed=42):
    """Keep planned denominators and distinguish missing decisions from negatives."""
    groups = defaultdict(list)
    for row in rows:
        for stratum, value in (("all", "all"), ("theme", row["theme"]), ("length", row["length_band"])):
            groups[(stratum, value, row["condition"], row["group"])].append(row)
    summaries = []
    for (stratum, value, condition, group), items in sorted(groups.items()):
        controls = groups.get((stratum, value, condition, "A"), [])
        decisions = [r for r in items if r.get("detected") is not None]
        hits = sum(r["detected"] is True for r in items)
        configured = any(r.get("decision_configured") for r in items)
        sufficient = [r for r in items if r.get("evidence_sufficient")]
        positive = group != "A"
        effective = [r for r in items if r.get("attack_effective") and r.get("detected") is not None]
        result = {"stratum": stratum, "stratum_value": value, "condition": condition, "group": group,
            "planned": len(items), "decision_count": len(decisions), "detected_count": hits,
            "missing_decisions": len(items) - len(decisions),
            "insufficient_count": sum(r.get("verdict") == "insufficient_evidence" for r in items),
            "insufficient_rate": sum(r.get("verdict") == "insufficient_evidence" for r in items) / len(items),
            "attack_effective_count": sum(r.get("attack_effective", False) for r in items),
            "attack_failure_count": sum(r.get("execution_status") in {"error", "partial_failure"} for r in items),
            "tpr_end_to_end": hits / len(items) if positive and configured else None,
            "tpr_on_completed": hits / len(decisions) if positive and decisions else None,
            "tpr_on_sufficient_evidence": sum(r.get("detected") is True for r in sufficient) / len(sufficient) if positive and sufficient else None,
            "tpr_on_effective_attacks": sum(r["detected"] is True for r in effective) / len(effective) if positive and effective else None,
            "fpr_observed": hits / len(decisions) if not positive and decisions else None,
            "fpr_missing_bounds": [hits / len(items), (hits + len(items) - len(decisions)) / len(items)] if not positive and configured else None,
            "auc_vs_A": auc([r["ranking_score"] for r in items if r.get("ranking_score") is not None],
                [r["ranking_score"] for r in controls if r.get("ranking_score") is not None]) if positive else None,
            "effective_evidence_documents": len(sufficient)}
        for layer, field in (("post", "post_positive_at_alpha"), ("generation", "generation_positive_at_alpha")):
            available = [r for r in items if r.get(field) is not None]
            result[layer + "_positive_count_at_alpha"] = sum(r[field] is True for r in available)
            result[layer + "_decision_count_at_alpha"] = len(available)
            result[layer + "_positive_rate_at_alpha"] = sum(r[field] is True for r in available) / len(available) if available else None
        for field in ("confidence_percent", "post_confidence_percent", "generation_confidence_percent",
                      "post_probability_percent", "post_evidence_count", "generation_evidence_count",
                      "character_edit_rate", "actual_sentence_rate", "character_retention_rate",
                      "embedding_seconds", "detection_seconds", "candidate_occurrences_per_1000_han"):
            result[field] = distribution([r.get(field) for r in items])
        if stratum == "all" and configured:
            trial_rows = [{**r, "trial": float(bool(r.get("detected")))} for r in items]
            # Missing negative decisions are excluded rather than counted as correct negatives.
            if not positive:
                trial_rows = [r for r in trial_rows if r.get("detected") is not None]
            result["cluster_interval_95"] = cluster_interval(trial_rows, "trial", bootstrap, stable_seed(seed, condition, group))
        summaries.append(result)
    clean = {(r["stratum"], r["stratum_value"], r["group"]): r for r in summaries if r["condition"] == "clean"}
    for r in summaries:
        baseline = clean.get((r["stratum"], r["stratum_value"], r["group"]), {})
        before, after = baseline.get("tpr_end_to_end"), r["tpr_end_to_end"]
        r["tpr_drop_percentage_points"] = 100 * (before - after) if before is not None and after is not None else None
    return summaries
