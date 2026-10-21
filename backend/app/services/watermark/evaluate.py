"""Reproducible paired smoke evaluation; public experiment keys are not secrets."""

import argparse
import hashlib
import hmac
import json
import random

from .cli import _demo_text
from .core import MAX_TEXT_LENGTH, DetectionResult, Watermarker
from .coverage import load_samples
from .features import (
    FEATURE_CHANNELS,
    INDEPENDENT_CHANNEL_GROUPS,
    INDEPENDENT_FEATURE_CHANNELS,
    FeatureWatermarker,
    IndependentFeatureWatermarker,
    feature_groups,
)
from .lexicon import EXPRESSION_PATTERN, SENTENCE_PATTERN, WORD_TO_GROUP


def synthetic_samples() -> list[tuple[str, str]]:
    """Include short and evidence-free inputs, without claiming corpus validity."""
    sentences = _demo_text().splitlines()
    samples = []
    for index in range(24):
        length = (3, 6, 12)[index % 3]
        text = "\n".join(f"在第{index + 1}轮实验中，{item}" for item in sentences[:length])
        samples.append((f"synthetic-{index}", text))
    samples.append(("no-carriers", "这是一段不含候选表达的普通介绍。"))
    return samples


def attack(text: str, name: str, rng: random.Random) -> str:
    """Controlled edits; context_edit is not a model-based paraphrase attack."""
    if name == "sentence_delete_20pct":
        matches = list(SENTENCE_PATTERN.finditer(text))
        deleted = set(rng.sample(range(len(matches)), len(matches) // 5))
        return "。\n".join(match.group() for index, match in enumerate(matches) if index not in deleted)
    if name == "character_delete_10pct":
        positions = [index for index, ch in enumerate(text) if '\u4e00' <= ch <= '\u9fff']
        deleted = set(rng.sample(positions, len(positions) // 10))
        return "".join(ch for index, ch in enumerate(text) if index not in deleted)
    if name == "synonym_flip_20pct":
        def substitute(match):
            word = match.group()
            if rng.random() >= 0.2:
                return word
            alternatives = WORD_TO_GROUP[word].alternatives
            return alternatives[1 - alternatives.index(word)]
        return EXPRESSION_PATTERN.sub(substitute, text)
    if name == "context_edit_20pct":
        matches = list(SENTENCE_PATTERN.finditer(text))
        changed = set(rng.sample(range(len(matches)), len(matches) // 5))
        suffixes = {match.end() for index, match in enumerate(matches) if index in changed}
        return "".join(ch + ("，细节仍待核对" if index + 1 in suffixes else "") for index, ch in enumerate(text))
    raise ValueError(f"Unknown attack: {name}")


def summarize(results: list[DetectionResult], positive: bool) -> dict[str, object]:
    count = len(results)
    supported = sum(item.verdict == "watermark_supported" for item in results)
    abstained = sum(item.verdict == "insufficient_evidence" for item in results)
    rates = [item.hit_rate for item in results if item.hit_rate is not None]
    return {
        "trials": count,
        "supported": supported,
        "insufficient_evidence": abstained,
        "detection_rate" if positive else "false_positive_rate": supported / count,
        "abstention_rate": abstained / count,
        "mean_evidence_count": sum(item.evidence_count for item in results) / count,
        "mean_hit_rate": sum(rates) / len(rates) if rates else None,
    }


def evaluate(
    samples: list[tuple[str, str]], seed: int = 42, trials: int = 4,
    threshold: float = 0.8, min_evidence: int = 20,
    include_independent: bool = False,
) -> dict[str, object]:
    """Every method sees the same inputs, experiment keys, and edit seeds."""
    if not samples or trials < 1:
        raise ValueError("Non-empty samples and positive trials are required.")
    for _, text in samples:
        Watermarker._validate_text(text)
        # Context edits insert a suffix. Keep all attacked inputs within bounds.
        if len(text) + 7 * (len(list(SENTENCE_PATTERN.finditer(text))) // 5) > MAX_TEXT_LENGTH:
            raise ValueError("Evaluation text is too long for the context-edit attack.")
    experiment_key = hashlib.new("sm3", f"PUBLIC-EXPERIMENT-ONLY:{seed}".encode()).digest()
    attacks = ("sentence_delete_20pct", "character_delete_10pct", "synonym_flip_20pct", "context_edit_20pct")
    methods = {}
    method_names = ("lexical", *FEATURE_CHANNELS)
    if include_independent:
        method_names += ("feature-channels",)
    for method in method_names:
        outcomes = {name: [] for name in ("original", "clean", "wrong_key", *attacks)}
        channel_outcomes = {
            channel: {name: [] for name in outcomes}
            for channel in INDEPENDENT_FEATURE_CHANNELS
        } if method == "feature-channels" else None
        edits = []
        review_errors = 0
        for trial in range(trials):
            key = hmac.new(experiment_key, f"key:{trial}".encode(), "sm3").digest()
            wrong_key = hmac.new(experiment_key, f"wrong:{trial}".encode(), "sm3").digest()
            if method == "lexical":
                marker = Watermarker(key)
                wrong_marker = Watermarker(wrong_key)
            elif method == "feature-channels":
                marker = IndependentFeatureWatermarker(key)
                wrong_marker = IndependentFeatureWatermarker(wrong_key)
            else:
                marker = FeatureWatermarker(key, method)
                wrong_marker = FeatureWatermarker(wrong_key, method)
            for sample_id, text in samples:
                result = marker.embed(text)
                review_errors += len(result.review_errors)
                edits.append(result.applied_edits)
                detections = {
                    "original": marker.detect(text, threshold, min_evidence),
                    "clean": marker.detect(result.text, threshold, min_evidence),
                    "wrong_key": wrong_marker.detect(result.text, threshold, min_evidence),
                }
                for name in attacks:
                    rng = random.Random(f"{seed}:{trial}:{sample_id}:{name}")
                    attacked = attack(result.text, name, rng)
                    detections[name] = marker.detect(attacked, threshold, min_evidence)
                for name, detection in detections.items():
                    outcomes[name].append(detection)
                    if channel_outcomes is not None:
                        for channel, channel_result in detection.channels.items():
                            channel_outcomes[channel][name].append(channel_result)
        method_report = {
            "algorithm_version": marker.algorithm_version,
            "lexicon_version": marker.lexicon_version,
            "eligible_group_count": (
                len(WORD_TO_GROUP) // 2
                if method == "lexical"
                else len(set().union(*INDEPENDENT_CHANNEL_GROUPS.values()))
                if method == "feature-channels"
                else len(feature_groups(method))
            ),
            "mean_applied_edits": sum(edits) / len(edits),
            "review_error_sentences": review_errors,
            "conditions": {name: summarize(items, name not in {"original", "wrong_key"}) for name, items in outcomes.items()},
        }
        if channel_outcomes is not None:
            method_report["channels"] = {
                channel: {
                    "conditions": {
                        name: summarize(items, name not in {"original", "wrong_key"})
                        for name, items in conditions.items()
                    }
                }
                for channel, conditions in channel_outcomes.items()
            }
        methods[method] = method_report
    return {
        "evaluation_version": "fixed-key-smoke-v2",
        "seed": seed, "key_trials": trials, "documents": len(samples),
        "key_policy": "public deterministic experiment keys; never use for publication",
        "reviewer": "mechanical; semantic quality has not been assessed",
        "threshold": threshold, "min_evidence": min_evidence,
        "include_independent": include_independent, "calibrated": False,
        "corpus_sm3": hashlib.new("sm3", json.dumps(samples, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "methods": methods,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="JSONL unwatermarked corpus, each row: {id, text}.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--min-evidence", type=int, default=20)
    parser.add_argument(
        "--include-independent",
        action="store_true",
        help="Also evaluate the orthogonal pinyin/strokes/radicals scheme.",
    )
    args = parser.parse_args(argv)
    try:
        samples = load_samples(args.input) if args.input else synthetic_samples()
        report = evaluate(
            samples,
            args.seed,
            args.trials,
            args.threshold,
            args.min_evidence,
            args.include_independent,
        )
        report["corpus_kind"] = "user-supplied unwatermarked corpus" if args.input else "synthetic smoke fixtures; not a research benchmark"
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
