"""Freeze a watermark baseline and evaluate deterministic text attacks.

The experiment deliberately separates clean baseline results from attacked
results.  The default key is a public demo key for reproducible experiments;
publication or deployment experiments must pass ``--key-file`` instead.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from app.services.watermark.core import Watermarker  # noqa: E402
from app.services.watermark.features import (  # noqa: E402
    ALL_FEATURE_CHANNELS,
    FeatureWatermarker,
    IndependentFeatureWatermarker,
)
from attacks import (  # noqa: E402
    delete_sentences,
    insert,
    layout,
    punctuation,
    reorder,
    replace,
)


SCHEMA_VERSION = "watermark-robustness-v1"
DEFAULT_KEY = bytes(range(32))
ATTACKS: dict[str, Callable[[str, int], list[Any]]] = {
    "replacement": replace.generate_variants,
    "sentence_deletion": delete_sentences.generate_variants,
    "layout": layout.generate_variants,
    "punctuation": punctuation.generate_variants,
    "sentence_reorder": reorder.generate_variants,
    "sentence_insertion": insert.generate_variants,
}


def _sm3(data: bytes) -> str:
    return hashlib.new("sm3", data).hexdigest()


def _code_files() -> list[Path]:
    return sorted([*ROOT.joinpath("backend/app").rglob("*.py"),
                   *ROOT.joinpath("scripts").rglob("*.py")])


def _code_digests() -> dict[str, str]:
    return {str(path.relative_to(ROOT)): _sm3(path.read_bytes()) for path in _code_files()}


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _marker(scheme: str, key: bytes, feature_channel: str):
    if scheme == "feature-channels":
        return IndependentFeatureWatermarker(key)
    if scheme == "features":
        return FeatureWatermarker(key, feature_channel)
    return Watermarker(key)


def _read_key(path: Path | None) -> bytes:
    key = path.read_bytes() if path else DEFAULT_KEY
    if len(key) != 32:
        raise ValueError("watermark key must contain exactly 32 bytes")
    return key


def _key_fingerprint(key: bytes) -> str:
    return hashlib.new("sm3", key).hexdigest()


def _read_corpus(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("id") or not isinstance(row.get("text"), str):
                raise ValueError(f"invalid corpus row at line {line_number}")
            rows.append(row)
    if not rows:
        raise ValueError(f"corpus is empty: {path}")
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _detection_summary(result: Any) -> dict[str, Any]:
    return asdict(result)


def freeze_baseline(args: argparse.Namespace) -> int:
    output = args.output_dir
    key = _read_key(args.key_file)
    marker = _marker(args.scheme, key, args.feature_channel)
    marker.detect("", args.threshold, args.min_evidence)
    corpora = [(path, _read_corpus(path)) for path in args.input_corpus]
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    ids = [f"{index:02d}--{item['id']}"
           for index, (_, corpus) in enumerate(corpora, 1)
           for item in corpus[:args.limit or len(corpus)]]
    if len(set(ids)) != len(ids) or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", value) for value in ids):
        raise ValueError("corpus IDs must be unique per batch and safe file names")
    output.mkdir(parents=True, exist_ok=False)
    samples_dir = output / "samples"
    samples_dir.mkdir()
    sources = []
    for index, (path, _) in enumerate(corpora, 1):
        source_dir = output / "sources" / f"{index:02d}"
        source_dir.mkdir(parents=True)
        for name in (path.name, "plan.json", "manifest.json", "prompts.md"):
            source = path.parent / name
            if source.is_file():
                shutil.copyfile(source, source_dir / name)
        sources.append({"path": str(path.resolve()), "batch": path.parent.name,
                        "sm3": _sm3(path.read_bytes())})
    code_digests = _code_digests()
    for relative in code_digests:
        target = output / "code_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    rows: list[dict[str, Any]] = []
    selected = [(f"{index:02d}", path, item)
                for index, (path, corpus) in enumerate(corpora, 1)
                for item in corpus[:args.limit or len(corpus)]]
    for batch_id, source_path, item in selected:
        original = item["text"]
        embedded = marker.embed(original)
        original_detection = marker.detect(original, args.threshold, args.min_evidence)
        watermarked_detection = marker.detect(
            embedded.text, args.threshold, args.min_evidence
        )
        sample_id = f"{batch_id}--{item['id']}"
        (samples_dir / f"{sample_id}.original.txt").write_text(original, encoding="utf-8")
        (samples_dir / f"{sample_id}.watermarked.txt").write_text(
            embedded.text, encoding="utf-8"
        )
        rows.append(
            {
                "id": sample_id,
                "source_id": item["id"],
                "batch": source_path.parent.name,
                "title": item.get("title"),
                "concept_ids": item.get("concept_ids", []),
                "length_profile": item.get("length_profile"),
                "original_text": original,
                "watermarked_text": embedded.text,
                "original_chars": len(original),
                "watermarked_chars": len(embedded.text),
                "original_sm3": _sm3(original.encode()),
                "watermarked_sm3": _sm3(embedded.text.encode()),
                "embed": asdict(embedded),
                "original_detection": _detection_summary(original_detection),
                "watermarked_detection": _detection_summary(watermarked_detection),
            }
        )
    _write_jsonl(output / "baseline.jsonl", rows)
    _write_json(
        output / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "stage": "baseline",
            "source_corpora": sources,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "git_revision": _git_revision(),
            "code_sm3": code_digests,
            "baseline_sm3": _sm3((output / "baseline.jsonl").read_bytes()),
            "sample_count": len(rows),
            "scheme": args.scheme,
            "feature_channel": args.feature_channel,
            "threshold": args.threshold,
            "min_evidence": args.min_evidence,
            "key_fingerprint_sm3": _key_fingerprint(key),
            "public_demo_key": args.key_file is None,
            "watermarker_algorithm": marker.algorithm_version,
            "watermarker_lexicon": marker.lexicon_version,
        },
    )
    _write_json(output / "summary.json", _aggregate([
        {**row, "attacked_watermarked_chars": row["watermarked_chars"]} for row in rows
    ]))
    print(f"已冻结 {len(rows)} 篇基线文章：{output}")
    return 0


def _load_baseline(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if _sm3((path / "baseline.jsonl").read_bytes()) != manifest.get("baseline_sm3"):
        raise ValueError("frozen baseline data digest mismatch")
    rows = []
    with (path / "baseline.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if manifest.get("stage") != "baseline" or not rows:
        raise ValueError(f"invalid baseline directory: {path}")
    return manifest, rows


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _mean(values: list[float | int | None]) -> float | None:
    numbers = [float(value) for value in values if value is not None]
    return sum(numbers) / len(numbers) if numbers else None


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    watermarked = [row["watermarked_detection"] for row in rows]
    original = [row["original_detection"] for row in rows]
    baseline_supported = [row for row in rows if row.get("baseline_watermarked_verdict",
                          row["watermarked_detection"]["verdict"]) == "watermark_supported"]
    return {
        "sample_count": len(rows),
        "unique_articles": len({row["id"] for row in rows}),
        "baseline_supported_count": len(baseline_supported),
        "baseline_supported_unique_articles": len({row["id"] for row in baseline_supported}),
        "watermarked_supported_count": sum(item["verdict"] == "watermark_supported" for item in watermarked),
        "original_false_positive_count": sum(item["verdict"] == "watermark_supported" for item in original),
        "conditional_survival_rate": _rate([
            row["watermarked_detection"]["verdict"] == "watermark_supported"
            for row in baseline_supported
        ]),
        "watermarked_detection_rate": _rate(
            [item["verdict"] == "watermark_supported" for item in watermarked]
        ),
        "watermarked_abstention_rate": _rate(
            [item["verdict"] == "insufficient_evidence" for item in watermarked]
        ),
        "watermarked_mean_hit_rate": _mean([item["hit_rate"] for item in watermarked]),
        "watermarked_mean_evidence": _mean(
            [item["evidence_count"] for item in watermarked]
        ),
        "original_false_positive_rate": _rate(
            [item["verdict"] == "watermark_supported" for item in original]
        ),
        "original_abstention_rate": _rate(
            [item["verdict"] == "insufficient_evidence" for item in original]
        ),
        "original_mean_hit_rate": _mean([item["hit_rate"] for item in original]),
        "original_mean_evidence": _mean(
            [item["evidence_count"] for item in original]
        ),
        "mean_watermarked_chars": _mean([row["watermarked_chars"] for row in rows]),
        "mean_attacked_watermarked_chars": _mean(
            [row["attacked_watermarked_chars"] for row in rows]
        ),
        "mean_evidence_retention": _mean([
            row["watermarked_detection"]["evidence_count"] / row["baseline_watermarked_evidence"]
            for row in rows if row.get("baseline_watermarked_evidence", 0) > 0
        ]),
        "mean_hit_rate_change": _mean([
            row["watermarked_detection"]["hit_rate"] - row["baseline_watermarked_hit_rate"]
            for row in rows if row.get("baseline_watermarked_hit_rate") is not None
            and row["watermarked_detection"]["hit_rate"] is not None
        ]),
        "mean_null_model_p_value": _mean([
            item.get("null_model_p_value") for item in watermarked
        ]),
    }


def _percent(value: float | None) -> str:
    return f"{value:.1%}" if value is not None else "N/A"


def _write_reports(
    output: Path, baseline: list[dict[str, Any]], results: list[dict[str, Any]],
    summary: dict[str, dict[str, Any]],
) -> None:
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group", *summary["all_attacks"]])
        writer.writeheader()
        for group, metrics in summary.items():
            writer.writerow({"group": group, **metrics})
    columns = ["id", "length_profile", "attack_id", "severity", "trial", "seed",
               "baseline_watermarked_verdict", "baseline_watermarked_evidence"]
    scores = ["verdict", "hits", "evidence_count", "hit_rate", "null_model_p_value", "calibrated"]
    with (output / "article_results.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = columns + [f"{kind}_{score}" for kind in ("original", "watermarked") for score in scores]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            flat = {column: row[column] for column in columns}
            for kind in ("original", "watermarked"):
                flat.update({f"{kind}_{score}": row[f"{kind}_detection"].get(score) for score in scores})
            writer.writerow(flat)
    lines = ["# Watermark robustness experiment", "",
             "Detection requires both hit rate >= 0.8 and at least 20 independent evidence items "
             "under the default settings. See manifest.json for the actual frozen thresholds.", "",
             "Hit rate and the fair-bit null-model p-value are uncalibrated scores; neither is a "
             "probability of source attribution. No model or human naturalness review was run.", "",
             "These are lexicon-development articles, a single public experiment key, and deterministic "
             "attacks. False-positive rates here are descriptive, not calibrated deployment estimates. "
             "Trials reuse the same articles; attack outcomes are not independent new documents.", "",
             "## Frozen clean baseline", "",
             "| Length profile | Articles | Mean chars | Mean evidence | Detection rate | False positives |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    profiles = sorted({str(row.get("length_profile")) for row in baseline})
    for profile in profiles:
        clean = [row for row in baseline if str(row.get("length_profile")) == profile]
        metrics = _aggregate([{**row, "attacked_watermarked_chars": row["watermarked_chars"]} for row in clean])
        lines.append(f"| {profile} | {len(clean)} | {metrics['mean_watermarked_chars']:.1f} | "
                     f"{metrics['watermarked_mean_evidence']:.2f} | "
                     f"{_percent(metrics['watermarked_detection_rate'])} | "
                     f"{_percent(metrics['original_false_positive_rate'])} |")
    lines += ["", "## Attacks", "",
              "Survival is conditional on the clean article already being detected. N/A means "
              "there were no clean detections in the group. Evidence retention is the mean ratio "
              "of attacked evidence count to clean evidence count; it can exceed 100% if attacks "
              "create new candidate contexts.", "",
              "| Attack | Outcomes | Detection | Survival | Abstention | False positives | Hit rate | Evidence | Evidence retention |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group, metrics in summary.items():
        if not group.startswith("attack:"):
            continue
        lines.append(
            f"| {group[7:]} | {metrics['sample_count']} | "
            f"{_percent(metrics['watermarked_detection_rate'])} | "
            f"{_percent(metrics['conditional_survival_rate'])} | "
            f"{_percent(metrics['watermarked_abstention_rate'])} | "
            f"{_percent(metrics['original_false_positive_rate'])} | "
            f"{_percent(metrics['watermarked_mean_hit_rate'])} | "
            f"{metrics['watermarked_mean_evidence']:.2f} | "
            f"{_percent(metrics['mean_evidence_retention'])} |"
        )
    lines += ["", "## Files", "",
              "- `attack_results.jsonl`: complete per-article results, operations, hashes, scores, and channel details.",
              "- `article_results.csv`: flattened per-article scores for spreadsheet analysis.",
              "- `summary.json` / `summary.csv`: aggregate, family, severity, exact attack, and length-profile metrics.",
              "- `texts/`: both attacked original and attacked watermarked texts, separated by attack and trial.", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def evaluate_attacks(args: argparse.Namespace) -> int:
    baseline_manifest, baseline_rows = _load_baseline(args.baseline_dir)
    key = _read_key(args.key_file)
    if _key_fingerprint(key) != baseline_manifest.get("key_fingerprint_sm3"):
        raise ValueError("key fingerprint does not match the frozen baseline")
    if args.trials < 1:
        raise ValueError("--trials must be positive")
    if _code_digests() != baseline_manifest.get("code_sm3"):
        raise ValueError("code changed since baseline freeze; run with its code_snapshot or freeze a new baseline")
    if args.output_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    text_dir = args.output_dir / "texts"
    text_dir.mkdir()
    marker = _marker(
        baseline_manifest["scheme"], key, baseline_manifest.get("feature_channel", "joint")
    )
    for item in baseline_rows:
        for kind in ("original", "watermarked"):
            actual = asdict(marker.detect(item[f"{kind}_text"], baseline_manifest["threshold"],
                                          baseline_manifest["min_evidence"]))
            if actual != item[f"{kind}_detection"]:
                raise ValueError(f"baseline detection changed: {item['id']} {kind}")
    attack_rows: list[dict[str, Any]] = []
    jobs = [(item, trial) for item in baseline_rows for trial in range(args.trials)]
    for item, trial in jobs:
        attack_seed = int(_sm3(f"{args.seed}:{item['id']}:{trial}".encode())[:12], 16)
        for family, generate in ATTACKS.items():
            original_variants = generate(item["original_text"], attack_seed)
            watermarked_variants = generate(item["watermarked_text"], attack_seed)
            if [variant.attack_id for variant in original_variants] != [
                variant.attack_id for variant in watermarked_variants
            ]:
                raise ValueError(f"attack variants differ for sample {item['id']} and {family}")
            for original_variant, watermarked_variant in zip(
                original_variants, watermarked_variants
            ):
                original_detection = marker.detect(
                    original_variant.text,
                    baseline_manifest["threshold"],
                    baseline_manifest["min_evidence"],
                )
                watermarked_detection = marker.detect(
                    watermarked_variant.text,
                    baseline_manifest["threshold"],
                    baseline_manifest["min_evidence"],
                )
                variant_dir = text_dir / family / original_variant.attack_id / f"trial-{trial:02d}"
                variant_dir.mkdir(parents=True, exist_ok=True)
                sample_id = item["id"]
                (variant_dir / f"{sample_id}.original.txt").write_text(
                    original_variant.text, encoding="utf-8"
                )
                (variant_dir / f"{sample_id}.watermarked.txt").write_text(
                    watermarked_variant.text, encoding="utf-8"
                )
                attack_rows.append(
                    {
                        "id": sample_id,
                        "batch": item.get("batch"),
                        "length_profile": item.get("length_profile"),
                        "trial": trial,
                        "title": item.get("title"),
                        "family": family,
                        "attack_id": watermarked_variant.attack_id,
                        "severity": watermarked_variant.severity,
                        "seed": watermarked_variant.seed,
                        "original_sm3": _sm3(original_variant.text.encode()),
                        "watermarked_sm3": _sm3(watermarked_variant.text.encode()),
                        "baseline_watermarked_verdict": item["watermarked_detection"]["verdict"],
                        "baseline_watermarked_evidence": item["watermarked_detection"]["evidence_count"],
                        "baseline_watermarked_hit_rate": item["watermarked_detection"]["hit_rate"],
                        "original_chars": len(item["original_text"]),
                        "watermarked_chars": len(item["watermarked_text"]),
                        "attacked_original_chars": len(original_variant.text),
                        "attacked_watermarked_chars": len(watermarked_variant.text),
                        "original_operations": original_variant.operations,
                        "watermarked_operations": watermarked_variant.operations,
                        "original_detection": _detection_summary(original_detection),
                        "watermarked_detection": _detection_summary(watermarked_detection),
                    }
                )
    _write_jsonl(args.output_dir / "attack_results.jsonl", attack_rows)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in attack_rows:
        grouped[row["family"]].append(row)
        grouped[f"{row['family']}:{row['severity']}"].append(row)
        grouped[f"attack:{row['attack_id']}"].append(row)
        grouped[f"profile:{row['length_profile']}"].append(row)
        grouped[f"profile:{row['length_profile']}:{row['attack_id']}"].append(row)
    summary = {key: _aggregate(value) for key, value in sorted(grouped.items())}
    summary["all_attacks"] = _aggregate(attack_rows)
    _write_json(args.output_dir / "summary.json", summary)
    _write_reports(args.output_dir, baseline_rows, attack_rows, summary)
    _write_json(
        args.output_dir / "manifest.json",
        {
            "schema_version": SCHEMA_VERSION,
            "stage": "evaluation",
            "baseline_dir": str(args.baseline_dir),
            "sample_count": len(baseline_rows),
            "attack_families": sorted(ATTACKS),
            "variants_per_sample_per_trial": sum(len(generate("示例。", args.seed)) for generate in ATTACKS.values()),
            "trials": args.trials,
            "baseline_sm3": baseline_manifest["baseline_sm3"],
            "code_sm3": _code_digests(),
            "result_sm3": _sm3((args.output_dir / "attack_results.jsonl").read_bytes()),
            "seed": args.seed,
            "key_fingerprint_sm3": _key_fingerprint(key),
            "scheme": baseline_manifest["scheme"],
            "threshold": baseline_manifest["threshold"],
            "min_evidence": baseline_manifest["min_evidence"],
        },
    )
    print(f"已完成 {len(attack_rows)} 条攻击样本评估：{args.output_dir}")
    print(json.dumps(summary["all_attacks"], ensure_ascii=False, indent=2))
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("baseline", "evaluate"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--output-dir", type=Path, required=True)
        sub.add_argument("--key-file", type=Path)
    baseline = subparsers.choices["baseline"]
    baseline.add_argument("--input-corpus", type=Path, nargs="+", required=True)
    baseline.add_argument("--threshold", type=float, default=0.8)
    baseline.add_argument("--min-evidence", type=int, default=20)
    baseline.add_argument("--limit", type=int, help="Maximum articles per input corpus")
    baseline.add_argument(
        "--scheme", choices=("lexical", "features", "feature-channels"), default="feature-channels"
    )
    baseline.add_argument("--feature-channel", choices=ALL_FEATURE_CHANNELS, default="joint")
    evaluate = subparsers.choices["evaluate"]
    evaluate.add_argument("--baseline-dir", type=Path, required=True)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--trials", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "baseline":
            return freeze_baseline(args)
        return evaluate_attacks(args)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
