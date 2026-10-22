"""Method-B confidence for generation-time mean-g evidence.

Two ways to supply scores:

1. Compute them from saved data (needs the 32-byte generation watermark key;
   text inputs also need a local tokenizer)::

       python3 scripts/gm_confidence.py \
           --identity private/gm-identity.json \
           --tokenizer models/Qwen3.5-9B \
           --baseline outputs/deepseek-study-plain-v1/articles \
           --marked B=outputs/four-group-B-last12-20261021 \
           --marked B=outputs/four-group-B-theme4-20261021 \
           --output outputs/gm-confidence-v1

2. Read precomputed scores from JSONL, one object per line::

       {"id": "x", "group": "A", "mean_g": 0.5, "effective_tokens": 120,
        "profile": "hybrid-hmac-sm3-h4-m30-r5-a80-v1"}

Group A is the unwatermarked baseline. It calibrates the null mean and a
quasi-binomial overdispersion factor; every other group is scored against it.

The output is a one-sided evidence confidence under a fair-bit null. It is not
a calibrated posterior probability that the text is watermarked.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.synthid.confidence import (  # noqa: E402
    DEFAULT_MIN_TOKENS,
    HYBRID_PROFILE,
    INTERPRETATION,
    METHOD_VERSION,
    NULL_MODEL,
    SUPPORTED_PROFILES,
    calibrate_baseline,
    score_records,
)

DEFAULT_PROFILE = HYBRID_PROFILE
DEFAULT_BASELINE_GROUP = "A"
CSV_FIELDS = (
    "id", "group", "profile", "mean_g", "effective_tokens", "null_mean",
    "overdispersion", "standard_error", "z_score", "p_value", "confidence",
    "confidence_percent", "status", "detected", "method_version",
)


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError("%s:%d: %s" % (path, number, error)) from error
    return rows


def validate_score_rows(rows):
    for index, row in enumerate(rows):
        if "id" not in row or "group" not in row:
            raise ValueError("Score row %d needs 'id' and 'group'" % index)
        profile = row.get("profile", DEFAULT_PROFILE)
        if profile not in SUPPORTED_PROFILES:
            raise ValueError("Score row %d has an unsupported profile" % index)
        row.setdefault("profile", profile)
        if row.get("mean_g") is not None:
            value = row["mean_g"]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Score row %d has an invalid mean_g" % index)
        tokens = row.get("effective_tokens")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("Score row %d has invalid effective_tokens" % index)
    return rows


def read_identity(path):
    identity = json.loads(Path(path).read_text(encoding="utf-8"))
    key = bytes.fromhex(identity["watermark_key"])
    if len(key) != 32:
        raise ValueError("Expected a 32-byte watermark key in %s" % path)
    return key


def watermark_key_id(key):
    return hashlib.new(
        "sm3", b"CryptoTrio/watermark-key-id/v1\x00" + key
    ).hexdigest()[:24]


def run_key_id(path):
    for name in ("protocol.json", "summary.json"):
        candidate = Path(path) / name
        if not candidate.exists():
            continue
        data = json.loads(candidate.read_text(encoding="utf-8"))
        if data.get("watermark_key_id"):
            return data["watermark_key_id"]
    return None


def verify_key_id(key, expected, source):
    if expected and watermark_key_id(key) != expected:
        raise ValueError(
            "Watermark key does not match %s (expected id %s, got %s)"
            % (source, expected, watermark_key_id(key))
        )


def make_detector(profile, key):
    from app.services.synthid.gm import GMDetector
    from app.services.synthid.hybrid import HybridDetector
    from app.services.synthid.league import LeagueDetector

    if profile == HYBRID_PROFILE:
        return HybridDetector(key)
    if profile == "tournament-hmac-sm3-h4-m30-v1":
        return GMDetector(key)
    if profile == "league-hmac-sm3-h4-r5-prototype":
        return LeagueDetector(key)
    raise ValueError("Unsupported generation watermark profile: %r" % (profile,))


def load_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False
    )


def run_profile(run_dir):
    for name in ("protocol.json", "summary.json"):
        path = Path(run_dir) / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = data.get("watermark_profile")
        if profile:
            return profile
        for record in data.get("records", []):
            if record.get("watermark_profile"):
                return record["watermark_profile"]
    return None


def is_token_run(path):
    records = Path(path) / "records"
    return records.is_dir() and any(records.glob("*.tokens.json"))


def score_token_run(path, group, profile, key):
    detector = make_detector(profile, key)
    rows = []
    for token_path in sorted((Path(path) / "records").glob("*.tokens.json")):
        ids = json.loads(token_path.read_text(encoding="utf-8"))
        if not isinstance(ids, list) or any(type(token) is not int for token in ids):
            raise ValueError("Invalid token list in %s" % token_path)
        result = detector.score(ids)
        rows.append({
            "id": token_path.name[: -len(".tokens.json")],
            "group": group,
            "profile": profile,
            "mean_g": result["mean_g"],
            "effective_tokens": result["effective_tokens"],
            "tokens": result["tokens"],
        })
    return rows


def score_text_dir(path, group, profile, key, tokenizer):
    detector = make_detector(profile, key)
    rows = []
    for text_path in sorted(Path(path).rglob("*.txt")):
        text = text_path.read_text(encoding="utf-8")
        ids = tokenizer.encode(text, add_special_tokens=False)
        result = detector.score(ids)
        rows.append({
            "id": str(text_path.relative_to(path)),
            "group": group,
            "profile": profile,
            "mean_g": result["mean_g"],
            "effective_tokens": result["effective_tokens"],
            "tokens": result["tokens"],
        })
    return rows


def collect_scores(args):
    key = read_identity(args.identity)
    verify_key_id(key, args.expected_key_id, "--expected-key-id")
    profile = args.profile
    rows = []
    tokenizer = None

    if args.baseline_scores:
        baseline_rows = validate_score_rows(read_jsonl(args.baseline_scores))
        for row in baseline_rows:
            row["group"] = DEFAULT_BASELINE_GROUP
        rows.extend(baseline_rows)
    elif args.baseline:
        baseline_profile = profile or run_profile(args.baseline) or DEFAULT_PROFILE
        tokenizer = load_tokenizer(args.tokenizer)
        rows.extend(score_text_dir(args.baseline, DEFAULT_BASELINE_GROUP,
                                   baseline_profile, key, tokenizer))
    else:
        raise SystemExit("Provide --baseline, --baseline-scores, or --scores-jsonl")

    for value in args.marked:
        group, path = value.split("=", 1) if "=" in value else (args.marked_group, value)
        marked_profile = profile or run_profile(path) or DEFAULT_PROFILE
        if is_token_run(path):
            verify_key_id(key, run_key_id(path), path)
            rows.extend(score_token_run(path, group, marked_profile, key))
        else:
            if tokenizer is None:
                tokenizer = load_tokenizer(args.tokenizer)
            rows.extend(score_text_dir(path, group, marked_profile, key, tokenizer))
    return validate_score_rows(rows)


def summarize(rows, baseline, alpha, min_tokens):
    groups = {}
    for row in rows:
        if row["group"] == DEFAULT_BASELINE_GROUP:
            continue
        bucket = groups.setdefault(row["group"], {
            "count": 0, "scored": 0, "insufficient": 0, "detected": 0,
            "confidence": [], "mean_g": [],
        })
        bucket["count"] += 1
        if row.get("mean_g") is not None:
            bucket["mean_g"].append(row["mean_g"])
        if row["status"] == "scored":
            bucket["scored"] += 1
            bucket["confidence"].append(row["confidence"])
            bucket["detected"] += int(bool(row["detected"]))
        else:
            bucket["insufficient"] += 1
    summary = {}
    for group, bucket in groups.items():
        values = sorted(bucket["confidence"])
        summary[group] = {
            "count": bucket["count"],
            "scored": bucket["scored"],
            "insufficient_evidence": bucket["insufficient"],
            "detected_at_alpha": bucket["detected"],
            "mean_confidence": (sum(values) / len(values)) if values else None,
            "median_confidence": (values[len(values) // 2] if values else None),
            "mean_mean_g": (sum(bucket["mean_g"]) / len(bucket["mean_g"]))
            if bucket["mean_g"] else None,
        }
    return {
        "method_version": METHOD_VERSION,
        "null_model": NULL_MODEL,
        "interpretation": INTERPRETATION,
        "calibrated": False,
        "alpha": alpha,
        "min_tokens": min_tokens,
        "baseline": baseline,
        "groups": summary,
    }


def write_outputs(output, rows, summary):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    scores_path = output / "scores.csv"
    with scores_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Generation-time mean-g confidence (method B)",
        "",
        "Baseline group: %s; %d eligible texts; null mean %.6f; overdispersion %.4f."
        % (DEFAULT_BASELINE_GROUP, summary["baseline"]["baseline_count"],
           summary["baseline"]["null_mean"], summary["baseline"]["overdispersion"]),
        "",
        "| Group | Texts | Scored | Insufficient | Detected at alpha=%s | Mean confidence | Median confidence |"
        % summary["alpha"],
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for group, item in sorted(summary["groups"].items()):
        def percent(value):
            return "n/a" if value is None else "%.2f%%" % (100 * value)
        lines.append("| %s | %d | %d | %d | %d | %s | %s |" % (
            group, item["count"], item["scored"], item["insufficient_evidence"],
            item["detected_at_alpha"], percent(item["mean_confidence"]),
            percent(item["median_confidence"])))
    lines += [
        "",
        "The score is a one-sided evidence confidence under a fair-bit null. "
        "It is not a posterior probability that the text is watermarked.",
        "Bit dependence and model/text distribution shift are only partly "
        "guarded by the baseline overdispersion factor.",
        "",
    ]
    (output / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return scores_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity", type=Path,
                        help="JSON file containing the 32-byte generation watermark key")
    parser.add_argument("--expected-key-id",
                        help="Optional 24-hex watermark key id to verify the loaded key")
    parser.add_argument("--tokenizer", type=Path,
                        help="Local tokenizer directory (required for text inputs)")
    parser.add_argument("--profile", choices=SUPPORTED_PROFILES,
                        help="Watermark profile; auto-detected for run directories")
    parser.add_argument("--baseline", type=Path,
                        help="Directory of unwatermarked group A text files")
    parser.add_argument("--baseline-scores", type=Path,
                        help="JSONL of precomputed group A scores")
    parser.add_argument("--marked", action="append", default=[],
                        help="GROUP=PATH or PATH of marked texts/token runs; repeatable")
    parser.add_argument("--marked-group", default="B",
                        help="Group label when --marked omits GROUP=")
    parser.add_argument("--scores-jsonl", type=Path,
                        help="JSONL containing baseline and marked scores")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-tokens", type=int, default=DEFAULT_MIN_TOKENS)
    args = parser.parse_args()

    if args.scores_jsonl:
        rows = validate_score_rows(read_jsonl(args.scores_jsonl))
        if not any(row["group"] == DEFAULT_BASELINE_GROUP for row in rows):
            raise SystemExit("Score JSONL needs at least one group A baseline row")
    else:
        if not args.identity:
            raise SystemExit("--identity is required when computing scores")
        if not args.marked:
            raise SystemExit("Provide at least one --marked input")
        if args.baseline and not args.tokenizer:
            raise SystemExit("--tokenizer is required to score text baselines")
        rows = collect_scores(args)

    baseline = calibrate_baseline(
        [row for row in rows if row["group"] == DEFAULT_BASELINE_GROUP],
        min_tokens=args.min_tokens,
    )
    scored = score_records(rows, baseline, alpha=args.alpha, min_tokens=args.min_tokens)
    summary = summarize(scored, baseline, args.alpha, args.min_tokens)
    path = write_outputs(args.output, scored, summary)
    print("Wrote %s and %s" % (path, path.parent / "summary.json"))


if __name__ == "__main__":
    main()
