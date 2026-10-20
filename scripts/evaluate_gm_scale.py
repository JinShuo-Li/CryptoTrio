"""Freeze a plain-text calibration threshold and score held-out GM generations."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def wilson(successes, total, z=1.959963984540054):
    if not total:
        return None
    p = successes / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [max(0, center - radius), min(1, center + radius)]


def percentile(values, proportion):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(proportion * len(ordered)) - 1)]


def score_of(row, field="text_detection"):
    detection = row[field]
    return detection["mean_g"] if detection["status"] == "uncalibrated" else None


def tally(rows, threshold, field="text_detection"):
    scores = [score_of(row, field) for row in rows]
    positives = sum(score is not None and score > threshold for score in scores)
    return {"total": len(rows), "eligible": sum(score is not None for score in scores),
            "abstained": sum(score is None for score in scores), "positive": positives,
            "positive_rate": positives / len(rows) if rows else None,
            "wilson_95": wilson(positives, len(rows)),
            "mean_g_eligible": statistics.mean(score for score in scores if score is not None)
            if any(score is not None for score in scores) else None}


def separation(plain, marked):
    negatives = [score_of(r) for r in plain]
    positives = [score_of(r) for r in marked]
    negatives = [s for s in negatives if s is not None]
    positives = [s for s in positives if s is not None]
    auc = (sum((p > n) + .5 * (p == n) for p in positives for n in negatives)
           / (len(positives) * len(negatives))) if positives and negatives else None
    by_id = {r["id"]: score_of(r) for r in plain}
    pairs = [(score_of(r), by_id[r["id"]]) for r in marked if r["id"] in by_id]
    pairs = [(p, n) for p, n in pairs if p is not None and n is not None]
    return {"auc_eligible": auc, "paired_eligible": len(pairs),
            "paired_marked_higher": sum(p > n for p, n in pairs),
            "paired_equal": sum(p == n for p, n in pairs)}


def evaluate(rows, expected_ids, token_cap=128):
    by_id = {(r["id"], r["mode"]): r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate sample ID/mode")
    expected = {(entry["id"], mode) for entry in expected_ids for mode in ("plain", "watermarked")}
    if not set(by_id) <= expected:
        raise ValueError("Unexpected sample ID or mode")
    for row in rows:
        expected_split = next(p["split"] for p in expected_ids if p["id"] == row["id"])
        if row["split"] != expected_split:
            raise ValueError("Recorded split differs from frozen prompt manifest")
    cal = [r for r in rows if r["split"] == "calibration" and r["mode"] == "plain"]
    cal_scores = [score_of(r) for r in cal]
    if len(cal) < 2 or any(s is None for s in cal_scores):
        raise ValueError("Calibration needs at least two eligible plain completions")
    threshold = max(cal_scores)
    selected = lambda split, mode: [r for r in rows if r["split"] == split and r["mode"] == mode]
    result = {"protocol": "max-calibration-plain-strict-greater-v1",
              "threshold": threshold, "threshold_source": "calibration plain responses only",
              "calibration_plain_count": len(cal), "calibration_plain_max": threshold,
              "expected": len(expected), "completed": len(rows),
              "missing": [{"id": id_, "mode": mode} for id_, mode in sorted(expected - set(by_id))],
              "splits": {}}
    for split in ("calibration", "evaluation"):
        plain, marked = selected(split, "plain"), selected(split, "watermarked")
        result["splits"][split] = {
            "plain": tally(plain, threshold), "watermarked": tally(marked, threshold),
            "score_separation": separation(plain, marked),
            "wrong_key_on_marked": tally(marked, threshold, "wrong_key_detection"),
            "marked_after_10pct_character_deletion": tally(
                [{**r, "text_detection": r["deletion_10pct"]["detection"]} for r in marked], threshold),
            "length_64_tokens": {mode: tally(
                [{**r, "text_detection": r["prefix_scores"]["64"]} for r in selected(split, mode)], threshold)
                for mode in ("plain", "watermarked")},
            "generation_seconds": {mode: {"p50": percentile([r["generation_seconds"] for r in selected(split, mode)], .5),
                                          "p95": percentile([r["generation_seconds"] for r in selected(split, mode)], .95)}
                                   for mode in ("plain", "watermarked")},
            "lengths": {mode: {"median_characters": statistics.median([r["characters"] for r in selected(split, mode)])
                                       if selected(split, mode) else None,
                               "at_token_cap": sum(len(r["token_ids"]) >= token_cap for r in selected(split, mode)),
                               "token_roundtrip_failures": sum(not r["token_roundtrip_equal"] for r in selected(split, mode)),
                               "effective_tokens_p50": percentile(
                                   [r["text_detection"]["effective_tokens"] for r in selected(split, mode)], .5)}
                        for mode in ("plain", "watermarked")},
            "detection_seconds": {"p50": percentile([r["detection_seconds"] for r in plain + marked], .5),
                                  "p95": percentile([r["detection_seconds"] for r in plain + marked], .95)},
            "publication_seconds": {"p50": percentile([r["publication_seconds"] for r in plain + marked], .5),
                                    "p95": percentile([r["publication_seconds"] for r in plain + marked], .95)},
            "crypto": {"authenticated": sum(r["verification"]["integrity"] == "authenticated_match" for r in plain + marked),
                       "modified_flagged": sum(r["modified_text_verification"]["integrity"] == "modified_since_signed" for r in plain + marked),
                       "forged_profile_rejected": sum(not r["forged_metadata_verification"]["signature_valid"] for r in plain + marked),
                       "prompts_recovered": sum(r["prompt_recovery_matches"] for r in plain + marked)}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    args = parser.parse_args()
    digest = lambda path: hashlib.new("sm3", path.read_bytes()).hexdigest()
    metadata_path = args.run / "metadata.json"
    samples_path = args.run / "samples.jsonl"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if digest(args.prompts) != metadata["prompts_sm3"]:
        raise ValueError("Prompt manifest changed after generation began")
    if metadata["profile"] not in {"tournament-hmac-sm3-h4-m30-v1", "league-hmac-sm3-h4-r5-prototype",
                                   "hybrid-hmac-sm3-h4-m30-r5-a80-v1"}:
        raise ValueError("Unexpected watermark profile")
    prompts = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prompts) != metadata["prompt_count"] or len({p["id"] for p in prompts}) != len(prompts):
        raise ValueError("Prompt count or IDs differ from the generation plan")
    calibration_families = {p["family"] for p in prompts if p["split"] == "calibration"}
    evaluation_families = {p["family"] for p in prompts if p["split"] == "evaluation"}
    if not calibration_families or not evaluation_families or calibration_families & evaluation_families:
        raise ValueError("Calibration and evaluation need disjoint prompt families")
    rows = [json.loads(line) for line in samples_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(r['text_detection']['profile'] != metadata['profile'] for r in rows):
        raise ValueError('Detection profile differs from run metadata')
    report = evaluate(rows, prompts, metadata["sampling"]["max_new_tokens"])
    report['profile'] = metadata['profile']
    report["source_sm3"] = digest(Path(__file__))
    report["prompts_sm3"] = digest(args.prompts)
    report["samples_sm3"] = digest(samples_path)
    report["metadata_sm3"] = digest(metadata_path)
    path = args.run / "evaluation.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
