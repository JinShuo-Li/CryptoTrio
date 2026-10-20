"""Compare complete paired tournament/hybrid pilots without loading a model."""

import argparse
import hashlib
import json
from pathlib import Path

from evaluate_gm_scale import evaluate

PROFILES = {"tournament": "tournament-hmac-sm3-h4-m30-v1",
            "hybrid": "hybrid-hmac-sm3-h4-m30-r5-a80-v1"}


def digest(path):
    return hashlib.new("sm3", path.read_bytes()).hexdigest()


def load_run(directory, name, prompts_path):
    read = lambda filename: json.loads((directory / filename).read_text(encoding="utf-8"))
    meta, summary, report = (read(f) for f in ("metadata.json", "summary.json", "evaluation.json"))
    prompts = [json.loads(line) for line in prompts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [json.loads(line) for line in (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if meta["profile"] != PROFILES[name] or report["profile"] != PROFILES[name]:
        raise ValueError("Unexpected comparison profile")
    if (meta["prompts_sm3"] != digest(prompts_path) or meta["prompt_count"] != len(prompts)
            or len({p["id"] for p in prompts}) != len(prompts)):
        raise ValueError("Prompt manifest differs from generation plan")
    cal = {p["family"] for p in prompts if p["split"] == "calibration"}
    test = {p["family"] for p in prompts if p["split"] == "evaluation"}
    if not cal or not test or cal & test:
        raise ValueError("Calibration/evaluation families must be present and disjoint")
    if any(r["text_detection"]["profile"] != PROFILES[name] for r in rows):
        raise ValueError("Sample detection profile mismatch")
    for field, path in (("samples_sm3", directory / "samples.jsonl"),
                        ("metadata_sm3", directory / "metadata.json"), ("prompts_sm3", prompts_path)):
        if report[field] != digest(path):
            raise ValueError("Evaluation fingerprint mismatch: " + field)
    fresh = evaluate(rows, prompts, meta["sampling"]["max_new_tokens"])
    if fresh["missing"] or any(report.get(k) != v for k, v in fresh.items()):
        raise ValueError("Incomplete or inconsistent evaluation")
    count = len(prompts) * 2
    if (summary["failures"] or any(summary[k] != count for k in ("planned", "attempted", "completed"))
            or not summary["audit"]["valid"]):
        raise ValueError("Incomplete run, failed samples, or invalid recorded audit")
    checks = {
        "authenticated_originals": lambda r: r["verification"]["integrity"] == "authenticated_match",
        "modified_bodies_flagged": lambda r: r["modified_text_verification"]["integrity"] == "modified_since_signed",
        "forged_metadata_rejected": lambda r: not r["forged_metadata_verification"]["signature_valid"],
        "encrypted_prompts_recovered": lambda r: r["prompt_recovery_matches"] is True,
    }
    if any(summary[k] != count or not all(check(r) for r in rows) for k, check in checks.items()):
        raise ValueError("Recorded crypto checks did not all pass")
    if name == "hybrid" and (meta["hybrid"]["tournament_weight"] != .8 or meta["hybrid"]["league_weight"] != .2):
        raise ValueError("Unexpected hybrid mixture")
    return meta, rows, report


def compare(batch, prompts_path):
    runs = {name: load_run(batch / name, name, prompts_path) for name in PROFILES}
    first, second = (runs[name][0] for name in PROFILES)
    for field in ("model", "sampling", "prompts_sm3", "tokenizer_sm3", "watermark_key_id", "source_sm3"):
        if first[field] != second[field]:
            raise ValueError("Mismatched paired setting: " + field)
    plain = [{r["id"]: r["text"] for r in runs[name][1] if r["mode"] == "plain"} for name in PROFILES]
    if plain[0] != plain[1]:
        raise ValueError("Plain controls differ; investigate before comparing")
    result = {"protocol": "fixed-a80-paired-pilot-v1", "plain_texts_identical": True,
              "accuracy_advantage_established": False, "profiles": {},
              "limitations": ["Small pilot; no population false-positive guarantee or quality blind test",
                              "Separate max-plain calibration thresholds; not proven equal population FPR",
                              "Hybrid computes both branches: unequal compute and PRF-bit budgets",
                              "Fixed weighted evidence is not an optimal likelihood detector",
                              "Crypto status uses recorded checks; this comparison does not reverify signatures",
                              "Raw scores from different profiles must not be compared directly"]}
    for name, (meta, rows, report) in runs.items():
        result["profiles"][name] = {"profile": meta["profile"], "completed": len(rows),
                                    "threshold": report["threshold"],
                                    "calibration_plain_count": report["calibration_plain_count"],
                                    "evaluation": report["splits"]["evaluation"],
                                    "recorded_crypto_checks_passed": True}
    # Paired outcomes are descriptive; do not fit the mixture or detector here.
    result["paired_marked_outcomes"] = {}
    for attack in ("original", "deletion_10pct"):
        labels = {}
        for name, (_, rows, report) in runs.items():
            labels[name] = {}
            for row in rows:
                if row["split"] != "evaluation" or row["mode"] != "watermarked":
                    continue
                evidence = row["text_detection"] if attack == "original" else row[attack]["detection"]
                labels[name][row["id"]] = (None if evidence["status"] != "uncalibrated"
                                          else evidence["mean_g"] > report["threshold"])
        counts = dict(both=0, tournament_only=0, hybrid_only=0, neither=0, abstained=0)
        for id_ in labels["tournament"]:
            a, b = labels["tournament"][id_], labels["hybrid"][id_]
            category = ("abstained" if a is None or b is None else "both" if a and b
                        else "tournament_only" if a else "hybrid_only" if b else "neither")
            counts[category] += 1
        result["paired_marked_outcomes"][attack] = counts
    return result


def markdown(result):
    lines = ["# Fixed 80:20 hybrid pilot", "", "Separate thresholds use calibration plain responses only.", "",
             "| Profile | Completed | Original TP | Plain FP | Deletion TP | Marked generation p50 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, profile in result["profiles"].items():
        ev = profile["evaluation"]
        counts = [f"{ev[k]['positive']}/{ev[k]['total']}" for k in
                  ("watermarked", "plain", "marked_after_10pct_character_deletion")]
        seconds = ev["generation_seconds"]["watermarked"]["p50"]
        lines.append(f"| {name} | {profile['completed']} | {' | '.join(counts)} | {seconds:.2f}s |")
    lines += ["", "Plain controls are identical. Recorded crypto checks passed for both runs.", "",
              "See comparison.json for Wilson intervals, abstentions, paired outcomes and timings.", ""]
    lines += ["- " + item for item in result["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.batch / "comparison.json", args.batch / "comparison.md"]
    if any(path.exists() for path in paths):
        raise FileExistsError("Comparison already exists; preserve it")
    result = compare(args.batch, args.prompts)
    with paths[0].open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    with paths[1].open("x", encoding="utf-8") as stream:
        stream.write(markdown(result))
    print(markdown(result))
    print(f"Saved: {paths[0]} and {paths[1]}")


if __name__ == "__main__":
    main()
