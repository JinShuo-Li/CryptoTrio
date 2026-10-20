"""Frozen three-profile confirmation with shared plain controls; no model loading."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

from evaluate_gm_scale import score_of, separation, tally

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "tournament": "tournament-hmac-sm3-h4-m30-v1",
    "league": "league-hmac-sm3-h4-r5-prototype",
    "hybrid": "hybrid-hmac-sm3-h4-m30-r5-a80-v1",
}
SOURCE_FILES = (
    "scripts/gm_reproduce.py", "scripts/gm_confirmation.py", "scripts/run-gm-confirmation.ps1",
    "scripts/local_model.py", "scripts/research_runtime.py", "scripts/evaluate_gm_scale.py",
    "backend/app/services/synthid/gm.py", "backend/app/services/synthid/league.py",
    "backend/app/services/synthid/hybrid.py", "backend/app/core/gm.py",
    "backend/app/services/provenance.py", "backend/examples/gm-confirmation-topics.json",
)
CALIBRATION_COUNT = 60
EVALUATION_COUNT = 20
ASPECTS = (
    "解释基本原理，配上一个容易理解的例子。",
    "按准备、操作、检查的顺序给出一份入门指南。",
    "介绍三个常见误区及其改进办法。",
    "比较两种可行的做法，说明各自适合的条件。",
    "设计一项利用普通材料完成的小练习，说明如何记录结果。",
    "为完全没有经验的读者回答几个常见疑问，并指出需要进一步了解的地方。",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.new("sm3", path.read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def make_prompts():
    topics = read(ROOT / "backend/examples/gm-confirmation-topics.json")
    rows = []
    # Evaluation is first so --limit 20 retains the exact same per-prompt seeds.
    for split, count in (("evaluation", 2), ("calibration", 6)):
        for family, topic in topics[split]:
            for index, aspect in enumerate(ASPECTS[:count]):
                rows.append({
                    "id": f"confirm-{split}-{family}-{index + 1:02}",
                    "family": family, "split": split,
                    "prompt": f"请用中文写约300字，主题是：{topic}。{aspect}不要编造统计数据、具体日期或权威出处。",
                })
    validate_manifest(rows)
    return rows


def validate_manifest(rows):
    if len(rows) != 80 or len({r["id"] for r in rows}) != 80 or len({r["prompt"] for r in rows}) != 80:
        raise ValueError("Expected 80 distinct prompts")
    if [r["split"] for r in rows] != ["evaluation"] * 20 + ["calibration"] * 60:
        raise ValueError("Expected 20 evaluation prompts followed by 60 calibration prompts")
    families = [{r["family"] for r in rows if r["split"] == s} for s in ("calibration", "evaluation")]
    if len(families[0]) != 10 or len(families[1]) != 10 or families[0] & families[1]:
        raise ValueError("Expected ten disjoint topic families per split")


def prepare(batch, seed, cap):
    prompts = make_prompts()
    if batch.exists():
        raise FileExistsError("Choose a fresh batch directory")
    if not 128 <= cap <= 1024:
        raise ValueError("Token cap must be 128..1024")
    batch.mkdir(parents=True)
    path = batch / "prompts.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for prompt in prompts:
            stream.write(json.dumps(prompt, ensure_ascii=False) + "\n")
    plan = {
        "protocol": "shared-plain-max-calibration-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": read(ROOT / "models/model-lock.json"), "seed": seed, "token_cap": cap,
        "calibration_plain_count": 60, "evaluation_prompts": 20,
        "planned_outputs": 140, "profiles": PROFILES,
        "hybrid_weights": {"tournament": .8, "league": .2},
        "threshold_rule": "max of 60 calibration plain scores; strict greater",
        "source_sm3": {name: digest(ROOT / name) for name in SOURCE_FILES},
        "prompts_sm3": digest(path),
    }
    write(batch / "plan.json", plan)
    print(f"Frozen 140-output plan: {batch}")


def check_plan(batch):
    plan = read(batch / "plan.json")
    if (plan["protocol"] != "shared-plain-max-calibration-v1" or plan["profiles"] != PROFILES
            or plan["hybrid_weights"] != {"tournament": .8, "league": .2}
            or plan["planned_outputs"] != 140):
        raise ValueError("Unexpected confirmation protocol")
    if plan["model"] != read(ROOT / "models/model-lock.json"):
        raise ValueError("Active model changed during the batch")
    if plan["source_sm3"] != {name: digest(ROOT / name) for name in SOURCE_FILES}:
        raise ValueError("Code changed during the batch; preserve results and investigate")
    if digest(batch / "prompts.jsonl") != plan["prompts_sm3"]:
        raise ValueError("Frozen manifest changed")
    prompts = [json.loads(line) for line in (batch / "prompts.jsonl").read_text(encoding="utf-8").splitlines()]
    validate_manifest(prompts)
    return plan, prompts


def validate_run(batch, stage):
    plan, prompts = check_plan(batch)
    plain = stage == "plain"
    expected = prompts if plain else prompts[:20]
    mode, mechanism = ("plain", "tournament") if plain else ("watermarked", stage)
    directory = batch / stage
    meta, summary = read(directory / "metadata.json"), read(directory / "summary.json")
    rows = [json.loads(line) for line in (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != len(expected) or len({r["id"] for r in rows}) != len(expected):
        raise ValueError("Missing or duplicate samples: " + stage)
    expected_by_id = {p["id"]: p for p in expected}
    if set(expected_by_id) != {r["id"] for r in rows}:
        raise ValueError("Sample IDs differ from plan")
    for row in rows:
        prompt = expected_by_id[row["id"]]
        if row["mode"] != mode or any(row[k] != prompt[k] for k in ("split", "family")):
            raise ValueError("Sample mode/split/family mismatch")
        if (row["text_detection"]["profile"] != PROFILES[mechanism]
                or row["verification"]["integrity"] != "authenticated_match"
                or row["modified_text_verification"]["integrity"] != "modified_since_signed"
                or row["forged_metadata_verification"]["signature_valid"]
                or row["prompt_recovery_matches"] is not True):
            raise ValueError("Recorded sample verification failed")
    count = len(expected)
    fields = ("planned", "attempted", "completed", "authenticated_originals", "modified_bodies_flagged",
              "forged_metadata_rejected", "encrypted_prompts_recovered")
    if summary["failures"] or not summary["audit"]["valid"] or any(summary[k] != count for k in fields):
        raise ValueError("Incomplete run or failed recorded crypto/audit checks")
    if (meta["model"] != plan["model"] or meta["prompts_sm3"] != plan["prompts_sm3"]
            or meta["prompt_count"] != count or meta["generation_mode"] != mode
            or meta["profile"] != PROFILES[mechanism]):
        raise ValueError("Generation metadata differs from plan")
    sampling = meta["sampling"]
    expected_sampling = {"seed": plan["seed"], "max_new_tokens": plan["token_cap"],
                         "temperature": .8, "top_k": 40, "top_p": .95,
                         "thinking": False if plan["model"]["model_id"].startswith("Qwen/Qwen3") else None}
    if sampling != expected_sampling:
        raise ValueError("Sampling settings differ from frozen plan")
    if any(plan["source_sm3"].get(name) != value for name, value in meta["source_sm3"].items()):
        raise ValueError("Generation source fingerprints differ from plan")
    return meta, rows


def freeze_threshold(rows):
    calibration = [r for r in rows if r["split"] == "calibration" and r["mode"] == "plain"]
    scores = [score_of(r) for r in calibration]
    if len(calibration) != 60 or any(s is None for s in scores):
        raise ValueError("Require all 60 eligible calibration plain responses")
    return max(scores)


def detector_runtime(meta):
    # Tokenizer and keyed CPU scoring only; never construct a language model.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(ROOT / "backend"))
    import research_runtime
    from transformers import AutoTokenizer
    from app.services.synthid.gm import GMDetector, watermark_key_id
    from app.services.synthid.league import LeagueDetector
    from app.services.synthid.hybrid import HybridDetector
    from gm_reproduce import read_watermark_key
    key = read_watermark_key(ROOT / "private/gm-identity.json")
    if watermark_key_id(key) != meta["watermark_key_id"]:
        raise ValueError("Watermark key changed")
    directory = Path(meta["model"]["local_path"])
    if digest(directory / "tokenizer.json") != meta["tokenizer_sm3"]:
        raise ValueError("Tokenizer changed")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    return tokenizer, {name: cls(key) for name, cls in
                       (("tournament", GMDetector), ("league", LeagueDetector), ("hybrid", HybridDetector))}


def rescore_plain(rows, tokenizer, detector):
    scored = []
    for row in rows:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        scored.append({"id": row["id"], "split": row["split"], "mode": "plain",
                       "text_detection": detector.score(ids, tokenizer.all_special_ids)})
    return scored


def calibrate(batch):
    plan, _ = check_plan(batch)
    meta, rows = validate_run(batch, "plain")
    if any((batch / name).exists() for name in PROFILES):
        raise ValueError("Freeze calibration before starting marked generation")
    path = batch / "calibration.json"
    if path.exists():
        raise FileExistsError("Calibration is already frozen")
    tokenizer, detectors = detector_runtime(meta)
    profiles = {}
    for name, detector in detectors.items():
        scored = rescore_plain(rows, tokenizer, detector)
        profiles[name] = {"profile": PROFILES[name], "threshold": freeze_threshold(scored), "plain_scores": scored}
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "plan_sm3": digest(batch / "plan.json"),
        "plain_samples_sm3": digest(batch / "plain/samples.jsonl"),
        "plain_metadata_sm3": digest(batch / "plain/metadata.json"),
        "source_sm3": plan["source_sm3"], "profiles": profiles,
        "threshold_source": "60 calibration plain responses only; evaluation excluded",
        "source_probability": None,
    }
    write(path, result)
    print("Frozen independent thresholds for tournament, league and hybrid.")


def evaluate_profile(plain, marked, threshold):
    held = [r for r in plain if r["split"] == "evaluation"]
    if len(held) != 20 or len(marked) != 20 or any(r["split"] != "evaluation" for r in marked):
        raise ValueError("Require 20 held-out plain and 20 marked responses")
    deleted = [{**r, "text_detection": r["deletion_10pct"]["detection"]} for r in marked]
    return {
        "threshold": threshold,
        "plain": tally(held, threshold), "watermarked": tally(marked, threshold),
        "marked_after_10pct_character_deletion": tally(deleted, threshold),
        "wrong_key_on_marked": tally(marked, threshold, "wrong_key_detection"),
        "score_separation": separation(held, marked),
        "generation_seconds_median": statistics.median(r["generation_seconds"] for r in marked),
        "publication_seconds_median": statistics.median(r["publication_seconds"] for r in marked),
        "detection_seconds_median": statistics.median(r["detection_seconds"] for r in marked),
        "visible_characters_median": statistics.median(r["characters"] for r in marked),
        "recorded_crypto_checks_passed": True,
    }


def evaluate_batch(batch):
    plan, _ = check_plan(batch)
    baseline, _ = validate_run(batch, "plain")
    frozen = read(batch / "calibration.json")
    for field, path in (("plan_sm3", "plan.json"), ("plain_samples_sm3", "plain/samples.jsonl"),
                        ("plain_metadata_sm3", "plain/metadata.json")):
        if frozen[field] != digest(batch / path):
            raise ValueError("Calibration input fingerprint mismatch")
    if frozen["source_sm3"] != plan["source_sm3"]:
        raise ValueError("Calibration used different code")
    result = {
        "protocol": plan["protocol"], "completed_outputs": 140,
        "calibration_plain_count": 60, "shared_evaluation_plain_count": 20,
        "calibration_sm3": digest(batch / "calibration.json"), "profiles": {},
        "limitations": [
            "20 held-out prompts; grouped topics; single model, embedding key and generation seed",
            "Shared plain controls count once, not three independent negative sets",
            "Max-plain thresholds do not guarantee a population false-positive rate",
            "New prompts only; no human-authored or other-model negative corpus",
            "No human naturalness review or synonym/paraphrase attack in this batch",
            "Mechanisms use different compute/bit budgets; sequential times are descriptive",
            "Wrong-key probes use one different random key per run, not a common multi-key study",
            "Crypto/audit checks are recorded generation checks, not independent signature re-verification",
        ],
        "source_fingerprints": {},
    }
    for name in PROFILES:
        meta, marked = validate_run(batch, name)
        for field in ("model", "sampling", "tokenizer_sm3", "watermark_key_id", "source_sm3"):
            if meta[field] != baseline[field]:
                raise ValueError("Mismatched experiment setting: " + field)
        if datetime.fromisoformat(meta["started_utc"]) <= datetime.fromisoformat(frozen["created_utc"]):
            raise ValueError("Marked generation started before calibration was frozen")
        scored = frozen["profiles"][name]
        if scored["profile"] != PROFILES[name] or scored["threshold"] != freeze_threshold(scored["plain_scores"]):
            raise ValueError("Frozen threshold or profile is inconsistent")
        result["profiles"][name] = evaluate_profile(scored["plain_scores"], marked, scored["threshold"])
        result["source_fingerprints"][name] = {
            f: digest(batch / name / f) for f in ("metadata.json", "samples.jsonl", "summary.json")}
    return result


def render(result):
    lines = ["# Three-profile confirmation", "",
             "60 shared plain calibration responses; 20 fresh evaluation prompts; 140 generated outputs.", "",
             "| Mechanism | Original TP | Plain FP | Deletion TP | Wrong-key positives | AUC | Marked median seconds |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, r in result["profiles"].items():
        counts = [f"{r[k]['positive']}/{r[k]['total']}" for k in
                  ("watermarked", "plain", "marked_after_10pct_character_deletion", "wrong_key_on_marked")]
        auc = r["score_separation"]["auc_eligible"]
        lines.append(f"| {name} | {' | '.join(counts)} | {auc} | {r['generation_seconds_median']:.2f} |")
    lines += ["", "See confirmation.json for thresholds, abstentions and Wilson intervals.", ""]
    lines += ["- " + limitation for limitation in result["limitations"]]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "calibrate", "evaluate"))
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--token-cap", type=int, default=512)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.batch, args.seed, args.token_cap)
    elif args.action == "check":
        check_plan(args.batch)
        print("Frozen plan and code match.")
    elif args.action == "calibrate":
        calibrate(args.batch)
    else:
        paths = [args.batch / "confirmation.json", args.batch / "confirmation.md"]
        if any(path.exists() for path in paths):
            raise FileExistsError("Confirmation report already exists")
        result = evaluate_batch(args.batch)
        write(paths[0], result)
        with paths[1].open("x", encoding="utf-8") as stream:
            stream.write(render(result))
        print(render(result))


if __name__ == "__main__":
    main()
