"""Export explicit allowlisted numerical evidence from completed local batches."""

import argparse
import hashlib
import json
from pathlib import Path

RUNS = (
    ("qwen35-tournament", "manual-20261020-070119-165/tournament"),
    ("qwen35-league", "manual-20261020-070119-165/league"),
    ("hybrid-pilot-tournament", "manual-20261020-115247-119/tournament"),
    ("hybrid-pilot-hybrid", "manual-20261020-115247-119/hybrid"),
)
EVIDENCE_FIELDS = ("profile", "tokens", "effective_tokens", "mean_g", "status", "calibrated",
                   "source_probability", "component_mean_g", "score_rule")


def digest(path):
    return hashlib.new("sm3", path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evidence(value):
    return {key: value[key] for key in EVIDENCE_FIELDS if key in value}


def project_row(row):
    result = {key: row[key] for key in ("id", "family", "split", "mode", "characters",
              "generation_seconds", "publication_seconds", "detection_seconds",
              "marked_steps", "repeated_steps", "token_roundtrip_equal")}
    result.update(
        text_detection=evidence(row["text_detection"]),
        wrong_key_detection=evidence(row["wrong_key_detection"]),
        deletion_10pct={"detection": evidence(row["deletion_10pct"]["detection"]),
                        "deleted_characters": row["deletion_10pct"]["deleted_characters"]},
        prefix_scores={n: evidence(v) for n, v in row["prefix_scores"].items()},
        crypto_checks={
            "authenticated_original": row["verification"]["integrity"] == "authenticated_match",
            "modified_body_flagged": row["modified_text_verification"]["integrity"] == "modified_since_signed",
            "forged_metadata_rejected": not row["forged_metadata_verification"]["signature_valid"],
            "prompt_recovered": row["prompt_recovery_matches"],
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-outputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Evidence destination already exists")
    exports = []
    for name, relative in RUNS:
        directory = args.source_outputs / relative
        meta, summary, evaluation = (read(directory / f) for f in ("metadata.json", "summary.json", "evaluation.json"))
        if summary["failures"] or summary["completed"] != summary["planned"] or evaluation["missing"]:
            raise ValueError("Only complete evaluated runs may be exported")
        if not summary["audit"]["valid"]:
            raise ValueError("Recorded audit check failed")
        for key, file in (("samples_sm3", "samples.jsonl"), ("metadata_sm3", "metadata.json")):
            if evaluation[key] != digest(directory / file):
                raise ValueError("Evaluation input fingerprint mismatch")
        rows = [json.loads(line) for line in (directory / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != summary["completed"] or len({(r["id"], r["mode"]) for r in rows}) != len(rows):
            raise ValueError("Sample count or uniqueness mismatch")
        projected = [project_row(row) for row in rows]
        if not all(all(row["crypto_checks"].values()) for row in projected):
            raise ValueError("Recorded crypto check failed")
        exports.append((name, {
            "schema": "cryptotrio-public-numerical-evidence-v1",
            "source_run": relative, "profile": meta["profile"],
            "model": {k: meta["model"][k] for k in ("model_id", "revision", "loading")},
            "sampling": meta["sampling"], "tokenizer_sm3": meta["tokenizer_sm3"],
            "prompts_sm3": meta["prompts_sm3"],
            "source_fingerprints": {f: digest(directory / f) for f in
                                    ("metadata.json", "samples.jsonl", "summary.json", "evaluation.json")},
            "generation_source_sm3": meta["source_sm3"],
            "threshold": evaluation["threshold"],
            "calibration_plain_count": evaluation["calibration_plain_count"],
            "sample_count": len(projected), "samples": projected,
            "limitations": ["Numeric projection only; raw text, tokens, proofs and all keys are omitted",
                            "Scores permit metric recounts but not independent keyed score reproduction",
                            "Plain controls are shared across mechanisms; repeated outputs are not independent",
                            "Recorded crypto/audit checks do not establish cryptographic certification"],
        }))
    args.output.mkdir(parents=True)
    for name, payload in exports:
        rows = payload.pop("samples")
        sample_file = args.output / (name + ".samples.jsonl")
        with sample_file.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        payload["samples_file"] = sample_file.name
        payload["exported_samples_sm3"] = digest(sample_file)
        with (args.output / (name + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Exported {len(exports)} completed runs with {sum(p['sample_count'] for _, p in exports)} numerical rows.")


if __name__ == "__main__":
    main()
