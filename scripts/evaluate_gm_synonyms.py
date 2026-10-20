"""Apply fixed Chinese lexical substitutions to held-out GM responses."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
import research_runtime
from app.services.provenance import verify_proof
from app.services.synthid.gm import GMDetector


# These are controlled edits, not a certified semantic-equivalence lexicon.
SUBSTITUTIONS = (("例如", "比如"), ("同时", "并且"), ("因此", "所以"),
                 ("可以", "能够"), ("采用", "使用"), ("首先", "第一步"),
                 ("办法", "方法"), ("需要", "应当"))


def substitute(text, limit=2):
    changes = []
    result = text
    for old, new in SUBSTITUTIONS:
        if old in result:
            result = result.replace(old, new, 1)
            changes.append({"old": old, "new": new})
        if len(changes) >= limit:
            break
    return result, changes


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--identity", type=Path, default=ROOT / "private/gm-identity.json")
    args = parser.parse_args()
    calibration = json.loads((args.run / "evaluation.json").read_text(encoding="utf-8"))
    threshold = calibration["threshold"]
    identity = json.loads(args.identity.read_text(encoding="utf-8"))
    metadata = json.loads((args.run / "metadata.json").read_text(encoding="utf-8"))
    model_path = Path(metadata["model"]["local_path"])
    if not model_path.is_dir():
        raise FileNotFoundError(f"Run tokenizer is no longer installed: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    detector = GMDetector(bytes.fromhex(identity["watermark_key"]))
    rows = [json.loads(line) for line in (args.run / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    attacked = []
    for row in rows:
        if row["split"] != "evaluation":
            continue
        text, changes = substitute(row["text"])
        if not changes:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        score = detector.score(ids, tokenizer.all_special_ids)
        proof = json.loads((args.run / row["proof_file"]).read_text(encoding="utf-8"))
        integrity = verify_proof(text, proof, [identity["public_pem"]])["integrity"]
        attacked.append({"id": row["id"], "mode": row["mode"], "edits": changes,
                         "characters": len(text), "effective_tokens": score["effective_tokens"],
                         "mean_g": score["mean_g"], "positive": score["status"] == "uncalibrated"
                         and score["mean_g"] > threshold, "integrity": integrity})
    report = {"protocol": "fixed-two-lexical-substitutions-v1", "threshold": threshold,
              "total_heldout": sum(r["split"] == "evaluation" for r in rows),
              "attackable": len(attacked), "rows": attacked,
              "by_mode": {mode: {"attackable": sum(r["mode"] == mode for r in attacked),
                                "positive_after_edit": sum(r["mode"] == mode and r["positive"] for r in attacked),
                                "integrity_modified": sum(r["mode"] == mode and r["integrity"] == "modified_since_signed" for r in attacked)}
                          for mode in ("plain", "watermarked")},
              "semantic_equivalence_reviewed": False}
    path = args.run / "synonym-evaluation.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
