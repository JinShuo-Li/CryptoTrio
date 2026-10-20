"""Recount published evidence with the standard library; no model or keys."""

import json
from pathlib import Path

from evaluate_gm_scale import tally
from export_research_evidence import digest
from confirmation_evidence import check as check_confirmation

ROOT = Path(__file__).resolve().parents[1]


def main():
    directory = ROOT / "docs/research/evidence"
    for metadata_path in sorted(directory.glob("*.json")):
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        path = directory / meta["samples_file"]
        if path.parent.resolve() != directory.resolve() or digest(path) != meta["exported_samples_sm3"]:
            raise ValueError("Exported sample path or digest mismatch")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != meta["sample_count"] or len({(r["id"], r["mode"]) for r in rows}) != len(rows):
            raise ValueError("Sample count/uniqueness mismatch")
        calibration = [r["text_detection"]["mean_g"] for r in rows
                       if r["split"] == "calibration" and r["mode"] == "plain"]
        if len(calibration) != meta["calibration_plain_count"] or max(calibration) != meta["threshold"]:
            raise ValueError("Threshold is inconsistent with calibration scores")
        if not all(all(row["crypto_checks"].values()) for row in rows):
            raise ValueError("Recorded crypto checks failed")
        plain = [r for r in rows if r["split"] == "evaluation" and r["mode"] == "plain"]
        marked = [r for r in rows if r["split"] == "evaluation" and r["mode"] == "watermarked"]
        deleted = [{**r, "text_detection": r["deletion_10pct"]["detection"]} for r in marked]
        counts = [tally(group, meta["threshold"]) for group in (marked, plain, deleted)]
        print(metadata_path.stem + ": TP, FP, deletion TP = " +
              ", ".join(f"{r['positive']}/{r['total']}" for r in counts))
    check_confirmation()


if __name__ == "__main__":
    main()
