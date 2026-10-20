"""Export/recount shared-control confirmation evidence without a model or keys."""

import argparse
import json
from pathlib import Path

import gm_confirmation
from export_research_evidence import digest, evidence, project_row, read

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "docs/research/confirmation-20261020"
STAGES = ("plain", "tournament", "league", "hybrid")


def load_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def throughput(rows):
    tokens = sum(row["generated_tokens"] for row in rows)
    seconds = sum(row["generation_seconds"] for row in rows)
    return {"generated_tokens": tokens, "generation_seconds": seconds,
            "aggregate_tokens_per_second": tokens / seconds}


def export(source_root, destination):
    if destination.exists():
        raise FileExistsError("Choose a fresh export directory")
    # Validate against the original frozen checkout, not packaging changes here.
    gm_confirmation.ROOT = source_root.resolve()
    batch = source_root / "outputs/confirmation-20261020-171236-198"
    report = gm_confirmation.evaluate_batch(batch)
    if report != read(batch / "confirmation.json"):
        raise ValueError("Saved confirmation differs from recomputed metrics")
    plan, frozen = read(batch / "plan.json"), read(batch / "calibration.json")
    projected = {}
    for stage in STAGES:
        rows = load_rows(batch / stage / "samples.jsonl")
        projected[stage] = [dict(project_row(row), generated_tokens=len(row["token_ids"])) for row in rows]
    for name in gm_confirmation.PROFILES:
        scores = {row["id"]: row for row in frozen["profiles"][name]["plain_scores"]}
        for row in projected["plain"]:
            score = scores[row["id"]]
            if score["split"] != row["split"] or score["mode"] != "plain":
                raise ValueError("Shared-control identity mismatch")
            row.setdefault("profile_detections", {})[name] = evidence(score["text_detection"])
    payload = {
        "schema": "cryptotrio-shared-control-evidence-v1",
        "source_run": batch.name, "completed_outputs": 140,
        "model": {key: plan["model"][key] for key in ("model_id", "revision", "loading")},
        "sampling": read(batch / "plain/metadata.json")["sampling"],
        "tokenizer_sm3": read(batch / "plain/metadata.json")["tokenizer_sm3"],
        "prompts_sm3": plan["prompts_sm3"], "generation_source_sm3": plan["source_sm3"],
        "source_protocol_fingerprints": {name: digest(batch / name) for name in
                                         ("plan.json", "calibration.json", "confirmation.json")},
        "source_run_fingerprints": {stage: {name: digest(batch / stage / name) for name in
                                           ("metadata.json", "samples.jsonl", "summary.json")}
                                    for stage in STAGES},
        "results": report["profiles"], "limitations": report["limitations"],
        "calibration_plain_count": 60, "evaluation_plain_count": 20,
        "files": {}, "throughput": {stage: throughput(rows) for stage, rows in projected.items()},
        "projection": "Numerical evidence only; no text, token IDs, proofs, keys or private paths",
        "timing": "Generated token count / generate wall time including prefill and processors; excludes loading and publication",
    }
    destination.mkdir(parents=True)
    for stage, rows in projected.items():
        path = destination / (stage + ".samples.jsonl")
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        payload["files"][stage] = {"name": path.name, "sm3": digest(path), "rows": len(rows)}
    with (destination / "bundle.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    check(destination)


def check(directory=DESTINATION):
    bundle = read(directory / "bundle.json")
    if (bundle["schema"] != "cryptotrio-shared-control-evidence-v1" or bundle["completed_outputs"] != 140
            or bundle["calibration_plain_count"] != 60 or bundle["evaluation_plain_count"] != 20
            or set(bundle["files"]) != set(STAGES)):
        raise ValueError("Unexpected confirmation schema/counts")
    data = {}
    for stage in STAGES:
        entry = bundle["files"][stage]
        path = directory / entry["name"]
        if path.parent.resolve() != directory.resolve() or digest(path) != entry["sm3"]:
            raise ValueError("Exported path/hash mismatch")
        rows = load_rows(path)
        count = 80 if stage == "plain" else 20
        if len(rows) != count or entry["rows"] != count or len({r["id"] for r in rows}) != count:
            raise ValueError("Missing or duplicate confirmation rows")
        mode = "plain" if stage == "plain" else "watermarked"
        if any(r["mode"] != mode or not all(r["crypto_checks"].values()) for r in rows):
            raise ValueError("Mode or recorded crypto failure")
        if throughput(rows) != bundle["throughput"][stage]:
            raise ValueError("Throughput mismatch")
        data[stage] = rows
    plain = data["plain"]
    if sum(r["split"] == "calibration" for r in plain) != 60 or sum(r["split"] == "evaluation" for r in plain) != 20:
        raise ValueError("Shared control split mismatch")
    evaluation_ids = {r["id"] for r in plain if r["split"] == "evaluation"}
    for name, profile in gm_confirmation.PROFILES.items():
        scored = [{**row, "text_detection": row["profile_detections"][name]} for row in plain]
        marked = data[name]
        if {r["id"] for r in marked} != evaluation_ids or any(
                r["text_detection"]["profile"] != profile for r in scored + marked):
            raise ValueError("Profile or paired ID mismatch")
        threshold = gm_confirmation.freeze_threshold(scored)
        result = gm_confirmation.evaluate_profile(scored, marked, threshold)
        if result != bundle["results"][name]:
            raise ValueError("Recounted confirmation differs from published results")
        counts = [result[key] for key in ("watermarked", "plain", "marked_after_10pct_character_deletion")]
        print("confirmation-" + name + ": TP, FP, deletion TP = " +
              ", ".join(f"{r['positive']}/{r['total']}" for r in counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "check"))
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    if args.action == "export":
        if args.source_root is None:
            parser.error("export requires --source-root pointing to the original frozen checkout")
        export(args.source_root, args.output)
    else:
        check(args.output)
