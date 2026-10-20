"""Compare a longer Qwen run with the exact matching short-run prompt pairs."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def load_run(path):
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (path / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return metadata, summary, rows


def compare(short_dir, long_dir):
    short_meta, short_summary, short_rows = load_run(short_dir)
    long_meta, long_summary, long_rows = load_run(long_dir)
    for field in ("profile", "watermark_key_id", "prompts_sm3", "tokenizer_sm3"):
        if short_meta[field] != long_meta[field]:
            raise ValueError(f"Runs do not share {field}")
    if short_meta["model"] != long_meta["model"]:
        raise ValueError("Runs do not share the pinned model")
    for field in ("seed", "temperature", "top_k", "top_p"):
        if short_meta["sampling"][field] != long_meta["sampling"][field]:
            raise ValueError(f"Runs do not share sampling setting {field}")
    if short_meta["sampling"]["max_new_tokens"] >= long_meta["sampling"]["max_new_tokens"]:
        raise ValueError("The second run must have a larger token cap")
    short = {(r["id"], r["mode"]): r for r in short_rows}
    long = {(r["id"], r["mode"]): r for r in long_rows}
    if len(short) != len(short_rows) or len(long) != len(long_rows) or not set(long) <= set(short):
        raise ValueError("Long-run samples need unique IDs present in the short run")
    pairs = []
    for key, large in long.items():
        small = short[key]
        pairs.append({"id": key[0], "mode": key[1],
                      "short_tokens": len(small["token_ids"]), "long_tokens": len(large["token_ids"]),
                      "short_characters": small["characters"], "long_characters": large["characters"],
                      "short_at_cap": len(small["token_ids"]) >= short_meta["sampling"]["max_new_tokens"],
                      "long_at_cap": len(large["token_ids"]) >= long_meta["sampling"]["max_new_tokens"],
                      "raw_prefix_equal": small["token_ids"] == large["token_ids"][:len(small["token_ids"])],
                      "short_visible_mean_g": small["text_detection"]["mean_g"],
                      "long_visible_mean_g": large["text_detection"]["mean_g"],
                      "long_prefix_mean_g": {length: large["prefix_scores"][str(length)]["mean_g"]
                                             for length in (64, 128, 256)},
                      "short_effective": small["text_detection"]["effective_tokens"],
                      "long_effective": large["text_detection"]["effective_tokens"],
                      "short_roundtrip_equal": small["token_roundtrip_equal"],
                      "long_roundtrip_equal": large["token_roundtrip_equal"],
                      "short_generation_seconds": small["generation_seconds"],
                      "long_generation_seconds": large["generation_seconds"],
                      "long_integrity": large["verification"]["integrity"]})
    by_mode = {}
    for mode in ("plain", "watermarked"):
        selected = [p for p in pairs if p["mode"] == mode]
        by_mode[mode] = {"completed": len(selected), "long_at_cap": sum(p["long_at_cap"] for p in selected),
                         "median_short_characters": statistics.median(p["short_characters"] for p in selected) if selected else None,
                         "median_long_characters": statistics.median(p["long_characters"] for p in selected) if selected else None,
                         "mean_short_g": statistics.mean(p["short_visible_mean_g"] for p in selected) if selected else None,
                         "mean_long_g": statistics.mean(p["long_visible_mean_g"] for p in selected) if selected else None,
                         "median_long_generation_seconds": statistics.median(p["long_generation_seconds"] for p in selected) if selected else None}
    return {"protocol": "matched-128-vs-384-descriptive-v1",
            "short_cap": short_meta["sampling"]["max_new_tokens"],
            "long_cap": long_meta["sampling"]["max_new_tokens"],
            "expected_long": long_summary["planned"], "completed_long": len(long_rows),
            "long_failures": long_summary["failures"], "raw_prefix_equal_count": sum(p["raw_prefix_equal"] for p in pairs),
            "authenticated_long": sum(p["long_integrity"] == "authenticated_match" for p in pairs),
            "by_mode": by_mode, "pairs": pairs,
            "short_samples_sm3": hashlib.new("sm3", (short_dir / "samples.jsonl").read_bytes()).hexdigest(),
            "long_samples_sm3": hashlib.new("sm3", (long_dir / "samples.jsonl").read_bytes()).hexdigest(),
            "analysis_source_sm3": hashlib.new("sm3", Path(__file__).read_bytes()).hexdigest(),
            "calibrated_detection": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-run", type=Path, required=True)
    parser.add_argument("--long-run", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.short_run, args.long_run)
    with (args.long_run / "length-comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({key: value for key, value in result.items() if key != "pairs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
