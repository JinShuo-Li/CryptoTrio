"""Export held-out A/B text pairs without exposing their watermark labels."""

import argparse
import csv
import json
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--blind-csv", type=Path, required=True)
    parser.add_argument("--private-key", type=Path, required=True,
                        help="Private answer mapping; do not hand this file to reviewers")
    parser.add_argument("--seed", type=int, default=20261019)
    args = parser.parse_args()
    if args.blind_csv.exists() or args.private_key.exists() or args.blind_csv == args.private_key:
        raise FileExistsError("Choose fresh and separate output paths")
    prompts = {p["id"]: p for p in (json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines())
               if p["split"] == "evaluation"}
    rows = [json.loads(line) for line in (args.run / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = {(r["id"], r["mode"]): r for r in rows if r["split"] == "evaluation"}
    rng = random.Random(args.seed)
    answer_key = {"seed": args.seed, "answers": {}}
    args.blind_csv.parent.mkdir(parents=True, exist_ok=True)
    args.private_key.parent.mkdir(parents=True, exist_ok=True)
    with args.blind_csv.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["pair_id", "prompt", "text_A", "text_B",
                                                  "which_has_watermark_A_or_B", "naturalness_A_1_to_5",
                                                  "naturalness_B_1_to_5", "factual_or_semantic_notes"])
        writer.writeheader()
        for id_, prompt in prompts.items():
            if (id_, "plain") not in pairs or (id_, "watermarked") not in pairs:
                continue
            marked_side = rng.choice(("A", "B"))
            plain_side = "B" if marked_side == "A" else "A"
            texts = {marked_side: pairs[(id_, "watermarked")]["text"],
                     plain_side: pairs[(id_, "plain")]["text"]}
            writer.writerow({"pair_id": id_, "prompt": prompt["prompt"],
                             "text_A": texts["A"], "text_B": texts["B"]})
            answer_key["answers"][id_] = marked_side
    with args.private_key.open("x", encoding="utf-8") as file:
        json.dump(answer_key, file, ensure_ascii=False, indent=2)
    print(f"Prepared {len(answer_key['answers'])} blinded pairs at {args.blind_csv}")


if __name__ == "__main__":
    main()
