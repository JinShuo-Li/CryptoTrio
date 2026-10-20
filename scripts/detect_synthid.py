"""Score a UTF-8 response using only its tokenizer and local research key."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import research_runtime
import torch
from transformers import AutoTokenizer
from app.services.synthid.core import MeanDetector, validate_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    active_model = Path(json.loads((ROOT / "models/model-lock.json").read_text(encoding="utf-8"))["local_path"])
    parser.add_argument("--model", type=Path, default=active_model)
    parser.add_argument("--key-file", type=Path, default=ROOT / "private/synthid-key.json")
    args = parser.parse_args()
    config = json.loads(args.key_file.read_text(encoding="utf-8"))
    validate_config(config)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    tokens = tokenizer.encode(args.input.read_text(encoding="utf-8"), add_special_tokens=False)
    print(json.dumps(MeanDetector(config).score(tokens, tokenizer.all_special_ids), indent=2))


if __name__ == "__main__":
    main()
