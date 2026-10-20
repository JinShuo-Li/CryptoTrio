"""Download the pinned public pilot model; never upload prompts or results."""

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def main():
    local = ROOT / "models/Qwen2.5-0.5B-Instruct"
    snapshot_download(
        MODEL, revision=REVISION, local_dir=local,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md", "LICENSE", "*.jinja"],
    )
    lock = ROOT / "models/model-lock.json"
    value = {"model_id": MODEL, "revision": REVISION, "local_path": str(local)}
    if lock.exists():
        existing = json.loads(lock.read_text(encoding="utf-8"))
        if existing["model_id"] != MODEL or existing["revision"] != REVISION:
            raise ValueError("Existing model lock differs; use a separate experiment directory")
    else:
        with lock.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
    print(f"Ready: {MODEL}@{REVISION}")


if __name__ == "__main__":
    main()
