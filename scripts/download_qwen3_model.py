"""Install the pinned local Qwen3 text model without uploading experiment data."""

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LOCAL = ROOT / "models/Qwen3-1.7B"
LOCK = ROOT / "models/model-lock.json"


def main():
    expected = {"model_id": MODEL, "revision": REVISION, "local_path": str(LOCAL)}
    if LOCK.exists():
        existing = json.loads(LOCK.read_text(encoding="utf-8"))
        if existing != expected:
            raise ValueError("Active model lock differs; inspect it before changing models")
    snapshot_download(
        MODEL, revision=REVISION, local_dir=LOCAL,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md", "LICENSE", "*.jinja"],
        max_workers=2,
    )
    if not LOCK.exists():
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with LOCK.open("x", encoding="utf-8") as stream:
            json.dump(expected, stream, ensure_ascii=False, indent=2)
    print(f"Ready: {MODEL}@{REVISION} in {LOCAL}")


if __name__ == "__main__":
    main()
