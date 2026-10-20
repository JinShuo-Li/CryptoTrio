"""Fresh-checkout activation checks using tiny synthetic files, without weights."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class ActivationTests(unittest.TestCase):
    def test_first_install_without_existing_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "scripts").mkdir()
            model = root / "models/Qwen3.5-9B"
            model.mkdir(parents=True)
            (root / "outputs").mkdir()
            original = Path(__file__).resolve().parents[2]
            shutil.copyfile(original / "scripts/activate_qwen35.py", root / "scripts/activate_qwen35.py")
            loader = root / "scripts/local_model.py"
            loader.write_bytes(b"# Synthetic loader fingerprint only\n")
            (model / "fake.safetensors").write_bytes(b"test-only")
            (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "fake.safetensors"}}))
            candidate = {"local_path": str(model), "model_id": "synthetic"}
            (root / "models/qwen35-candidate.json").write_text(json.dumps(candidate))
            report = {"model": candidate, "loader_sm3": hashlib.new("sm3", loader.read_bytes()).hexdigest(),
                      "samples": [{"mechanism": name, "text": "test", "marked_steps": 1}
                                  for name in ("plain", "tournament", "league")]}
            (root / "outputs/qwen35-loading-check.json").write_text(json.dumps(report))
            run = subprocess.run([sys.executable, "-B", str(root / "scripts/activate_qwen35.py")],
                                 capture_output=True, timeout=30)
            self.assertEqual(run.returncode, 0, run.stderr.decode(errors="replace"))
            self.assertEqual(json.loads((root / "models/model-lock.json").read_text()), candidate)
            self.assertFalse((root / "models/model-lock-before-qwen35.json").exists())


if __name__ == "__main__":
    unittest.main()
