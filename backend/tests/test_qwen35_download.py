"""Check candidate profiles and preservation without downloading any weights."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/download_qwen35_model.py"


class DownloadProfileTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("qwen35_download_test", SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.local = self.root / "models/Qwen3.5-9B"
        self.local.mkdir(parents=True)
        self.snapshot = Mock()
        for patcher in (
            patch.object(self.module, "ROOT", self.root),
            patch.object(self.module, "LOCAL", self.local),
            patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=self.snapshot)}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_default_profile_preserves_nf4_and_pinned_revision(self):
        with patch.object(sys, "argv", [str(SCRIPT)]):
            self.module.main()
        candidate = json.loads((self.root / "models/qwen35-candidate.json").read_text())
        self.assertEqual(candidate["loading"], "bnb-nf4-double-bf16")
        self.assertEqual(candidate["python_environment"], ".venv-qwen35")
        self.assertEqual(candidate["revision"], self.module.REVISION)
        self.assertEqual(self.snapshot.call_args.args, (self.module.MODEL,))
        self.assertEqual(self.snapshot.call_args.kwargs["revision"], self.module.REVISION)
        self.assertFalse((self.root / "models/model-lock.json").exists())

    def test_explicit_mps_candidate_is_separate_without_activation(self):
        with patch.object(sys, "argv", [str(SCRIPT), "--loading", "mps-fp16"]):
            self.module.main()
        candidate = json.loads((self.root / "models/qwen35-candidate.json").read_text())
        self.assertEqual(candidate["loading"], "mps-fp16")
        self.assertEqual(candidate["python_environment"], ".venv-mps")
        self.assertEqual(candidate["model_id"], self.module.MODEL)
        self.assertEqual(candidate["revision"], self.module.REVISION)
        self.assertTrue(candidate["text_only"])
        self.assertFalse((self.root / "models/model-lock.json").exists())

    def test_different_candidate_is_preserved_before_any_download(self):
        path = self.root / "models/qwen35-candidate.json"
        original = '{"loading": "existing-candidate"}\n'
        path.write_text(original)
        with patch.object(sys, "argv", [str(SCRIPT), "--loading", "mps-fp16"]):
            with self.assertRaisesRegex(ValueError, "Candidate configuration differs"):
                self.module.main()
        self.assertEqual(path.read_text(), original)
        self.snapshot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
