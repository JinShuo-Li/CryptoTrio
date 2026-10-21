"""Check public watermark interfaces stay isolated after branch integration."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
GM_AVAILABLE = (importlib.util.find_spec("cryptography") is not None
                and shutil.which("openssl") is not None)


class WatermarkInterfaceTests(unittest.TestCase):
    def test_lexical_roundtrip_without_generation_or_gm_imports(self):
        script = """
import importlib.abc
import sys
from pathlib import Path

class BlockOptionalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = ("torch", "transformers", "cryptography", "app.services.synthid",
                     "app.services.provenance", "app.core.gm")
        if any(fullname == name or fullname.startswith(name + ".") for name in forbidden):
            raise ImportError("Optional path was imported: " + fullname)

sys.meta_path.insert(0, BlockOptionalImports())
from app.services.watermark import IndependentFeatureWatermarker
text = Path("backend/examples/sample.txt").read_text(encoding="utf-8")
marker = IndependentFeatureWatermarker(bytes(range(32)))
marked = marker.embed(text)
assert marked.applied_edits > 0
assert marker.detect(marked.text).verdict == "watermark_supported"
"""
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT / "backend")},
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipUnless(GM_AVAILABLE, "Optional cryptography/OpenSSL required")
    def test_main_provenance_can_sign_lexical_output_without_replacing_its_detector(self):
        from app.core.gm import load_identity
        from app.services.provenance import RecordStore, verify_proof
        from app.services.watermark import IndependentFeatureWatermarker

        source = (ROOT / "backend/examples/sample.txt").read_text(encoding="utf-8")
        marker = IndependentFeatureWatermarker(bytes(range(32)))
        marked = marker.embed(source)
        with tempfile.TemporaryDirectory() as directory:
            identity = load_identity(Path(directory) / "identity.json")
            store = RecordStore(Path(directory) / "records.sqlite3", identity)
            proof = store.publish(
                marked.text, "", {"profile": marker.algorithm_version}, "user_imported",
            )
            trusted = [identity["public_pem"]]
            self.assertEqual(
                verify_proof(marked.text, proof, trusted)["integrity"],
                "authenticated_match",
            )
            changed = marked.text + "追加一句无关文字。"
            self.assertEqual(
                verify_proof(changed, proof, trusted)["integrity"],
                "modified_since_signed",
            )
            self.assertEqual(marker.detect(changed).verdict, "watermark_supported")


if __name__ == "__main__":
    unittest.main()
