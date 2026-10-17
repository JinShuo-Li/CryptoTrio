import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PipelineDemoTests(unittest.TestCase):
    def test_offline_pipeline_writes_all_artifacts(self):
        root = Path(__file__).resolve().parents[2]
        script = root / "scripts" / "controlled_pipeline_demo.py"
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "demo"
            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--offline",
                    "--count",
                    "2",
                    "--output-dir",
                    str(output_dir),
                ],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("2/2 篇检测为 watermark_supported", result.stdout)
            self.assertTrue((output_dir / "corpus.jsonl").exists())
            self.assertTrue((output_dir / "corpus.manifest.json").exists())
            self.assertTrue((output_dir / "coverage.json").exists())
            self.assertTrue((output_dir / "watermark.key").exists())
            self.assertTrue((output_dir / "offline-0001.watermarked.txt").exists())
            report = json.loads((output_dir / "pipeline-report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["watermark_supported"], 2)
            self.assertEqual(
                json.loads((output_dir / "corpus.manifest.json").read_text(encoding="utf-8"))["generator"],
                "offline-fixture",
            )


if __name__ == "__main__":
    unittest.main()
