import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PipelineDemoTests(unittest.TestCase):
    def test_domain_defaults_include_weighted_nouns_end_to_end(self):
        root = Path(__file__).resolve().parents[2]
        script = root / "scripts" / "controlled_pipeline_demo.py"
        with tempfile.TemporaryDirectory() as directory:
            for domain in ("information-security", "software-engineering", "machine-learning"):
                with self.subTest(domain=domain):
                    output_dir = Path(directory) / domain
                    result = subprocess.run(
                        [sys.executable, str(script), "--offline", "--domain", domain,
                         "--count", "2", "--output-dir", str(output_dir)],
                        cwd=root, capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    report = json.loads((output_dir / "pipeline-report.json").read_text(encoding="utf-8"))
                    self.assertEqual(report["watermark_supported"], 2)
                    self.assertEqual(len(report["groups"]), 12)
                    self.assertEqual(len(report["lexicon"]["groups"]), 48)
                    manifest = json.loads((output_dir / "corpus.manifest.json").read_text(encoding="utf-8"))
                    self.assertEqual(len(manifest["target_lexicon"]), 12)
                    for sample_id in report["reports"]:
                        sample = json.loads((output_dir / f"{sample_id}.report.json").read_text(encoding="utf-8"))
                        self.assertIn("terminology", sample["channel_edits"])
                        self.assertGreater(sample["detection"]["channels"]["terminology"]["evidence_count"], 0)
                        self.assertEqual(sample["detection"]["hit_rate"], 1)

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
