import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from app.services.watermark.cli import _demo_text, main


class CliTests(unittest.TestCase):
    def run_cli(self, arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = main(arguments)
        return code, output.getvalue(), errors.getvalue()

    def test_key_embed_and_detect_files(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "secret.key"
            source = Path(directory) / "source.txt"
            output = Path(directory) / "watermarked.txt"
            source.write_text(_demo_text(), encoding="utf-8")
            code, report, errors = self.run_cli(["init-key", "--output", str(key)])
            self.assertEqual(code, 0, errors)
            self.assertEqual(len(key.read_bytes()), 32)
            self.assertEqual(json.loads(report)["bytes"], 32)
            if os.name == "posix":
                self.assertEqual(key.stat().st_mode & 0o777, 0o600)
            code, report, errors = self.run_cli(
                ["embed", "--key-file", str(key), "--input", str(source), "--output", str(output)]
            )
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(report)["detection"]["verdict"], "watermark_supported")
            self.assertEqual(source.read_text(encoding="utf-8"), _demo_text())
            code, report, errors = self.run_cli(["detect", "--key-file", str(key), "--input", str(output)])
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(report)["hit_rate"], 1)

    def test_existing_files_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "secret.key"
            key.write_bytes(b"original")
            code, _, errors = self.run_cli(["init-key", "--output", str(key)])
            self.assertEqual(code, 1)
            self.assertTrue(errors)
            self.assertEqual(key.read_bytes(), b"original")
            output = Path(directory) / "existing.txt"
            output.write_text("original output", encoding="utf-8")
            code, _, _ = self.run_cli(["embed", "--text", "提高效率。", "--output", str(output)])
            self.assertEqual(code, 1)
            self.assertEqual(output.read_text(encoding="utf-8"), "original output")

    def test_demo(self):
        code, report, errors = self.run_cli(["demo"])
        self.assertEqual(code, 0, errors)
        data = json.loads(report)
        self.assertEqual(data["watermarked_detection"]["verdict"], "watermark_supported")
        self.assertEqual(data["excerpt_detection"]["hit_rate"], 1)


if __name__ == "__main__":
    unittest.main()
