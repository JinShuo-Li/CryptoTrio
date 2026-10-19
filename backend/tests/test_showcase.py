import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "watermark_showcase.py"
SPEC = importlib.util.spec_from_file_location("watermark_showcase", SCRIPT)
SHOWCASE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(SHOWCASE)


class ShowcaseTests(unittest.TestCase):
    def test_custom_input_displays_and_saves_detection_comparison(self):
        text = "\n".join(
            [
                "此外，哈希函数可以把文件映射为哈希值，通常用于检查完整性。",
                "例如，公钥密码区分公开的公钥和需要保管的私钥。",
            ] * 8
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.txt"
            prompt = root / "prompt.txt"
            key = root / "key.bin"
            output = root / "showcase"
            source.write_text(text, encoding="utf-8")
            prompt.write_text("请解释文件校验中的哈希函数和完整性。", encoding="utf-8")
            key.write_bytes(bytes(range(32)))
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(io.StringIO()):
                code = SHOWCASE.main([
                    "--input", str(source), "--prompt-file", str(prompt),
                    "--key-file", str(key), "--scheme", "lexical",
                    "--min-evidence", "1", "--save-dir", str(output),
                ])
            self.assertEqual(code, 0)
            self.assertIn("[输入 Prompt]", stream.getvalue())
            self.assertIn("[原文章]", stream.getvalue())
            self.assertIn("[修改后的文章]", stream.getvalue())
            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertGreater(report["embed"]["applied_edits"], 0)
            self.assertEqual(report["watermarked_detection"]["hit_rate"], 1)
            self.assertEqual((output / "original.txt").read_text(encoding="utf-8"), text)


if __name__ == "__main__":
    unittest.main()
