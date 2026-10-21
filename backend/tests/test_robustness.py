"""Check attack fidelity, frozen baseline integrity, and paired evaluation."""

import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from attacks import delete_sentences, insert, layout, punctuation, reorder, replace
from attacks.common import sentence_chunks
from app.services.watermark.features import IndependentFeatureWatermarker

SPEC = importlib.util.spec_from_file_location("watermark_robustness", ROOT / "scripts/watermark_robustness.py")
ROBUSTNESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ROBUSTNESS)


class AttackTests(unittest.TestCase):
    text = ("此外，哈希函数可以生成哈希值。通常，接收者需要验证完整性。"
            "例如，数字签名还能确认发送者。公钥密码使用两把不同的密钥。\n\n"
            "我们可以选择合适的算法。此时需要提高处理效率。必须降低操作风险。最后建立记录。")

    def test_every_attack_is_repeatable_and_handles_empty_input(self):
        for attack in ROBUSTNESS.ATTACKS.values():
            self.assertEqual(attack(self.text, 43), attack(self.text, 43))
            self.assertEqual(len(attack(self.text, 43)), len(attack("", 43)))
            for result in attack("", 43):
                self.assertEqual(result.text, "")

    def test_sentence_chunks_preserve_all_characters(self):
        for text in (self.text, "\n\n第一句。？！\n第二句", "；！\r\n", "尾句没有句号"):
            self.assertEqual("".join(sentence_chunks(text)), text)

    def test_deletion_removes_whole_chunks_and_keeps_content(self):
        chunks = sentence_chunks(self.text)
        for variant in delete_sentences.generate_variants(self.text, 7):
            self.assertLess(len(variant.text), len(self.text))
            remaining = sentence_chunks(variant.text)
            self.assertGreater(len(remaining), 0)
            self.assertTrue(all(chunk in chunks for chunk in remaining))

    def test_reordering_preserves_sentences_and_replacement_changes_words(self):
        for variant in reorder.generate_variants(self.text, 3):
            self.assertEqual(sorted(chunk.strip() for chunk in sentence_chunks(variant.text)),
                             sorted(chunk.strip() for chunk in sentence_chunks(self.text)))
            self.assertNotEqual(variant.text, self.text)
        for variant in replace.generate_variants(self.text, 3):
            self.assertGreater(variant.operations["replaced_occurrences"], 0)
            self.assertNotEqual(variant.text, self.text)

    def test_formatting_does_not_change_non_whitespace_characters(self):
        stripped = lambda value: "".join(value.split())
        for variant in layout.generate_variants(self.text):
            self.assertEqual(stripped(variant.text), stripped(self.text))

    def test_whole_sentence_deletion_preserves_remaining_watermark_hits(self):
        marker = IndependentFeatureWatermarker(bytes(range(32)))
        embedded = marker.embed(self.text).text
        for variant in delete_sentences.generate_variants(embedded, 7):
            detection = marker.detect(variant.text, min_evidence=1)
            self.assertEqual(detection.hit_rate, 1)

    def test_attack_scripts_run_as_standalone_commands(self):
        for script in ("replace", "delete_sentences", "layout", "punctuation", "reorder", "insert"):
            completed = subprocess.run(
                [sys.executable, str(ROOT / "scripts/attacks" / f"{script}.py"), "--help"],
                capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)


class RobustnessTests(unittest.TestCase):
    def run_cli(self, arguments):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return ROBUSTNESS.main(arguments)

    def test_freeze_evaluate_and_refuse_overwrite_or_tampered_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.jsonl"
            corpus.write_text(json.dumps({"id": "article-1", "text": AttackTests.text,
                                          "length_profile": "standard"}, ensure_ascii=False) + "\n")
            baseline = root / "baseline"
            evaluation = root / "evaluation"
            self.assertEqual(self.run_cli([
                "baseline", "--input-corpus", str(corpus), "--output-dir", str(baseline),
                "--min-evidence", "1",
            ]), 0)
            manifest = json.loads((baseline / "manifest.json").read_text())
            self.assertTrue(manifest["public_demo_key"])
            self.assertTrue((baseline / "code_snapshot/scripts/watermark_robustness.py").exists())
            args = ["evaluate", "--baseline-dir", str(baseline), "--output-dir", str(evaluation),
                    "--trials", "1"]
            self.assertEqual(self.run_cli(args), 0)
            self.assertEqual(self.run_cli(args), 1)
            rows = [json.loads(line) for line in (evaluation / "attack_results.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 22)
            self.assertEqual({row["family"] for row in rows}, set(ROBUSTNESS.ATTACKS))
            self.assertTrue((evaluation / "report.md").exists())
            self.assertTrue((evaluation / "summary.csv").exists())
            self.assertEqual(len(list((evaluation / "texts").rglob("*.txt"))), 44)
            replay = root / "replay"
            self.assertEqual(self.run_cli([
                "evaluate", "--baseline-dir", str(baseline), "--output-dir", str(replay),
                "--trials", "1",
            ]), 0)
            self.assertEqual((evaluation / "attack_results.jsonl").read_bytes(),
                             (replay / "attack_results.jsonl").read_bytes())
            with patch.object(ROBUSTNESS, "_code_digests", return_value={}):
                self.assertEqual(self.run_cli([
                    "evaluate", "--baseline-dir", str(baseline), "--output-dir", str(root / "changed-code"),
                ]), 1)
            wrong_key = root / "wrong.key"
            wrong_key.write_bytes(bytes(reversed(range(32))))
            self.assertEqual(self.run_cli([
                "evaluate", "--baseline-dir", str(baseline), "--output-dir", str(root / "wrong"),
                "--key-file", str(wrong_key),
            ]), 1)
            with (baseline / "baseline.jsonl").open("a") as handle:
                handle.write(" ")
            self.assertEqual(self.run_cli([
                "evaluate", "--baseline-dir", str(baseline), "--output-dir", str(root / "tampered"),
            ]), 1)

    def test_survival_excludes_clean_abstentions(self):
        rows = []
        for index, (before, after) in enumerate([
            ("watermark_supported", "watermark_supported"),
            ("watermark_supported", "insufficient_evidence"),
            ("insufficient_evidence", "insufficient_evidence"),
        ]):
            detection = {"verdict": after, "hit_rate": 1, "evidence_count": 5}
            rows.append({"id": str(index), "watermarked_detection": detection,
                         "original_detection": detection, "watermarked_chars": 50,
                         "attacked_watermarked_chars": 30, "baseline_watermarked_verdict": before})
        metrics = ROBUSTNESS._aggregate(rows)
        self.assertEqual(metrics["conditional_survival_rate"], 0.5)
        self.assertEqual(metrics["baseline_supported_count"], 2)
        self.assertAlmostEqual(metrics["watermarked_detection_rate"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
