import json
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from app.services.watermark import FeatureWatermarker
from app.services.watermark.cli import _demo_text
from app.services.watermark.evaluate import attack, evaluate, load_samples, summarize


class EvaluationTests(unittest.TestCase):
    def test_paired_evaluation_is_reproducible_and_counts_abstentions(self):
        samples = [("long", _demo_text()), ("empty", "")]
        first = evaluate(samples, seed=42, trials=1)
        self.assertEqual(first, evaluate(samples, seed=42, trials=1))
        self.assertEqual(set(first["methods"]), {"lexical", "joint", "pinyin", "strokes", "radicals"})
        for method in first["methods"].values():
            clean = method["conditions"]["clean"]
            self.assertEqual(clean["trials"], 2)
            self.assertEqual(clean["detection_rate"], 0.5)
            self.assertEqual(clean["abstention_rate"], 0.5)
            self.assertIn("false_positive_rate", method["conditions"]["original"])
            self.assertIn("false_positive_rate", method["conditions"]["wrong_key"])

    def test_optional_independent_method_reports_each_channel(self):
        report = evaluate([("long", _demo_text())], seed=42, trials=1, include_independent=True)
        method = report["methods"]["feature-channels"]
        self.assertEqual(method["eligible_group_count"], 66)
        self.assertEqual(set(method["channels"]), {"pinyin", "strokes", "radicals", "terminology", "lexical"})
        for channel in method["channels"].values():
            self.assertIn("clean", channel["conditions"])

    def test_summarize_does_not_remove_abstentions_from_denominator(self):
        base = FeatureWatermarker(bytes(range(32))).detect("")
        supported = replace(base, verdict="watermark_supported", hits=20, evidence_count=20, hit_rate=1)
        self.assertEqual(summarize([supported, base], True)["detection_rate"], 0.5)
        self.assertEqual(summarize([supported, base], False)["false_positive_rate"], 0.5)

    def test_sentence_deletion_retains_intact_evidence(self):
        marker = FeatureWatermarker(bytes(range(32)))
        text = marker.embed(_demo_text()).text
        detection = marker.detect(attack(text, "sentence_delete_20pct", random.Random(42)))
        self.assertEqual(detection.evidence_count, 20)
        self.assertEqual(detection.hit_rate, 1)

    def test_load_jsonl_and_reject_invalid_corpora(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.jsonl"
            source.write_text(json.dumps({"id": "one", "text": "采用方案。"}) + "\n", encoding="utf-8")
            self.assertEqual(load_samples(str(source)), [("one", "采用方案。")])
            for rows in ([], [{"text": 12}], [{"id": "same", "text": ""}] * 2,
                         [{"text": "字" * 20_001}]):
                with self.subTest(rows=len(rows)):
                    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_samples(str(source))


if __name__ == "__main__":
    unittest.main()
