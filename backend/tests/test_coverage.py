import json
import tempfile
import unittest
from pathlib import Path

from app.services.watermark.coverage import (
    analyze_text_coverage,
    coverage_report,
    load_samples,
)


class CoverageTests(unittest.TestCase):
    def test_reports_independent_channel_carriers(self):
        text = "因此采用方案提高效率，此外简而言之，通常促进效果。"
        report = analyze_text_coverage(text, min_evidence=1)
        self.assertEqual(report["candidate_occurrences"], 7)
        self.assertEqual(report["carrier_occurrences"], 7)
        self.assertEqual(report["channels"]["lexical"]["candidate_occurrences"], 1)
        self.assertEqual(report["channels"]["pinyin"]["candidate_occurrences"], 3)
        self.assertEqual(report["channels"]["strokes"]["candidate_occurrences"], 2)
        self.assertEqual(report["channels"]["radicals"]["candidate_occurrences"], 1)
        self.assertTrue(report["channels"]["pinyin"]["meets_min_evidence"])

    def test_jsonl_loader_and_aggregate_report(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.jsonl"
            source.write_text(
                "\n".join(
                    json.dumps({"id": str(index), "text": "因此采用方案提高效率。"}, ensure_ascii=False)
                    for index in range(2)
                ),
                encoding="utf-8",
            )
            samples = load_samples(str(source))
            report = coverage_report(samples, min_evidence=1)
        self.assertEqual(report["documents"], 2)
        self.assertEqual(report["channels"]["pinyin"]["documents_meeting_min_evidence"], 2)
        self.assertEqual(len(report["samples"]), 2)


if __name__ == "__main__":
    unittest.main()
