"""Check evidence strength, numerical extremes and real detector outputs."""

import json
import math
import unittest
from dataclasses import asdict

from app.services.watermark.core import DetectionResult, Watermarker
from app.services.watermark.features import FeatureWatermarker, IndependentFeatureWatermarker
from app.services.watermark.statistics import binomial_tail, detection_confidence, format_detection
from app.services.watermark.cli import _demo_text


class DetectionConfidenceTests(unittest.TestCase):
    def test_small_binomial_tails_match_exhaustive_fair_bit_enumeration(self):
        for count in range(1, 13):
            for hits in range(count + 1):
                expected = sum(math.comb(count, k) for k in range(hits, count + 1)) / 2 ** count
                self.assertAlmostEqual(binomial_tail(hits, count), expected, places=12)

    def test_same_hit_rate_has_stronger_support_with_more_evidence(self):
        small = detection_confidence(16, 20, 20)
        large = detection_confidence(160, 200, 20)
        self.assertGreater(large.z_score, small.z_score)
        self.assertLess(large.p_value, small.p_value)
        self.assertGreater(large.negative_log10_p, small.negative_log10_p)

    def test_zero_and_insufficient_evidence_never_report_a_strong_level(self):
        empty = detection_confidence(0, 0, 20)
        self.assertIsNone(empty.z_score)
        self.assertIsNone(empty.p_value)
        self.assertEqual(empty.level, "insufficient_evidence")
        short = detection_confidence(19, 19, 20)
        self.assertEqual(short.level, "insufficient_evidence")
        self.assertFalse(short.evidence_sufficient)

    def test_unbiased_and_below_chance_counts_show_weak_support(self):
        for hits in (0, 25, 50):
            score = detection_confidence(hits, 100, 20)
            self.assertEqual(score.level, "weak")
            self.assertLessEqual(score.z_score, 0)

    def test_large_perfect_match_keeps_finite_log_score_after_probability_underflow(self):
        score = detection_confidence(5000, 5000, 20)
        self.assertEqual(score.p_value, 0)
        self.assertAlmostEqual(score.negative_log10_p, 5000 * math.log10(2), places=9)
        self.assertEqual(score.level, "very_strong")
        json.dumps(asdict(score), allow_nan=False)

    def test_below_legacy_hit_threshold_can_still_show_strong_statistical_evidence(self):
        result = DetectionResult("not_detected", 109, 146, 146, 109/146, 0.8, 20)
        self.assertEqual(result.verdict, "not_detected")
        self.assertEqual(result.confidence.level, "very_strong")
        text = format_detection(result)
        self.assertIn("未达到当前检出阈值", text)
        self.assertIn("Z 分数", text)
        self.assertIn("不表示", text)

    def test_all_real_marker_schemes_serialize_confidence_and_keep_legacy_p_value(self):
        for marker_type in (Watermarker, FeatureWatermarker, IndependentFeatureWatermarker):
            marker = marker_type(bytes(range(32)))
            result = marker.detect(marker.embed(_demo_text()).text)
            document = asdict(result)
            self.assertIn("confidence", document)
            self.assertFalse(document["confidence"]["calibrated"])
            if hasattr(result, "null_model_p_value"):
                self.assertEqual(result.confidence.p_value, result.null_model_p_value)
            if hasattr(result, "channels"):
                for channel in result.channels.values():
                    self.assertEqual(channel.confidence.p_value, channel.null_model_p_value)
            json.dumps(document, allow_nan=False)

    def test_empty_result_can_be_printed_without_formatting_a_null_probability(self):
        text = format_detection(IndependentFeatureWatermarker(bytes(range(32))).detect("天气晴朗。"))
        self.assertIn("证据不足", text)
        self.assertIn("没有可用证据", text)


if __name__ == "__main__":
    unittest.main()
