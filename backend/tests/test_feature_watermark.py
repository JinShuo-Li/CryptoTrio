import math
import unittest

from app.services.watermark import FeatureWatermarker
from app.services.watermark.cli import _demo_text
from app.services.watermark.features import (
    EXPRESSION_FEATURES, FEATURE_CHANNELS, _binomial_tail, feature_catalog,
    feature_groups,
)
from app.services.watermark.lexicon import GROUPS
from app.services.watermark.reviewer import ReviewError


class RejectAllReviewer:
    name = "reject-all"

    def approve(self, sentence, proposals):
        return set()


class FailingReviewer:
    name = "failing"

    def approve(self, sentence, proposals):
        raise ReviewError("Service unavailable.")


class FeatureWatermarkTests(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(32))
        self.marker = FeatureWatermarker(self.key)
        self.original = _demo_text()

    def test_pinned_character_metadata(self):
        self.assertEqual(EXPRESSION_FEATURES["换言之"].strokes, (10, 7, 3))
        self.assertEqual(EXPRESSION_FEATURES["也就是说"].pinyin, ("ye3", "jiu4", "shi4", "shuo1"))
        self.assertEqual(EXPRESSION_FEATURES["总的来说"].radicals[-1], ("149'",))
        self.assertEqual(len(feature_catalog()["eligible_groups"]), 7)

    def test_all_channels_support_independent_blind_detection(self):
        for channel in FEATURE_CHANNELS:
            with self.subTest(channel=channel):
                marker = FeatureWatermarker(self.key, channel)
                result = marker.embed(self.original)
                detection = FeatureWatermarker(self.key, channel).detect(result.text)
                self.assertGreater(result.applied_edits, 0)
                self.assertEqual(detection.verdict, "watermark_supported")
                self.assertEqual(detection.hit_rate, 1)
                self.assertEqual(detection.channel, channel)
                self.assertIn(channel, detection.lexicon_version)
                self.assertAlmostEqual(detection.null_model_p_value, 2 ** -detection.evidence_count)
                self.assertFalse(detection.calibrated)

    def test_colliding_groups_do_not_provide_false_evidence(self):
        for channel in FEATURE_CHANNELS:
            with self.subTest(channel=channel):
                excluded = [group.alternatives[0] + "效率。" for group in GROUPS
                            if group.group_id not in feature_groups(channel)]
                text = "".join(excluded)
                marker = FeatureWatermarker(self.key, channel)
                self.assertEqual(marker.embed(text).text, text)
                detection = marker.detect(text)
                self.assertGreater(detection.candidate_occurrences, 0)
                self.assertEqual(detection.evidence_count, 0)
                self.assertIsNone(detection.null_model_p_value)

    def test_wrong_key_is_not_supported(self):
        for channel in FEATURE_CHANNELS:
            with self.subTest(channel=channel):
                text = FeatureWatermarker(self.key, channel).embed(self.original).text
                detection = FeatureWatermarker(bytes(reversed(self.key)), channel).detect(text)
                self.assertEqual(detection.verdict, "not_detected")

    def test_embedding_is_deterministic_and_idempotent(self):
        first = self.marker.embed(self.original)
        second = self.marker.embed(first.text)
        self.assertEqual(first.text, self.marker.embed(self.original).text)
        self.assertEqual(second.text, first.text)
        self.assertEqual(second.applied_edits, 0)

    def test_repetition_does_not_inflate_evidence(self):
        text = self.marker.embed(self.original).text
        once = self.marker.detect(text)
        repeated = self.marker.detect((text + "\n") * 5)
        self.assertEqual(once.evidence_count, repeated.evidence_count)
        self.assertEqual(once.hits, repeated.hits)
        self.assertEqual(once.null_model_p_value, repeated.null_model_p_value)

    def test_intact_sentence_excerpt_and_whitespace(self):
        text = self.marker.embed(self.original).text
        excerpt = "\n".join(text.splitlines()[2:10])
        detection = self.marker.detect(excerpt)
        self.assertEqual(detection.verdict, "watermark_supported")
        self.assertEqual(detection.hit_rate, 1)
        self.assertEqual(self.marker.detect(text).hit_rate, self.marker.detect(text.replace("，", "， ")).hit_rate)

    def test_short_and_empty_text_abstain(self):
        for text in ("", "提高效率。"):
            with self.subTest(text=text):
                detection = self.marker.detect(self.marker.embed(text).text)
                self.assertEqual(detection.verdict, "insufficient_evidence")

    def test_review_rejection_and_failure_preserve_text(self):
        for reviewer in (RejectAllReviewer(), FailingReviewer()):
            with self.subTest(reviewer=reviewer.name):
                result = self.marker.embed(self.original, reviewer)
                self.assertEqual(result.text, self.original)
                self.assertEqual(result.applied_edits, 0)
                self.assertGreater(result.skipped_edits, 0)
        self.assertTrue(self.marker.embed(self.original, FailingReviewer()).review_errors)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            FeatureWatermarker(b"short")
        with self.assertRaises(ValueError):
            FeatureWatermarker(self.key, "unknown")
        with self.assertRaises(ValueError):
            self.marker.embed("字" * 20_001)
        with self.assertRaises(ValueError):
            self.marker.detect(self.original, threshold=float("nan"))
        with self.assertRaises(ValueError):
            self.marker.detect(self.original, min_evidence=True)

    def test_binomial_tail_matches_fair_coin_enumeration(self):
        self.assertIsNone(_binomial_tail(0, 0))
        for count in range(1, 12):
            for hits in range(count + 1):
                expected = sum(math.comb(count, k) for k in range(hits, count + 1)) / 2 ** count
                self.assertAlmostEqual(_binomial_tail(hits, count), expected)
        expected = 0.5 + 0.5 * (math.comb(2000, 1000) / 2 ** 2000)
        self.assertAlmostEqual(_binomial_tail(1000, 2000), expected, places=10)


if __name__ == "__main__":
    unittest.main()
