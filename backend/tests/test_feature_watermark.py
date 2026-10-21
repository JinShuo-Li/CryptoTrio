import math
import unittest

from app.services.watermark import FeatureWatermarker, IndependentFeatureWatermarker
from app.services.watermark.cli import _demo_text
from app.services.watermark.features import (
    EXPRESSION_FEATURES, FEATURE_CHANNELS, INDEPENDENT_CHANNEL_GROUPS,
    INDEPENDENT_FEATURE_CHANNELS, _binomial_tail, feature_catalog,
    feature_groups, independent_feature_catalog,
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
        self.assertEqual(len(feature_catalog()["eligible_groups"]), 9)
        self.assertEqual(EXPRESSION_FEATURES["增加"].pinyin, ("zeng1", "jia1"))
        self.assertEqual(EXPRESSION_FEATURES["存储"].strokes, (6, 12))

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
        detection = self.marker.detect(excerpt, min_evidence=10)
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


class IndependentFeatureWatermarkTests(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(32))
        self.marker = IndependentFeatureWatermarker(self.key)

    @staticmethod
    def _channel_rich_text() -> str:
        # Every sentence carries at least one expression owned by each
        # independent channel, while the changing prefix keeps anchors unique.
        return "\n".join(
            f"第{i}项中，因此采用第{i}项方案提高第{i}项效率，此外第{i}项简而言之，通常第{i}项促进效果。"
            f"模型在第{i}轮使用训练数据集进行评估。"
            for i in range(32)
        )

    def test_ownership_is_disjoint_and_feature_eligible(self):
        groups = set().union(*INDEPENDENT_CHANNEL_GROUPS.values())
        self.assertEqual(
            sum(len(items) for items in INDEPENDENT_CHANNEL_GROUPS.values()),
            len(groups),
        )
        catalog = independent_feature_catalog()
        self.assertEqual(set(catalog["channels"]), set(INDEPENDENT_FEATURE_CHANNELS))
        for channel, group_ids in INDEPENDENT_CHANNEL_GROUPS.items():
            self.assertEqual(set(catalog["channels"][channel]["eligible"]), set(group_ids))

    def test_each_channel_controls_its_own_edits(self):
        result = self.marker.embed(self._channel_rich_text())
        self.assertGreater(result.applied_edits, 0)
        self.assertEqual(
            set(self.marker.channel_edit_counts(result)),
            set(INDEPENDENT_FEATURE_CHANNELS),
        )
        for edit in result.edits:
            self.assertIn(
                edit.group_id,
                INDEPENDENT_CHANNEL_GROUPS[self.marker.channel_for_group(edit.group_id)],
            )
        self.assertEqual(sum(self.marker.channel_edit_counts(result).values()), result.applied_edits)

    def test_detection_reports_independent_channel_scores(self):
        result = self.marker.embed(self._channel_rich_text())
        detection = self.marker.detect(result.text)
        self.assertEqual(detection.verdict, "watermark_supported")
        self.assertEqual(detection.hit_rate, 1)
        self.assertEqual(set(detection.channels), set(INDEPENDENT_FEATURE_CHANNELS))
        for channel, channel_result in detection.channels.items():
            with self.subTest(channel=channel):
                self.assertEqual(channel_result.verdict, "watermark_supported")
                self.assertEqual(channel_result.hit_rate, 1)
                self.assertIn(channel, channel_result.lexicon_version)

    def test_every_registered_group_has_exactly_one_owner(self):
        for group in GROUPS:
            self.assertIsNotNone(self.marker.channel_for_group(group.group_id))
        for group_id in ("g02", "g05", "g20", "g21", "g23"):
            self.assertEqual(self.marker.channel_for_group(group_id), "lexical")

    def test_wrong_master_key_is_not_supported(self):
        text = self.marker.embed(self._channel_rich_text()).text
        detection = IndependentFeatureWatermarker(bytes(reversed(self.key))).detect(text)
        self.assertEqual(detection.verdict, "not_detected")


if __name__ == "__main__":
    unittest.main()
