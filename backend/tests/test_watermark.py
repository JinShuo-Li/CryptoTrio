import hashlib
import unittest

from app.services.watermark import Watermarker
from app.services.watermark.cli import _demo_text
from app.services.watermark.lexicon import (
    EXPRESSION_PATTERN,
    SENTENCE_PATTERN,
    canonicalize,
    is_safe_carrier,
)
from app.services.watermark.reviewer import ReviewError


class RejectAllReviewer:
    name = "reject-all"

    def approve(self, sentence, proposals):
        return set()


class FailingReviewer:
    name = "failing"

    def approve(self, sentence, proposals):
        raise ReviewError("Service unavailable.")


class WatermarkTests(unittest.TestCase):
    def setUp(self):
        self.marker = Watermarker(bytes(range(32)))
        self.original = _demo_text()

    def test_environment_sm3_known_digest(self):
        self.assertEqual(
            hashlib.new("sm3", b"abc").hexdigest(),
            "66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0",
        )

    def test_blind_detection_after_embedding(self):
        result = self.marker.embed(self.original)
        # Detection uses a fresh object; no edit list or original text is supplied.
        detection = Watermarker(bytes(range(32))).detect(result.text)
        self.assertGreater(result.applied_edits, 0)
        self.assertEqual(detection.verdict, "watermark_supported")
        self.assertEqual(detection.hit_rate, 1)
        self.assertGreaterEqual(detection.evidence_count, 20)
        self.assertFalse(detection.calibrated)

    def test_embedding_is_deterministic_and_idempotent(self):
        first = self.marker.embed(self.original)
        self.assertEqual(first.text, self.marker.embed(self.original).text)
        second = self.marker.embed(first.text)
        self.assertEqual(second.text, first.text)
        self.assertEqual(second.applied_edits, 0)

    def test_unequal_length_replacements_preserve_anchors(self):
        source = "与此同时，这种方法提高效率；简单来说，通常采用示例说明。"
        result = self.marker.embed(source)
        before = [canonicalize(match.group()) for match in SENTENCE_PATTERN.finditer(source)]
        after = [canonicalize(match.group()) for match in SENTENCE_PATTERN.finditer(result.text)]
        self.assertEqual(before, after)
        self.assertEqual(self.marker.detect(result.text, min_evidence=1).hit_rate, 1)

    def test_only_approved_spans_change(self):
        source = "李明在2026年采用方案A，提高3.5%的效率；原始数值不是42。"
        result = self.marker.embed(source)
        reconstructed = []
        cursor = 0
        for edit in result.edits:
            self.assertEqual(source[edit.start:edit.end], edit.source)
            reconstructed.extend((source[cursor:edit.start], edit.target))
            cursor = edit.end
        reconstructed.append(source[cursor:])
        self.assertEqual("".join(reconstructed), result.text)
        for token in ("李明", "2026", "方案A", "3.5%", "不是42"):
            self.assertIn(token, result.text)

    def test_rejection_keeps_original(self):
        result = self.marker.embed(self.original, RejectAllReviewer())
        self.assertEqual(result.text, self.original)
        self.assertEqual(result.applied_edits, 0)
        self.assertEqual(result.skipped_edits, result.proposed_edits)

    def test_review_failure_keeps_original_and_is_reported(self):
        result = self.marker.embed(self.original, FailingReviewer())
        self.assertEqual(result.text, self.original)
        self.assertGreater(len(result.review_errors), 0)
        self.assertEqual(result.applied_edits, 0)

    def test_excerpt_of_intact_sentences_remains_detectable(self):
        result = self.marker.embed(self.original)
        excerpt = "\n".join(result.text.splitlines()[3:9])
        detection = self.marker.detect(excerpt)
        self.assertEqual(detection.verdict, "watermark_supported")
        self.assertEqual(detection.hit_rate, 1)

    def test_adding_unrelated_sentence_does_not_shift_anchors(self):
        result = self.marker.embed(self.original)
        before = self.marker.detect(result.text)
        after = self.marker.detect("这是新增的标题。\n" + result.text)
        self.assertEqual(before, after)

    def test_unrelated_edit_far_from_carrier_preserves_detection(self):
        source = "本次实验的背景说明用于描述输入数据、处理流程和系统边界，最终提高效率。"
        result = self.marker.embed(source)
        edited = result.text.replace("背景说明", "运行说明")
        detection = self.marker.detect(edited, min_evidence=1)
        self.assertEqual(detection.verdict, "watermark_supported")
        self.assertEqual(detection.hit_rate, 1)

    def test_carrier_filter_skips_literals_and_identifiers(self):
        text = "代码`提高`，变量foo提高bar，正文提高效率。"
        code_start = text.index("提高")
        identifier_start = text.index("提高", code_start + 1)
        prose_start = text.index("提高", identifier_start + 1)
        self.assertFalse(is_safe_carrier(text, code_start, code_start + 2))
        self.assertFalse(is_safe_carrier(text, identifier_start, identifier_start + 2))
        self.assertTrue(is_safe_carrier(text, prose_start, prose_start + 2))

    def test_repeating_document_does_not_inflate_evidence(self):
        text = self.marker.embed(self.original).text
        once = self.marker.detect(text)
        repeated = self.marker.detect((text + "\n") * 5)
        self.assertEqual(once.evidence_count, repeated.evidence_count)
        self.assertEqual(once.hits, repeated.hits)
        self.assertEqual(once.candidate_occurrences * 5, repeated.candidate_occurrences)

    def test_repeated_group_in_one_sentence_counts_once(self):
        detection = self.marker.detect("提高效率并提升质量，再提高一致性。")
        self.assertEqual(detection.evidence_count, 1)
        self.assertEqual(detection.candidate_occurrences, 3)
        self.assertEqual(detection.verdict, "insufficient_evidence")

    def test_wrong_key_is_not_supported_for_fixed_fixture(self):
        text = self.marker.embed(self.original).text
        detection = Watermarker(bytes(reversed(range(32)))).detect(text)
        self.assertEqual(detection.verdict, "not_detected")
        self.assertLess(detection.hit_rate, detection.threshold)

    def test_short_and_empty_text_abstain(self):
        empty = self.marker.detect("")
        self.assertEqual(empty.verdict, "insufficient_evidence")
        self.assertIsNone(empty.hit_rate)
        short = self.marker.detect(self.marker.embed("因此可以提高效率。").text)
        self.assertEqual(short.verdict, "insufficient_evidence")

    def test_longest_expression_matches_once(self):
        self.assertEqual(
            [match.group() for match in EXPRESSION_PATTERN.finditer("与此同时提高效率")],
            ["与此同时", "提高"],
        )

    def test_whitespace_normalization_keeps_anchor(self):
        self.assertEqual(canonicalize("此外，采用方案提高效率"), canonicalize(" 另外， 使用方案 提升效率 "))

    def test_invalid_inputs(self):
        for key in (b"", b"short", "a" * 32):
            with self.assertRaises(ValueError):
                Watermarker(key)
        with self.assertRaises(ValueError):
            self.marker.detect(self.original, threshold=0.5)
        with self.assertRaises(ValueError):
            self.marker.detect(self.original, min_evidence=0)
        with self.assertRaises(ValueError):
            self.marker.embed("a" * 20_001)


if __name__ == "__main__":
    unittest.main()
