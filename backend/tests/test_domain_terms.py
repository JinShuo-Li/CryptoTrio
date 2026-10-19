import unittest
from dataclasses import replace
from unittest.mock import patch

from app.services.corpus.generator import _group_evidence_counts, build_prompt, CorpusGenerationConfig
from app.services.watermark import IndependentFeatureWatermarker, Watermarker
from app.services.watermark.coverage import analyze_text_coverage
from app.services.watermark.domain_terms import DOMAIN_GROUPS
from app.services.watermark.lexicon import (
    EXPRESSION_PATTERN, GROUPS, WORD_TO_GROUP, carrier_context,
    is_safe_carrier, is_selected_carrier, lexicon_catalog,
)


class DomainTermTests(unittest.TestCase):
    key = bytes(range(32))

    @staticmethod
    def sentence(group, index, alternative=0):
        return f"系统在第{index}轮{group.context_cues[0]}实验中检查{group.alternatives[alternative]}的实施方式。"

    def test_catalog_has_four_domains_and_no_cross_concept_pairs(self):
        self.assertEqual(len(GROUPS), 48)
        for domain in ("information-security", "software-engineering", "machine-learning"):
            groups = lexicon_catalog(domain)["groups"]
            self.assertEqual(len(groups), 6)
            self.assertTrue(all(group["kind"] == "noun" for group in groups))
        crypto = lexicon_catalog("cryptography")["groups"]
        self.assertEqual(len(crypto), 6)
        self.assertTrue(all(group["domain"] == "cryptography" for group in crypto))
        training = WORD_TO_GROUP["训练集"]
        self.assertNotEqual(training, WORD_TO_GROUP["验证集"])
        self.assertNotEqual(training, WORD_TO_GROUP["测试集"])

    def test_every_noun_preserves_selection_and_blind_detection(self):
        for group in DOMAIN_GROUPS:
            with self.subTest(group=group.group_id):
                for index in range(16):
                    contexts = []
                    selections = []
                    for alternative in range(2):
                        sentence = self.sentence(group, index, alternative)
                        match = next(match for match in EXPRESSION_PATTERN.finditer(sentence)
                                     if WORD_TO_GROUP[match.group()] == group)
                        contexts.append(carrier_context(sentence, match.start(), match.end()))
                        selections.append(is_selected_carrier(sentence, match.start(), match.end()))
                    self.assertEqual(contexts[0], contexts[1])
                    self.assertEqual(selections[0], selections[1])
                text = "".join(self.sentence(group, index) for index in range(64))
                for marker in (Watermarker(self.key), IndependentFeatureWatermarker(self.key)):
                    result = marker.embed(text)
                    detection = marker.detect(result.text)
                    self.assertGreater(result.applied_edits, 0)
                    self.assertFalse(result.review_errors)
                    self.assertEqual(detection.verdict, "watermark_supported")
                    self.assertEqual(detection.hit_rate, 1)
                    self.assertEqual(marker.embed(result.text).text, result.text)

    def test_weights_change_sampling_without_changing_bit_counts(self):
        group = WORD_TO_GROUP["特征向量"]
        selected = []
        for weight in (0.25, 0.9):
            adjusted = replace(group, weight=weight)
            with patch.dict(WORD_TO_GROUP, {word: adjusted for word in group.alternatives}):
                accepted = set()
                for index in range(200):
                    sentence = self.sentence(group, index)
                    start = sentence.index(group.alternatives[0])
                    if is_selected_carrier(sentence, start, start + len(group.alternatives[0])):
                        accepted.add(index)
                selected.append(accepted)
        self.assertTrue(selected[0] < selected[1])
        self.assertTrue(20 < len(selected[0]) < 90)
        self.assertTrue(140 < len(selected[1]) < 200)

    def test_context_and_literal_guards(self):
        for sentence in (
            "这份材料只提到身份认证。",
            "系统解释身份认证和身份验证之间的区别。",
            "系统统计身份认证率。",
            "用户阅读“身份认证”的定义。",
            "系统调用foo身份认证bar。",
        ):
            start = sentence.index("身份认证")
            self.assertFalse(is_safe_carrier(sentence, start, start + 4), sentence)

    def test_repeated_nouns_cannot_change_their_own_eligibility(self):
        marker = IndependentFeatureWatermarker(self.key)
        for second in ("身份认证", "身份验证"):
            sentence = f"用户先完成身份认证，再核对{second}的处理结果。"
            self.assertEqual(marker.embed(sentence).text, sentence)
            self.assertEqual(marker.detect(sentence).evidence_count, 0)

    def test_generation_coverage_and_detection_share_selected_evidence(self):
        text = "".join(self.sentence(group, index)
                       for group in DOMAIN_GROUPS for index in range(12))
        marker = IndependentFeatureWatermarker(self.key)
        before = marker.detect(text, min_evidence=1)
        coverage = analyze_text_coverage(text, min_evidence=1)
        generation = _group_evidence_counts(text)
        self.assertEqual(before.evidence_count, coverage["carrier_evidence_count"])
        self.assertEqual(before.evidence_count, sum(generation.values()))
        self.assertEqual(before.evidence_count,
                         sum(domain["evidence_count"] for domain in coverage["domains"].values()))
        for domain in coverage["domains"].values():
            self.assertLessEqual(domain["selected_occurrences"], domain["safe_occurrences"])
            self.assertLessEqual(domain["safe_occurrences"], domain["raw_occurrences"])
        result = marker.embed(text)
        after = marker.detect(result.text)
        self.assertEqual(before.evidence_count, after.evidence_count)
        self.assertEqual(after.hit_rate, 1)

    def test_distant_number_changes_do_not_inflate_identical_local_evidence(self):
        suffix = "背景说明用于描述输入数据、处理流程和边界条件，最终提高处理效率。"
        text = "".join(f"第{index}项实验，{suffix}" for index in range(30))
        detection = Watermarker(self.key).detect(text)
        self.assertEqual(detection.evidence_count, 1)
        self.assertEqual(detection.verdict, "insufficient_evidence")

    def test_prompt_includes_domain_and_weight_constraints(self):
        config = CorpusGenerationConfig(topic="用户登录安全", group_ids=("sec01", "sec02"))
        prompt = build_prompt(config, 1)
        self.assertIn("information-security", prompt)
        self.assertIn("采样权重 0.9", prompt)
        self.assertIn("不要只修改远处的序号", prompt)

    def test_cryptography_aliases_are_variant_invariant_and_detectable(self):
        for group in DOMAIN_GROUPS[-6:]:
            with self.subTest(group=group.group_id):
                text = "".join(
                    f"密码学在第{index}轮{group.context_cues[0]}场景中采用{group.alternatives[index % 2]}完成说明。"
                    for index in range(48)
                )
                marker = IndependentFeatureWatermarker(self.key)
                result = marker.embed(text)
                detection = marker.detect(result.text, min_evidence=1)
                self.assertGreater(result.applied_edits, 0)
                self.assertEqual(detection.verdict, "watermark_supported")
                self.assertEqual(detection.hit_rate, 1)


if __name__ == "__main__":
    unittest.main()
