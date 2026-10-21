"""Regression checks for deterministic compound and grammatical protection."""

import unittest

from app.services.corpus.generator import _group_evidence_counts
from app.services.watermark import IndependentFeatureWatermarker, Watermarker
from app.services.watermark.coverage import analyze_text_coverage
from app.services.watermark.lexicon import (
    EXPRESSION_PATTERN, WORD_TO_GROUP, canonicalize, carrier_context, is_safe_carrier,
)
from app.services.watermark.prose_terms import PROSE_GROUPS


POSITIVE_TEMPLATES = {
    "p01": "{word}公钥可信，就能继续处理。",
    "p02": "{word}数据加密，来源也需要核查。",
    "p03": "{word}网络是否可靠，都需要管理密钥。",
    "p04": "公开的信息{word}可信。",
    "p05": "{word}用户需要管理密钥。",
    "p06": "{word}用户处理文件。",
    "p07": "系统{word}一对密钥。",
    "p08": "浏览器{word}对面的身份。",
    "p09": "用户{word}文件完整性。",
    "p10": "用户{word}哈希值。",
    "p11": "攻击者{word}文件内容。",
    "p12": "用户{word}公钥。",
    "p13": "系统通过网络{word}数据。",
    "p14": "{word}加密文件。",
    "p15": "{word}解密文件。",
    "p16": "{word}获取系统数据。",
    "p17": "文件内容{word}一致。",
    "p18": "这{word}文件来源仍需核查。",
}

NEGATIVE_TEMPLATES = (
    ("p07", "密钥{word}算法属于标准术语。"),
    ("p07", "随机数{word}器不能使用固定种子。"),
    ("p07", "我们讨论{word}式模型的性质。"),
    ("p07", "这个错误会{word}一个风险。"),
    ("p07", "这时很容易{word}一个直觉。"),
    ("p07", "读者{word}了一个疑问。"),
    ("p08", "协议返回{word}消息。"),
    ("p09", "系统调用完整性{word}函数。"),
    ("p11", "文件的{word}时间没有变化。"),
    ("p12", "密钥{word}函数必须遵循接口。"),
    ("p13", "TLS不是{word}层本身。"),
    ("p13", "这里讨论{word}加密的边界。"),
    ("p14", "协议定义{word}字段。"),
    ("p18", "用户正在阅读{word}文件。"),
    ("g21", "磁盘{word}空间已经用尽。"),
    ("g20", "这里讨论语法{word}器的结构。"),
    ("g23", "系统安装了一个{word}程序。"),
    ("g02", "我们解释之{word}需要认证的原因。"),
)


class ProseTermTests(unittest.TestCase):
    @staticmethod
    def span(sentence, group_id):
        return next(match for match in EXPRESSION_PATTERN.finditer(sentence)
                    if WORD_TO_GROUP[match.group()].group_id == group_id)

    def test_positive_forms_share_safety_and_context(self):
        for group in PROSE_GROUPS:
            with self.subTest(group=group.group_id):
                anchors = []
                for word in group.alternatives:
                    sentence = POSITIVE_TEMPLATES[group.group_id].format(word=word)
                    match = self.span(sentence, group.group_id)
                    self.assertTrue(is_safe_carrier(sentence, match.start(), match.end()), sentence)
                    anchors.append(carrier_context(sentence, match.start(), match.end()))
                self.assertEqual(anchors[0], anchors[1])

    def test_protected_compounds_block_both_alternatives(self):
        groups = {group.group_id: group for group in WORD_TO_GROUP.values()}
        for group_id, template in NEGATIVE_TEMPLATES:
            for word in groups[group_id].alternatives:
                sentence = template.format(word=word)
                match = self.span(sentence, group_id)
                self.assertFalse(is_safe_carrier(sentence, match.start(), match.end()), sentence)

    def test_guard_is_unchanged_when_neighboring_carriers_are_rewritten(self):
        for sentence in ("用户检查哈希值。", "用户核查散列值。"):
            match = self.span(sentence, "p09")
            self.assertFalse(is_safe_carrier(sentence, match.start(), match.end()))
        for sentence in ("用户核对哈希值。", "用户比对散列值。"):
            match = self.span(sentence, "p10")
            self.assertTrue(is_safe_carrier(sentence, match.start(), match.end()))
        self.assertEqual(canonicalize("用户核对哈希值。"), canonicalize("用户比对散列值。"))

    def test_protected_terms_survive_complete_embedding(self):
        original = "密钥生成算法、随机数生成器、传输层协议和存储空间都是固定术语。"
        for marker in (Watermarker(bytes(range(32))), IndependentFeatureWatermarker(bytes(range(32)))):
            self.assertEqual(marker.embed(original).text, original)

    def test_every_new_pair_embeds_and_detects_without_original_or_model(self):
        for group in PROSE_GROUPS:
            text = "".join(f"在第{index}次实验中，" + POSITIVE_TEMPLATES[group.group_id].format(word=group.alternatives[index % 2])
                           for index in range(24))
            marker = IndependentFeatureWatermarker(bytes(range(32)))
            result = marker.embed(text)
            with self.subTest(group=group.group_id):
                self.assertFalse(result.review_errors)
                self.assertEqual(marker.embed(result.text).text, result.text)
                detection = IndependentFeatureWatermarker(bytes(range(32))).detect(result.text, min_evidence=1)
                self.assertEqual(detection.hit_rate, 1)
                self.assertEqual(detection.evidence_count, analyze_text_coverage(text)["carrier_evidence_count"])
                self.assertEqual(detection.evidence_count, sum(_group_evidence_counts(text).values()))

    def test_explicit_comparisons_are_not_collapsed(self):
        sentence = "如果和假如都是条件表达，攻击者和攻击方指同一个角色。"
        for group_id in ("p01", "p16"):
            for match in EXPRESSION_PATTERN.finditer(sentence):
                if WORD_TO_GROUP[match.group()].group_id == group_id:
                    self.assertFalse(is_safe_carrier(sentence, match.start(), match.end()))


if __name__ == "__main__":
    unittest.main()
