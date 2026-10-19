import unittest

from app.services.corpus.discovery import discover_vocabulary
from app.services.corpus.keyword_policy import keyword_policy
from app.services.watermark.lexicon import GROUPS


class KeywordPolicyTests(unittest.TestCase):
    def test_identifiers_and_distinct_roles_have_no_replacement_candidates(self):
        for term in ("SM2", "SM3", "SM4", "HTTPS", "TLS", "HMAC", "密钥", "公钥", "私钥",
                     "明文", "密文", "加密", "解密", "数字签名", "数字证书", "消息认证"):
            with self.subTest(term=term):
                policy = keyword_policy(term)
                self.assertEqual(policy.replacement_policy, "preserve_term")
                self.assertEqual(policy.difficulty, "high")
                self.assertFalse(policy.candidate_forms)

    def test_alias_and_context_candidates_preserve_technical_distinctions(self):
        self.assertEqual(keyword_policy("哈希函数").candidate_forms, ("散列函数",))
        self.assertNotIn("密码杂凑函数", keyword_policy("哈希函数").candidate_forms)
        self.assertEqual(keyword_policy("消息认证码").candidate_forms, ("消息鉴别码",))
        self.assertEqual(keyword_policy("MAC").replacement_policy, "review_context")
        self.assertEqual(keyword_policy("密码").replacement_policy, "review_context")
        self.assertNotIn("密钥", keyword_policy("口令").candidate_forms)
        self.assertEqual(keyword_policy("摘要").replacement_policy, "review_context")

    def test_observed_keyword_catalog_keeps_frequency_and_no_new_carriers(self):
        samples = [("one", "SM2的公钥和私钥需要区分。摘要也称哈希值。用户的登录口令不等于密钥。"),
                   ("two", "消息认证码与数字签名各有用途。")]
        report = discover_vocabulary(samples)
        terms = {item["term"]: item for item in report["reference_terms"]}
        self.assertEqual(terms["SM2"]["occurrences"], 1)
        self.assertEqual(terms["SM2"]["replacement_policy"], "preserve_term")
        self.assertEqual(terms["哈希值"]["replacement_policy"], "review_alias")
        self.assertEqual(report["keyword_review"]["observed_keywords"], len(terms))
        self.assertEqual(sum(report["keyword_review"][name] for name in
                             ("preserve_term", "review_alias", "review_context")), len(terms))
        self.assertEqual(len(GROUPS), 66)


if __name__ == "__main__":
    unittest.main()
