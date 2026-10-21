"""Keep semantic rejects out of runnable Cilin profiles."""

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/cilin_expand.py"
SPEC = importlib.util.spec_from_file_location("cilin_expand", SCRIPT)
EXPAND = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPAND)
from cilin_inventory import clean_cilin


class CilinExpansionTests(unittest.TestCase):
    def test_monosemy_does_not_override_semantic_rejection(self):
        cleaned = clean_cilin("Hg01A01= 退役 退伍\nHg01A02= 本次 此次\n".encode("gbk"))
        audits, groups = EXPAND.audit_import(cleaned["entries"], cleaned["word_senses"])
        self.assertEqual(len(groups), 1)
        self.assertEqual(set(groups[0].alternatives), {"本次", "此次"})
        rejected = next(row for row in audits if "退役" in row["words"])
        self.assertIn("semantic_rejection", rejected["reasons"])

    def test_larger_families_are_not_arbitrarily_cut_into_binary_pairs(self):
        cleaned = clean_cilin("Hg01A01= 学校 校园 校方\n".encode("gbk"))
        audits, groups = EXPAND.audit_import(cleaned["entries"], cleaned["word_senses"])
        self.assertEqual(groups, [])
        self.assertEqual(audits[0]["words"], ["学校", "校园", "校方"])
        self.assertIn("nonbinary_original_group", audits[0]["reasons"])

    def test_phrase_review_can_rescue_a_core_without_enabling_bare_polysemous_word(self):
        cleaned = clean_cilin("Da01A01= 疑问 问题\nDa01A02= 问题 事故\n".encode("gbk"))
        _, broad = EXPAND.audit_import(cleaned["entries"], cleaned["word_senses"])
        self.assertEqual(broad, [])
        reviewed, reviews = EXPAND.reviewed_groups(cleaned["entries"])
        self.assertEqual(len(reviewed), 1)
        self.assertEqual(set(reviewed[0].alternatives), {"回答这个疑问", "回答这个问题"})
        self.assertNotIn("问题", {word for group in reviewed for word in group.alternatives})
        self.assertTrue(any(row["status"] == "rejected" for row in reviews))

    def test_known_cross_word_fragments_are_excluded(self):
        cleaned = clean_cilin("Ba01A01= 内胎 里带\nBa01A02= 后影 背影\n"
                              "Ha01A01= 复旧 复古\nHa01A02= 设卡 立卡\n".encode("gbk"))
        audits, groups = EXPAND.audit_import(cleaned["entries"], cleaned["word_senses"])
        self.assertEqual(groups, [])
        self.assertTrue(all("semantic_rejection" in row["reasons"] for row in audits))


if __name__ == "__main__":
    unittest.main()
