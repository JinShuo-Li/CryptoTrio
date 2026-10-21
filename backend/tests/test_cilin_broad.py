"""Exercise relaxed dictionary pairing, ownership and resumable generation."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from cilin_broad import build_broad, export_readable, readable_rows
from cilin_cross_domain import generate, make_plan
from cilin_inventory import clean_cilin
from app.services.watermark.catalog import ExperimentalLexicon
from app.services.watermark.lexicon import WORD_TO_GROUP


class CilinBroadTests(unittest.TestCase):
    def build(self, text):
        data = clean_cilin(text.encode("gbk"))
        groups, rows, audits = build_broad(data["entries"], data["word_senses"])
        return data, groups, rows, audits

    def test_larger_families_and_polysemy_are_retained_without_merging_senses(self):
        data, groups, rows, _ = self.build("Aa01A01= 人物 人士 人氏 人选\nAa01A02= 人物 角色\n")
        self.assertEqual(len(groups), 2)
        self.assertEqual(len({w for g in groups for w in g.alternatives}), 4)
        for row in rows:
            source = next(e for e in data["entries"] if e["entry_id"] == row["entry_id"])
            self.assertTrue(set((row["source"], row["target"])) <= set(source["words"]))
        self.assertTrue(any("multiple_dictionary_memberships" in r["risks"] for r in rows))
        self.assertFalse(any(set(g.alternatives) == {"人氏", "角色"} for g in groups))
        ExperimentalLexicon(groups)

    def test_unequal_lengths_and_other_function_classes_are_allowed(self):
        _, groups, rows, _ = self.build("Ka01A01= 也许 说不定\n")
        self.assertEqual(len(groups), 1)
        self.assertIn("unequal_length", rows[0]["risks"])
        self.assertIn("register_or_function_context", rows[0]["risks"])

    def test_exact_base_ownership_and_known_failures_are_preserved(self):
        _, groups, _, _ = self.build("Aa01A01= 内胎 里带\nAa01A02= 退役 退伍\nAa01A03= 提高 增高\n")
        self.assertFalse(any(w in WORD_TO_GROUP for g in groups for w in g.alternatives))
        self.assertEqual(groups, [])

    def test_readable_exports_include_actual_pairs_and_risk_flags(self):
        data, groups, rows, _ = self.build("Aa01A01= 人物 人士\nAa01A02= 人物 角色\n")
        readable = readable_rows(groups, rows, [])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            export_readable(output, readable)
            self.assertIn("人物", (output / "词表.csv").read_text(encoding="utf-8-sig"))
            self.assertIn("含多义词候选", (output / "词表.md").read_text())
            self.assertIn("textContent", (output / "词表.html").read_text())

    def test_saved_article_is_reused_without_another_paid_request(self):
        plan = make_plan({"baseline": None}, "test-model", "https://example.invalid")
        plan["articles"] = plan["articles"][:1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-only"}):
                with patch("cilin_cross_domain.DeepSeekCorpusGenerator.request_text", return_value="生活记录。" * 40) as request:
                    first = generate(output, plan)
                    second = generate(output, plan)
            self.assertEqual(request.call_count, 1)
            self.assertEqual(first, second)
            self.assertEqual(len((output / "corpus.jsonl").read_text().splitlines()), 1)
            self.assertNotIn("target_groups", first[0])
            self.assertIn("prompt_sm3", json.loads(next((output / "articles").iterdir()).read_text()))


if __name__ == "__main__":
    unittest.main()
