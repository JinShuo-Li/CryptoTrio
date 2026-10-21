"""Verify original-only vocabulary counting and carrier-ownership diagnostics."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/watermark_vocabulary_inventory.py"
SPEC = importlib.util.spec_from_file_location("watermark_vocabulary_inventory", SCRIPT)
INVENTORY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INVENTORY)


class VocabularyInventoryTests(unittest.TestCase):
    def test_deduplicate_originals_and_separate_controlled_records(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"batch-{index}.jsonl" for index in range(2)]
            rows = [{"id": "one", "text": "如果需要，请保存文件。"},
                    {"id": "controlled", "text": "采用固定的受控词汇。", "target_groups": ["g10"]}]
            paths[0].write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows))
            paths[1].write_text(json.dumps(rows[0], ensure_ascii=False))
            articles, manifest = INVENTORY.load_originals(paths)
            self.assertEqual(len(articles), 1)
            self.assertEqual(len(articles[0]["sources"]), 2)
            self.assertEqual(manifest["natural_source_records"], 2)
            self.assertEqual(len(manifest["excluded_controlled_articles"]), 1)

    def test_frequency_document_counts_and_nested_family_matching(self):
        articles = [{"id": "one", "text": "如果浏览器是网页浏览器，如果需要。"},
                    {"id": "two", "text": "如果打开浏览器。"}]
        substrings = {row["text"]: row for row in INVENTORY.count_substrings(articles)}
        self.assertEqual(substrings["如果"]["occurrences"], 3)
        self.assertEqual(substrings["如果"]["documents"], 2)
        families = {row["source"]: row for row in INVENTORY.review_candidates(articles)}
        self.assertEqual(families["浏览器"]["occurrences"], 3)
        self.assertEqual(families["浏览器"]["form_counts"], {"浏览器": 2, "网页浏览器": 1})

    def test_all_registered_contexts_now_have_a_channel_owner(self):
        articles = [{"id": "one", "text": "所以要保存原始文件。通常需要验证结果。", "sources": [], "sm3": "test"}]
        report = INVENTORY.build_inventory(articles)
        unowned = {row["group_id"]: row["selected_contexts"] for row in report["registered_but_unowned"]}
        self.assertEqual(unowned, {})
        self.assertEqual(report["all_registered_context_diagnostic"]["mean_contexts"],
                         report["coverage_summary"]["mean_independent_evidence"])
        self.assertEqual(len(INVENTORY.GROUPS), 66)


if __name__ == "__main__":
    unittest.main()
