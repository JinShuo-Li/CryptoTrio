"""Exercise Cilin conflict isolation and review-only contextual discovery."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/cilin_inventory.py"
SPEC = importlib.util.spec_from_file_location("cilin_inventory", SCRIPT)
CILIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CILIN)


def clean(text):
    return CILIN.clean_cilin(text.encode("gbk"))


class CilinCleaningTests(unittest.TestCase):
    def test_preserve_relations_headers_and_deduplicate_without_merging_senses(self):
        result = clean("A 人\nAa01A01= 研究 研讨 研究\nAa01A01= 研讨 研究\n"
                       "Aa01A02= 研究 琢磨\nAa01A03# 男人 女人\nAa01A04@ 独立\n")
        self.assertEqual(len(result["entries"]), 4)
        first = result["entries"][0]
        self.assertEqual(first["words"], ["研究", "研讨"])
        self.assertEqual(first["source_lines"], [2, 3])
        self.assertEqual(len(result["word_senses"]["研究"]), 2)
        self.assertEqual(len(result["word_senses"]["研讨"]), 1)
        self.assertEqual(result["statistics"]["removed_duplicate_words"], 1)
        self.assertEqual(result["statistics"]["exact_duplicate_records"], 1)
        self.assertEqual(result["headers"][0]["words"], ["人"])

    def test_conflicting_codes_are_quarantined_and_senses_remain_visible(self):
        result = clean("Ga05A01= 灰心 丧气\nGa05A01= 计划 筹划\n"
                       "Ga06A01= 计划 打算\n")
        self.assertEqual([row["code"] for row in result["entries"]], ["Ga06A01="])
        self.assertEqual(len(result["quarantine"]), 2)
        self.assertEqual(len(result["word_senses"]["计划"]), 2)
        self.assertTrue(result["word_senses"]["计划"][0]["quarantined"])
        self.assertNotEqual(result["quarantine"][0]["entry_id"], result["quarantine"][1]["entry_id"])

    def test_conflicting_header_quarantines_descendants(self):
        result = clean("Aa01 标题\nAa01 冲突\nAa01A01= 研究 研讨\nAb01A01= 发觉 发现\n")
        self.assertEqual(len(result["entries"]), 1)
        self.assertEqual(result["quarantine"][-1]["reason"], "conflicting_ancestor_code")

    def test_malformed_and_empty_word_records_are_preserved_for_audit(self):
        result = clean("invalid 词语\nAa01A01=\nAa01A02= 研究 研讨\n")
        self.assertEqual(len(result["quarantine"]), 2)
        self.assertEqual(result["quarantine"][0]["raw_line"], "invalid 词语")
        with self.assertRaises(UnicodeDecodeError):
            CILIN.clean_cilin(b"\xff")

    def test_routes_do_not_treat_every_K_class_as_function_synonyms(self):
        self.assertEqual(CILIN.route_for("Kc01A01="), "function_context_review")
        self.assertEqual(CILIN.route_for("Kf01A01="), "other_K_context_review")
        self.assertEqual(CILIN.route_for("Hg01A01="), "content_phrase_review")


class CilinDiscoveryTests(unittest.TestCase):
    def test_candidates_use_only_clean_synonym_records_and_expose_missing_forms(self):
        result = clean("Hg01A01= 研究 研讨\nHg01A02# 研究 发现\nHg01A03= 研究 琢磨\n"
                       "Hg02A01= 研究 商量\nHg02A01= 灰心 丧气\n")
        articles = [{"id": "one", "text": "研究问题。"}, {"id": "two", "text": "研究原因。"}]
        observed = CILIN.word_observations(result["entries"], articles)
        pairs, stats = CILIN.pair_candidates(result, observed)
        self.assertTrue(pairs)
        for pair in pairs:
            self.assertNotIn("发现", (pair["source"], pair["target"]))
            self.assertNotIn("商量", (pair["source"], pair["target"]))
            self.assertEqual(pair["status"], "review_only")
            self.assertIn(0, (pair["source_documents"], pair["target_documents"]))
            self.assertIn("multiple_dictionary_senses", pair["flags"])
        self.assertEqual(stats["exported_pairs"], 2)

    def test_phrase_windows_count_actual_counterparts_and_keep_direction(self):
        pairs = [{"source": "研究", "target": "研讨", "route": "content_phrase_review",
                  "sense_entry_ids": ["L000001"], "flags": []}]
        articles = [{"id": "one", "text": "研究问题，研究方法。"},
                    {"id": "two", "text": "研讨问题，研究方法。"}]
        windows, _ = CILIN.phrase_windows(pairs, articles)
        indexed = {(row["source_phrase"], row["target_phrase"]): row for row in windows}
        both = indexed[("研究问题", "研讨问题")]
        self.assertTrue(both["both_forms_attested"])
        self.assertEqual(both["source_documents"], 1)
        self.assertEqual(both["target_documents"], 1)
        missing = indexed[("研究方法", "研讨方法")]
        self.assertFalse(missing["both_forms_attested"])
        self.assertEqual(missing["target_documents"], 0)
        self.assertIsNone(missing["target_example"])

    def test_function_hypothesis_probes_require_dictionary_support(self):
        result = clean("Kc08A01= 如果 只要\nKc09B01= 所以 之所以\n")
        probes = CILIN.hypothesis_checks(result["entries"])
        self.assertEqual(len(probes[0]["same_synonym_entries"]), 1)
        self.assertEqual(probes[0]["provenance"], "authored_diagnostic_not_corpus_observation")
        self.assertEqual(probes[-1]["same_synonym_entries"], [])

    def test_end_to_end_preserves_input_and_refuses_output_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, corpus, output = root / "cilin.txt", root / "corpus.jsonl", root / "run"
            data = "Hg01A01= 研究 研讨\nKc08A01= 如果 只要\n".encode("gbk")
            source.write_bytes(data)
            corpus.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in (
                {"id": "one", "text": "如果研究问题。"},
                {"id": "two", "text": "如果研讨问题。"},
                {"id": "copy", "text": "如果研究问题。"},
                {"id": "controlled", "text": "受控生成。", "target_groups": ["g10"]})), encoding="utf-8")
            args = ["--source", str(source), "--input-corpus", str(corpus), "--output-dir", str(output)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(CILIN.main(args), 0)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["corpus"]["unique_natural_articles"], 2)
            self.assertFalse(manifest["runtime_lexicon_modified"])
            self.assertEqual(source.read_bytes(), data)
            before = (output / "synonyms.jsonl").read_bytes()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(CILIN.main(args), 1)
            self.assertEqual((output / "synonyms.jsonl").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
