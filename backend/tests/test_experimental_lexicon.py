"""Check isolated catalogs, version binding and real CLI blind detection."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from app.services.watermark.catalog import (
    ExperimentalLexicon, catalog_document, group_for_pair, load_experimental_lexicon,
)
from app.services.watermark.cli import main
from app.services.watermark.core import Watermarker
from app.services.watermark.features import IndependentFeatureWatermarker
from app.services.watermark.lexicon import GROUPS, WORD_TO_GROUP


class ExperimentalLexiconTests(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(32))
        self.group = group_for_pair("用于加密", "用来加密")

    def test_catalog_isolation_and_version_depend_on_all_alternatives(self):
        first = ExperimentalLexicon([self.group])
        second = ExperimentalLexicon([group_for_pair("本次", "此次")])
        self.assertNotEqual(first.LEXICON_VERSION, second.LEXICON_VERSION)
        self.assertNotIn("用于加密", WORD_TO_GROUP)
        self.assertEqual(len(GROUPS), 66)
        self.assertEqual(Watermarker(self.key).detect("用于加密。").candidate_occurrences, 0)
        self.assertEqual(Watermarker(self.key, lexicon=first).detect("用于加密。").candidate_occurrences, 1)

    def test_overlapping_ownership_and_duplicate_groups_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            ExperimentalLexicon([group_for_pair("提高", "增高")])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ExperimentalLexicon([self.group, self.group])

    def test_blind_roundtrip_and_unequal_length_canonical_anchors(self):
        catalog = ExperimentalLexicon([group_for_pair("回答这个疑问", "回答这个问题"),
                                       group_for_pair("立刻采取行动", "立即采取行动"),
                                       group_for_pair("这台电脑", "这台计算机")])
        source = "首先回答这个问题，然后立刻采取行动。这台电脑再次回答这个疑问。"
        for marker_type in (Watermarker, IndependentFeatureWatermarker):
            marker = marker_type(self.key, lexicon=catalog)
            marked = marker.embed(source)
            fresh = marker_type(self.key, lexicon=catalog)
            self.assertEqual(fresh.detect(marked.text, min_evidence=1).hit_rate, 1)
            self.assertEqual(catalog.canonicalize(source), catalog.canonicalize(marked.text))
            self.assertEqual(fresh.embed(marked.text).text, marked.text)
            if marker_type is IndependentFeatureWatermarker:
                detected = fresh.detect(marked.text, min_evidence=1)
                self.assertEqual(detected.channels["lexical"].evidence_count, detected.evidence_count)

    def test_file_digest_rejects_changed_alternative_and_wrong_base(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lexicon.json"
            data = catalog_document([self.group], review_status="agent_reviewed_experimental")
            path.write_text(json.dumps(data, ensure_ascii=False))
            loaded = load_experimental_lexicon(path)
            self.assertEqual(loaded.extra_groups, (self.group,))
            data = json.loads(path.read_text())
            data["extra_groups"][0]["alternatives"][1] = "用作加密"
            path.write_text(json.dumps(data, ensure_ascii=False))
            with self.assertRaisesRegex(ValueError, "digest"):
                load_experimental_lexicon(path)
            data["base_lexicon_version"] = "other-version"
            path.write_text(json.dumps(data, ensure_ascii=False))
            with self.assertRaisesRegex(ValueError, "base version"):
                load_experimental_lexicon(path)

    def test_actual_cli_embed_and_detect_with_same_explicit_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog, key, output = root / "lexicon.json", root / "key", root / "marked.txt"
            catalog.write_text(json.dumps(catalog_document([self.group], review_status="experimental")))
            key.write_bytes(self.key)
            shared = ["--key-file", str(key), "--lexicon-file", str(catalog), "--scheme", "feature-channels"]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["embed", *shared, "--text", "该密钥用于加密。", "--output", str(output)]), 0)
            report = io.StringIO()
            with contextlib.redirect_stdout(report):
                self.assertEqual(main(["detect", *shared, "--input", str(output), "--min-evidence", "1"]), 0)
            detected = json.loads(report.getvalue())
            self.assertEqual(detected["hit_rate"], 1)
            self.assertIn("cilin-experimental", detected["lexicon_version"])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["detect", "--key-file", str(key), "--lexicon-file", str(catalog),
                    "--scheme", "features", "--text", "用于加密。"]), 1)


if __name__ == "__main__":
    unittest.main()
