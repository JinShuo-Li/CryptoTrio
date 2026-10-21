"""Verify the breadth and edit-intensity pilot helpers."""

import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("watermark_natural_grid", ROOT / "scripts/watermark_natural_grid.py")
GRID = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GRID)


class NaturalGridTests(unittest.TestCase):
    text = "第一句包含足够长的说明性文字用于测试。第二句包含足够长的说明性文字用于测试。第三句包含足够长的说明性文字用于测试。第四句包含足够长的说明性文字用于测试。第五句包含足够长的说明性文字用于测试。"

    def payload(self, source, target, sentence_index):
        return json.dumps({"sentence_index": sentence_index, "edit": {"source": source, "target": target}}, ensure_ascii=False)

    def test_nested_sentence_sets_are_stable_and_nested(self):
        first = GRID.nested_sentence_sets(self.text, self.text, 42)
        second = GRID.nested_sentence_sets(self.text, self.text, 42)
        self.assertEqual(first, second)
        self.assertEqual(first["B0"], [])
        for left, right in zip((first["B1"], first["B2"], first["B3"], first["B4"]),
                               (first["B2"], first["B3"], first["B4"], None)):
            if right is not None:
                self.assertTrue(set(left).issubset(right))

    def test_grid_validator_enforces_actual_intensity_band(self):
        valid = self.payload("说明性", "介绍性的", 0)
        after, edits, metrics = GRID.validate_grid_edit(self.text, valid, "I2", 0)
        self.assertEqual(len(edits), 1)
        self.assertEqual(metrics["changed_characters"], 3)
        self.assertNotEqual(after, self.text)
        with self.assertRaisesRegex(ValueError, "requires 6-10"):
            GRID.validate_grid_edit(self.text, valid, "I3", 0)

    def test_grid_validator_keeps_no_op_as_explicit_no_op(self):
        content = json.dumps({"sentence_index": 1, "edit": None}, ensure_ascii=False)
        after, edits, metrics = GRID.validate_grid_edit(self.text, content, "I4", 1)
        self.assertEqual(after, self.text)
        self.assertEqual(edits, [])
        self.assertEqual(metrics["changed_characters"], 0)


if __name__ == "__main__":
    unittest.main()
