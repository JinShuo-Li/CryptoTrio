import unittest

from app.services.watermark.text_features import extract_text_features


class TextFeatureTests(unittest.TestCase):
    def test_profile_covers_surface_and_structure_signals(self):
        profile = extract_text_features("此外，AI提高效率。\n因此，2026年采用方案。")
        self.assertEqual(profile.sentence_count, 2)
        self.assertEqual(profile.chinese_count, 13)
        self.assertEqual(profile.digit_count, 4)
        self.assertEqual(profile.latin_count, 2)
        self.assertGreater(profile.punctuation_count, 0)
        self.assertGreater(profile.bigram_entropy, 0)
        self.assertEqual(profile.candidate_expression_count, 4)
        self.assertEqual(profile.candidate_group_count, 4)

    def test_empty_and_whitespace_are_well_defined(self):
        profile = extract_text_features(" \n\t")
        self.assertEqual(profile.non_space_count, 0)
        self.assertEqual(profile.sentence_count, 0)
        self.assertEqual(profile.character_entropy, 0)
        self.assertEqual(profile.as_dict()["chinese_ratio"], 0)


if __name__ == "__main__":
    unittest.main()
