"""Check study-specific character counts, frozen tasks, and eligibility rules."""

import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).with_name('run_study_v4.py')
spec = importlib.util.spec_from_file_location('study', path)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class TokenizerStub:
    def encode(self, text, add_special_tokens=False):
        return list(text)


class StudyTests(unittest.TestCase):
    def test_han_count_excludes_punctuation_latin_and_digits(self):
        metrics = study.text_metrics('中文A12，\U00020000。\n\n测试！', TokenizerStub())
        self.assertEqual(metrics['han_characters'], 5)
        self.assertEqual(metrics['digits'], 2)
        self.assertEqual(metrics['sentences'], 2)
        self.assertEqual(metrics['paragraphs'], 2)

    def test_last_three_themes_have_six_families_and_eighteen_tasks(self):
        tasks = study.task_manifest()
        self.assertEqual(len(tasks), 18)
        self.assertEqual(len({t['id'] for t in tasks}), 18)
        self.assertEqual(len({t['family'] for t in tasks}), 6)
        self.assertEqual([t['global_index'] for t in tasks], list(range(18, 36)))
        self.assertEqual({t['theme'] for t in tasks}, {'文化旅行', '消费科技', '说明或评论'})
        for length in study.LENGTHS:
            self.assertEqual(sum(t['length'] == length for t in tasks), 6)

    def test_eligibility_rejects_truncation_even_when_length_matches(self):
        task = study.task_manifest()[0]
        text = '中' * 550 + '。'
        metrics = study.text_metrics(text, TokenizerStub())
        self.assertEqual(study.eligibility(text, metrics, task, True), [])
        self.assertIn('token_budget_exhausted_without_eos',
                      study.eligibility(text, metrics, task, False))

    def test_eligibility_rejects_metadata_title_and_incomplete_ending(self):
        task = study.task_manifest()[0]
        for text, reason in [
            (task['title'] + '\n' + '中' * 550 + '。', 'title_in_body'),
            ('# 说明\n' + '中' * 550 + '。', 'heading_or_list_in_body'),
            ('中' * 550, 'no_complete_final_sentence'),
            ('<think>思考</think>' + '中' * 550 + '。', 'thinking_markup_in_body'),
        ]:
            self.assertIn(reason, study.eligibility(
                text, study.text_metrics(text, TokenizerStub()), task, True))


if __name__ == '__main__':
    unittest.main(verbosity=2)
