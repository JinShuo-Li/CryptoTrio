"""Verify sentence-scoped single-patch editing and offline replay."""

import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("watermark_natural_edit", ROOT / "scripts/watermark_natural_edit.py")
EDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EDIT)
import watermark_robustness as ROBUSTNESS


class NaturalEditTests(unittest.TestCase):
    text = ("密码学帮助我们保护信息。发送者需要认真检查收到的结果。"
            "接收者通常使用密钥验证消息。数字签名能够说明消息的来源。"
            "攻击者可能尝试修改消息。哈希函数将文件映射为哈希值。"
            "我们还需要保存原始文件。密钥生成算法必须保证随机性。"
            "SM4采用128位密钥。不同算法解决不同的问题。")

    def run_cli(self, module, args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return module.main(args)

    def payload(self, source="认真", target="仔细", sentence_index=1):
        return json.dumps({"sentence_index": sentence_index,
                           "edit": {"source": source, "target": target}}, ensure_ascii=False)

    def noop(self, sentence_index=1):
        return json.dumps({"sentence_index": sentence_index, "edit": None}, ensure_ascii=False)

    def prepare(self, root):
        corpus = root / "corpus.jsonl"
        corpus.write_text(json.dumps({"id": "article-1", "text": self.text,
                                      "length_profile": "standard"}, ensure_ascii=False) + "\n", encoding="utf-8")
        baseline = root / "baseline"
        experiment = root / "experiment"
        self.assertEqual(self.run_cli(ROBUSTNESS, [
            "baseline", "--input-corpus", str(corpus), "--output-dir", str(baseline),
            "--min-evidence", "1",
        ]), 0)
        self.assertEqual(self.run_cli(EDIT, [
            "plan", "--baseline-dir", str(baseline), "--output-dir", str(experiment),
            "--profiles", "local-wording",
        ]), 0)
        return experiment

    def test_prompt_requires_one_planned_sentence_and_hides_detector_details(self):
        prompt = EDIT.build_prompt(self.text, "local-wording", 1)
        for requirement in ("目标句子", "只能有一处", "sentence_index", "source", "target", "5%", "专业术语"):
            self.assertIn(requirement, prompt + EDIT.SYSTEM_PROMPT)
        for forbidden in ("水印", "HMAC", "group_id", "min_evidence", "hit_rate"):
            self.assertNotIn(forbidden, prompt + EDIT.SYSTEM_PROMPT)
        self.assertIn(f"最多 {int(len(self.text) * 0.05)} 字符", prompt)
        self.assertIn("少量原有上下文", prompt)

    def test_patch_is_scoped_to_sentence_and_duplicate_text_elsewhere_is_allowed(self):
        repeated = "第一句需要认真检查。第二句也要认真检查。" + "这是一段用于保持测试比例的科普文本。" * 8
        after, edits, metrics = EDIT.validate_edits(
            repeated, self.payload("认真", "仔细", sentence_index=1), "local-wording", 1
        )
        self.assertTrue(after.startswith("第一句需要认真检查。第二句也要仔细检查。"))
        self.assertEqual(edits[0]["sentence_index"], 1)
        self.assertEqual(metrics["changed_characters"], 2)
        self.assertEqual(EDIT.validate_edits(self.text, self.noop(), "proofread", 1)[0], self.text)

    def test_rejects_wrong_index_broad_rewrite_cross_boundary_and_fact_change(self):
        cases = [
            (self.payload(sentence_index=0), 1),
            (json.dumps({"sentence_index": 1, "edit": {"source": "发送者需要认真检查收到的结果", "target": "全文重写"}}, ensure_ascii=False), 1),
            (json.dumps({"sentence_index": 1, "edit": {"source": "信息。发送者", "target": "信息与发送者"}}, ensure_ascii=False), 1),
            (json.dumps({"sentence_index": 8, "edit": {"source": "SM4采用128位", "target": "SM4采用256位"}}, ensure_ascii=False), 8),
            (json.dumps({"sentence_index": 1, "edit": {"source": "认真", "target": "认真"}}, ensure_ascii=False), 1),
        ]
        for content, expected in cases:
            with self.subTest(content=content), self.assertRaises(ValueError):
                EDIT.validate_edits(self.text, content, "local-polish", expected)

    def test_rejects_multiple_fields_and_accepts_duplicate_source_in_other_sentence(self):
        content = json.dumps({"sentence_index": 1, "edit": {
            "source": "认真", "target": "仔细", "extra": "reject"
        }}, ensure_ascii=False)
        with self.assertRaises(ValueError):
            EDIT.validate_edits(self.text, content, "local-polish", 1)
        repeated = "甲需要认真检查。乙需要认真检查。" + "这是一段用于保持测试比例的科普文本。" * 8
        after, _, _ = EDIT.validate_edits(repeated, self.payload("认真", "仔细", 1), "local-polish", 1)
        self.assertTrue(after.startswith("甲需要认真检查。乙需要仔细检查。"))

    def test_repeated_word_inside_sentence_requires_only_local_context(self):
        sentence = "先认真检查，再认真核对。"
        repeated = sentence + sentence + "这是一段用于保持测试比例的科普文本。" * 8
        with self.assertRaisesRegex(ValueError, "include short unchanged context"):
            EDIT.validate_edits(repeated, self.payload("认真", "仔细", 1), "local-wording", 1)
        after, edits, _ = EDIT.validate_edits(
            repeated, self.payload("再认真核对", "再仔细核对", 1), "local-wording", 1
        )
        self.assertEqual(after, sentence + "先认真检查，再仔细核对。" + repeated[len(sentence) * 2:])
        self.assertEqual(edits[0]["start"], len(sentence) + sentence.index("再认真核对"))

    def test_rejects_multiple_patches_duplicate_json_fields_and_invalid_indices(self):
        edit = {"source": "认真", "target": "仔细"}
        cases = [
            json.dumps({"sentence_index": 1, "edits": [edit, edit]}),
            json.dumps({"sentence_index": 1, "edit": [edit, edit]}),
            json.dumps([{"sentence_index": 1, "edit": edit}]),
            '{"sentence_index":1,"edit":null,"edit":{"source":"认真","target":"仔细"}}',
            '{"sentence_index":1,"edit":{"source":"认真","source":"检查","target":"核对"}}',
        ]
        for index in (True, "1", 1.0, -1, 999):
            cases.append(self.noop(index))
        for content in cases:
            with self.subTest(content=content), self.assertRaises(ValueError):
                EDIT.validate_edits(self.text, content, "local-wording", 1)
        for expected in (None, True, -1, 999):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                EDIT.validate_edits(self.text, self.noop(), "local-wording", expected)

    def test_rejects_neighbor_source_and_sentence_level_identifier_changes(self):
        with self.assertRaisesRegex(ValueError, "not its neighbors"):
            EDIT.validate_edits(self.text, self.payload("数字签名", "电子签名", 1), "local-wording", 1)
        text = "SM4采用128与256位密钥。" + self.text
        with self.assertRaisesRegex(ValueError, "number or English identifier"):
            EDIT.validate_edits(text, self.payload("与", "", 0), "local-wording", 0)

    def test_edited_watermark_text_keeps_unrelated_paragraph(self):
        marker = EDIT._marker("feature-channels", bytes(range(32)), "joint")
        source = marker.embed(self.text + "\n\n这一段保持原样，用来检验段落结构。").text
        index = 1
        after, edits, _ = EDIT.validate_edits(source, self.payload("认真", "仔细", index), "local-wording", index)
        self.assertTrue(after.endswith("\n\n这一段保持原样，用来检验段落结构。"))
        self.assertEqual(len(edits), 1)
        self.assertGreater(marker.detect(after, min_evidence=1).evidence_count, 0)

    def test_plan_records_same_sentence_for_original_and_watermarked_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            experiment = self.prepare(Path(directory))
            plan = EDIT.load_plan(experiment)
            self.assertEqual(len(plan["jobs"]), 2)
            self.assertEqual(plan["jobs"][0]["sentence_index"], plan["jobs"][1]["sentence_index"])
            self.assertEqual(plan["jobs"][0]["seed"], plan["jobs"][1]["seed"])
            for job in plan["jobs"]:
                self.assertEqual(job["prompt"], EDIT.build_prompt(job["before"], job["profile"], job["sentence_index"]))

    def test_paired_sentence_selection_uses_shared_candidates(self):
        original = "第一句包含足够长的说明性文字。短句。第三句也包含足够长的说明性文字。"
        watermarked = "第一句包含足够长的说明性文字。第二句现在包含足够长的说明性文字。第三句也包含足够长的说明性文字。"
        for seed in range(6):
            self.assertEqual(EDIT._choose_sentence_index(original, seed, watermarked), (0, 2)[seed % 2])
        with self.assertRaisesRegex(ValueError, "sentence counts differ"):
            EDIT._choose_sentence_index(original, 0, watermarked + "多出一句。")

    def test_plan_run_resume_and_report_with_single_patch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = self.prepare(root)
            planned = EDIT.load_plan(experiment)["jobs"][0]
            planned_index = planned["sentence_index"]
            left, right = EDIT._sentence_spans(planned["before"])[planned_index]
            response = self.payload(planned["before"][left:left + 2], "编辑", planned_index)
            run = ["run", "--output-dir", str(experiment), "--max-requests", "1"]
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-token"}), patch.object(
                EDIT.DeepSeekCorpusGenerator, "request_text", return_value=response
            ) as request:
                self.assertEqual(self.run_cli(EDIT, run), 0)
                self.assertEqual(request.call_count, 1)
                self.assertEqual(self.run_cli(EDIT, run), 0)
                self.assertEqual(request.call_count, 2)
                self.assertEqual(self.run_cli(EDIT, run), 0)
                self.assertEqual(request.call_count, 2)
            report = root / "report"
            self.assertEqual(self.run_cli(EDIT, ["report", "--output-dir", str(experiment),
                                               "--report-dir", str(report)]), 0)
            summary = json.loads((report / "summary.json").read_text())
            self.assertEqual(summary["effective_edited_pairs"], 1)
            self.assertEqual(summary["job_counts"], {"accepted": 2})
            self.assertNotIn("test-token", "".join(path.read_text() for path in (experiment / "jobs").rglob("*.json")))

    def test_retry_keeps_planned_sentence_and_accepts_repeated_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repeated = "第一句需要认真检查。第二句也要认真检查。" + self.text
            with patch.object(self, "text", repeated), patch.object(EDIT, "_choose_sentence_index", return_value=1):
                experiment = self.prepare(root)
            job = EDIT.load_plan(experiment)["jobs"][0]
            responses = [self.payload(sentence_index=0), self.payload(sentence_index=1)]
            run = ["run", "--output-dir", str(experiment), "--max-requests", "1"]
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-token"}), patch.object(
                EDIT.DeepSeekCorpusGenerator, "request_text", side_effect=responses
            ) as request:
                self.assertEqual(self.run_cli(EDIT, run), 0)
                self.assertEqual(self.run_cli(EDIT, run), 0)
                self.assertEqual(request.call_count, 2)
                self.assertIn(job["prompt"], request.call_args.args[0])
                self.assertIn("仍只编辑编号 1", request.call_args.args[0])
                self.assertIn("planned target 1", request.call_args.args[0])
            saved = experiment / "jobs" / job["job_id"]
            first = json.loads((saved / "attempt-01.request.json").read_text())
            retry = json.loads((saved / "attempt-02.request.json").read_text())
            self.assertEqual(first["sentence_index"], retry["sentence_index"])
            result = json.loads((saved / "result.json").read_text())
            self.assertEqual(result["status"], "accepted")
            self.assertEqual(result["attempt"], 2)
            self.assertEqual((saved / "after.txt").read_text(), repeated.replace("第二句也要认真检查", "第二句也要仔细检查", 1))
            report = root / "report"
            self.assertEqual(self.run_cli(EDIT, ["report", "--output-dir", str(experiment),
                                               "--report-dir", str(report)]), 0)
            records = [json.loads(line) for line in (report / "job_results.jsonl").read_text().splitlines()]
            self.assertEqual([record["sentence_index"] for record in records], [1, 1])
            self.assertEqual([record["status"] for record in records], ["accepted", "pending"])

    def test_failed_response_is_recorded_without_becoming_detection_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiment = self.prepare(root)
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-token"}), patch.object(
                EDIT.DeepSeekCorpusGenerator, "request_text", return_value='{"edits":[]}'
            ):
                self.assertEqual(self.run_cli(EDIT, ["run", "--output-dir", str(experiment)]), 0)
            report = root / "report"
            self.assertEqual(self.run_cli(EDIT, ["report", "--output-dir", str(experiment),
                                               "--report-dir", str(report)]), 0)
            summary = json.loads((report / "summary.json").read_text())
            self.assertEqual(summary["job_counts"], {"failed": 2})
            self.assertEqual(summary["effective_edited_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
