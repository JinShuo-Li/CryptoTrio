import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services.corpus.discovery import discover_vocabulary
from app.services.corpus.generator import CorpusGenerationError
from app.services.corpus.natural import analyze_corpus, create_plan, generate_corpus


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit):
        text = "哈希函数也称散列函数，消息摘要可以帮助检查内容完整性。密钥应妥善保管。"
        return json.dumps({"choices": [{"message": {"content": text}}]}, ensure_ascii=False).encode()


class NaturalCorpusTests(unittest.TestCase):
    def test_plan_has_distinct_scenes_without_carrier_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            plan = create_plan(output, "deepseek-chat", "https://api.deepseek.com")
            self.assertEqual(len(plan["articles"]), 10)
            self.assertEqual(plan["schema_version"], "cryptography-natural-pilot-v3")
            self.assertEqual(plan["length_profile"], "standard")
            self.assertEqual((plan["target_min_chars"], plan["target_max_chars"]), (700, 1000))
            self.assertIn(plan["articles"][0]["prompt"], (output / "prompts.md").read_text())
            self.assertEqual(len({article["scene"] for article in plan["articles"]}), 10)
            for article in plan["articles"]:
                self.assertNotIn("水印", article["prompt"])
                self.assertNotIn("g01", article["prompt"])
                self.assertNotIn("表达组", article["prompt"])
                self.assertGreaterEqual(len(article["concept_ids"]), 2)
                self.assertEqual(len(article["concept_ids"]), len(article["concepts"]))
                for section in ("【读者与阅读目标】", "【内容组织】", "【本篇准确性检查】", "【术语与语言】", "【长度与输出】"):
                    self.assertIn(section, article["prompt"])
                self.assertIn("【本篇概念覆盖】", article["prompt"])
            self.assertIn("缺少认证", plan["articles"][2]["prompt"])
            self.assertIn("盐值通常不需要保密", plan["articles"][5]["prompt"])
            with self.assertRaises(FileExistsError):
                create_plan(output, "different", "https://api.deepseek.com")

    def test_length_profile_freezes_longer_prompt_and_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = create_plan(Path(directory), "deepseek-chat", "https://api.deepseek.com", 1, "long")
            article = plan["articles"][0]
            self.assertEqual(plan["length_profile"], "long")
            self.assertEqual((plan["target_min_chars"], plan["target_max_chars"]), (2000, 2400))
            self.assertEqual(plan["max_chars"], 2800)
            self.assertIn("2000至2400", article["prompt"])
            self.assertIn("两个阶段或两个参与者视角", article["prompt"])

    def test_real_http_payload_resume_and_reports_without_real_api(self):
        calls = []

        def request(request, timeout):
            payload = json.loads(request.data)
            calls.append(payload)
            self.assertNotIn("表达组", payload["messages"][1]["content"])
            self.assertEqual(request.headers["Authorization"], "Bearer test-secret")
            if len(calls) == 2:
                raise CorpusGenerationError("simulated interrupted second request")
            return FakeResponse()

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            create_plan(output, "deepseek-chat", "https://api.deepseek.com", 2)
            with patch("app.services.corpus.generator.urllib.request.urlopen", request):
                with contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(CorpusGenerationError):
                        generate_corpus(output, "test-secret")
                    self.assertEqual(len((output / "corpus.jsonl").read_text().splitlines()), 1)
                    rows = generate_corpus(output, "test-secret")
                    generate_corpus(output, "test-secret")
            self.assertEqual(len(calls), 3)
            self.assertEqual(len(rows), 2)
            self.assertTrue(rows[0]["quality_flags"])
            report = analyze_corpus(output)
            self.assertEqual(report["documents"], 2)
            self.assertEqual(report["concept_coverage"]["targeted_documents"], 2)
            self.assertEqual(len(report["concept_coverage"]["samples"]), 2)
            self.assertTrue((output / "vocabulary.md").exists())
            keywords = json.loads((output / "keywords.json").read_text())
            self.assertEqual(keywords["observed_keywords"], len(keywords["keywords"]))
            self.assertTrue((output / "keywords.md").exists())
            for path in output.rglob("*"):
                if path.is_file():
                    self.assertNotIn("test-secret", path.read_text())
            record = output / "records" / "crypto-01.json"
            data = json.loads(record.read_text())
            data["text"] += "篡改"
            record.write_text(json.dumps(data, ensure_ascii=False))
            with self.assertRaisesRegex(ValueError, "digest"):
                analyze_corpus(output)

    def test_concept_coverage_distinguishes_targeted_and_observed_terms(self):
        report = discover_vocabulary(
            [("one", "哈希函数把文件映射为哈希值，结果用于检查完整性。")],
            {"one": ("hash_integrity", "digital_signature")},
        )
        coverage = report["concept_coverage"]
        self.assertEqual(coverage["targeted_documents"], 1)
        self.assertEqual(coverage["documents_meeting_targets"], 0)
        sample = coverage["samples"][0]
        self.assertEqual(sample["covered_concepts"], ["hash_integrity"])
        self.assertEqual(sample["missing_concepts"], ["digital_signature"])

    def test_discovery_reports_observed_terms_and_document_frequency(self):
        samples = [
            ("one", "哈希函数生成消息摘要。校验结果用于辅助发现篡改。密钥需要妥善保存。"),
            ("two", "消息摘要可以公开。消息摘要帮助核对文件。校验结果还需可信来源。"),
        ]
        report = discover_vocabulary(samples)
        terms = {item["term"]: item for item in report["reference_terms"]}
        self.assertEqual(terms["消息摘要"]["occurrences"], 3)
        self.assertEqual(terms["消息摘要"]["documents"], 2)
        self.assertNotIn("数字签名", terms)
        self.assertEqual(report, discover_vocabulary(samples))
        self.assertEqual(len(report["coverage"]["samples"]), 2)

    def test_env_file_is_literal_and_preserves_exported_key(self):
        script = Path(__file__).resolve().parents[2] / "scripts" / "cryptography_corpus.py"
        spec = importlib.util.spec_from_file_location("cryptography_corpus", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"DEEPSEEK_API_KEY": "already-set"}, clear=True):
            path = Path(directory) / ".env"
            path.write_text('export DEEPSEEK_API_KEY="file-key"\nDEEPSEEK_MODEL=literal$(value)\nUNRELATED=ignored\n')
            module.load_api_environment(path)
            self.assertEqual(os.environ["DEEPSEEK_API_KEY"], "already-set")
            self.assertEqual(os.environ["DEEPSEEK_MODEL"], "literal$(value)")
            self.assertNotIn("UNRELATED", os.environ)


if __name__ == "__main__":
    unittest.main()
