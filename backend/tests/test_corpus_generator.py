import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services.corpus.generator import (
    CorpusGenerationConfig,
    CorpusGenerationError,
    DeepSeekCorpusGenerator,
    build_prompt,
    write_corpus,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit=-1):
        return self.payload


class CorpusGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.config = CorpusGenerationConfig(
            topic="信息安全中的访问控制",
            group_ids=("g01", "g17"),
            count=1,
            min_chars=20,
            max_chars=120,
            temperature=0,
            seed=42,
            min_evidence=2,
        )
        self.text = (
            "在信息安全中的访问控制研究中，提高策略的可解释性有助于降低误配风险。"
            "系统还可以增加审计记录，从而支持后续分析和复核。"
        )

    def test_prompt_contains_topic_and_all_target_groups(self):
        prompt = build_prompt(self.config, 2)
        self.assertIn(self.config.topic, prompt)
        self.assertIn("g01", prompt)
        self.assertIn("提高", prompt)
        self.assertIn("增加", prompt)
        self.assertIn("累计自然使用", prompt)
        self.assertIn("1 次", prompt)

    def test_validation_requires_distinct_sentence_evidence(self):
        config = CorpusGenerationConfig(
            topic=self.config.topic,
            group_ids=("g01", "g17"),
            min_chars=20,
            max_chars=120,
            min_evidence=4,
        )
        repeated = "提高效率，提高质量，系统稳定。增加记录，增加审计，便于复核。"
        with self.assertRaisesRegex(CorpusGenerationError, "total=2/4"):
            DeepSeekCorpusGenerator._validate_text(repeated, config)

        distinct = "提高效率，实验清晰。提高质量，过程稳定。增加记录，便于复核。增加审计，支持分析。"
        DeepSeekCorpusGenerator._validate_text(distinct, config)

        aggregate_config = CorpusGenerationConfig(
            topic=self.config.topic,
            group_ids=("g01", "g04", "g22"),
            min_chars=20,
            max_chars=800,
            min_evidence=20,
        )
        uneven = "".join(
            [*(f"提高效率{i}。例如场景{i}。" for i in range(6)),
             *(f"验证结果{i}。" for i in range(8))]
        )
        DeepSeekCorpusGenerator._validate_text(uneven, aggregate_config)

    def test_generate_parses_response_and_keeps_request_metadata(self):
        request_seen = {}

        def fake_urlopen(request, timeout):
            request_seen["url"] = request.full_url
            request_seen["headers"] = dict(request.headers)
            request_seen["payload"] = json.loads(request.data)
            return FakeResponse({"choices": [{"message": {"content": self.text}}]})

        with patch("app.services.corpus.generator.urllib.request.urlopen", fake_urlopen):
            samples = DeepSeekCorpusGenerator(
                "secret", model="deepseek-chat", base_url="https://api.deepseek.com"
            ).generate(self.config)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].text, self.text)
        self.assertEqual(samples[0].attempts, 1)
        self.assertEqual(request_seen["url"], "https://api.deepseek.com/chat/completions")
        self.assertEqual(request_seen["headers"]["Authorization"], "Bearer secret")
        self.assertEqual(request_seen["payload"]["seed"], 42)
        self.assertNotIn("secret", samples[0].prompt_sha256)

    def test_invalid_response_is_retried_then_reported(self):
        def fake_urlopen(_request, timeout):
            return FakeResponse({"choices": [{"message": {"content": "太短"}}]})

        config = CorpusGenerationConfig(
            topic=self.config.topic,
            group_ids=self.config.group_ids,
            min_chars=20,
            max_chars=120,
            max_attempts=2,
        )
        with patch("app.services.corpus.generator.urllib.request.urlopen", fake_urlopen):
            with self.assertRaisesRegex(CorpusGenerationError, "2 attempts"):
                DeepSeekCorpusGenerator("secret").generate(config)

    def test_write_corpus_creates_jsonl_and_manifest_without_secret(self):
        generator = DeepSeekCorpusGenerator("secret")
        with patch.object(generator, "_request", return_value=self.text):
            samples = generator.generate(self.config)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "corpus.jsonl"
            manifest = Path(directory) / "corpus.manifest.json"
            write_corpus(samples, output, manifest, self.config, "https://api.deepseek.com")
            row = json.loads(output.read_text(encoding="utf-8"))
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(row["id"], "deepseek-0001")
            self.assertEqual(metadata["schema_version"], "controlled-corpus-v1")
            self.assertEqual(metadata["request"]["group_ids"], ["g01", "g17"])
            self.assertNotIn("secret", output.read_text(encoding="utf-8"))
            self.assertNotIn("secret", json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
