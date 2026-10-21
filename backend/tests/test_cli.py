import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services.watermark.cli import _demo_text, main


class FakeChatResponse:
    def __init__(self, text):
        self.payload = json.dumps(
            {"choices": [{"message": {"content": text}}]}, ensure_ascii=False
        ).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit=-1):
        return self.payload


class CliTests(unittest.TestCase):
    def run_cli(self, arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = main(arguments)
        return code, output.getvalue(), errors.getvalue()

    def test_fluency_cli_reviews_single_positions_and_reuses_persisted_decisions(self):
        requests = []

        def response(request, timeout):
            data = json.loads(json.loads(request.data)["messages"][1]["content"])
            requests.append(data)
            self.assertEqual(len(data["proposals"]), 1)
            item = data["proposals"][0]
            self.assertEqual(data["sentence"][item["start"]:item["end"]], item["source"])
            return FakeChatResponse(json.dumps({"decisions": [
                {"candidate_id": item["candidate_id"], "acceptable": True}]}))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            key, cache = root / "key", root / "review-cache.jsonl"
            key.write_bytes(bytes(range(32)))
            arguments = ["embed", "--text", _demo_text(), "--key-file", str(key),
                "--reviewer", "model-fluency", "--model", "test-model", "--review-cache", str(cache)]
            with patch("app.services.watermark.reviewer.urllib.request.urlopen", side_effect=response):
                first_code, first, errors = self.run_cli(arguments)
                self.assertEqual(first_code, 0, errors)
                count = len(requests)
                second_code, second, errors = self.run_cli(arguments)
                self.assertEqual(second_code, 0, errors)
            first, second = json.loads(first), json.loads(second)
            self.assertGreater(count, 0)
            self.assertEqual(len(requests), count)
            self.assertEqual(first["text"], second["text"])
            self.assertEqual(first["reviewer"], "model-fluency-v1")
            self.assertEqual(second["review_summary"]["cache_hits"], count)

    def test_review_cache_cannot_be_enabled_for_mechanical_embedding(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "key"
            key.write_bytes(bytes(range(32)))
            code, _, errors = self.run_cli(["embed", "--text", "提高效率。", "--key-file", str(key),
                "--review-cache", str(Path(directory) / "cache.jsonl")])
            self.assertEqual(code, 1)
            self.assertIn("model-fluency", errors)

    def test_detect_outputs_confidence_in_json_and_readable_text(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "key"
            key.write_bytes(bytes(range(32)))
            arguments = ["detect", "--text", "天气晴朗。", "--key-file", str(key)]
            code, output, errors = self.run_cli(arguments)
            self.assertEqual(code, 0, errors)
            score = json.loads(output)["confidence"]
            self.assertEqual(score["level"], "insufficient_evidence")
            self.assertIsNone(score["z_score"])
            code, output, errors = self.run_cli(arguments + ["--format", "text"])
            self.assertEqual(code, 0, errors)
            self.assertIn("水印证据强度：证据不足", output)
            self.assertIn("不表示文本来自 AI", output)

    def test_key_embed_and_detect_files(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "secret.key"
            source = Path(directory) / "source.txt"
            output = Path(directory) / "watermarked.txt"
            source.write_text(_demo_text(), encoding="utf-8")
            code, report, errors = self.run_cli(["init-key", "--output", str(key)])
            self.assertEqual(code, 0, errors)
            self.assertEqual(len(key.read_bytes()), 32)
            self.assertEqual(json.loads(report)["bytes"], 32)
            if os.name == "posix":
                self.assertEqual(key.stat().st_mode & 0o777, 0o600)
            code, report, errors = self.run_cli(
                ["embed", "--key-file", str(key), "--input", str(source), "--output", str(output)]
            )
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(report)["detection"]["verdict"], "watermark_supported")
            self.assertEqual(source.read_text(encoding="utf-8"), _demo_text())
            code, report, errors = self.run_cli(["detect", "--key-file", str(key), "--input", str(output)])
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(report)["hit_rate"], 1)

    def test_existing_files_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "secret.key"
            key.write_bytes(b"original")
            code, _, errors = self.run_cli(["init-key", "--output", str(key)])
            self.assertEqual(code, 1)
            self.assertTrue(errors)
            self.assertEqual(key.read_bytes(), b"original")
            output = Path(directory) / "existing.txt"
            output.write_text("original output", encoding="utf-8")
            code, _, _ = self.run_cli(["embed", "--text", "提高效率。", "--output", str(output)])
            self.assertEqual(code, 1)
            self.assertEqual(output.read_text(encoding="utf-8"), "original output")

    def test_demo(self):
        code, report, errors = self.run_cli(["demo"])
        self.assertEqual(code, 0, errors)
        data = json.loads(report)
        self.assertEqual(data["watermarked_detection"]["verdict"], "watermark_supported")
        self.assertEqual(data["excerpt_detection"]["hit_rate"], 1)

    def test_feature_file_pipeline_with_persistent_key(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "fixed.key"
            key.write_bytes(bytes(range(32)))
            output = Path(directory) / "features.txt"
            selection = ["--scheme", "features", "--feature-channel", "joint", "--key-file", str(key)]
            code, report, errors = self.run_cli(
                ["embed", *selection, "--text", _demo_text(), "--output", str(output)]
            )
            self.assertEqual(code, 0, errors)
            self.assertNotIn("text", json.loads(report))
            code, report, errors = self.run_cli(["detect", *selection, "--input", str(output)])
            self.assertEqual(code, 0, errors)
            data = json.loads(report)
            self.assertEqual(data["verdict"], "watermark_supported")
            self.assertEqual(data["channel"], "joint")
            self.assertIn("null_model_p_value", data)
            code, report, errors = self.run_cli(["demo", *selection])
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(report)["watermarked_detection"]["hit_rate"], 1)

    def test_independent_feature_channel_pipeline(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "independent.key"
            output = Path(directory) / "independent.txt"
            key.write_bytes(bytes(range(32)))
            selection = [
                "--scheme", "feature-channels", "--key-file", str(key),
            ]
            code, report, errors = self.run_cli(
                ["embed", *selection, "--text", _demo_text(), "--output", str(output)]
            )
            self.assertEqual(code, 0, errors)
            data = json.loads(report)
            self.assertEqual(data["detection"]["verdict"], "watermark_supported")
            self.assertEqual(
                set(data["channel_edits"]),
                {"pinyin", "strokes", "radicals", "terminology", "lexical"},
            )
            self.assertEqual(
                set(data["detection"]["channels"]),
                {"pinyin", "strokes", "radicals", "terminology", "lexical"},
            )
            code, report, errors = self.run_cli(
                ["detect", *selection, "--input", str(output)]
            )
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(report)["hit_rate"], 1)

    def test_feature_catalog_does_not_require_key(self):
        code, report, errors = self.run_cli(["feature-catalog", "--feature-channel", "radicals"])
        self.assertEqual(code, 0, errors)
        self.assertEqual(json.loads(report)["unicode_version"], "17.0.0")
        self.assertTrue(json.loads(report)["eligible_groups"])

    def test_domain_lexicon_catalog_does_not_require_key(self):
        code, report, errors = self.run_cli(["lexicon-catalog", "--domain", "machine-learning"])
        self.assertEqual(code, 0, errors)
        data = json.loads(report)
        self.assertEqual(len(data["groups"]), 6)
        self.assertTrue(all(group["domain"] == "machine-learning" for group in data["groups"]))
        self.assertIn("sampling", data["weight_meaning"])

    def test_independent_feature_catalog_does_not_require_key(self):
        code, report, errors = self.run_cli(
            ["feature-catalog", "--feature-channel", "independent"]
        )
        self.assertEqual(code, 0, errors)
        self.assertEqual(
            set(json.loads(report)["channels"]),
            {"pinyin", "strokes", "radicals", "terminology", "lexical"},
        )

    def test_analyze_reports_text_statistics(self):
        code, report, errors = self.run_cli(["analyze", "--text", "此外，提高效率。"])
        self.assertEqual(code, 0, errors)
        data = json.loads(report)
        self.assertEqual(data["sentence_count"], 1)
        self.assertGreater(data["candidate_expression_count"], 0)

    def test_coverage_reports_jsonl_carriers(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corpus.jsonl"
            source.write_text(
                json.dumps({"id": "one", "text": "因此采用方案提高效率。"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            code, report, errors = self.run_cli(["coverage", "--input", str(source), "--min-evidence", "1"])
        self.assertEqual(code, 0, errors)
        data = json.loads(report)
        self.assertEqual(data["documents"], 1)
        self.assertEqual(data["channels"]["pinyin"]["documents_meeting_min_evidence"], 1)

    def test_generate_corpus_uses_deepseek_configuration_and_writes_manifest(self):
        text = "提高访问控制策略的清晰度，可以增加审计记录并降低误配风险。"

        def fake_urlopen(request, timeout):
            self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer test-secret")
            return FakeChatResponse(text)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "controlled.jsonl"
            manifest = Path(directory) / "controlled.manifest.json"
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-secret"}), patch(
                "app.services.corpus.generator.urllib.request.urlopen", fake_urlopen
            ):
                code, report, errors = self.run_cli([
                    "generate-corpus", "--topic", "访问控制", "--group", "g01",
                    "--group", "g17", "--output", str(output),
                    "--manifest-output", str(manifest), "--min-chars", "20",
                    "--max-chars", "120", "--temperature", "0", "--min-evidence", "2",
                ])
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(report)["samples"], 1)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["id"], "deepseek-0001")
            self.assertEqual(
                json.loads(manifest.read_text(encoding="utf-8"))["request"]["group_ids"],
                ["g01", "g17"],
            )

    def test_embed_can_write_audit_record(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "secret.key"
            audit = Path(directory) / "audit.json"
            key.write_bytes(bytes(range(32)))
            code, report, errors = self.run_cli([
                "embed", "--key-file", str(key), "--text", _demo_text(),
                "--audit-output", str(audit), "--model-name", "demo",
            ])
            self.assertEqual(code, 0, errors)
            self.assertTrue(audit.exists())
            data = json.loads(report)
            self.assertEqual(data["audit"]["model_name"], "demo")
            self.assertEqual(json.loads(audit.read_text(encoding="utf-8"))["model_name"], "demo")

    def test_sm2_signed_audit_can_be_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            watermark_key = root / "watermark.key"
            sm2_private = root / "audit.sm2.key"
            sm2_public = root / "audit.sm2.pub"
            audit = root / "audit.json"
            watermark_key.write_bytes(bytes(range(32)))
            code, _, errors = self.run_cli([
                "init-sm2-key", "--private-output", str(sm2_private),
                "--public-output", str(sm2_public),
            ])
            self.assertEqual(code, 0, errors)
            code, _, errors = self.run_cli([
                "embed", "--key-file", str(watermark_key), "--text", _demo_text(),
                "--audit-sm2-private-key", str(sm2_private), "--audit-output", str(audit),
            ])
            self.assertEqual(code, 0, errors)
            code, report, errors = self.run_cli([
                "verify-audit", "--input", str(audit), "--key-file", str(watermark_key),
                "--public-key-file", str(sm2_public),
            ])
            self.assertEqual(code, 0, errors)
            self.assertEqual(json.loads(report), {"integrity_valid": True, "signature_valid": True})


if __name__ == "__main__":
    unittest.main()
