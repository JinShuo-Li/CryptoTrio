import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from app.services.watermark import LocalModelReviewer, Watermarker
from app.services.watermark.cli import _demo_text
from app.services.watermark.reviewer import Proposal, ReviewError


class ReviewerTests(unittest.TestCase):
    def setUp(self):
        self.proposals = [Proposal("s0:p0", 0, 2, "提高", "提升", "g01")]

    def test_valid_and_fenced_decisions(self):
        content = '{"decisions":[{"candidate_id":"s0:p0","acceptable":true}]}'
        for value in (content, "```json\n" + content + "\n```"):
            with self.subTest(value=value):
                self.assertEqual(LocalModelReviewer._parse_decisions(value, self.proposals), {"s0:p0"})

    def test_malformed_decisions_fail_closed(self):
        invalid = (
            "not JSON",
            "[]",
            '{"decisions":[]}',
            '{"decisions":[{"candidate_id":"unknown","acceptable":true}]}',
            '{"decisions":[{"candidate_id":"s0:p0","acceptable":"false"}]}',
            '{"decisions":[{"candidate_id":"s0:p0","acceptable":true},{"candidate_id":"s0:p0","acceptable":false}]}',
            '{"decisions":[{"candidate_id":[],"acceptable":true}]}',
            '{"decisions":[{"candidate_id":"s0:p0","acceptable":true,"text":"bad"}]}',
        )
        for content in invalid:
            with self.subTest(content=content), self.assertRaises(ReviewError):
                LocalModelReviewer._parse_decisions(content, self.proposals)

    def test_http_adapter_and_full_pipeline_without_real_model(self):
        requests = []

        def fake_urlopen(request, timeout):
            payload = json.loads(request.data)
            requests.append((request.full_url, payload))
            data = json.loads(payload["messages"][1]["content"])
            decisions = [
                {"candidate_id": item["candidate_id"], "acceptable": True}
                for item in data["proposals"]
            ]
            body = json.dumps(
                {"choices": [{"message": {"content": json.dumps({"decisions": decisions})}}]}
            ).encode()
            return io.BytesIO(body)

        with patch("app.services.watermark.reviewer.urllib.request.urlopen", side_effect=fake_urlopen):
            reviewer = LocalModelReviewer("test-model")
            marker = Watermarker(bytes(range(32)))
            result = marker.embed(_demo_text(), reviewer)
        self.assertEqual(result.reviewer, "local-model")
        self.assertEqual(result.review_errors, [])
        self.assertEqual(marker.detect(result.text).hit_rate, 1)
        self.assertGreater(len(requests), 0)
        for url, payload in requests:
            self.assertEqual(url, "http://127.0.0.1:8000/v1/chat/completions")
            self.assertEqual(payload["model"], "test-model")
            user_data = json.loads(payload["messages"][1]["content"])
            self.assertEqual(set(user_data), {"sentence", "proposals"})
            self.assertNotIn("watermark_key", json.dumps(payload))

    def test_unavailable_service_preserves_original(self):
        with patch(
            "app.services.watermark.reviewer.urllib.request.urlopen",
            side_effect=urllib.error.URLError("offline"),
        ):
            marker = Watermarker(bytes(range(32)))
            result = marker.embed(_demo_text(), LocalModelReviewer("test-model"))
        self.assertEqual(result.text, _demo_text())
        self.assertEqual(result.applied_edits, 0)
        self.assertTrue(result.review_errors)

    def test_invalid_connection_configuration(self):
        for address in ("file:///tmp/model", "http://user:pass@localhost/v1", "http://localhost/v1?key=secret"):
            with self.subTest(address=address), self.assertRaises(ValueError):
                LocalModelReviewer("model", address)
        with self.assertRaises(ValueError):
            LocalModelReviewer("")


if __name__ == "__main__":
    unittest.main()
