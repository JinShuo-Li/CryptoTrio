import io
import json
import unittest
import urllib.error
import tempfile
from pathlib import Path
from unittest.mock import patch

from app.services.watermark import LocalModelReviewer, Watermarker
from app.services.watermark.cli import _demo_text
from app.services.watermark.reviewer import (
    FLUENCY_SYSTEM_PROMPT, FluencyModelReviewer, Proposal, ReviewError,
)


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


class FluencyReviewerTests(unittest.TestCase):
    @staticmethod
    def response(acceptable, requests):
        def handle(request, timeout):
            payload = json.loads(request.data)
            data = json.loads(payload["messages"][1]["content"])
            requests.append((payload, data))
            item = data["proposals"][0]
            content = {"decisions": [{"candidate_id": item["candidate_id"], "acceptable": acceptable}]}
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(content)}}]}).encode())
        return handle

    def test_one_candidate_and_updated_offsets_after_unequal_length_acceptance(self):
        requests = []
        sentence = "电脑立刻启动。"
        proposals = [Proposal("s0:p0", 0, 2, "电脑", "计算机", "x"),
                     Proposal("s0:p1", 2, 4, "立刻", "立即", "y")]
        with patch("app.services.watermark.reviewer.urllib.request.urlopen", side_effect=self.response(True, requests)):
            reviewer = FluencyModelReviewer("test-model")
            self.assertEqual(reviewer.approve(sentence, proposals), {"s0:p0", "s0:p1"})
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0][1]["sentence"], sentence)
        second = requests[1][1]
        self.assertEqual(second["sentence"], "计算机立刻启动。")
        self.assertEqual(second["proposals"][0]["start"], 3)
        self.assertEqual(second["proposals"][0]["end"], 5)
        self.assertEqual(second["edited_sentence"], "计算机立即启动。")
        for payload, data in requests:
            self.assertEqual(len(data["proposals"]), 1)
            self.assertEqual(payload["messages"][0]["content"], FLUENCY_SYSTEM_PROMPT)

    def test_rejection_keeps_current_text_and_repeated_words_use_the_supplied_span(self):
        requests = []
        proposals = [Proposal("a", 0, 2, "电脑", "计算机", "x"),
                     Proposal("b", 3, 5, "电脑", "计算机", "x")]
        with patch("app.services.watermark.reviewer.urllib.request.urlopen", side_effect=self.response(False, requests)):
            reviewer = FluencyModelReviewer("test-model")
            self.assertEqual(reviewer.approve("电脑和电脑。", proposals), set())
        self.assertEqual(requests[1][1]["sentence"], "电脑和电脑。")
        self.assertEqual(requests[1][1]["edited_sentence"], "电脑和计算机。")

    def test_durable_cache_reuses_identical_request_but_not_a_different_model(self):
        requests = []
        proposals = [Proposal("a", 0, 2, "电脑", "计算机", "x")]
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache.jsonl"
            with patch("app.services.watermark.reviewer.urllib.request.urlopen", side_effect=self.response(True, requests)):
                first = FluencyModelReviewer("test-model", api_key="not-a-real-secret", cache_path=cache)
                first.approve("电脑启动。", proposals)
                second = FluencyModelReviewer("test-model", cache_path=cache)
                second.approve("电脑启动。", proposals)
                FluencyModelReviewer("other-model", cache_path=cache).approve("电脑启动。", proposals)
            self.assertEqual(len(requests), 2)
            self.assertTrue(second.decisions[0]["cache_hit"])
            self.assertNotIn("not-a-real-secret", cache.read_text())

    def test_invalid_positions_and_overlaps_make_no_requests(self):
        cases = ([Proposal("a", 0, 2, "错误", "计算机", "x")],
            [Proposal("a", -1, 1, "电脑", "计算机", "x")],
            [Proposal("a", 0, 2, "电脑", "计算机", "x"), Proposal("b", 1, 3, "脑启", "开始", "y")])
        with patch("app.services.watermark.reviewer.urllib.request.urlopen") as request:
            for proposals in cases:
                with self.subTest(proposals=proposals), self.assertRaises(ReviewError):
                    FluencyModelReviewer("test-model").approve("电脑启动。", proposals)
        request.assert_not_called()

    def test_malformed_api_response_is_not_cached_and_preserves_sentence(self):
        with patch("app.services.watermark.reviewer.urllib.request.urlopen", return_value=io.BytesIO(b'{}')):
            reviewer = FluencyModelReviewer("test-model")
            marker = Watermarker(bytes(range(32)))
            result = marker.embed(_demo_text(), reviewer)
        self.assertEqual(result.text, _demo_text())
        self.assertTrue(result.review_errors)
        self.assertEqual(reviewer._cache, {})


if __name__ == "__main__":
    unittest.main()
