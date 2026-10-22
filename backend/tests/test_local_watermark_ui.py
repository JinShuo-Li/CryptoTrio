"""Validate the loopback chat boundary without loading a language model."""

from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from local_watermark import LocalServer, handler_for, validate_request


class FakeModel:
    def __init__(self):
        self.gate = threading.Lock()
        self.busy = False
        self.calls = 0

    def status(self):
        return {"service": "cryptotrio-local-chat", "busy": self.busy}

    def reply(self, messages, watermark, limit, lexical=False):
        self.calls += 1
        return {"text": "本机测试", "watermark": watermark, "lexical": lexical}


class LocalChatTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.server = LocalServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        self.port = self.server.server_address[1]
        self.server.RequestHandlerClass = handler_for(self.model, self.port, "test-session-token")
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)

    def request(self, payload, extra=None):
        headers = {"Content-Type": "application/json", "X-Local-Token": "test-session-token",
                   "Origin": f"http://127.0.0.1:{self.port}"}
        headers.update(extra or {})
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request("POST", "/api/chat", json.dumps(payload), headers)
        response = connection.getresponse()
        result = response.status, json.loads(response.read())
        connection.close()
        return result

    def test_all_four_layer_combinations(self):
        for generation in (False, True):
            for lexical in (False, True):
                code, body = self.request({"messages": [{"role": "user", "content": "你好"}],
                    "watermark": generation, "lexical": lexical})
                self.assertEqual(code, 200)
                self.assertEqual((body["watermark"], body["lexical"]), (generation, lexical))

    def test_valid_multiturn_and_watermark(self):
        code, body = self.request({"messages": [{"role": "user", "content": "你好"},
                                {"role": "assistant", "content": "你好"},
                                {"role": "user", "content": "继续"}], "watermark": True})
        self.assertEqual(code, 200)
        self.assertTrue(body["watermark"])
        self.assertEqual(self.model.calls, 1)

    def test_cross_origin_and_missing_token_rejected_before_model(self):
        payload = {"messages": [{"role": "user", "content": "你好"}]}
        for headers in ({"Origin": "https://example.org"}, {"X-Local-Token": ""},
                        {"Host": f"example.org:{self.port}"}):
            self.assertEqual(self.request(payload, headers)[0], 403)
        self.assertEqual(self.model.calls, 0)

    def test_invalid_request_releases_model_lock(self):
        self.assertEqual(self.request({"messages": []})[0], 400)
        self.assertFalse(self.model.busy)
        self.assertEqual(self.request({"messages": [{"role": "user", "content": "你好"}]})[0], 200)

    def test_concurrent_request_does_not_start_second_generation(self):
        self.model.gate.acquire()
        try:
            self.assertEqual(self.request({"messages": [{"role": "user", "content": "你好"}]})[0], 409)
            self.assertEqual(self.model.calls, 0)
        finally:
            self.model.gate.release()

    def test_invalid_roles_types_and_limits(self):
        valid = {"messages": [{"role": "user", "content": "你好"}]}
        for payload in ([], {"messages": [{"role": "system", "content": "x"}]},
                        {"messages": [{"role": "user", "content": " "}]},
                        {**valid, "max_new_tokens": True}, {**valid, "max_new_tokens": 50000},
                        {**valid, "watermark": "false"}):
            with self.assertRaises(ValueError):
                validate_request(payload)


if __name__ == "__main__":
    unittest.main()
