"""Local Qwen generation and independent two-layer watermark detection."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import sys
import threading
import time
from dataclasses import asdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import research_runtime

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def validate_request(data):
    if not isinstance(data, dict):
        raise ValueError("请求必须是 JSON 对象。")
    messages = data.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 21 or len(messages) % 2 != 1:
        raise ValueError("对话最多保留 10 轮，请新建对话后继续。")
    cleaned = []
    for index, message in enumerate(messages):
        role = "user" if index % 2 == 0 else "assistant"
        if not isinstance(message, dict) or message.get("role") != role:
            raise ValueError("对话顺序无效，请新建对话。")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip() or len(content) > 6000:
            raise ValueError("每条消息需要包含文字，且不能超过 6000 字符。")
        cleaned.append({"role": role, "content": content})
    if any(type(data.get(name, False)) is not bool for name in ("watermark", "lexical")):
        raise ValueError("水印选项无效。")
    limit = data.get("max_new_tokens", 512)
    if type(limit) is not int or limit not in (128, 512, 768, 1536, 3072):
        raise ValueError("请选择页面提供的回答长度。")
    return cleaned, data.get("watermark", False), limit, data.get("lexical", False)


class ChatModel:
    def __init__(self, data_root, detector_only=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from app.services.synthid.hybrid import HybridDetector
        from app.services.watermark.features import IndependentFeatureWatermarker
        from app.core.gm import hmac_sm3

        self.torch = torch
        self.gate = threading.Lock()
        self.busy = False
        self.lock = json.loads((data_root / "models/model-lock.json").read_text(encoding="utf-8"))
        directory = Path(self.lock["local_path"]).resolve()
        if directory.parent != (data_root / "models").resolve():
            raise ValueError("Active model must be inside the project models directory")
        import local_model
        local_model.ROOT = data_root
        self.model = None
        self.device = "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        self.detector_only = detector_only
        torch.set_num_threads(4)
        identity = json.loads((data_root / "private/gm-identity.json").read_text(encoding="utf-8"))
        self.key = bytes.fromhex(identity["watermark_key"])
        self.detector = HybridDetector(self.key)
        self.lexical = IndependentFeatureWatermarker(hmac_sm3(self.key, b"CryptoTrio/fusion/lexical/v1\x00"))
        self.threshold = self.load_threshold(data_root, directory)

    def load_threshold(self, data_root, directory):
        from app.services.synthid.gm import watermark_key_id
        from app.core.gm import sm3
        bundle = json.loads((ROOT / "docs/research/confirmation-20261020/bundle.json").read_text(encoding="utf-8"))
        metadata = data_root / "outputs" / bundle["source_run"] / "hybrid/metadata.json"
        if not metadata.is_file():
            return None
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        if (all(self.lock.get(k) == v for k, v in bundle["model"].items())
                and saved.get("watermark_key_id") == watermark_key_id(self.key)
                and sm3((directory / "tokenizer.json").read_bytes()) == bundle["tokenizer_sm3"]):
            return bundle["results"]["hybrid"]["threshold"]
        return None

    def detect(self, text):
        from app.services.fusion.policy import generation_layer
        from app.services.watermark.statistics import CONFIDENCE_LABELS
        if not isinstance(text, str) or not text.strip() or len(text) > 20000:
            raise ValueError("请输入 1 至 20000 字符的待检测文本。")
        score = self.detector.score(self.tokenizer.encode(text, add_special_tokens=False), self.tokenizer.all_special_ids)
        generation = generation_layer(self.detector.profile, score, self.threshold).as_dict()
        generation["detail"]["threshold_source"] = "confirmation-20261020 (offline reference)" if self.threshold is not None else None
        lexical = asdict(self.lexical.detect(text))
        lexical["confidence"]["label"] = CONFIDENCE_LABELS[lexical["confidence"]["level"]]
        return {"generation": generation, "lexical": lexical}

    def status(self):
        torch = self.torch
        return {"service": "cryptotrio-local-watermark", "model": self.lock["model_id"],
                "model_loaded": self.model is not None, "detector_only": self.detector_only,
                "reference_threshold": self.threshold,
                "device": self.device, "busy": self.busy,
                "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
                "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2) if self.device == "cuda" else None,
                "training": False, "offline": True}

    def reply(self, messages, watermark, limit, lexical=False):
        from transformers import LogitsProcessorList
        from app.services.synthid.hybrid import HybridProcessor as GMProcessor, PROFILE
        if self.detector_only:
            raise ValueError("当前为仅检测模式，请使用完整启动脚本启用生成。")
        if self.model is None:
            from local_model import load_local_model
            self.tokenizer, self.model, self.device = load_local_model(self.lock)
        torch = self.torch
        from local_model import chat_template_options
        template_options = chat_template_options(self.lock['model_id'])
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                      add_generation_prompt=True, **template_options)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.device)
        prompt_tokens = inputs.input_ids.shape[1]
        if prompt_tokens > 2048:
            raise ValueError("当前对话已超过 2048 token，请新建对话，或缩短输入。")
        processor = GMProcessor(self.key, prompt_tokens, enabled=watermark)
        if self.device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                repetition_penalty=1.0, max_new_tokens=limit, use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                logits_processor=LogitsProcessorList([processor]))
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        token_ids = output[0, prompt_tokens:].tolist()
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        score = self.detector.score(self.tokenizer.encode(text, add_special_tokens=False),
                                    self.tokenizer.all_special_ids)
        stops = self.model.generation_config.eos_token_id
        stops = stops if isinstance(stops, list) else [stops]
        original = text
        embedded = self.lexical.embed(text) if lexical else None
        text = embedded.text if embedded else text
        return {"text": text, "original_text": original,
                "lexical": lexical, "applied_edits": embedded.applied_edits if embedded else 0,
                "detection": self.detect(text) if text.strip() else None,
                "tokens": len(token_ids), "seconds": round(elapsed, 2),
                "watermark": watermark, "profile": PROFILE if watermark else "none",
                "marked_steps": processor.marked_steps, "mean_g": score["mean_g"],
                "calibrated": False, "effective_tokens": score["effective_tokens"],
                "truncated": len(token_ids) >= limit and token_ids[-1] not in stops,
                "status": self.status()}


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True


def handler_for(model, port, token):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{host}" for host in hosts}
    page = (ROOT / "frontend/local-watermark/index.html").read_text(encoding="utf-8").replace("__LOCAL_TOKEN__", token)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            # Do not persist conversation content or URLs in access logs.
            pass

        def send(self, code, body, content_type="application/json; charset=utf-8"):
            data = body.encode("utf-8") if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def allowed_host(self):
            if self.headers.get("Host") not in hosts:
                self.send(403, {"error": "仅允许本机访问。"})
                return False
            return True

        def do_GET(self):
            if not self.allowed_host():
                return
            if self.path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self.send(200, model.status())
            else:
                self.send(404, {"error": "页面不存在。"})

        def do_POST(self):
            if not self.allowed_host():
                return
            if (self.headers.get("Origin") not in origins
                    or not secrets.compare_digest(self.headers.get("X-Local-Token", ""), token)):
                self.send(403, {"error": "请从本机对话页面发送请求。"})
                return
            if self.path == "/api/shutdown":
                self.send(200, {"stopped": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if self.path not in ("/api/chat", "/api/detect"):
                self.send(404, {"error": "接口不存在。"})
                return
            if not model.gate.acquire(blocking=False):
                self.send(409, {"error": "模型正在回答，请稍后再试。"})
                return
            model.busy = True
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 96000:
                    raise ValueError("请求过长或为空，请缩短对话。")
                self.connection.settimeout(30)
                payload = json.loads(self.rfile.read(length))
                if self.path == "/api/detect":
                    if not isinstance(payload, dict):
                        raise ValueError("请求必须是 JSON 对象。")
                    result = model.detect(payload.get("text"))
                else:
                    args = validate_request(payload)
                    result = model.reply(*args)
                self.send(200, result)
            except (ValueError, UnicodeError) as exc:
                self.send(400, {"error": str(exc)})
            except Exception as exc:
                print(f"Chat request failed: {type(exc).__name__}", flush=True)
                self.send(500, {"error": "本地处理失败，请检查服务日志或重新启动。"})
            finally:
                model.busy = False
                model.gate.release()

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--detector-only", action="store_true")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    import urllib.error
    import urllib.request
    import webbrowser
    url = f"http://127.0.0.1:{args.port}"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/api/status", timeout=2) as response:
            existing = json.load(response)
        if existing.get("service") != "cryptotrio-local-watermark":
            raise RuntimeError("The selected port belongs to another service")
        print(f"Already running: {url}", flush=True)
        if args.open_browser:
            webbrowser.open(url)
        return
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        pass
    model = ChatModel(args.data_root.resolve(), args.detector_only)
    server = LocalServer(("127.0.0.1", args.port), handler_for(model, args.port, secrets.token_hex(32)))
    print(f"Ready: {url}", flush=True)
    if args.open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
