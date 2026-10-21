"""Run paired local-model development experiments, without detection claims."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import research_runtime
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from local_model import device_name, model_dtype, resolve_device, synchronize, use_generation_cache
from app.services.synthid.core import MeanDetector, PROFILE, key_id, load_or_create_key, watermark_config


def digest(path):
    return hashlib.new("sm3", Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def auc(positive, negative):
    if not positive or not negative:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in positive for b in negative) / (len(positive) * len(negative))


def summarize(rows):
    summary = {}
    for mode in ("plain", "watermarked"):
        selected = [r for r in rows if r["mode"] == mode]
        scores = [r["text_detection"]["mean_g"] for r in selected if r["text_detection"]["status"] == "uncalibrated"]
        summary[mode] = {"generated": len(selected), "eligible": len(scores),
                         "insufficient": len(selected) - len(scores),
                         "mean_g": statistics.mean(scores) if scores else None,
                         "mean_generation_seconds": statistics.mean(r["generation_seconds"] for r in selected) if selected else None}
    pos = [r["text_detection"]["mean_g"] for r in rows if r["mode"] == "watermarked" and r["text_detection"]["status"] == "uncalibrated"]
    neg = [r["text_detection"]["mean_g"] for r in rows if r["mode"] == "plain" and r["text_detection"]["status"] == "uncalibrated"]
    summary.update(development_auroc=auc(pos, neg), calibrated=False,
                   detection_rate=None, false_positive_rate=None,
                   note="Development scores only; no frozen threshold, independent test set, or human quality study.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    active_model = Path(json.loads((ROOT / "models/model-lock.json").read_text(encoding="utf-8"))["local_path"])
    parser.add_argument("--model", type=Path, default=active_model)
    parser.add_argument("--prompts", type=Path, default=ROOT / "backend/examples/synthid-prompts.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, default=ROOT / "private/synthid-key.json")
    parser.add_argument("--wrong-key-file", type=Path, default=ROOT / "private/synthid-wrong-key.json")
    parser.add_argument("--device", choices=("auto", "cuda", "xpu", "mps", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261015)
    args = parser.parse_args()
    if not 5 <= args.max_new_tokens <= 1024 or args.limit < 1:
        parser.error("Use 5..1024 new tokens and a positive prompt limit")
    prompts = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
    if not prompts or len({p["id"] for p in prompts}) != len(prompts):
        parser.error("Prompts must be nonempty with unique IDs")
    if any(p.get("split") != "development" for p in prompts):
        parser.error("This runner is for development data only")
    device = args.device
    if device == "auto":
        device = resolve_device()
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        parser.error("Intel XPU requested but unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("Apple MPS requested but unavailable")
    config = load_or_create_key(args.key_file)
    wrong_config = load_or_create_key(args.wrong_key_file)
    if key_id(config) == key_id(wrong_config):
        parser.error("Wrong-key control must use a distinct key")
    args.output.mkdir(parents=True, exist_ok=False)
    # Keep the experiment offline; preparation downloads a fixed snapshot separately.
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    dtype = model_dtype(device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False,
        dtype=dtype, attn_implementation="sdpa"
    ).to(device).eval()
    detector = MeanDetector(config)
    wrong_detector = MeanDetector(wrong_config)
    stops = model.generation_config.eos_token_id
    stops = stops if isinstance(stops, list) else [stops]
    stops = [x for x in stops + [tokenizer.pad_token_id] if x is not None]
    settings = dict(do_sample=True, temperature=0.8, top_k=40, top_p=0.95,
                    max_new_tokens=args.max_new_tokens, repetition_penalty=1.0,
                    pad_token_id=tokenizer.pad_token_id, use_cache=use_generation_cache(device))
    lock = ROOT / "models/model-lock.json"
    model_lock = json.loads(lock.read_text(encoding="utf-8")) if lock.exists() else None
    source_paths = [Path(__file__), ROOT / "scripts/research_runtime.py",
                    ROOT / "backend/app/services/synthid/core.py", args.prompts]
    metadata = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "profile": PROFILE,
        "key_id": key_id(config), "wrong_key_id": key_id(wrong_config),
        "model_path": str(args.model.resolve()), "model_lock": model_lock,
        "model_config_sm3": digest(args.model / "config.json"),
        "tokenizer_sm3": digest(args.model / "tokenizer.json"),
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda": torch.version.cuda, "device": device,
        "gpu": device_name(device),
        "dtype": str(dtype), "settings": settings, "seed": args.seed,
        "prompt_count": len(prompts), "source_sm3": {p.name: digest(p) for p in source_paths},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "prompt_boundary": "response only; first 4 response tokens are unmarked and unscored",
        "context_history": 1024, "layers": 30, "table_rng": "CPU on every device",
        "quality_review": "not performed", "calibrated": False,
    }
    write_json(args.output / "metadata.json", metadata)
    # Warm the model once; timings below are exploratory and include generation only.
    warm = tokenizer("Hello", return_tensors="pt").to(device)
    with torch.inference_mode():
        model.generate(**warm, max_new_tokens=2, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    rows, failures = [], []
    with (args.output / "samples.jsonl").open("x", encoding="utf-8") as stream:
        for index, prompt in enumerate(prompts):
            # Counterbalance execution order; reset sampling seed for each arm.
            modes = ("plain", "watermarked") if index % 2 == 0 else ("watermarked", "plain")
            template_options = {"enable_thinking": False} if "Qwen3" in args.model.name else {}
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt["prompt"]}], tokenize=False,
                add_generation_prompt=True, **template_options)
            inputs = tokenizer(rendered, return_tensors="pt").to(device)
            for mode in modes:
                try:
                    set_seed(args.seed + index)
                    synchronize(device)
                    started = time.perf_counter()
                    with torch.inference_mode():
                        output = model.generate(
                            **inputs, **settings,
                            watermarking_config=watermark_config(config) if mode == "watermarked" else None)
                    synchronize(device)
                    elapsed = time.perf_counter() - started
                    ids = output[0, inputs.input_ids.shape[1]:].tolist()
                    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    retokenized = tokenizer.encode(text, add_special_tokens=False)
                    trimmed = ids[:next((i for i, token in enumerate(ids) if token in stops), len(ids))]
                    rng = random.Random(args.seed + index)
                    drop = set(rng.sample(range(len(text)), int(len(text) * 0.1)))
                    attacked = "".join(c for i, c in enumerate(text) if i not in drop)
                    row = {
                        "id": prompt["id"], "family": prompt["family"], "split": "development",
                        "mode": mode, "seed": args.seed + index, "prompt": prompt["prompt"],
                        "text": text, "token_ids": ids, "characters": len(text),
                        "generation_seconds": elapsed,
                        "raw_token_detection": detector.score(ids, stops),
                        "text_detection": detector.score(retokenized),
                        "token_roundtrip_equal": trimmed == retokenized,
                        "wrong_key_detection": wrong_detector.score(retokenized),
                        "prefix_scores": {str(n): detector.score(retokenized[:n]) for n in (64, 128, 256)},
                        "deletion_10pct": {"text": attacked, "deleted_characters": len(drop),
                                           "detection": detector.score(tokenizer.encode(attacked, add_special_tokens=False))},
                    }
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"{prompt['id']} {mode}: {len(ids)} tokens, mean_g={row['text_detection']['mean_g']}, {elapsed:.2f}s", flush=True)
                except Exception as exc:
                    failures.append({"id": prompt["id"], "mode": mode, "error": repr(exc)})
                    print(f"FAILED {prompt['id']} {mode}: {exc}", flush=True)
    report = summarize(rows)
    report.update(attempted=len(prompts) * 2, completed=len(rows), failures=failures)
    write_json(args.output / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
