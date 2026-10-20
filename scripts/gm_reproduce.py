"""Local Qwen tournament pilot and GM content-proof tools."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import re
import secrets
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import research_runtime
from app.core.gm import canonical, load_identity, openssl_path, sm3
from app.services.provenance import RecordStore, verify_proof

MODEL_LOCK = ROOT / "models/model-lock.json"
IDENTITY = ROOT / "private/gm-identity.json"
DATABASE = ROOT / "private/gm-records.sqlite3"


def active_model_dir():
    return Path(json.loads(MODEL_LOCK.read_text(encoding="utf-8"))["local_path"])


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def read_watermark_key(identity_path):
    identity = json.loads(Path(identity_path).read_text(encoding="utf-8"))
    key = bytes.fromhex(identity["watermark_key"])
    if len(key) != 32:
        raise ValueError("Invalid watermark key size")
    return key


def generation_modes(selection, index):
    if selection == "paired":
        return ("plain", "watermarked") if index % 2 == 0 else ("watermarked", "plain")
    if selection in {"plain", "watermarked"}:
        return (selection,)
    raise ValueError("Unknown generation mode")


def detect(args):
    import torch
    from transformers import AutoTokenizer
    from app.services.synthid.gm import GMDetector
    if args.mechanism == "league":
        from app.services.synthid.league import LeagueDetector as GMDetector
    elif args.mechanism == "hybrid":
        from app.services.synthid.hybrid import HybridDetector as GMDetector
    tokenizer = AutoTokenizer.from_pretrained(args.model or active_model_dir(),
                                              local_files_only=True, trust_remote_code=False)
    text = args.input.read_bytes().decode("utf-8")
    ids = tokenizer.encode(text, add_special_tokens=False)
    print(json.dumps(GMDetector(read_watermark_key(args.identity)).score(ids, tokenizer.all_special_ids), indent=2))


def verify(args):
    proof = json.loads(args.proof.read_text(encoding="utf-8"))
    result = verify_proof(args.input.read_bytes().decode("utf-8"), proof,
                          [args.trusted_public_key.read_text(encoding="ascii")])
    print(json.dumps(result, indent=2))
    return 0 if result["integrity"] == "authenticated_match" else 2


def inspect_store(args):
    if not args.database.is_file() or not args.identity.is_file():
        raise FileNotFoundError("Generate a local record first")
    store = RecordStore(args.database, load_identity(args.identity))
    if args.record_id:
        record = store.get(args.record_id)
        # Query exports only public body/proof, never encrypted or decrypted prompts.
        print(json.dumps({"text": record["text"], "proof": record["proof"]}, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(store.audit_status(), indent=2))


def generate(args):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, set_seed
    from app.services.synthid.gm import GMDetector, GMProcessor, PROFILE, watermark_key_id
    if args.mechanism == "league":
        from app.services.synthid.league import LeagueDetector as GMDetector, LeagueProcessor as GMProcessor, PROFILE
    elif args.mechanism == "hybrid":
        from app.services.synthid.hybrid import HybridDetector as GMDetector, HybridProcessor as GMProcessor, PROFILE

    prompts = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
    if (not prompts or len({p["id"] for p in prompts}) != len(prompts)
            or any(p.get("split") not in {"development", "calibration", "evaluation"}
                   or not re.fullmatch(r"[A-Za-z0-9_-]+", p["id"]) for p in prompts)):
        raise ValueError("Expected distinct prompt IDs and a recognized experiment split")
    if not 8 <= args.max_new_tokens <= 1024 or args.limit < 1:
        raise ValueError("Use 8..1024 tokens and a positive prompt limit")
    mode_selection = getattr(args, "mode", "paired")
    planned = len(prompts) * len(generation_modes(mode_selection, 0))
    if args.output.exists():
        raise FileExistsError("Choose a new output directory; experiment results are never overwritten")
    identity = load_identity(args.identity)
    store = RecordStore(args.database, identity)
    key = bytes.fromhex(identity["watermark_key"])
    wrong_key = secrets.token_bytes(32)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    lock = json.loads(MODEL_LOCK.read_text(encoding="utf-8"))
    model_dir = active_model_dir()
    if not model_dir.is_dir() or model_dir.resolve().parent != (ROOT / "models").resolve():
        raise ValueError("Active model must exist in the local models directory")
    print(f"Loading {lock['model_id']} on {device}; no network access", flush=True)
    from local_model import load_local_model
    tokenizer, model, device = load_local_model(lock, cpu=args.cpu)
    # CPU oversubscription can dominate small-batch decoding on a laptop.
    torch.set_num_threads(4)
    stops = model.generation_config.eos_token_id
    stops = stops if isinstance(stops, list) else [stops]
    stops = [x for x in stops + tokenizer.all_special_ids if x is not None]
    detector, wrong = GMDetector(key), GMDetector(wrong_key)
    args.output.mkdir(parents=True)
    (args.output / "issuer-public.pem").write_bytes(identity["public_pem"].encode("ascii"))
    sampling = {"temperature": 0.8, "top_k": 40, "top_p": 0.95,
                "max_new_tokens": args.max_new_tokens, "seed": args.seed,
                "thinking": False if lock["model_id"].startswith("Qwen/Qwen3") else None}
    metadata = {"started_utc": datetime.now(timezone.utc).isoformat(), "profile": PROFILE,
                "model": lock, "sampling": sampling, "prompt_count": len(prompts),
                "generation_mode": mode_selection,
                "python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__,
                "platform": platform.platform(), "device": device,
                "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                "openssl_executable": openssl_path(), "watermark_key_id": watermark_key_id(key),
                "wrong_key_id": watermark_key_id(wrong_key), "wrong_key_persisted": False,
                "calibrated": False, "quality_review": "not performed",
                "source_sm3": {name: sm3((ROOT / name).read_bytes()) for name in (
                    "scripts/gm_reproduce.py", "scripts/research_runtime.py", "scripts/local_model.py", "backend/app/core/gm.py",
                    "backend/app/services/synthid/gm.py", "backend/app/services/synthid/league.py",
                    "backend/app/services/synthid/hybrid.py", "backend/app/services/provenance.py")},
                "prompts_sm3": sm3(args.prompts.read_bytes()),
                "tokenizer_sm3": sm3((model_dir / "tokenizer.json").read_bytes()),
                "mechanism": args.mechanism,
                "differences_from_paper": "HMAC-SM3 PRF; top-40 support; full response context deduplication; no speculative decoding or Bayesian detector; " + {
                    "tournament": "30 sequential binary tournament layers",
                    "league": "five-round two-draw majority comparator",
                    "hybrid": "0.8*tournament(p)+0.2*league(p); both branches start from the same filtered p",
                }[args.mechanism]}
    if args.mechanism == "hybrid":
        from app.services.synthid.hybrid import TOURNAMENT_WEIGHT, LEAGUE_WEIGHT, SCORE_RULE
        metadata["hybrid"] = {"tournament_weight": TOURNAMENT_WEIGHT, "league_weight": LEAGUE_WEIGHT,
                              "tournament_layers": 30, "league_rounds": 5,
                              "score_rule": SCORE_RULE, "ratio_tuned_on_this_batch": False}
    write_json(args.output / "metadata.json", metadata)
    neutral = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                   repetition_penalty=1.0, max_new_tokens=args.max_new_tokens,
                   pad_token_id=tokenizer.pad_token_id, use_cache=True)
    warm = tokenizer("Hello", return_tensors="pt").to(device)
    with torch.inference_mode():
        model.generate(**warm, **{**neutral, "max_new_tokens": 2})
    rows, failures, attempted, fatal = [], [], 0, False
    with (args.output / "samples.jsonl").open("x", encoding="utf-8") as stream:
        for index, prompt in enumerate(prompts):
            messages = [{"role": "user", "content": prompt["prompt"]}]
            template_options = {"enable_thinking": False} if lock["model_id"].startswith("Qwen/Qwen3") else {}
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     **template_options)
            inputs = tokenizer(rendered, return_tensors="pt").to(device)
            modes = generation_modes(mode_selection, index)
            for mode in modes:
                attempted += 1
                try:
                    set_seed(args.seed + index)
                    processor = GMProcessor(key, inputs.input_ids.shape[1], enabled=mode == "watermarked")
                    if device == "cuda":
                        torch.cuda.synchronize()
                    started = time.perf_counter()
                    with torch.inference_mode():
                        output = model.generate(**inputs, **neutral, logits_processor=LogitsProcessorList([processor]))
                    if device == "cuda":
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    raw_ids = output[0, inputs.input_ids.shape[1]:].tolist()
                    text = tokenizer.decode(raw_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    prefix = f"{prompt['id']}-{mode}"
                    body_path = args.output / (prefix + ".txt")
                    with body_path.open("x", encoding="utf-8", newline="") as body_file:
                        body_file.write(text)
                    watermark = {"profile": PROFILE if mode == "watermarked" else "none",
                                 "key_id": watermark_key_id(key) if mode == "watermarked" else None,
                                 "model_id": lock["model_id"], "model_revision": lock["revision"],
                                 "tokenizer_sm3": metadata["tokenizer_sm3"],
                                 "sampling": {**sampling, "seed": args.seed + index}}
                    if args.mechanism == "hybrid" and mode == "watermarked":
                        watermark["sampling"]["hybrid"] = metadata["hybrid"]
                    started = time.perf_counter()
                    proof = store.publish(text, prompt["prompt"], watermark, "local_model_generated")
                    publication_time = time.perf_counter() - started
                    write_json(args.output / (prefix + ".proof.json"), proof)
                    verification = store.verify(text, proof, [identity["public_pem"]])
                    changed = store.verify(text + "追加的一句话。", proof, [identity["public_pem"]])
                    tampered_proof = json.loads(json.dumps(proof))
                    tampered_proof["payload"]["watermark"]["profile"] = "forged-profile"
                    forged = store.verify(text, tampered_proof, [identity["public_pem"]])
                    rng = random.Random(args.seed + index)
                    drop = set(rng.sample(range(len(text)), int(len(text) * 0.1)))
                    deleted = "".join(c for i, c in enumerate(text) if i not in drop)
                    record_id = proof["payload"]["record_id"]
                    trimmed = raw_ids[:next((i for i, token in enumerate(raw_ids) if token in stops), len(raw_ids))]
                    started = time.perf_counter()
                    detection = detector.score(ids, stops)
                    detection_time = time.perf_counter() - started
                    row = {"id": prompt["id"], "family": prompt["family"], "split": prompt["split"], "mode": mode,
                           "text": text, "token_ids": raw_ids, "characters": len(text),
                           "generation_seconds": elapsed, "publication_seconds": publication_time,
                           "detection_seconds": detection_time,
                           "marked_steps": processor.marked_steps, "repeated_steps": processor.repeated_steps,
                           "raw_token_detection": detector.score(raw_ids, stops), "text_detection": detection,
                           "token_roundtrip_equal": trimmed == ids, "wrong_key_detection": wrong.score(ids, stops),
                           "prefix_scores": {str(n): detector.score(ids[:n], stops) for n in (64, 128, 256)},
                           "deletion_10pct": {"text": deleted, "deleted_characters": len(drop),
                                              "detection": detector.score(tokenizer.encode(deleted, add_special_tokens=False), stops)},
                           "proof_file": prefix + ".proof.json", "verification": verification,
                           "modified_text_verification": changed, "forged_metadata_verification": forged,
                           "prompt_recovery_matches": store.recover_prompt(record_id) == prompt["prompt"]}
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"[{len(rows)}/{planned}] {prefix}: {len(raw_ids)} tokens, {elapsed:.2f}s, mean_g={detection['mean_g']}, integrity={verification['integrity']}", flush=True)
                except Exception as exc:
                    failures.append({"id": prompt["id"], "mode": mode, "error_type": type(exc).__name__})
                    print(f"FAILED {prompt['id']} {mode}: {type(exc).__name__}", flush=True)
                    if isinstance(exc, torch.AcceleratorError):
                        fatal = True
                        break
            if fatal:
                break
    summary = {"planned": planned, "attempted": attempted, "completed": len(rows), "failures": failures,
               "calibrated": False, "detection_rate": None, "false_positive_rate": None,
               "authenticated_originals": sum(r["verification"]["integrity"] == "authenticated_match" for r in rows),
               "modified_bodies_flagged": sum(r["modified_text_verification"]["integrity"] == "modified_since_signed" for r in rows),
               "forged_metadata_rejected": sum(not r["forged_metadata_verification"]["signature_valid"] for r in rows),
               "encrypted_prompts_recovered": sum(r["prompt_recovery_matches"] for r in rows),
               "audit": store.audit_status()}
    for mode in ("plain", "watermarked"):
        selected = [r for r in rows if r["mode"] == mode]
        eligible = [r for r in selected if r["text_detection"]["status"] == "uncalibrated"]
        summary[mode] = {"generated": len(selected), "eligible": len(eligible), "insufficient": len(selected) - len(eligible),
                         "mean_g": statistics.mean(r["text_detection"]["mean_g"] for r in eligible) if eligible else None,
                         "mean_generation_seconds": statistics.mean(r["generation_seconds"] for r in selected) if selected else None}
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generation = sub.add_parser("generate", help="Paired Qwen + HMAC-SM3 tournament + signed records")
    generation.add_argument("--prompts", type=Path, default=ROOT / "backend/examples/synthid-prompts.jsonl")
    generation.add_argument("--limit", type=int, default=2)
    generation.add_argument("--max-new-tokens", type=int, default=128)
    generation.add_argument("--seed", type=int, default=20261018)
    generation.add_argument("--identity", type=Path, default=IDENTITY)
    generation.add_argument("--database", type=Path, default=DATABASE)
    generation.add_argument("--output", type=Path, required=True)
    generation.add_argument("--cpu", action="store_true")
    generation.add_argument("--mechanism", choices=("tournament", "league", "hybrid"), default="hybrid")
    generation.add_argument("--mode", choices=("paired", "plain", "watermarked"), default="paired",
                            help="Single-mode generation supports shared-control confirmation batches")
    generation.set_defaults(func=generate)
    detection = sub.add_parser("detect", help="Watermark evidence, without a language model")
    detection.add_argument("--input", type=Path, required=True)
    detection.add_argument("--model", type=Path, help="Tokenizer directory; defaults to the active model")
    detection.add_argument("--identity", type=Path, default=IDENTITY)
    detection.add_argument("--mechanism", choices=("tournament", "league", "hybrid"), default="hybrid")
    detection.set_defaults(func=detect)
    verification = sub.add_parser("verify", help="Verify a proof against an explicitly trusted public key")
    verification.add_argument("--input", type=Path, required=True)
    verification.add_argument("--proof", type=Path, required=True)
    verification.add_argument("--trusted-public-key", type=Path, required=True)
    verification.set_defaults(func=verify)
    inspection = sub.add_parser("records", help="Inspect audit status or query one public record")
    inspection.add_argument("--identity", type=Path, default=IDENTITY)
    inspection.add_argument("--database", type=Path, default=DATABASE)
    inspection.add_argument("--record-id")
    inspection.set_defaults(func=inspect_store)
    args = parser.parse_args()
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
