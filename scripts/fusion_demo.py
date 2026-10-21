"""Dual-layer demo: hybrid generation watermark + lexical feature channels.

Use --no-model for a CPU-only lexical demonstration. The model path loads the
active local checkpoint and should be run only when its memory is available.
"""

import argparse
from datetime import datetime, timezone
import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from app.core.gm import load_identity, sm3
from app.services.fusion import (
    FusionMarker, publish_passport, render_card, verify_passport,
)
from app.services.provenance import RecordStore

DEFAULT_PROMPT = (
    "请用中文写一篇约400字的科普短文，解释为什么天空是蓝色的，以及日出日落时为什么偏红。"
    "请自然使用“因此、例如、然而、此外、总体而言、与此同时、显著、采用”等连接词，"
    "不要使用标题、列表或 Markdown。"
)


def delete_fraction(text: str, fraction: float, seed: int) -> str:
    rng = random.Random(seed)
    drop = set(rng.sample(range(len(text)), int(len(text) * fraction)))
    return "".join(char for index, char in enumerate(text) if index not in drop)


def status_text(layer: dict | None) -> str:
    if layer is None:
        return "[ ] not evaluated"
    icon = {"positive": "[+]", "negative": "[x]", "uncalibrated": "[?]",
            "insufficient": "[-]", "not_evaluated": "[ ]"}.get(layer["status"], "[?]")
    return f"{icon} {layer['status']}"


def summary_table(rows: list[tuple[str, dict]]) -> str:
    lines = [f"{'scenario':<22}{'generation':<24}{'lexical':<24}verdict"]
    lines.append("-" * 92)
    for name, report in rows:
        fusion = report["fusion"]
        lines.append(
            f"{name:<22}{status_text(report.get('generation')):<24}"
            f"{status_text(report.get('lexical')):<24}"
            f"{fusion['verdict']} ({fusion['grade']})")
    return "\n".join(lines)


def generate(lock, tokenizer, model, device, marker, prompt, max_new_tokens, seed,
             watermarked: bool) -> str:
    import torch
    from transformers import LogitsProcessorList, set_seed
    from local_model import chat_template_options, use_generation_cache
    from app.services.synthid.hybrid import HybridProcessor

    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, **chat_template_options(lock["model_id"]))
    inputs = tokenizer(rendered, return_tensors="pt").to(device)
    neutral = dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                   repetition_penalty=1.0, max_new_tokens=max_new_tokens,
                   pad_token_id=tokenizer.pad_token_id,
                   use_cache=use_generation_cache(device))
    set_seed(seed)
    processor = HybridProcessor(marker.generation_key, inputs.input_ids.shape[1],
                                enabled=watermarked)
    with torch.inference_mode():
        output = model.generate(**inputs, **neutral,
                                logits_processor=LogitsProcessorList([processor]))
    return tokenizer.decode(output[0, inputs.input_ids.shape[1]:],
                            skip_special_tokens=True, clean_up_tokenization_spaces=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Existing text (required with --no-model)")
    parser.add_argument("--no-model", action="store_true", help="Lexical layer only; no checkpoint")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--identity", type=Path, default=ROOT / "private/gm-identity.json")
    parser.add_argument("--database", type=Path, default=ROOT / "private/gm-records.sqlite3")
    parser.add_argument("--gm-threshold", type=float, default=0.52)
    parser.add_argument("--lex-threshold", type=float, default=0.8)
    parser.add_argument("--lex-min-evidence", type=int, default=12)
    parser.add_argument("--attack-fraction", type=float, default=0.1)
    args = parser.parse_args()

    if args.no_model and (args.input is None):
        parser.error("--no-model requires --input")
    if not 0 < args.attack_fraction < 1:
        parser.error("--attack-fraction must be between 0 and 1")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output or ROOT / "outputs" / f"fusion-demo-{stamp}"
    output.mkdir(parents=True, exist_ok=False)

    identity = load_identity(args.identity)
    store = RecordStore(args.database, identity)
    marker = FusionMarker(bytes.fromhex(identity["watermark_key"]),
                          args.lex_threshold, args.lex_min_evidence)
    files = []
    rows = []
    model_meta = None
    tokenizer = model = device = None
    lock = None

    if args.no_model:
        source = args.input.read_text(encoding="utf-8")
        outcome = marker.mark(source)
        report = marker.detect(outcome.text)
        (output / "marked.txt").write_text(outcome.text, encoding="utf-8", newline="")
        (output / "lexical-only.report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        files.append("marked.txt")
        rows.append(("lexical only", report))
        passport = publish_passport(
            marker, outcome.text, source, report, identity, store, origin="user_imported")
        signed_text, signed_report = outcome.text, report
    else:
        from local_model import load_local_model
        from app.services.synthid.hybrid import HybridDetector
        lock = json.loads((ROOT / "models/model-lock.json").read_text(encoding="utf-8"))
        tokenizer, model, device = load_local_model(lock)
        model_meta = {"model_id": lock["model_id"], "revision": lock["revision"],
                      "device": device, "loading": lock.get("loading"),
                      "dtype": str(next(model.parameters()).dtype)}
        plain = generate(lock, tokenizer, model, device, marker, args.prompt,
                         args.max_new_tokens, args.seed, False)
        generated = generate(lock, tokenizer, model, device, marker, args.prompt,
                             args.max_new_tokens, args.seed, True)
        dual = marker.mark(generated).text
        lexical_only = marker.mark(plain).text
        attacked = delete_fraction(dual, args.attack_fraction, args.seed + 1)
        detector = HybridDetector(marker.generation_key)
        reports = {
            "plain": marker.detect(plain, tokenizer=tokenizer, generation_detector=detector,
                                   gm_threshold=args.gm_threshold),
            "lexical only": marker.detect(lexical_only, tokenizer=tokenizer,
                                          generation_detector=detector,
                                          gm_threshold=args.gm_threshold),
            "dual layer": marker.detect(dual, tokenizer=tokenizer,
                                        generation_detector=detector,
                                        gm_threshold=args.gm_threshold),
            "dual after deletion": marker.detect(attacked, tokenizer=tokenizer,
                                                 generation_detector=detector,
                                                 gm_threshold=args.gm_threshold),
        }
        for name, text in (("plain", plain), ("generation-watermarked", generated),
                           ("lexical-only", lexical_only), ("dual", dual),
                           ("dual-attacked", attacked)):
            path = output / f"{name}.txt"
            path.write_text(text, encoding="utf-8", newline="")
            files.append(path.name)
        for name, report in reports.items():
            path = output / f"{name.replace(' ', '-')}.report.json"
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            files.append(path.name)
            rows.append((name, report))
        signed_text, signed_report = dual, reports["dual layer"]
        passport = publish_passport(
            marker, signed_text, args.prompt, signed_report, identity, store,
            origin="local_model_generated", model_id=lock["model_id"],
            model_revision=lock["revision"],
            tokenizer_sm3=sm3((Path(lock["local_path"]) / "tokenizer.json").read_bytes()))

    verification = verify_passport(signed_text, passport, [identity["public_pem"]])
    (output / "passport.json").write_text(
        json.dumps(passport, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "issuer-public.pem").write_text(identity["public_pem"], encoding="ascii")
    (output / "report.json").write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_meta,
        "gm_threshold": args.gm_threshold,
        "gm_threshold_source": "CLI value; not calibrated for this run",
        "lexical_min_evidence": args.lex_min_evidence,
        "scenarios": {name: report for name, report in rows},
        "verification": verification,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    card = render_card(passport, verification, use_color=False)
    (output / "report.md").write_text(
        "# Dual-layer watermark demo\n\n```text\n" + card + "\n```\n\n" +
        summary_table(rows) + "\n", encoding="utf-8")
    files.extend(["passport.json", "issuer-public.pem", "report.json", "report.md"])

    print(summary_table(rows))
    print()
    print(render_card(passport, verification))
    print()
    print(f"Output: {output}")
    print("Generation scores are uncalibrated unless a matching threshold was frozen; "
          "grades are evidence labels, not probabilities.")
    return 0 if verification["passport_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
