"""CLI for lexical marking, dual-layer detection and passport verification."""

import argparse
import json
from pathlib import Path
import sys

from app.core.gm import load_identity, sm3
from app.services.provenance import RecordStore

from .card import render_card
from .passport import publish_passport, verify_passport
from .pipeline import FusionMarker

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_IDENTITY = ROOT / "private/gm-identity.json"
DEFAULT_DATABASE = ROOT / "private/gm-records.sqlite3"


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read(200_001)
    return Path(path).read_text(encoding="utf-8")


def _marker(args, identity) -> FusionMarker:
    master = bytes.fromhex(identity["watermark_key"])
    return FusionMarker(master, args.lex_threshold, args.lex_min_evidence)


def _active_model_dir() -> Path | None:
    lock = ROOT / "models/model-lock.json"
    if not lock.is_file():
        return None
    path = Path(json.loads(lock.read_text(encoding="utf-8"))["local_path"])
    return path if path.is_dir() else None


def _tokenizer(args):
    path = Path(args.model) if args.model else _active_model_dir()
    if path is None:
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def _add_key_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--identity", type=Path, default=DEFAULT_IDENTITY)
    parser.add_argument("--lex-threshold", type=float, default=0.8)
    parser.add_argument("--lex-min-evidence", type=int, default=20)


def _mark(args) -> int:
    source = _read_text(args.input)
    if not source.strip():
        raise ValueError("Input text is empty")
    identity = load_identity(args.identity)
    store = RecordStore(args.database, identity)
    marker = _marker(args, identity)
    outcome = marker.mark(source)
    report = marker.detect(outcome.text)
    passport = publish_passport(
        marker, outcome.text, source, report, identity, store, origin=args.origin)
    verification = verify_passport(outcome.text, passport, [identity["public_pem"]])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "marked.txt").write_text(outcome.text, encoding="utf-8", newline="")
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "passport.json").write_text(
        json.dumps(passport, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "issuer-public.pem").write_text(
        identity["public_pem"], encoding="ascii")
    (args.output / "report.md").write_text(
        render_card(passport, verification, use_color=False) + "\n", encoding="utf-8")
    print(render_card(passport, verification))
    return 0


def _detect(args) -> int:
    source = _read_text(args.input)
    identity = load_identity(args.identity)
    marker = _marker(args, identity)
    tokenizer = _tokenizer(args)
    detector = None
    if tokenizer is not None:
        from app.services.synthid.hybrid import HybridDetector
        detector = HybridDetector(marker.generation_key)
    report = marker.detect(source, tokenizer=tokenizer, generation_detector=detector,
                           gm_threshold=args.gm_threshold)
    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_card({"report": report}))
    return 0


def _verify(args) -> int:
    source = _read_text(args.input)
    passport = json.loads(args.passport.read_text(encoding="utf-8"))
    trusted = [args.trusted_public_key.read_text(encoding="ascii")]
    result = verify_passport(source, passport, trusted)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passport_valid"] else 2


def _render(args) -> int:
    passport = json.loads(args.passport.read_text(encoding="utf-8"))
    verification = None
    if args.input and args.trusted_public_key:
        verification = verify_passport(
            _read_text(args.input), passport,
            [args.trusted_public_key.read_text(encoding="ascii")])
    print(render_card(passport, verification))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    mark = sub.add_parser("mark", help="Apply the lexical layer and publish a signed passport")
    mark.add_argument("--input", required=True, help="UTF-8 text file, or - for stdin")
    mark.add_argument("--output", type=Path, required=True, help="New output directory")
    mark.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    mark.add_argument("--origin", choices=("user_imported", "local_model_generated"),
                      default="user_imported")
    _add_key_args(mark)
    mark.set_defaults(func=_mark)

    detect = sub.add_parser("detect", help="Score both layers; no model is loaded without a tokenizer")
    detect.add_argument("--input", required=True)
    detect.add_argument("--model", type=Path, help="Tokenizer directory; defaults to the active model")
    detect.add_argument("--gm-threshold", type=float,
                        help="Frozen generation threshold; omit for an uncalibrated signal")
    detect.add_argument("--format", choices=("card", "json"), default="card")
    _add_key_args(detect)
    detect.set_defaults(func=_detect)

    verify = sub.add_parser("verify", help="Verify a passport and its evidence digest")
    verify.add_argument("--input", required=True)
    verify.add_argument("--passport", type=Path, required=True)
    verify.add_argument("--trusted-public-key", type=Path, required=True)
    verify.set_defaults(func=_verify)

    render = sub.add_parser("render", help="Render a saved passport")
    render.add_argument("--passport", type=Path, required=True)
    render.add_argument("--input")
    render.add_argument("--trusted-public-key", type=Path)
    render.set_defaults(func=_render)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args) or 0
