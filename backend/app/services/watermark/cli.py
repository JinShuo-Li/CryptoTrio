"""Command-line entry points; keys stay in files and are not printed."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from .core import Watermarker
from app.core.crypto import generate_key
from .reviewer import LocalModelReviewer, MechanicalReviewer, Reviewer


def _json_print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _read_text(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    if args.input == "-":
        return sys.stdin.read(20_001)
    with Path(args.input).open(encoding="utf-8", newline="") as source:
        return source.read(20_001)


def _read_key(filename: str) -> bytes:
    return Path(filename).read_bytes()


def _build_reviewer(args: argparse.Namespace) -> Reviewer:
    if args.reviewer == "mechanical":
        return MechanicalReviewer()
    if not args.model:
        raise ValueError("--model is required when --reviewer local-model is selected.")
    return LocalModelReviewer(
        model=args.model,
        base_url=args.base_url,
        api_key=os.environ.get("WATERMARK_MODEL_API_KEY"),
        timeout=args.timeout,
    )


def _add_text_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Text supplied directly (may enter shell history).")
    group.add_argument("--input", help="UTF-8 input file; use - for standard input.")


def _add_review_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reviewer", choices=("mechanical", "local-model"), default="mechanical")
    parser.add_argument("--model", help="Name exposed by the local model server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--timeout", type=float, default=30)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Basic keyed Chinese text watermark prototype.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    key_parser = subparsers.add_parser("init-key", help="Create a private, random 32-byte key file.")
    key_parser.add_argument("--output", default=".watermark.key")

    embed_parser = subparsers.add_parser("embed", help="Embed a watermark into API output or another text.")
    _add_text_args(embed_parser)
    _add_review_args(embed_parser)
    embed_parser.add_argument("--key-file", default=".watermark.key")
    embed_parser.add_argument("--output", help="Write watermarked text to a new UTF-8 file.")

    detect_parser = subparsers.add_parser("detect", help="Detect using only the text and key.")
    _add_text_args(detect_parser)
    detect_parser.add_argument("--key-file", default=".watermark.key")
    detect_parser.add_argument("--threshold", type=float, default=0.8)
    detect_parser.add_argument("--min-evidence", type=int, default=20)

    subparsers.add_parser("demo", help="Run an offline pipeline with a temporary key, without network calls.")
    return parser


def _demo_text() -> str:
    topics = (
        "数据清洗", "文本分类", "检索排序", "知识整理", "实验分析", "程序测试",
        "资源调度", "信息检索", "文档管理", "内容审核", "系统监控", "任务分配",
    )
    return "\n".join(
        f"此外，在{topic}任务中，通常可以采用分阶段方案提高处理效率，因此需要先检查输入质量。"
        for topic in topics
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init-key":
            key = generate_key()
            # O_EXCL avoids accidentally replacing the key needed for old texts.
            descriptor = os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(descriptor, "wb") as target:
                target.write(key)
            _json_print({"key_file": str(Path(args.output)), "bytes": len(key)})
        elif args.command == "embed":
            if args.output and Path(args.output).exists():
                raise FileExistsError("Output file already exists; choose a new filename.")
            marker = Watermarker(_read_key(args.key_file))
            result = marker.embed(_read_text(args), _build_reviewer(args))
            report = asdict(result)
            report["detection"] = asdict(marker.detect(result.text))
            if args.output:
                with Path(args.output).open("x", encoding="utf-8", newline="") as target:
                    target.write(result.text)
                report.pop("text")
                report["output_file"] = str(Path(args.output))
            _json_print(report)
        elif args.command == "detect":
            marker = Watermarker(_read_key(args.key_file))
            _json_print(asdict(marker.detect(_read_text(args), args.threshold, args.min_evidence)))
        else:
            original = _demo_text()
            marker = Watermarker(generate_key())
            result = marker.embed(original)
            excerpt = "\n".join(result.text.splitlines()[2:8])
            _json_print(
                {
                    "mode": "mechanical (no AI semantic review)",
                    "original_text": original,
                    "watermarked_text": result.text,
                    "applied_edits": result.applied_edits,
                    "original_detection": asdict(marker.detect(original)),
                    "watermarked_detection": asdict(marker.detect(result.text)),
                    "excerpt_detection": asdict(marker.detect(excerpt)),
                    "wrong_key_detection": asdict(Watermarker(generate_key()).detect(result.text)),
                }
            )
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
