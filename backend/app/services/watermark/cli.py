"""Command-line entry points; keys stay in files and are not printed."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from app.services.corpus import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    CorpusGenerationConfig,
    DeepSeekCorpusGenerator,
    write_corpus,
)
from .core import Watermarker
from .audit import (
    create_audit_record, sign_audit_record, verify_audit_record,
    verify_audit_signature, write_audit_record,
)
from app.core.sm2 import SM2KeyPair
from .features import (
    ALL_FEATURE_CHANNELS,
    FeatureWatermarker,
    IndependentFeatureWatermarker,
    feature_catalog,
    independent_feature_catalog,
)
from .coverage import coverage_report, load_samples
from app.core.crypto import generate_key
from .reviewer import FluencyModelReviewer, LocalModelReviewer, MechanicalReviewer, Reviewer
from .text_features import extract_text_features
from .lexicon import DOMAINS, lexicon_catalog
from .statistics import format_detection
from .reference import detect_with_reference, format_reference, load_reference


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
    if args.review_cache and args.reviewer != "model-fluency":
        raise ValueError("--review-cache requires --reviewer model-fluency")
    if args.reviewer == "mechanical":
        return MechanicalReviewer()
    if not args.model:
        raise ValueError("--model is required for model review.")
    reviewer_class = FluencyModelReviewer if args.reviewer == "model-fluency" else LocalModelReviewer
    options = {"cache_path": args.review_cache} if args.reviewer == "model-fluency" else {}
    return reviewer_class(
        model=args.model,
        base_url=args.base_url,
        api_key=os.environ.get("WATERMARK_MODEL_API_KEY"),
        timeout=args.timeout,
        **options,
    )


def _add_text_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Text supplied directly (may enter shell history).")
    group.add_argument("--input", help="UTF-8 input file; use - for standard input.")


def _add_review_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--reviewer", choices=("mechanical", "local-model", "model-fluency"), default="mechanical")
    parser.add_argument("--review-cache", type=Path,
                        help="Append/reuse fluency judgments in a JSONL file; stores sentence text.")
    parser.add_argument("--model", help="Name exposed by the local model server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--timeout", type=float, default=30)


def _add_audit_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-name", default="unknown",
                        help="Model identifier stored in the audit record.")
    parser.add_argument("--prompt", help="Optional prompt; only its SM3 digest is stored.")
    parser.add_argument("--audit-output", help="Write an HMAC-SM3 integrity-protected audit JSON file.")
    parser.add_argument("--audit-sm2-private-key",
                        help="Optional 32-byte SM2 private key for a public audit signature.")


def _add_scheme_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scheme",
        choices=("lexical", "features", "feature-channels"),
        default="lexical",
        help=(
            "Watermark scheme; feature-channels gives pinyin, strokes, and "
            "radicals, terminology, and lexical prose separate carrier groups."
        ),
    )
    parser.add_argument("--feature-channel", choices=ALL_FEATURE_CHANNELS, default="joint",
                        help="Feature signature used by --scheme features.")
    parser.add_argument("--lexicon-file", type=Path,
                        help="Explicit experimental lexicon JSON; lexical or feature-channels only.")


def _build_marker(args: argparse.Namespace, key: bytes) -> Watermarker:
    catalog = None
    if args.lexicon_file:
        if args.scheme == "features":
            raise ValueError("Experimental lexicons support lexical and feature-channels only")
        from .catalog import load_experimental_lexicon
        catalog = load_experimental_lexicon(args.lexicon_file)
    if args.scheme == "feature-channels":
        return IndependentFeatureWatermarker(key, lexicon=catalog)
    if args.scheme == "features":
        return FeatureWatermarker(key, args.feature_channel)
    return Watermarker(key, lexicon=catalog)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Basic keyed Chinese text watermark prototype.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    key_parser = subparsers.add_parser("init-key", help="Create a private, random 32-byte key file.")
    key_parser.add_argument("--output", default=".watermark.key")

    sm2_parser = subparsers.add_parser("init-sm2-key", help="Create an SM2 audit signing key pair.")
    sm2_parser.add_argument("--private-output", default=".audit.sm2.key")
    sm2_parser.add_argument("--public-output", default=".audit.sm2.pub")

    embed_parser = subparsers.add_parser("embed", help="Embed a watermark into API output or another text.")
    _add_text_args(embed_parser)
    _add_review_args(embed_parser)
    _add_audit_args(embed_parser)
    _add_scheme_args(embed_parser)
    embed_parser.add_argument("--key-file", default=".watermark.key")
    embed_parser.add_argument("--output", help="Write watermarked text to a new UTF-8 file.")

    detect_parser = subparsers.add_parser("detect", help="Detect using only the text and key.")
    _add_text_args(detect_parser)
    _add_scheme_args(detect_parser)
    detect_parser.add_argument("--key-file", default=".watermark.key")
    detect_parser.add_argument("--threshold", type=float,
                               help="Legacy hit-rate cutoff (default 0.8); incompatible with references.")
    detect_parser.add_argument("--reference-file", type=Path,
                               help="Fit-derived ordinary/watermarked reference JSON; replaces hit-rate cutoff.")
    detect_parser.add_argument("--watermark-prior", type=float,
                               help="Prior probability in reference mode (default 0.5).")
    detect_parser.add_argument("--min-evidence", type=int, default=20)
    detect_parser.add_argument("--format", choices=("json", "text"), default="json",
                               help="JSON result or a readable Chinese score summary.")

    demo_parser = subparsers.add_parser("demo", help="Run an offline pipeline without network calls.")
    _add_scheme_args(demo_parser)
    demo_parser.add_argument("--key-file", help="Reuse a fixed key; otherwise generate a temporary one.")

    catalog_parser = subparsers.add_parser("feature-catalog", help="Inspect public feature data and usable groups.")
    catalog_parser.add_argument(
        "--feature-channel",
        choices=(*ALL_FEATURE_CHANNELS, "independent"),
        default="joint",
    )

    analyze_parser = subparsers.add_parser("analyze", help="Extract descriptive text statistics without embedding.")
    _add_text_args(analyze_parser)

    lexicon_parser = subparsers.add_parser("lexicon-catalog", help="Inspect domain terms and sampling weights.")
    lexicon_parser.add_argument("--domain", choices=DOMAINS)

    coverage_parser = subparsers.add_parser(
        "coverage", help="Report public carrier coverage for a JSONL corpus."
    )
    coverage_parser.add_argument("--input", required=True, help="JSONL corpus with {id, text} rows.")
    coverage_parser.add_argument("--min-evidence", type=int, default=20)

    corpus_parser = subparsers.add_parser(
        "generate-corpus", help="Generate controlled Chinese carrier text with DeepSeek."
    )
    corpus_parser.add_argument("--topic", required=True, help="Topic for the generated text.")
    corpus_parser.add_argument(
        "--group", dest="group_ids", action="append", required=True,
        help="Target expression group, repeat for multiple groups (for example --group g01).",
    )
    corpus_parser.add_argument("--output", required=True, help="Output JSONL corpus file.")
    corpus_parser.add_argument(
        "--manifest-output", help="Metadata manifest; defaults to [output].manifest.json."
    )
    corpus_parser.add_argument("--count", type=int, default=1)
    corpus_parser.add_argument("--min-chars", type=int, default=300)
    corpus_parser.add_argument("--max-chars", type=int, default=800)
    corpus_parser.add_argument("--style", default="中文技术说明文")
    corpus_parser.add_argument("--temperature", type=float, default=0.7)
    corpus_parser.add_argument("--max-attempts", type=int, default=3)
    corpus_parser.add_argument("--seed", type=int)
    corpus_parser.add_argument(
        "--min-evidence", type=int, default=20,
        help="Minimum aggregate watermark evidence required in each generated sample.",
    )
    corpus_parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))
    corpus_parser.add_argument(
        "--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
    )
    corpus_parser.add_argument("--timeout", type=float, default=60)

    audit_parser = subparsers.add_parser("verify-audit", help="Verify an audit JSON record.")
    audit_parser.add_argument("--input", required=True, help="Audit JSON file.")
    audit_parser.add_argument("--key-file", required=True, help="Watermark key used for the audit MAC.")
    audit_parser.add_argument("--public-key-file", help="Optional 64-byte SM2 public key.")
    return parser


def _demo_text() -> str:
    topics = (
        "数据清洗", "文本分类", "检索排序", "知识整理", "实验分析", "程序测试",
        "资源调度", "信息检索", "文档管理", "内容审核", "系统监控", "任务分配",
    )
    return "\n".join(
        f"此外，{topic}通常采用{topic}方案提高{topic}的处理效率，因此需要检查输入质量。"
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
        elif args.command == "init-sm2-key":
            private_path, public_path = Path(args.private_output), Path(args.public_output)
            if private_path.exists() or public_path.exists():
                raise FileExistsError("An SM2 key output file already exists; choose new filenames.")
            pair = SM2KeyPair.generate()
            descriptor = os.open(private_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(descriptor, "wb") as target:
                target.write(pair.private_key)
            try:
                descriptor = os.open(public_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                with os.fdopen(descriptor, "wb") as target:
                    target.write(pair.public_key)
            except Exception:
                private_path.unlink(missing_ok=True)
                raise
            _json_print({"private_key_file": str(private_path), "public_key_file": str(public_path)})
        elif args.command == "embed":
            if args.output and Path(args.output).exists():
                raise FileExistsError("Output file already exists; choose a new filename.")
            key = _read_key(args.key_file)
            marker = _build_marker(args, key)
            input_text = _read_text(args)
            reviewer = _build_reviewer(args)
            if args.review_cache and args.output and args.review_cache.resolve() == Path(args.output).resolve():
                raise ValueError("Review cache and text output must use different paths")
            result = marker.embed(input_text, reviewer)
            report = asdict(result)
            if isinstance(reviewer, FluencyModelReviewer):
                report["review_summary"] = {
                    "policy": reviewer.name, "decisions": len(reviewer.decisions),
                    "accepted": sum(row["acceptable"] for row in reviewer.decisions),
                    "rejected": sum(not row["acceptable"] for row in reviewer.decisions),
                    "cache_hits": sum(row["cache_hit"] for row in reviewer.decisions),
                    "cache_file": str(args.review_cache) if args.review_cache else None,
                }
            if isinstance(marker, IndependentFeatureWatermarker):
                report["channel_edits"] = marker.channel_edit_counts(result)
            detection = marker.detect(result.text)
            report["detection"] = asdict(detection)
            audit = create_audit_record(
                input_text, result, detection, key,
                model_name=args.model_name, prompt=args.prompt,
            )
            if args.audit_sm2_private_key:
                audit = sign_audit_record(audit, Path(args.audit_sm2_private_key).read_bytes())
            report["audit"] = audit.as_dict()
            if args.audit_output:
                write_audit_record(audit, args.audit_output)
                report["audit_output"] = str(Path(args.audit_output))
            if args.output:
                with Path(args.output).open("x", encoding="utf-8", newline="") as target:
                    target.write(result.text)
                report.pop("text")
                report["output_file"] = str(Path(args.output))
            _json_print(report)
        elif args.command == "detect":
            marker = _build_marker(args, _read_key(args.key_file))
            if args.reference_file:
                if args.threshold is not None:
                    raise ValueError("--threshold cannot be combined with --reference-file")
                report = detect_with_reference(marker, _read_text(args), load_reference(args.reference_file),
                    watermark_prior=args.watermark_prior if args.watermark_prior is not None else 0.5,
                    min_evidence=args.min_evidence)
                if args.format == "text":
                    print(format_reference(report))
                else:
                    _json_print(report)
            else:
                if args.watermark_prior is not None:
                    raise ValueError("--watermark-prior requires --reference-file")
                detection = marker.detect(_read_text(args),
                    args.threshold if args.threshold is not None else 0.8, args.min_evidence)
                if args.format == "text":
                    print(format_detection(detection))
                else:
                    _json_print(asdict(detection))
        elif args.command == "feature-catalog":
            catalog = (
                independent_feature_catalog()
                if args.feature_channel == "independent"
                else feature_catalog(args.feature_channel)
            )
            _json_print(catalog)
        elif args.command == "lexicon-catalog":
            _json_print(lexicon_catalog(args.domain))
        elif args.command == "analyze":
            _json_print(extract_text_features(_read_text(args)).as_dict())
        elif args.command == "coverage":
            report = coverage_report(load_samples(args.input), args.min_evidence)
            report["input"] = str(Path(args.input))
            _json_print(report)
        elif args.command == "generate-corpus":
            api_key = os.environ.get("DEEPSEEK_API_KEY")
            if not api_key:
                raise ValueError("DEEPSEEK_API_KEY must be set for generate-corpus")
            config = CorpusGenerationConfig(
                topic=args.topic,
                group_ids=tuple(args.group_ids),
                count=args.count,
                min_chars=args.min_chars,
                max_chars=args.max_chars,
                style=args.style,
                temperature=args.temperature,
                max_attempts=args.max_attempts,
                seed=args.seed,
                min_evidence=args.min_evidence,
            )
            generator = DeepSeekCorpusGenerator(
                api_key=api_key,
                model=args.model,
                base_url=args.base_url,
                timeout=args.timeout,
            )
            samples = generator.generate(config)
            manifest_path = args.manifest_output or str(
                Path(args.output).with_suffix(".manifest.json")
            )
            write_corpus(samples, args.output, manifest_path, config, args.base_url)
            _json_print(
                {
                    "output": str(Path(args.output)),
                    "manifest": str(Path(manifest_path)),
                    "samples": len(samples),
                    "model": args.model,
                    "target_groups": list(config.group_ids),
                }
            )
        elif args.command == "verify-audit":
            with Path(args.input).open(encoding="utf-8") as source:
                audit = json.load(source)
            key = _read_key(args.key_file)
            report = {"integrity_valid": verify_audit_record(audit, key)}
            if args.public_key_file:
                report["signature_valid"] = verify_audit_signature(
                    audit, Path(args.public_key_file).read_bytes()
                )
            _json_print(report)
        else:
            original = _demo_text()
            marker = _build_marker(args, _read_key(args.key_file) if args.key_file else generate_key())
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
                    "wrong_key_detection": asdict(_build_marker(args, generate_key()).detect(result.text)),
                }
            )
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
