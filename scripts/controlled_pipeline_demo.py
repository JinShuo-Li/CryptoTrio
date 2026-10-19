"""Run the controlled-corpus-to-watermark demonstration end to end.

Run from the repository root. The normal mode calls DeepSeek; ``--offline``
uses a deterministic local fixture so the rest of the pipeline can be shown
without spending API credits or configuring a key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.core.crypto import generate_key  # noqa: E402
from app.services.corpus import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    CorpusGenerationConfig,
    DeepSeekCorpusGenerator,
    GeneratedSample,
    write_corpus,
)
from app.services.watermark.coverage import coverage_report, load_samples  # noqa: E402
from app.services.watermark.features import (  # noqa: E402
    IndependentFeatureWatermarker, INDEPENDENT_FEATURE_CHANNELS,
)
from app.services.watermark.lexicon import DOMAINS, GROUPS, lexicon_catalog  # noqa: E402
from app.services.corpus.generator import _group_evidence_counts  # noqa: E402
from app.services.watermark.reviewer import LocalModelReviewer, MechanicalReviewer  # noqa: E402


def _group_map() -> dict[str, tuple[str, str]]:
    return {group.group_id: group.alternatives for group in GROUPS}


def _parse_groups(value: str) -> tuple[str, ...]:
    groups = tuple(item.strip() for item in value.split(",") if item.strip())
    known = _group_map()
    if not groups:
        raise ValueError("at least one group is required")
    unknown = sorted(set(groups) - set(known))
    if unknown:
        raise ValueError("unknown expression group(s): " + ", ".join(unknown))
    unsupported = sorted(
        group_id for group_id in groups
        if IndependentFeatureWatermarker.channel_for_group(group_id) is None
    )
    if unsupported:
        raise ValueError(
            "groups are not independent feature carriers: " + ", ".join(unsupported)
        )
    if len(set(groups)) != len(groups):
        raise ValueError("groups must be unique")
    return groups


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _offline_samples(config: CorpusGenerationConfig) -> list[GeneratedSample]:
    """Build readable local samples that satisfy exactly the same constraints."""

    alternatives = _group_map()
    groups = {group.group_id: group for group in GROUPS}
    samples: list[GeneratedSample] = []
    for index in range(1, config.count + 1):
        filler = (
            f"围绕{config.topic}，实验先整理输入数据，再比较不同访问路径的结果。"
            "系统会记录关键参数、异常情况和评估指标，以便复核实验结论。"
        )
        text = ""
        counts = {}
        for round_number in range(1, config.min_evidence * 10 + 1):
            for group_id in config.group_ids:
                enough_total = sum(counts.get(item, 0) for item in config.group_ids) >= config.min_evidence
                if enough_total and counts.get(group_id, 0):
                    continue
                group = groups[group_id]
                cue = group.context_cues[0] if group.context_cues else "流程"
                text += (
                    f"系统在第{index}项{cue}实验的第{round_number}轮中，"
                    f"讨论{group.alternatives[0]}的具体实施方式。"
                )
                counts = _group_evidence_counts(text)
            if (sum(counts.get(group_id, 0) for group_id in config.group_ids) >= config.min_evidence
                    and all(counts.get(group_id, 0) for group_id in config.group_ids)):
                break
        else:
            raise ValueError("offline fixture could not satisfy carrier constraints")
        while len(text) < config.min_chars:
            text += filler
        if len(text) > config.max_chars:
            raise ValueError(
                f"offline sample cannot fit [{config.min_chars}, {config.max_chars}] characters"
            )
        prompt = f"offline fixture {index}: {config.topic}"
        samples.append(
            GeneratedSample(
                sample_id=f"offline-{index:04d}",
                text=text,
                topic=config.topic,
                target_groups=config.group_ids,
                target_expressions=tuple(
                    word for group_id in config.group_ids for word in alternatives[group_id]
                ),
                model="offline-fixture",
                prompt_sha256=_sha256(prompt),
                response_sha256=_sha256(text),
                generated_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                attempts=1,
            )
        )
    return samples


def _default_output_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return ROOT / "outputs" / f"controlled-demo-{stamp}"


def _write_key(path: Path) -> bytes:
    key = generate_key()
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(key)
    return key


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the complete controlled watermark pipeline.")
    parser.add_argument("--topic", default="企业数据访问控制")
    parser.add_argument(
        "--groups", help="Comma-separated carrier groups; overrides domain defaults.",
    )
    parser.add_argument("--domain", choices=DOMAINS, default="general")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--min-chars", type=int, default=300)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--style", default="中文技术说明文")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))
    parser.add_argument("--base-url", default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--min-evidence", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--reviewer", choices=("mechanical", "local-model"), default="mechanical")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--offline", action="store_true", help="Use a deterministic local fixture instead of DeepSeek.")
    return parser


def run_pipeline(args: argparse.Namespace) -> dict[str, object]:
    default_groups = ["g01", "g03", "g04", "g06", "g22", "g24"]
    if args.domain != "general":
        default_groups.extend(group.group_id for group in GROUPS if group.domain == args.domain)
    group_ids = _parse_groups(args.groups or ",".join(default_groups))
    config = CorpusGenerationConfig(
        topic=args.topic,
        group_ids=group_ids,
        count=args.count,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        style=args.style,
        temperature=args.temperature,
        max_attempts=args.max_attempts,
        seed=args.seed,
        min_evidence=args.min_evidence,
    )
    output_dir = args.output_dir or _default_output_dir()
    output_dir = output_dir if output_dir.is_absolute() else ROOT / output_dir
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    output_dir.mkdir(parents=True)

    print("[1/5] 生成受控语料")
    if args.offline:
        samples = _offline_samples(config)
        generator_name = "offline-fixture"
        print("      使用本地固定样本，没有调用外部 API")
    else:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY must be set, or use --offline")
        samples = DeepSeekCorpusGenerator(
            api_key=api_key,
            model=args.model,
            base_url=args.base_url,
            timeout=args.timeout,
        ).generate(config)
        generator_name = "deepseek-chat-completions"
        print(f"      使用模型：{args.model}")

    corpus_path = output_dir / "corpus.jsonl"
    manifest_path = output_dir / "corpus.manifest.json"
    write_corpus(
        samples,
        corpus_path,
        manifest_path,
        config,
        "offline://fixture" if args.offline else args.base_url,
        generator_name,
    )
    print(f"      已生成 {len(samples)} 篇，保存到 {corpus_path}")

    print("[2/5] 检查载体覆盖率")
    coverage = coverage_report(load_samples(corpus_path), args.min_evidence)
    (output_dir / "coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        "      " + "/".join(INDEPENDENT_FEATURE_CHANNELS) + " 总证据数："
        + "/".join(str(coverage["channels"][channel]["total_evidence_count"])
                   for channel in INDEPENDENT_FEATURE_CHANNELS)
    )

    print("[3/5] 创建水印密钥")
    key_path = output_dir / "watermark.key"
    key = _write_key(key_path)
    print(f"      密钥保存到 {key_path}（不会打印密钥内容）")

    print("[4/5] 嵌入水印")
    marker = IndependentFeatureWatermarker(key)
    if args.reviewer == "local-model":
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY must be set for local-model review")
        reviewer = LocalModelReviewer(args.model, args.base_url, api_key, args.timeout)
    else:
        reviewer = MechanicalReviewer()
    detection_reports: list[dict[str, object]] = []
    for sample in samples:
        source_path = output_dir / f"{sample.sample_id}.source.txt"
        watermarked_path = output_dir / f"{sample.sample_id}.watermarked.txt"
        report_path = output_dir / f"{sample.sample_id}.report.json"
        source_path.write_text(sample.text, encoding="utf-8")
        result = marker.embed(sample.text, reviewer)
        watermarked_path.write_text(result.text, encoding="utf-8")
        detection = marker.detect(result.text, args.threshold, args.min_evidence)
        report = {
            "sample_id": sample.sample_id,
            "reviewer": reviewer.name,
            "applied_edits": result.applied_edits,
            "review_errors": result.review_errors,
            "channel_edits": marker.channel_edit_counts(result),
            "detection": asdict(detection),
            "source_file": str(source_path),
            "watermarked_file": str(watermarked_path),
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        detection_reports.append(report)
    print(f"      已处理 {len(detection_reports)} 篇文本")

    print("[5/5] 汇总检测结果")
    supported = sum(
        report["detection"]["verdict"] == "watermark_supported"
        for report in detection_reports
    )
    summary = {
        "topic": config.topic,
        "domain": args.domain,
        "groups": list(config.group_ids),
        "lexicon": lexicon_catalog(),
        "offline": args.offline,
        "reviewer": reviewer.name,
        "samples": len(samples),
        "watermark_supported": supported,
        "output_dir": str(output_dir),
        "corpus": str(corpus_path),
        "manifest": str(manifest_path),
        "coverage": str(output_dir / "coverage.json"),
        "reports": [report["sample_id"] for report in detection_reports],
    }
    summary_path = output_dir / "pipeline-report.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"      {supported}/{len(samples)} 篇检测为 watermark_supported")
    print(f"      完整报告：{summary_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        run_pipeline(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
