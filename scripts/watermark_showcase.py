"""Display a prompt, source article, watermarked article, and detection scores.

The default mode reuses one article from the local natural-corpus pilot, so it
does not call an API. Use ``--generate`` to request a fresh article from the
DeepSeek-compatible endpoint described by the selected plan.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.crypto import generate_key  # noqa: E402
from app.services.corpus.generator import DeepSeekCorpusGenerator  # noqa: E402
from app.services.watermark.core import Watermarker  # noqa: E402
from app.services.watermark.features import (  # noqa: E402
    ALL_FEATURE_CHANNELS,
    FeatureWatermarker,
    IndependentFeatureWatermarker,
)


DEFAULT_PLAN = ROOT / "outputs" / "cryptography-pilot-concept-v2" / "plan.json"
DEFAULT_ARTICLE_ID = "crypto-04"


def _load_plan_article(plan_path: Path, article_id: str) -> tuple[dict, dict]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    article = next((item for item in plan.get("articles", []) if item.get("id") == article_id), None)
    if article is None:
        raise ValueError(f"article ID not found in plan: {article_id}")
    return plan, article


def _load_source_from_plan(plan_path: Path, article_id: str) -> tuple[str, str, dict, dict]:
    plan, article = _load_plan_article(plan_path, article_id)
    record_path = plan_path.parent / "records" / f"{article_id}.json"
    if not record_path.is_file():
        return article["prompt"], "", plan, article
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("id") != article_id or not record.get("text"):
        raise ValueError(f"invalid source record: {record_path}")
    return article["prompt"], record["text"], plan, article


def _read_prompt_and_text(args: argparse.Namespace) -> tuple[str, str, dict, dict]:
    if args.input:
        text = Path(args.input).read_text(encoding="utf-8")
        prompt = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt
        if not prompt:
            raise ValueError("--prompt or --prompt-file is required with --input")
        return prompt, text, {}, {}

    if not args.plan.is_file():
        raise FileNotFoundError(
            f"plan is missing: {args.plan}; run scripts/cryptography_corpus.py plan first"
        )
    prompt, text, plan, article = _load_source_from_plan(args.plan, args.article_id)
    if args.generate:
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is required with --generate")
        client = DeepSeekCorpusGenerator(
            api_key=api_key,
            model=plan["model"],
            base_url=plan["base_url"],
            timeout=args.timeout,
        )
        text = client.request_text(
            prompt,
            max_chars=plan.get("max_chars", 1600),
            temperature=plan.get("temperature", 0.8),
            seed=plan.get("seed"),
            system_prompt=plan.get("system_prompt", "你是中文技术文案生成器。"),
        )
    elif not text:
        record_path = args.plan.parent / "records" / f"{args.article_id}.json"
        raise FileNotFoundError(
            f"source record is missing: {record_path}; use --generate or --input"
        )
    return prompt, text, plan, article


def _build_marker(scheme: str, key: bytes, feature_channel: str):
    if scheme == "feature-channels":
        return IndependentFeatureWatermarker(key)
    if scheme == "features":
        return FeatureWatermarker(key, feature_channel)
    return Watermarker(key)


def _confidence(result) -> str:
    value = result.hit_rate
    if value is None:
        return "无（没有可用证据）"
    return f"{value:.2%}（原型命中率，未校准）"


def _print_detection(label: str, result) -> None:
    print(f"\n[{label}检测]")
    print(f"判定：{result.verdict}")
    print(f"检测置信程度：{_confidence(result)}")
    print(f"命中数/证据数：{result.hits}/{result.evidence_count}")
    print(f"候选出现数：{result.candidate_occurrences}")
    print(f"阈值：{result.threshold:.2%}；最低证据数：{result.min_evidence}")
    if hasattr(result, "null_model_p_value"):
        print(f"公平随机模型 p 值：{result.null_model_p_value:.6g}")
    if hasattr(result, "channels"):
        print("通道明细：")
        for channel, channel_result in result.channels.items():
            print(
                f"  - {channel}: {channel_result.verdict}, "
                f"{_confidence(channel_result)}, "
                f"{channel_result.hits}/{channel_result.evidence_count}"
            )


def _write_outputs(directory: Path, prompt: str, original: str, watermarked: str, report: dict) -> None:
    directory.mkdir(parents=False, exist_ok=False)
    (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
    (directory / "original.txt").write_text(original, encoding="utf-8")
    (directory / "watermarked.txt").write_text(watermarked, encoding="utf-8")
    (directory / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", help="UTF-8 original article; use with --prompt or --prompt-file.")
    source.add_argument("--plan", type=Path, default=DEFAULT_PLAN,
                        help="Natural-corpus plan containing the prompt and article record.")
    parser.add_argument("--article-id", default=DEFAULT_ARTICLE_ID)
    parser.add_argument("--prompt", help="Prompt text when --input is used.")
    parser.add_argument("--prompt-file", type=Path, help="Prompt file when --input is used.")
    parser.add_argument("--generate", action="store_true",
                        help="Request a fresh article from the plan's API; otherwise reuse its record.")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--scheme", choices=("lexical", "features", "feature-channels"),
                        default="feature-channels")
    parser.add_argument("--feature-channel", choices=ALL_FEATURE_CHANNELS, default="joint")
    parser.add_argument("--key-file", type=Path,
                        help="32-byte watermark key; omitted means a temporary in-memory key.")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--min-evidence", type=int, default=20,
                        help="Detection evidence floor; 20 is the project default.")
    parser.add_argument("--save-dir", type=Path,
                        help="Write prompt, both texts, and report to a new directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.input and args.generate:
            raise ValueError("--generate requires --plan, not --input")
        prompt, original, plan, article = _read_prompt_and_text(args)
        key = args.key_file.read_bytes() if args.key_file else generate_key()
        marker = _build_marker(args.scheme, key, args.feature_channel)
        result = marker.embed(original)
        original_detection = marker.detect(original, args.threshold, args.min_evidence)
        watermarked_detection = marker.detect(result.text, args.threshold, args.min_evidence)

        print("=" * 72)
        print("水印展示：密码学科普文章")
        print("=" * 72)
        if article:
            print(f"文章：{article.get('id')}｜{article.get('title')}")
        print(f"方案：{args.scheme}；词库版本：{result.lexicon_version}")
        print("\n[输入 Prompt]\n" + prompt)
        print("\n[原文章]\n" + original)
        print("\n[修改后的文章]\n" + result.text)
        print(f"\n[嵌入统计]\n候选出现数：{result.candidate_occurrences}；提出修改：{result.proposed_edits}；实际修改：{result.applied_edits}；跳过：{result.skipped_edits}")
        _print_detection("原文章", original_detection)
        _print_detection("修改后文章", watermarked_detection)

        report = {
            "article_id": article.get("id") if article else None,
            "scheme": args.scheme,
            "threshold": args.threshold,
            "min_evidence": args.min_evidence,
            "prompt": prompt,
            "original_text": original,
            "watermarked_text": result.text,
            "embed": asdict(result),
            "original_detection": asdict(original_detection),
            "watermarked_detection": asdict(watermarked_detection),
        }
        if args.save_dir:
            _write_outputs(args.save_dir, prompt, original, result.text, report)
            print(f"\n展示文件已写入：{args.save_dir}")
        return 0
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
