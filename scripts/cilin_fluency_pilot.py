"""Compare broad mechanical embedding with permissive per-position fluency review."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from cilin_expand import ROOT, read_jsonl
from cilin_inventory import sm3, write_json, write_jsonl
from cryptography_corpus import load_api_environment
from app.services.corpus.generator import DEFAULT_BASE_URL, DEFAULT_MODEL
from app.services.watermark.catalog import load_experimental_lexicon
from app.services.watermark.features import IndependentFeatureWatermarker
from app.services.watermark.reviewer import FLUENCY_REVIEW_VERSION, FluencyModelReviewer
from app.services.watermark.statistics import CONFIDENCE_LABELS


def run(args):
    load_api_environment(ROOT / ".env")
    articles = [row for row in read_jsonl(args.corpus) if row["length_band"] == args.length_band]
    if not articles:
        raise ValueError("No articles available for length band: " + args.length_band)
    catalog = load_experimental_lexicon(args.lexicon)
    model = os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
    base_url = os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL
    manifest = {"policy": FLUENCY_REVIEW_VERSION, "model": model, "base_url": base_url,
        "corpus_file_sm3": sm3(args.corpus.read_bytes()), "lexicon_file_sm3": sm3(args.lexicon.read_bytes()),
        "article_ids": [row["id"] for row in articles], "length_band": args.length_band, "trial": 0,
        "public_key_derivation": "SM3(public-cilin-cross-domain-key-v1:0)",
        "threshold": 0.8, "min_evidence": 20,
        "code_sm3": {str(p.relative_to(ROOT)): sm3(p.read_bytes()) for p in (
            Path(__file__), ROOT / "backend/app/services/watermark/reviewer.py",
            ROOT / "backend/app/services/watermark/core.py", ROOT / "backend/app/services/watermark/features.py",
            ROOT / "backend/app/services/watermark/lexicon.py", ROOT / "backend/app/services/watermark/catalog.py",
            ROOT / "backend/app/services/watermark/statistics.py")}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Pilot configuration changed; choose a new output directory")
    else:
        write_json(manifest_path, manifest)
    key = bytes.fromhex(sm3(b"public-cilin-cross-domain-key-v1:0"))
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is missing")

    def process(article):
        record_path = args.output_dir / (article["id"] + ".json")
        if record_path.exists():
            return json.loads(record_path.read_text())
        reviewer = FluencyModelReviewer(model=model, base_url=base_url, api_key=api_key,
            timeout=args.timeout, cache_path=args.output_dir / "cache" / (article["id"] + ".jsonl"))
        marker = IndependentFeatureWatermarker(key, lexicon=catalog)
        mechanical = marker.embed(article["text"])
        reviewed = marker.embed(article["text"], reviewer)
        record = {"article": article["id"], "domain": article["domain"], "original": article["text"],
            "plain_detection": asdict(marker.detect(article["text"])),
            "mechanical": asdict(mechanical), "mechanical_detection": asdict(marker.detect(mechanical.text)),
            "reviewed": asdict(reviewed), "reviewed_detection": asdict(marker.detect(reviewed.text)),
            "decisions": reviewer.decisions}
        with record_path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
        return record

    records = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(process, row): row["id"] for row in articles}
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            decisions = record["decisions"]
            rejected = sum(not row["acceptable"] for row in decisions)
            print(f"{record['article']}: {len(decisions)} decisions, {rejected} rejected; "
                f"detection={record['reviewed_detection']['verdict']}; "
                f"Z={record['reviewed_detection']['confidence']['z_score']:.3f}", flush=True)
    records.sort(key=lambda row: row["article"])
    write_jsonl(args.output_dir / "trial_records.jsonl", records)
    decisions = [row for record in records for row in record["decisions"]]
    summary = {"articles": len(records), "key_trials": 1, "decisions": len(decisions),
        "accepted": sum(row["acceptable"] for row in decisions),
        "rejected": sum(not row["acceptable"] for row in decisions),
        "cache_hits": sum(row["cache_hit"] for row in decisions),
        "mechanical_edits": sum(row["mechanical"]["applied_edits"] for row in records),
        "reviewed_edits": sum(row["reviewed"]["applied_edits"] for row in records),
        "mechanical_detected": sum(row["mechanical_detection"]["verdict"] == "watermark_supported" for row in records),
        "reviewed_detected": sum(row["reviewed_detection"]["verdict"] == "watermark_supported" for row in records),
        "plain_positives": sum(row["plain_detection"]["verdict"] == "watermark_supported" for row in records),
        "review_errors": sum(len(row["reviewed"]["review_errors"]) for row in records),
        "calibrated": False}
    summary["length_band"] = args.length_band
    summary["rejection_rate"] = summary["rejected"] / len(decisions) if decisions else None
    summary["canonical_rejections"] = sum(error["reason"] == "Canonical anchor changed; edits skipped."
        for row in records for error in row["reviewed"]["review_errors"])
    summary["request_error_sentence_batches"] = summary["review_errors"] - summary["canonical_rejections"]
    for profile in ("plain", "mechanical", "reviewed"):
        detections = [row[profile + "_detection"] for row in records]
        count = sum(row["evidence_count"] for row in detections)
        summary[profile + "_pooled_hit_rate"] = sum(row["hits"] for row in detections) / count if count else None
        summary[profile + "_mean_evidence"] = count / len(records)
        z_scores = [row["confidence"]["z_score"] for row in detections if row["confidence"]["z_score"] is not None]
        summary[profile + "_mean_z"] = sum(z_scores) / len(z_scores) if z_scores else None
    summary["reviewed_p_value_range"] = [min(row["reviewed_detection"]["confidence"]["p_value"] for row in records),
        max(row["reviewed_detection"]["confidence"]["p_value"] for row in records)]
    write_json(args.output_dir / "summary.json", summary)
    length_label = {"short": "短", "medium": "中等长度", "long": "长"}[args.length_band]
    lines = ["# 大词表与宽松通顺度审核", "", f"词表{len(catalog.GROUPS):,}组，{len(records)}篇{length_label}文章，固定一个公开实验密钥。",
        "每次请求只审核当前句子的一个指定位置；程序提供替换后句子。只要求基本通顺，允许语气、程度及近义差别。",
        "不要求严格语义等价，不进行事实核查。检测仍使用原规则：命中率0.8，至少20条证据。", "",
        f"共返回{summary['decisions']}项有效判断：通过{summary['accepted']}项，拒绝{summary['rejected']}项。",
        f"机械替换检出{summary['mechanical_detected']}/{len(records)}，审核后检出{summary['reviewed_detected']}/{len(records)}。",
        f"实际修改从{summary['mechanical_edits']}处变为{summary['reviewed_edits']}处，审核或锚点错误共{summary['review_errors']}次。",
        "通过数不等于最终应用数，句子级同步检查或请求错误可能导致整句修改跳过。", "",
        "| 领域 | 有效判断 | 拒绝数 | 机械命中率 | 审核后命中率 | 审核后证据 | 审核后结论 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for record in records:
        before, after = record["mechanical_detection"], record["reviewed_detection"]
        lines.append(f"| {record['domain']} | {len(record['decisions'])} | "
            f"{sum(not row['acceptable'] for row in record['decisions'])} | {before['hit_rate']:.1%} | "
            f"{after['hit_rate']:.1%} | {after['evidence_count']} | {after['verdict']} |")
    lines += ["", "## 统计证据强度", "", "| 领域 | 原文Z | 机械替换Z | 审核后Z | 审核后p值 | 审核后证据强度 |",
        "| --- | ---: | ---: | ---: | ---: | --- |"]
    for record in records:
        before = record["mechanical_detection"]["confidence"]
        after = record["reviewed_detection"]["confidence"]
        plain = record["plain_detection"]["confidence"]
        lines.append(f"| {record['domain']} | {plain['z_score']:.3f} | {before['z_score']:.3f} | "
            f"{after['z_score']:.3f} | {after['p_value']:.6g} | {CONFIDENCE_LABELS[after['level']]} |")
    lines += ["", "统计量基于独立公平随机位假设，未经真实原文校准，不表示AI或来源概率。", ""]
    lines += ["", "## 逐处审核记录", "", "这是一轮小样本流程验证，模型判断不是人工标注，不能据此声称语义正确率。",
        "审核只发生在嵌入阶段，检测仍统计被拒绝的位置，因此命中率可能下降。本次不重新调整阈值。", ""]
    for record in records:
        lines += [f"### {record['domain']} · {record['article']}", "", "#### 原文", "", record["original"], "",
            "#### 审核后的水印文本", "", record["reviewed"]["text"], "",
            "| 原表达 | 指定替换 | 审核 | 当前句子 |", "| --- | --- | --- | --- |"]
        for row in record["decisions"]:
            sentence = row["sentence"].replace("\n", " ").replace("|", "／")
            lines.append(f"| {row['source']} | {row['target']} | {'通过' if row['acceptable'] else '拒绝'} | {sentence} |")
        lines.append("")
    (args.output_dir / "审核实验报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "outputs/cilin-cross-domain-v1/corpus.jsonl")
    parser.add_argument("--lexicon", type=Path, default=ROOT / "outputs/cilin-broad-v1/broad.lexicon.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--length-band", choices=("short", "medium", "long"), default="short")
    parser.add_argument("--timeout", type=float, default=60)
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
