"""Recount two fluency pilots without model calls or threshold changes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from cilin_expand import ROOT, read_jsonl
from cilin_inventory import sm3, write_csv, write_json
from app.services.watermark.statistics import CONFIDENCE_LABELS, detection_confidence


def load_run(path):
    manifest = json.loads((path / "manifest.json").read_text())
    records = read_jsonl(path / "trial_records.jsonl")
    if {r["article"] for r in records} != set(manifest["article_ids"]) or len(records) != len(manifest["article_ids"]):
        raise ValueError("Incomplete or duplicate pilot records: " + str(path))
    for record in records:
        for field in ("plain_detection", "mechanical_detection", "reviewed_detection"):
            result = record[field]
            result["confidence"] = asdict(detection_confidence(result["hits"], result["evidence_count"], result["min_evidence"]))
    return manifest, records


def summarize(records):
    decisions = [d for r in records for d in r["decisions"]]
    result = {"articles": len(records), "decisions": len(decisions),
        "rejected": sum(not d["acceptable"] for d in decisions),
        "plain_positive": sum(r["plain_detection"]["verdict"] == "watermark_supported" for r in records),
        "review_errors": sum(len(r["reviewed"]["review_errors"]) for r in records)}
    result["rejection_rate"] = result["rejected"] / len(decisions) if decisions else None
    for stage in ("mechanical", "reviewed"):
        detections = [r[stage + "_detection"] for r in records]
        n = sum(d["evidence_count"] for d in detections)
        result[stage] = {"detected": sum(d["verdict"] == "watermark_supported" for d in detections),
            "hits": sum(d["hits"] for d in detections), "evidence": n,
            "pooled_hit_rate": sum(d["hits"] for d in detections) / n if n else None,
            "mean_z": sum(d["confidence"]["z_score"] for d in detections) / len(detections),
            "edits": sum(r[stage]["applied_edits"] for r in records)}
    result["reviewed_p_value_range"] = [min(r["reviewed_detection"]["confidence"]["p_value"] for r in records),
        max(r["reviewed_detection"]["confidence"]["p_value"] for r in records)]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-run", type=Path, default=ROOT / "outputs/cilin-fluency-pilot-v2")
    parser.add_argument("--new-run", type=Path, default=ROOT / "outputs/cilin-fluency-medium-v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    previous_manifest, previous = load_run(args.previous_run)
    new_manifest, current = load_run(args.new_run)
    for key in ("policy", "model", "base_url", "lexicon_file_sm3", "public_key_derivation", "threshold", "min_evidence"):
        if previous_manifest[key] != new_manifest[key]:
            raise ValueError("Pilot conditions differ: " + key)
    summaries = {"previous_short": summarize(previous), "new_medium": summarize(current),
        "combined": summarize(previous + current)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "comparison.json", summaries)
    rows = []
    for batch, records in (("前轮短文", previous), ("新增中等文章", current)):
        for r in records:
            before, after = r["mechanical_detection"], r["reviewed_detection"]
            rejected = sum(not d["acceptable"] for d in r["decisions"])
            rows.append({"批次": batch, "文章": r["article"], "领域": r["domain"], "字符数": len(r["original"]),
                "有效审核": len(r["decisions"]), "拒绝数": rejected,
                "拒绝比例": rejected / len(r["decisions"]) if r["decisions"] else None,
                "机械修改数": r["mechanical"]["applied_edits"], "审核后修改数": r["reviewed"]["applied_edits"],
                "机械命中率": before["hit_rate"], "审核后命中率": after["hit_rate"],
                "机械Z": before["confidence"]["z_score"], "审核后Z": after["confidence"]["z_score"],
                "审核后p": after["confidence"]["p_value"], "审核后证据": after["evidence_count"],
                "审核后强度": CONFIDENCE_LABELS[after["confidence"]["level"]], "审核后判定": after["verdict"]})
    write_csv(args.output_dir / "逐篇数据.csv", rows, tuple(rows[0]))
    lines = ["# 宽松审核追加实验对照", "", "固定18,521组词表、同一宽松通顺度提示词、同一模型名称和同一个公开实验密钥。",
        "本次新增六类各一篇中等长度文章，与前轮六篇短文并列。未重新生成文章、未修改检测阈值。",
        "每次只审核当前句子的一个指定位置，不要求严格语义等价。", "",
        "## 汇总", "", "| 批次 | 文章 | 审核数 | 拒绝比例 | 修改数：机械→审核 | 检出：机械→审核 | 合并命中率：机械→审核 | 平均Z：机械→审核 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in (("previous_short", "前轮短文"), ("new_medium", "新增中等文章"), ("combined", "合计")):
        s = summaries[key]
        before, after = s["mechanical"], s["reviewed"]
        lines.append(f"| {label} | {s['articles']} | {s['decisions']} | {s['rejection_rate']:.1%} | "
            f"{before['edits']}→{after['edits']} | {before['detected']}/{s['articles']}→{after['detected']}/{s['articles']} | "
            f"{before['pooled_hit_rate']:.2%}→{after['pooled_hit_rate']:.2%} | {before['mean_z']:.2f}→{after['mean_z']:.2f} |")
    lines += ["", "合并命中率 = 所有文章的命中总数 / 证据总数；平均Z只是逐篇Z分数的算术平均，不是合并检验。",
        "原规则检出要求命中率至少80%、证据至少20条。Z和p值用于描述连续信号强弱，尚未校准。", "",
        "## 新增六篇的影响", "", "| 领域 | 字符数 | 拒绝比例 | 命中率：机械→审核 | Z：机械→审核 | 审核后p值 | 证据强度 | 原规则检出 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
    for r in rows:
        if r["批次"] != "新增中等文章":
            continue
        lines.append(f"| {r['领域']} | {r['字符数']} | {r['拒绝比例']:.1%} | {r['机械命中率']:.2%}→{r['审核后命中率']:.2%} | "
            f"{r['机械Z']:.2f}→{r['审核后Z']:.2f} | {r['审核后p']:.3g} | {r['审核后强度']} | "
            f"{'是' if r['审核后判定'] == 'watermark_supported' else '否'} |")
    total = summaries["combined"]
    lines += ["", "## 解释范围", "",
        f"十二篇原文对照阳性{total['plain_positive']}/{total['articles']}；审核或锚点错误共{total['review_errors']}次，详细原因保留在逐篇记录中。",
        "审核后的拒绝位置仍进入检测统计，因此拒绝修改会降低命中率；没有根据审核记录从检测证据中删去这些位置。",
        "两批文章同时存在题目与篇幅差异，不能把批次差异单独归因于长度。每篇仅一个密钥，是描述性追加实验。",
        "较长文章通常可提供更多证据；Z同时受命中率和证据数影响。更小的p值不表示已经测得更高的来源概率。",
        "模型通过/拒绝不是人工质量标签，拒绝比例不等于语义错误率。没有测得攻击后鲁棒性，也没有重新校准误报率。", "",
        "## 查看原文和逐处审核", "",
        f"- [前轮短文报告](../{args.previous_run.name}/审核实验报告.md)",
        f"- [新增中等文章报告](../{args.new_run.name}/审核实验报告.md)",
        "- [逐篇数据表](逐篇数据.csv)", ""]
    (args.output_dir / "追加实验对照.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(args.output_dir / "manifest.json", {"analysis": "offline recount; no API calls or threshold changes",
        "input_sm3": {str(path): sm3(path.read_bytes()) for run in (args.previous_run, args.new_run)
            for path in (run / "manifest.json", run / "trial_records.jsonl")},
        "code_sm3": {str(p.relative_to(ROOT)): sm3(p.read_bytes()) for p in (
            Path(__file__), ROOT / "backend/app/services/watermark/statistics.py")}})
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
