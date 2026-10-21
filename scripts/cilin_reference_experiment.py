"""Evaluate reference odds on saved paired fluency pilots without API calls."""

import argparse
import json
from pathlib import Path

from app.core.crypto import sm3_digest
from app.services.watermark.catalog import load_experimental_lexicon
from app.services.watermark.features import IndependentFeatureWatermarker
from app.services.watermark.reference import (
    detect_with_reference, fit_reference, reference_score, write_reference,
)
from cilin_expand import ROOT
from cilin_fluency_compare import load_run
from cilin_inventory import sm3, write_csv, write_json


def split_pairs(pairs, held_out, *, by_domain=False):
    """Keep the original and watermarked counterpart in the same fold."""
    field = "domain" if by_domain else "article"
    train = [p for p in pairs if p[field] != held_out]
    test = [p for p in pairs if p[field] == held_out]
    if not train or not test:
        raise ValueError("Both training and held-out article pairs are required")
    return train, test


def evaluate(pairs, key, policy, min_evidence, *, by_domain=False):
    field = "domain" if by_domain else "article"
    rows = []
    for held_out in sorted({p[field] for p in pairs}):
        train, test = split_pairs(pairs, held_out, by_domain=by_domain)
        profile = fit_reference(train, key=key, review_policy=policy)
        for p in test:
            for stage, label in (("plain_detection", 0), ("reviewed_detection", 1)):
                d = p[stage]
                for prior in (0.01, 0.1, 0.5):
                    score = reference_score(d["hits"], d["evidence_count"], profile,
                        watermark_prior=prior, min_evidence=min_evidence)
                    rows.append({"article": p["article"], "domain": p["domain"], "watermarked": label,
                        "held_out": held_out, "training_articles": list(profile.article_ids),
                        "legacy_verdict": d["verdict"], **score})
    return rows


def summarize(rows):
    result = {}
    for prior in (0.01, 0.1, 0.5):
        selected = [r for r in rows if r["watermark_prior"] == prior]
        plain, marked = ([r for r in selected if r["watermarked"] == label] for label in (0, 1))
        result[str(prior)] = {"watermarked_articles": len(marked), "plain_articles": len(plain),
            "true_positives": sum(r["verdict"] == "watermark_supported" for r in marked),
            "false_positives": sum(r["verdict"] == "watermark_supported" for r in plain),
            "abstentions": sum(r["verdict"] == "insufficient_evidence" for r in selected),
            "watermarked_probability_range": [min(r["watermark_probability"] for r in marked),
                max(r["watermark_probability"] for r in marked)],
            "plain_probability_range": [min(r["watermark_probability"] for r in plain),
                max(r["watermark_probability"] for r in plain)]}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short-run", type=Path, default=ROOT / "outputs/cilin-fluency-pilot-v2")
    parser.add_argument("--medium-run", type=Path, default=ROOT / "outputs/cilin-fluency-medium-v1")
    parser.add_argument("--lexicon", type=Path, default=ROOT / "outputs/cilin-broad-v1/broad.lexicon.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = [load_run(p) for p in (args.short_run, args.medium_run)]
    manifest = runs[0][0]
    for name in ("policy", "model", "base_url", "lexicon_file_sm3", "public_key_derivation", "min_evidence"):
        if runs[1][0][name] != manifest[name]:
            raise ValueError("Pilot conditions differ: " + name)
    if manifest["public_key_derivation"] != "SM3(public-cilin-cross-domain-key-v1:0)":
        raise ValueError("This experiment supports only the documented public trial-0 key")
    if sm3(args.lexicon.read_bytes()) != manifest["lexicon_file_sm3"]:
        raise ValueError("Lexicon input digest mismatch")
    pairs = [p for _, records in runs for p in records]
    key = sm3_digest(b"public-cilin-cross-domain-key-v1:0")
    marker = IndependentFeatureWatermarker(key, lexicon=load_experimental_lexicon(args.lexicon))
    # Re-extract evidence blindly from both saved texts, without review decisions.
    for p in pairs:
        for stage, text in (("plain_detection", p["original"]), ("reviewed_detection", p["reviewed"]["text"])):
            current = marker.detect(text)
            for name in ("hits", "evidence_count", "algorithm_version", "lexicon_version"):
                if getattr(current, name) != p[stage][name]:
                    raise ValueError(f"Saved detection drift: {p['article']} {stage} {name}")
    full = fit_reference(pairs, key=key, review_policy=manifest["policy"])
    article_rows = evaluate(pairs, key, manifest["policy"], manifest["min_evidence"])
    domain_rows = evaluate(pairs, key, manifest["policy"], manifest["min_evidence"], by_domain=True)
    summary = {"plain_hits": full.plain.hits, "plain_evidence": full.plain.evidence_count,
        "plain_raw_match_rate": full.plain.hits / full.plain.evidence_count,
        "watermarked_hits": full.watermarked.hits, "watermarked_evidence": full.watermarked.evidence_count,
        "watermarked_raw_match_rate": full.watermarked.hits / full.watermarked.evidence_count,
        "legacy_true_positives": sum(p["reviewed_detection"]["verdict"] == "watermark_supported" for p in pairs),
        "legacy_false_positives": sum(p["plain_detection"]["verdict"] == "watermark_supported" for p in pairs),
        "leave_article_pair_out": summarize(article_rows), "leave_domain_out": summarize(domain_rows)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_reference(full, args.output_dir / "reference-profile.json")
    write_json(args.output_dir / "summary.json", summary)
    write_json(args.output_dir / "held-out-results.json", {"article": article_rows, "domain": domain_rows})
    table = [{"文章": r["article"], "领域": r["domain"], "类别": "水印" if r["watermarked"] else "原文",
        "命中": r["hits"], "证据": r["evidence_count"], "命中率": r["hit_rate"],
        "先验": r["watermark_prior"], "水印条件概率": r["watermark_probability"],
        "对数贝叶斯因子": r["log_bayes_factor"], "判定": r["verdict"],
        "普通参照命中率": r["plain_reference_match_rate"], "水印参照命中率": r["watermarked_reference_match_rate"]}
        for r in article_rows]
    write_csv(args.output_dir / "逐篇概率.csv", table, tuple(table[0]))
    example = next(p for p in pairs if p["article"] == "domain-03-1")
    train, _ = split_pairs(pairs, example["article"])
    profile = fit_reference(train, key=key, review_policy=manifest["policy"])
    write_reference(profile, args.output_dir / "example-held-out-profile.json")
    (args.output_dir / "example-marked.txt").write_text(example["reviewed"]["text"], encoding="utf-8")
    (args.output_dir / "public-experiment.key").write_bytes(key)
    example_score = detect_with_reference(marker, example["reviewed"]["text"], profile)
    write_json(args.output_dir / "example-detection.json", example_score)
    lines = ["# 普通原文参照与水印条件概率实验", "",
        "使用已有六个领域、每类一短一中共12篇文章，以及它们经过DeepSeek宽松审核的水印版。没有调用API，没有重新修改文本。",
        "检测仅从文本与密钥重新提取证据，24份文本的命中数与已有记录全部一致。", "",
        "## 计算口径", "",
        "每个去重候选证据的事件是是否命中密钥目标，记作X=0或1；审核通过/拒绝不是这个事件。",
        "H0：普通未加水印；H1：同一词表、密钥与审核策略下的水印。每类汇总训练文章的命中h和证据n。",
        "采用共同的Beta(1/2,1/2)命中率先验，训练后为Beta(h+1/2,n-h+1/2)。测试文本k/n的似然由Beta-Binomial后验预测计算。",
        "L_j = C(n,k) × B(k+a_j,n-k+b_j)/B(a_j,b_j)。",
        "P(H1|k,n,参照,模型) = π L1 / [π L1 + (1-π) L0]。",
        "π是水印文章先验，默认50%是对称实验设定，不是测得的现实占比。参照命中率采用平滑后的均值。",
        "主判定采用等误判代价：后验赔率>1，且至少20条证据；不使用80%命中率阈值。平局不判阳性。",
        "模型假设每类共用一个命中率，位置在给定命中率后独立。Beta积分只处理参数不确定性，不能自动消除同句相关性或领域差异。",
        "概率公式见[Stan官方Beta-Binomial定义](https://mc-stan.org/docs/functions-reference/beta-binomial-distribution.html)。", "",
        "## 原始分布", "",
        f"- 普通原文：{full.plain.hits}/{full.plain.evidence_count} = {summary['plain_raw_match_rate']:.2%}。",
        f"- 审核后水印：{full.watermarked.hits}/{full.watermarked.evidence_count} = {summary['watermarked_raw_match_rate']:.2%}。",
        "- 以上12篇汇总只描述数据；后面的测试概率全部由该篇/该领域以外的数据计算。", "",
        "## 留出验证", "",
        "按文章留出：每轮排除一篇文章的原文和水印版，用其余11对拟合，再测试这一对，共12轮。",
        "按领域留出：每轮排除一个领域的两对文章，用其余10对拟合，共6轮。没有用测试对选择参数或阈值。", "",
        "| 验证方式 | 水印先验 | 水印检出 | 原文误报 | 水印文本条件概率范围 | 原文条件概率最高值 |",
        "| --- | ---: | ---: | ---: | --- | ---: |"]
    for name, label in (("leave_article_pair_out", "留文章对"), ("leave_domain_out", "留领域")):
        for prior, s in summary[name].items():
            low, high = s["watermarked_probability_range"]
            lines.append(f"| {label} | {float(prior):.0%} | {s['true_positives']}/{s['watermarked_articles']} | "
                f"{s['false_positives']}/{s['plain_articles']} | {low:.6%}–{high:.6%} | {s['plain_probability_range'][1]:.6%} |")
    lines += ["", f"历史80%规则仅作对照：水印检出{summary['legacy_true_positives']}/12，原文误报{summary['legacy_false_positives']}/12。", "",
        "## 逐篇结果（留文章对，先验50%）", "",
        "| 文章 | 领域 | 原文命中率 | 水印命中率 | 原文水印条件概率 | 水印版条件概率 |",
        "| --- | --- | ---: | ---: | ---: | ---: |"]
    for p in pairs:
        selected = [r for r in article_rows if r["article"] == p["article"] and r["watermark_prior"] == 0.5]
        plain, marked = sorted(selected, key=lambda r: r["watermarked"])
        lines.append(f"| {p['article']} | {p['domain']} | {plain['hit_rate']:.2%} | {marked['hit_rate']:.2%} | "
            f"{plain['watermark_probability']:.6%} | {marked['watermark_probability']:.6%} |")
    lines += ["", "## 使用与限制", "",
        "`reference-profile.json`使用全部12对拟合，供未来独立新文本检测；本报告留出成绩不使用该全量文件。",
        "`example-held-out-profile.json`排除了教育短文及其原文，可用于重现示例。密钥是公开实验密钥，不可用于生产。",
        "参照绑定算法、词表版本和密钥；更换审核策略应重新建参照。SM3摘要用于检测文件意外变化，不是签名。",
        "目前只有12对、一个公开密钥，原文是未加水印的DeepSeek文本，未包含独立人类语料。留出测试仍来自同一小型数据集，并非独立最终测试。",
        "0/12误报不能说明总体误报率为0。概率接近100%可能受独立假设放大，不能当作实测准确率或AI作者概率。",
        "下一步应冻结参照、先验和判定规则，增加完全独立的普通文本、人类文本、多密钥与编辑攻击测试，再检查概率校准。",
        "完整逐篇数据和训练文章列表见held-out-results.json，CSV便于查看。", ""]
    (args.output_dir / "参照概率实验报告.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(args.output_dir / "manifest.json", {"analysis": "offline paired leave-out beta-binomial reference experiment",
        "public_key_derivation": manifest["public_key_derivation"], "review_policy": manifest["policy"],
        "priors_predefined": [0.01, 0.1, 0.5], "rate_prior": [0.5, 0.5], "min_evidence": manifest["min_evidence"],
        "input_sm3": {str(p): sm3(p.read_bytes()) for run in (args.short_run, args.medium_run)
            for p in (run / "manifest.json", run / "trial_records.jsonl")},
        "lexicon_file_sm3": sm3(args.lexicon.read_bytes()),
        "code_sm3": {str(p.relative_to(ROOT)): sm3(p.read_bytes()) for p in (
            Path(__file__), ROOT / "backend/app/services/watermark/reference.py",
            ROOT / "backend/app/services/watermark/cli.py")}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
