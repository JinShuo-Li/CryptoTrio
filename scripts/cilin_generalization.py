"""Test three fresh fiction lengths against a frozen reference profile."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from app.services.corpus.generator import DEFAULT_BASE_URL, DEFAULT_MODEL
from app.services.watermark.catalog import load_experimental_lexicon
from app.services.watermark.features import IndependentFeatureWatermarker
from app.services.watermark.reference import detect_with_reference, load_reference
from app.services.watermark.reviewer import FLUENCY_REVIEW_VERSION, FluencyModelReviewer
from cilin_cross_domain import generate
from cilin_expand import ROOT, read_jsonl
from cilin_inventory import sm3, write_csv, write_json, write_jsonl
from cryptography_corpus import load_api_environment

TOPIC = "老街修伞铺的老师傅与一位年轻快递员，因为一把旧雨伞从误解走向理解"
LENGTHS = (("short", 500, 800, "写成4至6个自然段"),
    ("medium", 1100, 1500, "写成8至10个自然段，展开人物的行动和对话"),
    ("long", 2500, 3200, "写成15至17个自然段，每段约160至210字，充分展开铺垫、冲突、转折和结尾"))


def code_digests():
    paths = [Path(__file__), ROOT / "scripts/cilin_cross_domain.py",
        ROOT / "backend/app/services/corpus/generator.py"]
    paths += [ROOT / "backend/app/services/watermark" / (name + ".py")
        for name in ("core", "features", "lexicon", "catalog", "reviewer", "statistics", "reference")]
    return {str(p.relative_to(ROOT)): sm3(p.read_bytes()) for p in paths}


def make_plan(args):
    reference = load_reference(args.reference)
    if reference.review_policy != FLUENCY_REVIEW_VERSION:
        raise ValueError("Reference review policy differs from the experimental policy")
    model = os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
    base_url = os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL
    articles = []
    for band, low, high, structure in LENGTHS:
        prompt = (f"请创作一篇原创中文现实生活短篇故事，主题是：{TOPIC}。这是虚构故事。"
            f"正文必须约{low}至{high}个字符（含标点），{structure}。"
            "通过具体场景、行动、细节和少量对话推动情节，人物不要脸谱化，结尾不要总结大道理。"
            "请独立完成一篇有开头、发展和结尾的完整故事，不要写提纲、科普说明、清单或写作建议。"
            "不要涉及密码学、网络安全或水印，不引用真实新闻或真实机构的声明。只输出故事正文，不输出标题。")
        articles.append({"id": "fiction-umbrella-" + band, "domain": "文学叙事",
            "topic": TOPIC, "length_band": band, "min_chars": low, "max_chars": high, "prompt": prompt})
    return {"schema_version": "cilin-generalization-fiction-v1", "model": model, "base_url": base_url,
        "system_prompt": "你是中文小说作者，根据用户要求创作自然流畅的原创故事。只输出故事正文。",
        "temperature": 0.8, "articles": articles,
        "generation_policy": "one request per article; no lexicon hints, evidence quotas, length or score resampling",
        "reference_path": str(args.reference.resolve()), "reference_file_sm3": sm3(args.reference.read_bytes()),
        "reference_profile_id": reference.profile_id, "training_article_ids": list(reference.article_ids),
        "lexicon_path": str(args.lexicon.resolve()), "lexicon_file_sm3": sm3(args.lexicon.read_bytes()),
        "key_tag": reference.key_tag, "review_policy": FLUENCY_REVIEW_VERSION,
        "watermark_prior": 0.5, "min_evidence": 20, "code_sm3": code_digests()}


def load_plan(args):
    plan = json.loads((args.output_dir / "plan.json").read_text())
    if plan != make_plan(args):
        raise ValueError("Frozen inputs or code changed; choose a new output directory")
    return plan


def load_articles(args, plan):
    articles = read_jsonl(args.output_dir / "corpus.jsonl")
    if len(articles) != 3 or {a["id"] for a in articles} != {a["id"] for a in plan["articles"]}:
        raise ValueError("The three frozen article IDs are required")
    for a in articles:
        if sm3(a["text"].encode()) != a["text_sm3"]:
            raise ValueError("Original article digest mismatch")
        if a["id"] in plan["training_article_ids"]:
            raise ValueError("Test article overlaps reference training IDs")
    return articles


def review(args, plan):
    articles = load_articles(args, plan)
    catalog = load_experimental_lexicon(args.lexicon)
    profile = load_reference(args.reference)
    key = args.key_file.read_bytes()
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is missing")
    directory = args.output_dir / "review"
    directory.mkdir(exist_ok=True)

    def process(article):
        path = directory / (article["id"] + ".json")
        if path.exists():
            return json.loads(path.read_text())
        marker = IndependentFeatureWatermarker(key, lexicon=catalog)
        # Bind the actual key/catalog before the first paid review request.
        plain = detect_with_reference(marker, article["text"], profile,
            watermark_prior=plan["watermark_prior"], min_evidence=plan["min_evidence"])
        reviewer = FluencyModelReviewer(model=plan["model"], base_url=plan["base_url"],
            api_key=api_key, timeout=args.timeout, cache_path=directory / "cache" / (article["id"] + ".jsonl"))
        mechanical = marker.embed(article["text"])
        reviewed = marker.embed(article["text"], reviewer)
        record = {"article": article["id"], "domain": article["domain"], "length_band": article["length_band"],
            "original": article["text"], "original_sm3": article["text_sm3"],
            "reviewed_text_sm3": sm3(reviewed.text.encode()),
            "mechanical": asdict(mechanical), "reviewed": asdict(reviewed), "decisions": reviewer.decisions,
            "plain_detection": plain,
            "mechanical_detection": detect_with_reference(marker, mechanical.text, profile),
            "reviewed_detection": detect_with_reference(marker, reviewed.text, profile),
            "prior_sensitivity": {str(prior): {stage: detect_with_reference(marker, text, profile, watermark_prior=prior)
                for stage, text in (("plain", article["text"]), ("reviewed", reviewed.text))}
                for prior in (0.01, 0.1)},
            "legacy_plain_detection": asdict(marker.detect(article["text"])),
            "legacy_reviewed_detection": asdict(marker.detect(reviewed.text))}
        # Completed records persist immediately; successful individual decisions
        # are also cached in case the process stops before this point.
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
        print(f"{article['id']}: chars={len(article['text'])}, decisions={len(reviewer.decisions)}, "
            f"edits={reviewed.applied_edits}, result={record['reviewed_detection']['verdict']}", flush=True)
        return record

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(process, a) for a in articles]
        for future in as_completed(futures):
            future.result()


def report(args, plan):
    articles = load_articles(args, plan)
    profile = load_reference(args.reference)
    marker = IndependentFeatureWatermarker(args.key_file.read_bytes(), lexicon=load_experimental_lexicon(args.lexicon))
    records, table = [], []
    for article in articles:
        r = json.loads((args.output_dir / "review" / (article["id"] + ".json")).read_text())
        if r["original_sm3"] != article["text_sm3"] or r["original"] != article["text"]:
            raise ValueError("Review record original mismatch")
        if sm3(r["reviewed"]["text"].encode()) != r["reviewed_text_sm3"]:
            raise ValueError("Reviewed text digest mismatch")
        for stage, text in (("plain", r["original"]), ("reviewed", r["reviewed"]["text"])):
            # A fresh blind pass does not consult approval or edit records.
            score = detect_with_reference(marker, text, profile)
            if score != r[stage + "_detection"]:
                raise ValueError("Detection drift during independent report pass")
        for d in r["decisions"]:
            if d["sentence"][d["start"]:d["end"]] != d["source"]:
                raise ValueError("Review span mismatch")
            if d["edited_sentence"] != d["sentence"][:d["start"]] + d["target"] + d["sentence"][d["end"]:]:
                raise ValueError("Review proposal text mismatch")
        records.append(r)
        before, after = r["plain_detection"], r["reviewed_detection"]
        table.append({"文章": r["article"], "长度档": r["length_band"], "实际字符": len(r["original"]),
            "请求字符下限": article["min_chars"], "请求字符上限": article["max_chars"],
            "长度达标": article["within_requested_length"], "证据数": after["evidence_count"],
            "原文命中率": before["hit_rate"], "审核后命中率": after["hit_rate"],
            "原文水印条件概率": before["watermark_probability"], "水印版条件概率": after["watermark_probability"],
            "水印版对数贝叶斯因子": after["log_bayes_factor"],
            "审核判断": len(r["decisions"]), "审核拒绝": sum(not d["acceptable"] for d in r["decisions"]),
            "实际修改": r["reviewed"]["applied_edits"], "审核或同步错误": len(r["reviewed"]["review_errors"]),
            "水印版判定": after["verdict"], "原文判定": before["verdict"]})
    summary = {"articles": len(records), "reference_profile_id": profile.profile_id,
        "reference_refitted": False, "watermark_prior": 0.5,
        "reviewed_detected": sum(r["reviewed_detection"]["verdict"] == "watermark_supported" for r in records),
        "plain_positive": sum(r["plain_detection"]["verdict"] == "watermark_supported" for r in records),
        "mechanical_edits": sum(r["mechanical"]["applied_edits"] for r in records),
        "reviewed_edits": sum(r["reviewed"]["applied_edits"] for r in records),
        "decisions": sum(len(r["decisions"]) for r in records),
        "rejected": sum(not d["acceptable"] for r in records for d in r["decisions"]),
        "review_errors": sum(len(r["reviewed"]["review_errors"]) for r in records),
        "canonical_rejections": sum(e["reason"] == "Canonical anchor changed; edits skipped."
            for r in records for e in r["reviewed"]["review_errors"]),
        "lengths": table, "probability_calibrated": False}
    write_json(args.output_dir / "summary.json", summary)
    write_jsonl(args.output_dir / "trial_records.jsonl", records)
    write_csv(args.output_dir / "逐篇数据.csv", table, tuple(table[0]))
    lines = ["# 新叙事文体短中长泛化实验", "",
        f"主题：{TOPIC}。三篇独立生成、同主题、同叙事文体，实际长度见下表。",
        "参照模型来自上一轮12对短中篇文章，生成前已经冻结。本次文章没有加入参照训练，也没有据结果调整词表、审核提示词、先验或判定规则。",
        "固定18,521组大词表、同一公开实验密钥、DeepSeek逐位置宽松通顺度审核。每次审核一个句子的一个指定替换。",
        "每篇只生成一次，不因篇幅或检测结果重新抽样。没有向生成模型提供词表或要求水印证据。", "",
        "| 长度档 | 实际字符 | 证据数 | 实际修改 | 拒绝/审核 | 命中率：原文→水印 | 原文水印条件概率 | 水印版条件概率 | 水印判定 |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |"]
    labels = {"short": "短", "medium": "中", "long": "长"}
    for row in table:
        lines.append(f"| {labels[row['长度档']]} | {row['实际字符']} | {row['证据数']} | {row['实际修改']} | "
            f"{row['审核拒绝']}/{row['审核判断']} | {row['原文命中率']:.2%}→{row['审核后命中率']:.2%} | "
            f"{row['原文水印条件概率']:.6%} | {row['水印版条件概率']:.6%} | {row['水印版判定']} |")
    lines += ["", f"审核后检出{summary['reviewed_detected']}/3；未加水印同文对照阳性{summary['plain_positive']}/3。",
        f"有效审核{summary['decisions']}次，拒绝{summary['rejected']}次；机械修改{summary['mechanical_edits']}处，审核后实际修改{summary['reviewed_edits']}处。",
        f"审核或同步错误共{summary['review_errors']}次，其中同步锚点拒绝{summary['canonical_rejections']}次。完整错误记录保留在trial_records.jsonl。", "",
        "## 先验敏感性", "", "| 水印先验 | 水印检出 | 原文误报 |", "| --- | ---: | ---: |"]
    for prior in (0.01, 0.1, 0.5):
        values = [{"plain": r["plain_detection"], "reviewed": r["reviewed_detection"]} if prior == 0.5
            else r["prior_sensitivity"][str(prior)] for r in records]
        lines.append(f"| {prior:.0%} | {sum(v['reviewed']['verdict'] == 'watermark_supported' for v in values)}/3 | "
            f"{sum(v['plain']['verdict'] == 'watermark_supported' for v in values)}/3 |")
    lines += ["", "## 口径与限制", "",
        "原文是未加水印的DeepSeek生成故事，不是人类原文。概率为给定参照、先验与Beta-Binomial模型的条件概率，不是实测准确率或AI作者概率。",
        "主先验固定50%，等误判代价下后验赔率>1且至少20条证据才检出；没有使用80%命中率规则。",
        "总体匹配数不是审核通过数；被审核拒绝的位置仍进入盲检测。通过数可能因整句同步保护而不等于最终修改数。",
        "同题独立生成有助于固定主题和文体，但三篇内容、句式仍不同，不能仅凭每档一篇声称长度的因果效应。",
        "每档一篇、同一生成模型和密钥，只能作为新题目/文体/长度的初步外部验证，不能证明普遍泛化能力或真实误报率。",
        "高检出率不代表替换全部自然或语义无损；模型审核不是人工自然度评测。", "",
        "## 原文、审核后全文与逐处审核", ""]
    for article, r in zip(articles, records):
        lines += [f"### {labels[r['length_band']]}篇 · {r['article']}", "",
            f"请求{article['min_chars']}–{article['max_chars']}字符；实际{len(r['original'])}字符；长度达标：{article['within_requested_length']}。", "",
            "#### 原文", "", r["original"], "", "#### 审核后水印全文", "", r["reviewed"]["text"], "",
            "#### 实际应用的替换", "", "| 原文位置 | 原表达 | 替换表达 |", "| --- | --- | --- |"]
        lines.extend(f"| [{e['start']},{e['end']}) | {e['source']} | {e['target']} |" for e in r["reviewed"]["edits"])
        lines += ["", "#### 逐处审核", "", "| 原表达 | 替换表达 | 通过 | 当前句子 |", "| --- | --- | --- | --- |"]
        lines.extend(f"| {d['source']} | {d['target']} | {d['acceptable']} | "
            f"{d['sentence'].replace(chr(10), ' ').replace('|', '／')} |" for d in r["decisions"])
        lines.append("")
    (args.output_dir / "泛化实验报告.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(args.output_dir / "manifest.json", {"plan_sm3": sm3((args.output_dir / "plan.json").read_bytes()),
        "corpus_sm3": sm3((args.output_dir / "corpus.jsonl").read_bytes()),
        "reference_file_sm3": sm3(args.reference.read_bytes()), "reference_profile_id": profile.profile_id,
        "lexicon_file_sm3": sm3(args.lexicon.read_bytes()), "code_sm3": code_digests(),
        "review_file_sm3": {r["article"]: sm3((args.output_dir / "review" / (r["article"] + ".json")).read_bytes())
            for r in records}})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "generate", "review", "report"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs/cilin-reference-v1/reference-profile.json")
    parser.add_argument("--lexicon", type=Path, default=ROOT / "outputs/cilin-broad-v1/broad.lexicon.json")
    parser.add_argument("--key-file", type=Path, default=ROOT / "outputs/cilin-reference-v1/public-experiment.key")
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args(argv)
    load_api_environment(ROOT / ".env")
    if args.command == "plan":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "plan.json").open("x", encoding="utf-8") as handle:
            json.dump(make_plan(args), handle, ensure_ascii=False, indent=2)
        print("Frozen three fiction articles and reference profile.")
    else:
        plan = load_plan(args)
        if args.command == "generate":
            generate(args.output_dir, plan, args.timeout, workers=3)
        elif args.command == "review":
            review(args, plan)
        else:
            report(args, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
