"""Generate unconstrained cross-domain prose and compare frozen Cilin catalogs."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from cilin_expand import ROOT, read_jsonl
from cilin_inventory import sm3, write_json, write_jsonl
from cryptography_corpus import load_api_environment
from app.services.corpus.generator import DEFAULT_BASE_URL, DEFAULT_MODEL, DeepSeekCorpusGenerator
from app.services.watermark.catalog import load_experimental_lexicon
from app.services.watermark.features import IndependentFeatureWatermarker

DOMAINS = (
    ("生活", ("合租室友怎样安排家务并解决分歧", "一家人周末逛菜市场做饭", "居民参与社区旧物交换活动")),
    ("模拟新闻", ("虚构小城新建社区阅读空间的现场报道", "虚构社区优化公交站点后的居民反馈", "虚构城市举办周末手工市集的报道")),
    ("教育", ("大学生第一次组织小组课程作业", "班级试行同伴互助学习的经历", "新生适应大学自主学习的过程")),
    ("旅行文化", ("雨天游览一座小城的观察和感受", "参观地方手工艺展览的经历", "一次有分歧但最终达成共识的家庭旅行")),
    ("体育", ("业余跑步爱好者如何安排日常训练", "校园篮球队经历失利后调整合作方式", "社区趣味运动会中不同年龄居民的参与")),
    ("消费科技", ("普通家庭购买扫地机器人时的取舍", "大学生整理手机照片并学习使用相册功能", "居民尝试智能家居后的便利与困扰")),
)
LENGTHS = ((500, 800), (1000, 1400), (1800, 2200))
SYSTEM = "你是中文作者，请根据题目自然写作。只输出正文，不输出思考过程、标题或写作说明。"


def make_plan(catalogs, model, base_url):
    articles = []
    for domain_index, (domain, topics) in enumerate(DOMAINS):
        for index, topic in enumerate(topics):
            low, high = LENGTHS[index]
            prompt = (f"请写一篇关于“{topic}”的中文文章，类型为{domain}。正文约{low}至{high}个字符，"
                "分成自然段，围绕具体人物、场景和事情展开，语言自然，避免模板化罗列。"
                "不要涉及密码学、网络安全或水印。不要编造真实机构的声明、统计数据或引文。"
                + ("这是虚构的新闻写作练习，请在正文开头明确标注‘模拟新闻’，不对应任何真实事件。"
                   if domain == "模拟新闻" else "")
                + "只输出正文。")
            articles.append({"id": f"domain-{domain_index+1:02d}-{index+1}", "domain": domain,
                "topic": topic, "length_band": ("short", "medium", "long")[index],
                "min_chars": low, "max_chars": high, "prompt": prompt})
    return {"schema_version": "cilin-cross-domain-v1", "model": model, "base_url": base_url,
        "system_prompt": SYSTEM, "temperature": 0.8, "articles": articles,
        "catalogs": {name: {"path": str(path.resolve()) if path else None,
            "file_sm3": sm3(path.read_bytes()) if path else None} for name, path in catalogs.items()},
        "generation_policy": "one request per article, no lexicon hints, no coverage/evidence quotas, no length resampling",
        "evaluation": {"trials": 4, "threshold": 0.8, "min_evidence": 20,
            "key_derivation": "SM3(public-cilin-cross-domain-key-v1:{trial})"}}


def generate(output, plan, timeout=180, workers=3):
    """Persist each successful response immediately; resume only missing IDs."""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is missing; no API requests were made")
    directory = output / "articles"
    directory.mkdir(exist_ok=True)
    client = DeepSeekCorpusGenerator(api_key, model=plan["model"],
        base_url=plan["base_url"], timeout=timeout)

    def request(article):
        path = directory / (article["id"] + ".json")
        if path.exists():
            return article["id"], False
        text = client.request_text(article["prompt"], max_chars=article["max_chars"] + 400,
            temperature=plan["temperature"], system_prompt=plan["system_prompt"])
        if not text or len(text) < 100:
            raise ValueError("Empty or implausibly short response: " + article["id"])
        record = {**article, "text": text, "text_sm3": sm3(text.encode()),
            "model": plan["model"], "generated_at": datetime.now(timezone.utc).isoformat(),
            "characters": len(text), "within_requested_length": article["min_chars"] <= len(text) <= article["max_chars"],
            "prompt_sm3": sm3((plan["system_prompt"] + "\n" + article["prompt"]).encode())}
        # Exclusive writes prevent concurrent/resumed runs from replacing data.
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
        return article["id"], True

    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(request, article): article["id"] for article in plan["articles"]}
        for future in as_completed(futures):
            try:
                article_id, requested = future.result()
                print(article_id + (": saved" if requested else ": reused"), flush=True)
            except Exception as exc:
                errors.append(f"{futures[future]}: {exc}")
    records = [json.loads((directory / (a["id"] + ".json")).read_text())
        for a in plan["articles"] if (directory / (a["id"] + ".json")).exists()]
    write_jsonl(output / "corpus.jsonl", records)
    if errors:
        raise ValueError("Some requests failed; saved results can be resumed. " + "; ".join(errors))
    return records


def evaluate(output, plan):
    articles = read_jsonl(output / "corpus.jsonl")
    if len(articles) != len(plan["articles"]) or {a["id"] for a in articles} != {a["id"] for a in plan["articles"]}:
        raise ValueError("Corpus is incomplete or IDs do not match the frozen plan")
    for article in articles:
        if sm3(article["text"].encode()) != article["text_sm3"]:
            raise ValueError("Article digest mismatch")
    destination = output / "evaluation"
    destination.mkdir(exist_ok=False)
    records, summaries, domains = [], {}, {}
    comparison_rows = []
    for name, spec in plan["catalogs"].items():
        path = Path(spec["path"]) if spec["path"] else None
        if path and sm3(path.read_bytes()) != spec["file_sm3"]:
            raise ValueError("Frozen catalog changed: " + name)
        catalog = load_experimental_lexicon(path) if path else None
        print("Evaluating " + name, flush=True)
        totals, by_domain, edited_groups = Counter(), defaultdict(Counter), set()
        article_verdicts = defaultdict(list)
        for trial in range(plan["evaluation"]["trials"]):
            key = bytes.fromhex(sm3(f"public-cilin-cross-domain-key-v1:{trial}".encode()))
            marker = IndependentFeatureWatermarker(key, lexicon=catalog)
            for article in articles:
                text = article["text"]
                plain = marker.detect(text)
                marked = marker.embed(text)
                detected = marker.detect(marked.text)
                repeated = marker.embed(marked.text)
                # Record synchronization issues rather than hide or resample them.
                metrics = {"samples": 1, "marked_positive": detected.verdict == "watermark_supported",
                    "plain_positive": plain.verdict == "watermark_supported",
                    "insufficient": detected.verdict == "insufficient_evidence", "evidence": detected.evidence_count,
                    "edits": marked.applied_edits, "characters": len(text),
                    "canonical_rejections": len(marked.review_errors),
                    "non_idempotent": repeated.text != marked.text,
                    "imperfect_hit_rate": detected.hit_rate is not None and detected.hit_rate < 1}
                totals.update(metrics)
                by_domain[article["domain"]].update(metrics)
                edited_groups.update(e.group_id for e in marked.edits if e.group_id.startswith("cx"))
                article_verdicts[article["id"]].append(detected.verdict == "watermark_supported")
                edit_rows = [{**asdict(edit), "context": text[max(0, edit.start-24):edit.end+24]} for edit in marked.edits]
                records.append({"profile": name, "trial": trial, "article": article["id"],
                    "domain": article["domain"], "original_detection": asdict(plain),
                    "marked_detection": asdict(detected), "embedding": asdict(marked), "edit_contexts": edit_rows,
                    "idempotent": repeated.text == marked.text})
                if trial == 0:
                    comparison_rows.extend([f"## {name} · {article['id']} · {article['domain']}", "",
                        f"修改 {marked.applied_edits} 处；证据 {detected.evidence_count} 条；结论 {detected.verdict}。", "",
                        "### 原文", "", text, "", "### 水印文本", "", marked.text, "",
                        "### 逐处修改", "", "| 原表达 | 替换表达 | 原文上下文 |", "| --- | --- | --- |"])
                    comparison_rows.extend(f"| {e['source']} | {e['target']} | {e['context'].replace(chr(10), ' ').replace('|', '／')} |" for e in edit_rows)
                    comparison_rows.append("")
        summaries[name] = {**dict(totals), "total_groups": 66 if catalog is None else len(catalog.GROUPS),
            "distinct_extra_groups_edited": len(edited_groups), "unique_articles": len(articles),
            "marked_rate": totals["marked_positive"] / totals["samples"],
            "plain_positive_rate": totals["plain_positive"] / totals["samples"],
            "mean_evidence": totals["evidence"] / totals["samples"],
            "edits_per_1000_chars": totals["edits"] * 1000 / totals["characters"],
            "articles_detected_all_keys": sum(all(v) for v in article_verdicts.values()),
            "calibrated": False}
        domains[name] = {domain: dict(counts) for domain, counts in by_domain.items()}
    write_jsonl(destination / "trial_records.jsonl", records)
    write_json(destination / "comparison.json", summaries)
    write_json(destination / "domains.json", domains)
    write_json(destination / "manifest.json", {"plan_sm3": sm3((output / "plan.json").read_bytes()),
        "corpus_sm3": sm3((output / "corpus.jsonl").read_bytes()),
        "code_sm3": {str(p.relative_to(ROOT)): sm3(p.read_bytes()) for p in (
            Path(__file__), ROOT / "backend/app/services/watermark/catalog.py",
            ROOT / "backend/app/services/watermark/core.py", ROOT / "backend/app/services/watermark/lexicon.py",
            ROOT / "backend/app/services/watermark/features.py")}})
    (destination / "原文与修改对照.md").write_text("\n".join(comparison_rows), encoding="utf-8")
    lines = ["# 跨领域词表扩展实验", "", f"DeepSeek 生成 {len(articles)} 篇文章，六类主题、短中长三档；每篇使用四个公开实验密钥。",
        "提示词不提供词表、不要求水印证据；词表在生成前冻结。模拟新闻是虚构写作，不是真实报道。",
        "", "检出率 = 水印文本判定支持水印的次数 / 文章与密钥组合总次数。原文阳性为未加水印的同文对照。",
        "四个密钥重复使用同一篇文章，不能当作独立文章。阈值固定为命中率 0.8、最少证据 20，未经校准。", "",
        "| 词表 | 总组数 | 水印检出 | 原文阳性 | 证据不足 | 平均证据 | 每千字修改 | 幂等失败 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in summaries.items():
        lines.append(f"| {name} | {row['total_groups']} | {row['marked_positive']}/{row['samples']} ({row['marked_rate']:.1%}) | "
            f"{row['plain_positive']}/{row['samples']} | {row['insufficient']} | {row['mean_evidence']:.2f} | "
            f"{row['edits_per_1000_chars']:.2f} | {row['non_idempotent']} |")
    lines += ["", "## 分领域结果", "", "| 词表 | 领域 | 水印检出 | 原文阳性 | 证据不足 |", "| --- | --- | --- | --- | --- |"]
    for name, bucket in domains.items():
        for domain, row in bucket.items():
            lines.append(f"| {name} | {domain} | {row['marked_positive']}/{row['samples']} | "
                f"{row['plain_positive']}/{row['samples']} | {row['insufficient']} |")
    lines += ["", "## 解释范围", "", "这是同一模型生成的跨题材小样本摸底，不是人类新闻基准，也没有攻击后鲁棒性结果。",
        "词表扩大可能提升证据覆盖，但自动替换的语义和语体错误率尚未测定。高检出率不能证明自然度或语义保持。",
        "请查看《原文与修改对照.md》逐项核查实际修改；含多义词的配对可以在后续接入小模型审核。", ""]
    (destination / "实验报告.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "generate", "evaluate"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--broad-lexicon", type=Path)
    parser.add_argument("--prior-dir", type=Path, default=ROOT / "outputs/cilin-expansion-v3")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args(argv)
    load_api_environment(ROOT / ".env")
    plan_path = args.output_dir / "plan.json"
    if args.command == "plan":
        if not args.broad_lexicon or plan_path.exists():
            parser.error("Specify a broad lexicon and a new plan output path")
        catalogs = {"baseline": None, "reviewed": args.prior_dir / "reviewed.lexicon.json",
            "rule_screened": args.prior_dir / "rule_screened.lexicon.json", "broad": args.broad_lexicon}
        plan = make_plan(catalogs, os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL,
            os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(plan_path, plan)
        print(f"Frozen {len(plan['articles'])} articles and {len(catalogs)} catalogs: {plan_path}")
    else:
        plan = json.loads(plan_path.read_text())
        if args.command == "generate":
            generate(args.output_dir, plan, args.timeout)
        else:
            evaluate(args.output_dir, plan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
