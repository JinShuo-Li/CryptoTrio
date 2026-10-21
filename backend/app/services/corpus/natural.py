"""A resumable ten-article natural cryptography prose pilot."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from .concepts import (
    TOPIC_CONCEPTS,
    concept_specs,
    prompt_concept_rows,
)
from .discovery import discover_vocabulary
from .generator import DeepSeekCorpusGenerator


PROMPT_VERSION = "cryptography-popular-science-v4-detailed-length-profiles"

# A plan freezes one profile, so every batch can be compared without changing
# prompts or API limits halfway through generation.
LENGTH_PROFILES: Mapping[str, Mapping[str, object]] = {
    "standard": {
        "min_chars": 700,
        "max_chars": 1000,
        "api_max_chars": 1600,
        "paragraphs": "4至7段",
        "guidance": "至少展开一个具体例子，并说明一个局限或常见误解。",
    },
    "extended": {
        "min_chars": 1400,
        "max_chars": 1800,
        "api_max_chars": 2200,
        "paragraphs": "6至9段",
        "guidance": "除主案例外，再加入一个边界情况或决策对比，分别解释前提、过程、结果和局限。",
    },
    "long": {
        "min_chars": 2000,
        "max_chars": 2400,
        "api_max_chars": 2800,
        "paragraphs": "8至12段",
        "guidance": "从同一场景的两个阶段或两个参与者视角展开，加入一个具体例子、一个常见误解和一个边界情况；每段都推进解释，不要用空话填充。",
    },
}
SYSTEM_PROMPT = (
    "你是一位具有密码学知识的中文科普作者，读者是没有密码学基础的普通大学生。"
    "你的任务是写出可以独立阅读的科普正文，以真实生活中的问题组织解释，"
    "兼顾准确性、连贯性和可读性。专业术语首次出现时，用读者能够理解的语言解释。"
    "类比只是帮助理解的工具，必须交代与真实机制不一致之处。"
    "严格区分保密性、完整性、身份或来源认证等不同目标，不把单一密码技术描述成万能安全保证。"
    "不编造真实产品的内部实现、协议细节、实验数据、标准条款或引用来源。"
    "对无法确定的实现细节，采用明确标注的简化假设，或省略该细节。"
    "不要输出思考过程、自我评价、写作计划或对指令的复述。"
)
TOPICS = (
    ("浏览校园网站时，HTTPS保护了什么？", "新生在公共Wi-Fi上查询校园网站", "用一次浏览经历解释传输保护及其边界，区分连接安全和网站本身是否可信", "生活场景叙事", TOPIC_CONCEPTS[0]),
    ("聊天消息怎样变成别人看不懂的内容？", "两名同学希望私下交流旅行安排", "借助生活类比说明对称加密的作用、双方共享秘密的难点，以及类比的局限", "类比讲解", TOPIC_CONCEPTS[1]),
    ("从未见面的双方怎样建立安全通信？", "学生第一次连接远程服务器", "解释公开信息和秘密信息如何分工，区分公钥加密和密钥协商，不要求推导数学公式", "循序渐进的原理说明", TOPIC_CONCEPTS[2]),
    ("下载文件后，如何发现它被改过？", "学生下载课程资料并核对发布者提供的校验值", "解释摘要能够检查什么，强调校验值来源可信的重要性及摘要与加密的区别", "问题与解答式讲解", TOPIC_CONCEPTS[3]),
    ("软件更新为什么需要数字签名？", "电脑提示安装一个应用更新", "介绍发布者签名和接收者检查的过程，说明签名、文件保密和软件安全性各自的边界", "流程讲解", TOPIC_CONCEPTS[4]),
    ("网站应该怎样保存登录口令？", "学生担心校园论坛数据库泄露", "解释直接保存口令的风险、加盐与专用口令散列的作用，避免把普通快速哈希描述成完整方案", "常见误解辨析", TOPIC_CONCEPTS[5]),
    ("支付消息怎样防止金额被偷偷修改？", "学生使用校园卡支付午餐费用", "聚焦共享秘密条件下消息完整性与认证，区分保密、身份确认和重放防护，不虚构真实支付协议", "简化案例分析", TOPIC_CONCEPTS[6]),
    ("把备份加密以后，密钥应该放在哪里？", "学生把研究资料备份到云端", "讨论数据和密钥的保管、恢复与轮换之间的取舍，说明服务端加密和用户自己掌握密钥的差异", "围绕选择展开的说明文", TOPIC_CONCEPTS[7]),
    ("手机丢了，为什么加密资料可能找不回来？", "学生遗失手机，希望恢复加密笔记", "解释设备丢失、口令重置和数据解密的差异，讨论事先设计恢复机制的意义与代价", "因果解释", TOPIC_CONCEPTS[8]),
    ("SM2、SM3、SM4为什么需要分工？", "学生阅读校园信息系统的密码技术介绍", "介绍三类算法的基本用途，用同一业务场景说明组合使用的思路，不讨论最新标准或虚构合规结论", "概念比较", TOPIC_CONCEPTS[9]),
)

TOPIC_GUIDANCE = (
    "说明旁观网络流量与冒充网站是不同问题；介绍浏览器确认通信对象的作用。"
    "说明加密连接不能保证网页内容诚实，也不等于设备没有恶意软件。"
    "不要把整个通信过程讲成用服务器公钥直接加密所有网页内容。",
    "围绕发送者、接收者和旁观者展开；解释明文、密文与共享密钥的关系。"
    "说明同一秘密如何安全交给双方是另一个问题，避免把加密等同于隐藏通信的存在。",
    "说明公开信息可供他人知道，而私有信息需要自己保管。"
    "区分建立共享秘密与确认对方身份，说明缺少认证可能遭遇冒充；"
    "避免把所有公钥算法描述成可以同样用于加密、签名和密钥协商。",
    "说明同一文件的摘要如何被计算和比较，以及仅凭普通摘要不能确认发布者身份。"
    "如果文件和校验值一起被攻击者替换，普通比较并不足以建立信任；"
    "不要把摘要说成能够还原原文的压缩包，也不要声称碰撞在数学上绝不可能。",
    "用发布者保管签名私钥、接收者使用可信公钥检查的简化流程解释。"
    "指出签名可以帮助发现修改、核对来源，但不自动证明程序没有漏洞或恶意功能；"
    "不要把签名解释成所有算法都适用的私钥加密。",
    "区分登录口令和用于数据加密的密钥。"
    "解释独立随机盐值与增加猜测成本分别解决什么问题；盐值通常不需要保密。"
    "说明专门的口令散列机制与直接使用一次普通快速哈希的区别，不给出未经论证的安全参数。",
    "明确这是一套为了讲解而简化的支付示例，不能宣称是现实校园卡的内部协议。"
    "解释消息内容与认证信息的对应关系，以及为什么参与者要保管共享秘密；"
    "说明合法消息被再次发送属于另一类问题，需要额外的防重放设计。",
    "比较服务商掌握解密能力与用户独立保管秘密的两种假设。"
    "结合备份可用性、密钥泄露和设备损坏说明取舍，区分更换保护密钥与重新处理已有数据；"
    "不要把把密钥放在密文旁边且不加保护描述成有效隔离。",
    "区分恢复账号访问权限与恢复解密所需秘密。"
    "解释事先的恢复密钥、受保护备份等机制为何可能有用，以及它们可能增加的保管责任。"
    "不要声称所有加密服务都能通过客服或重置登录口令恢复内容。",
    "分别说明SM2的公钥密码用途、SM3的密码杂凑用途与SM4的对称加密用途。"
    "在一个抽象的信息传递场景中交代它们如何分工，避免把三者混成同一种加密算法。"
    "不要求全部算法都在每个步骤中出现，也不声称仅选用这些算法就自动满足合规要求。",
)


def build_article_prompt(
    title: str,
    scene: str,
    focus: str,
    style: str,
    index: int,
    concept_ids: tuple[str, ...] | None = None,
    min_chars: int = 700,
    max_chars: int = 1000,
    paragraphs: str = "4至7段",
    paragraph_guidance: str = "至少展开一个具体例子，并说明一个局限或常见误解。",
) -> str:
    """Specify audience, scenario, explanation goals, and accuracy boundaries."""
    selected_concepts = concept_ids or TOPIC_CONCEPTS[index]
    concept_lines = "\n".join(
        f"- {concept.label}：建议自然使用 {'、'.join(concept.terms[:4])}；{concept.prompt}"
        for concept in concept_specs(selected_concepts)
    )
    return f"""请写一篇可以直接向普通大学生发布的中文密码学科普文章。

【读者与阅读目标】
读者刚进入大学，会使用浏览器、聊天软件和云盘，但没有学过密码学、网络协议或高等数学。
读完后，读者应能用自己的话说明：场景里要解决什么问题，技术为什么有帮助，以及它仍然不能保证什么。

【本篇选题】
拟定标题：{title}
具体生活场景：{scene}
核心讲解重点：{focus}
叙述方式：{style}

【内容组织】
从上述场景中一个具体的疑问、担忧或选择切入，避免空泛介绍信息时代的重要性。
沿着问题展开解释必要概念，再讲清参与者之间发生的主要过程，使前后形成因果联系。
至少用一个贴合本场景的具体例子帮助理解；涉及假想消息、文件或金额时，明确它们只是示例。
可以使用生活类比，但要指出类比不能代表真实机制的地方，不要用类比代替原理解释。
交代这项技术生效需要的关键前提、能够解决的问题，以及至少一个相关的局限或常见误解。
结尾回到开头的场景，给出读者可以理解的认识或判断，不要突然转为产品推荐。
以上是逻辑要求，请根据叙述方式自然安排段落，不必按同一模板逐项列出。

【详细展开要求】
文章需要形成完整的解释链：场景中的问题、参与者和目标 → 必要概念 → 技术过程
或决策步骤 → 具体例子 → 成功所需的前提 → 不能解决的问题 → 回到场景的判断。
{paragraph_guidance}
如果篇幅较长，请通过新的例子、参与者视角、边界条件或取舍来增加信息，不要把同一
结论换词重复，也不要为了增加字数堆砌算法名称。每一段都应当承担上述链条中的一个
功能，段落之间要有因果或转折关系。

【本篇准确性检查】
{TOPIC_GUIDANCE[index]}

【本篇概念覆盖】
本篇只需围绕下列 {len(selected_concepts)} 个相关概念展开。每个概念至少在一个完整句子中
自然出现并得到解释；这些词是写作提示，不是术语表，也不是要求机械重复的候选词。每个
概念选择合适的表达即可，不要把多个概念集中列举或为了满足数量重复同一句话。
{concept_lines}
如果某个候选词会让句子不自然，应优先保证事实和语义连贯，可以使用同一概念的普通中文解释，
但不能把不同概念混为一谈。

【术语与语言】
首次使用必要术语时，紧接着用简单中文解释；缩写只有确有必要时才使用，并解释含义。
专业概念的名称保持一致，避免为了变换措辞混淆含义不同的技术。
只介绍服务于本篇问题的概念，不必把密码学知识全部串联进来；不要堆砌术语、算法名称或定义。
语气平实，句子长短自然变化，不使用营销口号、空泛赞美或绝对安全的承诺。
不编造统计数据、真实机构的操作流程、法规标准条款或参考文献；无需提供引文。

【长度与输出】
正文目标为{min_chars}至{max_chars}个汉字，以讲清问题为先；不要为了达到下限重复句子。
自然分段，通常{paragraphs}即可，不使用标题、小标题、编号列表、表格、代码块或复杂数学公式。
只输出文章正文，不输出拟定标题、文章提纲、字数说明或检查清单。
提交前自行检查概念、前提和因果关系，直接给出检查后的正文。"""


def _digest(text: str) -> str:
    return hashlib.new("sm3", text.encode("utf-8")).hexdigest()


def _write_json(path: Path, data) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def create_plan(
    output: Path,
    model: str,
    base_url: str,
    count: int = 10,
    length_profile: str = "standard",
) -> dict:
    if not 1 <= count <= len(TOPICS):
        raise ValueError("count must be between 1 and 10")
    if length_profile not in LENGTH_PROFILES:
        raise ValueError(f"length_profile must be one of {tuple(LENGTH_PROFILES)}")
    if (output / "plan.json").exists():
        raise FileExistsError("plan already exists; use generate to resume or a different output directory")
    output.mkdir(parents=True, exist_ok=True)
    profile = LENGTH_PROFILES[length_profile]
    articles = []
    for index, (title, scene, focus, style, concept_ids) in enumerate(TOPICS[:count], 1):
        prompt = build_article_prompt(
            title, scene, focus, style, index - 1, concept_ids,
            min_chars=int(profile["min_chars"]), max_chars=int(profile["max_chars"]),
            paragraphs=str(profile["paragraphs"]), paragraph_guidance=str(profile["guidance"]),
        )
        articles.append({"id": f"crypto-{index:02d}", "title": title,
                         "scene": scene, "focus": focus, "style": style,
                         "concept_ids": list(concept_ids),
                         "concepts": prompt_concept_rows(concept_ids), "prompt": prompt})
    plan = {
        "schema_version": "cryptography-natural-pilot-v3",
        "prompt_version": PROMPT_VERSION,
        "purpose": "lexicon-development-only",
        "model": model, "base_url": base_url.rstrip("/"),
        "length_profile": length_profile,
        "target_min_chars": int(profile["min_chars"]),
        "target_max_chars": int(profile["max_chars"]),
        "temperature": 0.8, "max_chars": int(profile["api_max_chars"]), "seed": None,
        "system_prompt": SYSTEM_PROMPT, "articles": articles,
    }
    _write_json(output / "plan.json", plan)
    preview = ["# Generation prompts", "", "## System prompt", "", SYSTEM_PROMPT, ""]
    for article in articles:
        preview.extend(["## " + article["id"], "", article["prompt"], ""])
    (output / "prompts.md").write_text("\n".join(preview), encoding="utf-8")
    catalog = ["# Cryptography popular-science pilot", "",
               "Audience: a university freshman without a cryptography background.",
               f"Ten natural articles, approximately {profile['min_chars']}-{profile['max_chars']} Chinese characters each ({length_profile} profile).",
               "Purpose: vocabulary development. Soft concept coverage guides the prose; no exact carrier or evidence quota.", ""]
    catalog.extend(f"{index}. {article['title']} — {article['scene']}"
                   for index, article in enumerate(articles, 1))
    (output / "catalog.md").write_text("\n".join(catalog) + "\n", encoding="utf-8")
    return plan


def load_plan(output: Path) -> dict:
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    if plan.get("schema_version") not in {
        "cryptography-natural-pilot-v1", "cryptography-natural-pilot-v2", "cryptography-natural-pilot-v3"
    }:
        raise ValueError("unsupported natural corpus plan")
    return plan


def _load_records(output: Path, plan: dict) -> list[dict]:
    rows = []
    for article in plan["articles"]:
        record = output / "records" / (article["id"] + ".json")
        if not record.exists():
            continue
        row = json.loads(record.read_text(encoding="utf-8"))
        if (row["id"] != article["id"] or row["prompt_sm3"] != _digest(article["prompt"])
                or row["text_sm3"] != _digest(row["text"])
                or row["plan_sm3"] != _digest(json.dumps(plan, ensure_ascii=False, sort_keys=True))):
            raise ValueError("saved sample does not match its plan or digest: " + article["id"])
        rows.append(row)
    return rows


def export_corpus(output: Path, plan: dict) -> list[dict]:
    rows = _load_records(output, plan)
    for row in rows:
        article_path = output / "articles" / (row["id"] + ".txt")
        if article_path.exists() and article_path.read_text(encoding="utf-8") != row["text"]:
            raise ValueError("article was edited; preserving it: " + str(article_path))
        if not article_path.exists():
            article_path.write_text(row["text"], encoding="utf-8")
    (output / "corpus.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    _write_json(output / "manifest.json", {
        "schema_version": plan["schema_version"], "purpose": plan["purpose"],
        "prompt_version": plan.get("prompt_version", "legacy"),
        "model": plan["model"], "base_url": plan["base_url"],
        "requested_articles": len(plan["articles"]), "completed_articles": len(rows),
        "generation_policy": "one API request per new article; fixed length profile and soft concept coverage guidance; no exact vocabulary or evidence quota; no length-based resampling",
        "length_profile": plan.get("length_profile", "legacy"),
        "target_min_chars": plan.get("target_min_chars", 600),
        "target_max_chars": plan.get("target_max_chars", 1600),
        "review_status": "not fact-checked or human-reviewed",
        "samples": [{**{key: row[key] for key in ("id", "characters", "prompt_sm3", "text_sm3", "plan_sm3", "quality_flags")},
                     "concept_ids": row.get("concept_ids", [])}
                    for row in rows],
    })
    return rows


def generate_corpus(output: Path, api_key: str, timeout: float = 120) -> list[dict]:
    plan = load_plan(output)
    client = DeepSeekCorpusGenerator(api_key, model=plan["model"], base_url=plan["base_url"], timeout=timeout)
    for folder in ("records", "articles"):
        (output / folder).mkdir(exist_ok=True)
    rows = export_corpus(output, plan)
    completed = {row["id"] for row in rows}
    for article in plan["articles"]:
        if article["id"] in completed:
            print(f"{article['id']}: already saved; skipping API request", flush=True)
            continue
        print(f"{article['id']}: generating {article['title']}", flush=True)
        text = client.request_text(
            article["prompt"], max_chars=plan["max_chars"], temperature=plan["temperature"],
            seed=plan["seed"], system_prompt=plan["system_prompt"],
        )
        if not text:
            raise ValueError("empty article returned: " + article["id"])
        flags = []
        target_min = int(plan.get("target_min_chars", 600))
        target_max = int(plan.get("target_max_chars", 1600))
        if not target_min <= len(text) <= target_max:
            flags.append(f"outside preferred {target_min}-{target_max} character range; retained")
        if text[-1] not in "。！？!?）)】]”\"":
            flags.append("possibly incomplete ending; review required")
        row = {
            **{key: article[key] for key in ("id", "title", "scene", "focus", "style")},
            "concept_ids": article.get("concept_ids", []),
            "length_profile": plan.get("length_profile", "legacy"),
            "text": text, "model": plan["model"], "purpose": plan["purpose"],
            "prompt_sm3": _digest(article["prompt"]), "text_sm3": _digest(text),
            "plan_sm3": _digest(json.dumps(plan, ensure_ascii=False, sort_keys=True)),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "characters": len(text), "quality_flags": flags,
        }
        # Save the response before derived exports, so interruption cannot
        # cause already-persisted completions to be requested again.
        with (output / "records" / (article["id"] + ".json")).open("x", encoding="utf-8") as target:
            json.dump(row, target, ensure_ascii=False, indent=2)
            target.write("\n")
        rows = export_corpus(output, plan)
        print(f"{article['id']}: saved {len(text)} characters", flush=True)
    return rows


def analyze_corpus(output: Path) -> dict:
    rows = _load_records(output, load_plan(output))
    assignments = {
        row["id"]: tuple(row.get("concept_ids", ()))
        for row in rows if row.get("concept_ids")
    }
    report = discover_vocabulary([(row["id"], row["text"]) for row in rows], assignments)
    _write_json(output / "vocabulary.json", report)
    _write_json(output / "keywords.json", {**report["keyword_review"], "keywords": report["reference_terms"]})
    keyword_lines = ["# Cryptography keyword review", "",
                     "Observed keywords are included for topic selection and contextual review.",
                     "Candidate forms require semantic and grammatical review; this file does not enable automatic replacements.",
                     "Raw substring counts include overlapping compounds and possible segmentation artifacts.", "",
                     "| Keyword | Occurrences | Documents | Policy | Difficulty | Candidate forms | Constraint |",
                     "| --- | ---: | ---: | --- | --- | --- | --- |"]
    keyword_lines.extend(
        f"| {item['term']} | {item['occurrences']} | {item['documents']} | {item['replacement_policy']} | {item['difficulty']} | {' / '.join(item['candidate_forms']) or 'Keep original'} | {item['constraint']} |"
        for item in report["reference_terms"]
    )
    (output / "keywords.md").write_text("\n".join(keyword_lines) + "\n", encoding="utf-8")
    summary = report["coverage_summary"]
    lines = ["# Natural cryptography corpus vocabulary", "",
             f"Documents: {len(rows)}; characters: {report['total_characters']}; "
             f"length profile: {load_plan(output).get('length_profile', 'legacy')}.",
             f"Mean independent evidence: {summary['mean_independent_evidence']:.2f}; "
             f"documents meeting 20 evidence: {summary['documents_meeting_20_evidence']}/{len(rows)}.",
             "", "This corpus is for lexicon development, not held-out evaluation.",
             "Counts overlap for nested reference terms. Candidate substrings are not validated words or synonyms.",
             "", "## Concept coverage", "",
             f"Targeted articles meeting all concepts: {report['concept_coverage']['documents_meeting_targets']}/{report['concept_coverage']['targeted_documents'] or 0}.",
             "| Article | Target concepts | Covered | Missing |", "| --- | ---: | ---: | --- |"]
    lines.extend(
        f"| {item['id']} | {len(item['target_concepts'])} | {len(item['covered_concepts'])} | {', '.join(item['missing_concepts']) or '—'} |"
        for item in report["concept_coverage"]["samples"]
    )
    lines.extend(["", "## Existing carrier coverage", "", "| Article | Characters | Evidence |",
                  "| --- | ---: | ---: |"])
    lines.extend(f"| {item['id']} | {item['characters']} | {item['carrier_evidence_count']} |"
                 for item in report["coverage"]["samples"])
    lines.extend(["", "## Existing vocabulary groups", "", "| Group | Alternatives | Raw occurrences | Selected evidence | Owner |",
                  "| --- | --- | ---: | ---: | --- |"])
    lines.extend(f"| {item['group_id']} | {' / '.join(item['alternatives'])} | {item['raw_occurrences']} | {item['selected_evidence']} | {item['independent_owner'] or 'lexical only'} |"
                 for item in report["existing_groups"])
    lines.extend(["", "## Observed reference terminology", "", "| Term | Occurrences | Documents |",
                  "| --- | ---: | ---: |"])
    lines.extend(f"| {item['term']} | {item['occurrences']} | {item['documents']} |"
                 for item in report["reference_terms"][:40])
    lines.extend(["", "## Discovered substrings requiring review", "", "| Substring | Occurrences | Documents |",
                  "| --- | ---: | ---: |"])
    lines.extend(f"| {item['text']} | {item['occurrences']} | {item['documents']} |"
                 for item in report["discovered_substrings"][:40])
    (output / "vocabulary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
