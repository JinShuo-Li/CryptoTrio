"""Descriptive vocabulary discovery for unmodified Chinese prose.

Chinese substrings are discovery candidates, not segmented words or synonyms.
The reference vocabulary is used only after generation and never in prompts.
"""

import re
from collections import Counter
from dataclasses import asdict

from app.services.watermark.coverage import coverage_report
from app.services.watermark.features import IndependentFeatureWatermarker
from app.services.watermark.lexicon import EXPRESSION_PATTERN, GROUPS, WORD_TO_GROUP
from .concepts import concept_coverage_report
from .generator import _group_evidence_counts
from .keyword_policy import KEYWORD_POLICY_VERSION, keyword_policy


REFERENCE_TERMS = tuple(dict.fromkeys((
    "密码学", "加密", "解密", "明文", "密文", "密钥", "公钥", "私钥",
    "对称加密", "非对称加密", "对称密码", "公钥密码", "非对称密码",
    "密钥交换", "密钥协商", "会话密钥", "密钥管理", "密钥生成", "密钥派生",
    "哈希", "散列", "杂凑", "哈希函数", "散列函数", "哈希算法", "散列算法",
    "密码杂凑函数",
    "摘要", "消息摘要", "数字指纹", "完整性", "篡改", "完整性校验",
    "数字签名", "签名验证", "验签", "身份认证", "身份验证",
    "消息认证码", "消息鉴别码", "消息认证", "数字证书", "证书颁发机构",
    "认证机构", "口令", "密码", "盐值", "加盐", "随机数", "随机数生成器",
    "暴力破解", "字典攻击", "重放攻击", "中间人攻击", "前向安全",
    "端到端加密", "传输加密", "数据加密", "备份", "密钥轮换", "密钥恢复",
    "访问控制", "访问权限", "审计日志", "审计记录", "安全漏洞",
    "TLS", "HTTPS", "HMAC", "MAC", "SM2", "SM3", "SM4", "AES", "RSA",
    "哈希值", "散列值", "密码哈希函数", "登录口令", "登录密码", "非对称密码",
)))
_HAN_RUN = re.compile(r"[\u4e00-\u9fff]+")
_EDGE_STOP = frozenset("的了是在和与而也就这那把被对从到为以于它你我们着地得将让一个种能可以及不有会要中上下来去其所当如果因为")


def _examples(samples, phrase, limit=2):
    examples = []
    for sample_id, text in samples:
        start = text.find(phrase)
        if start >= 0:
            examples.append({"id": sample_id, "context": text[max(0, start - 24):start + len(phrase) + 32]})
        if len(examples) >= limit:
            break
    return examples


def discover_vocabulary(
    samples: list[tuple[str, str]],
    concept_assignments: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, object]:
    """Report observed vocabulary, unknown substrings, and detector coverage."""
    coverage = coverage_report(samples)
    concept_coverage = concept_coverage_report(samples, concept_assignments)
    terms = []
    for term in REFERENCE_TERMS:
        counts = [text.count(term) for _, text in samples]
        if sum(counts):
            terms.append({"term": term, "occurrences": sum(counts),
                          "documents": sum(count > 0 for count in counts),
                          **asdict(keyword_policy(term)),
                          "examples": _examples(samples, term)})
    terms.sort(key=lambda item: (-item["documents"], -item["occurrences"], item["term"]))

    occurrences, documents = Counter(), Counter()
    for _, text in samples:
        local = Counter()
        for run in _HAN_RUN.findall(text):
            for length in range(2, 7):
                local.update(run[index:index + length] for index in range(len(run) - length + 1))
        occurrences.update(local)
        documents.update(local.keys())
    candidates = {
        term for term, count in occurrences.items()
        if count >= 3 and documents[term] >= 2
        and term[0] not in _EDGE_STOP and term[-1] not in _EDGE_STOP
        and term not in REFERENCE_TERMS
    }
    # Suppress fragments mostly accounted for by a one-character extension.
    fragments = set()
    for extended, count in occurrences.items():
        if len(extended) < 3:
            continue
        for fragment in (extended[:-1], extended[1:]):
            if fragment in candidates and count >= 0.8 * occurrences[fragment]:
                fragments.add(fragment)
    candidates -= fragments
    ordered = sorted(candidates, key=lambda term: (-documents[term], -occurrences[term], -len(term), term))[:60]

    group_counts, group_documents, group_evidence = Counter(), Counter(), Counter()
    for _, text in samples:
        local = Counter(WORD_TO_GROUP[match.group()].group_id for match in EXPRESSION_PATTERN.finditer(text))
        group_counts.update(local)
        group_documents.update(local.keys())
        group_evidence.update(_group_evidence_counts(text))
    groups = [
        {"group_id": group.group_id, "alternatives": group.alternatives,
         "domain": group.domain, "weight": group.weight,
         "raw_occurrences": group_counts[group.group_id],
         "documents": group_documents[group.group_id],
         "selected_evidence": group_evidence[group.group_id],
         "independent_owner": IndependentFeatureWatermarker.channel_for_group(group.group_id)}
        for group in GROUPS if group_counts[group.group_id]
    ]
    groups.sort(key=lambda item: (-item["selected_evidence"], item["group_id"]))
    evidence = [item["carrier_evidence_count"] for item in coverage["samples"]]
    return {
        "analysis_version": "cryptography-vocabulary-v3-concept-coverage",
        "purpose": "lexicon development; not held-out evaluation",
        "documents": len(samples),
        "total_characters": sum(len(text) for _, text in samples),
        "counting_notes": [
            "Reference terms use case-sensitive substring counts; nested terms overlap.",
            "Discovered 2-6 character substrings are not segmented words or synonym pairs.",
            "Exact vocabulary and evidence quotas are not supplied; natural generation may use soft concept targets.",
        ],
        "concept_coverage": concept_coverage,
        "reference_terms": terms,
        "keyword_review": {
            "policy_version": KEYWORD_POLICY_VERSION,
            "purpose": "Keyword selection and contextual review; does not register automatic watermark replacements.",
            "observed_keywords": len(terms),
            "preserve_term": sum(item["replacement_policy"] == "preserve_term" for item in terms),
            "review_alias": sum(item["replacement_policy"] == "review_alias" for item in terms),
            "review_context": sum(item["replacement_policy"] == "review_context" for item in terms),
        },
        "discovered_substrings": [
            {"text": term, "occurrences": occurrences[term], "documents": documents[term],
             "status": "requires human term and semantic review", "examples": _examples(samples, term)}
            for term in ordered
        ],
        "existing_groups": groups,
        "coverage_summary": {
            "mean_independent_evidence": sum(evidence) / len(evidence),
            "min_independent_evidence": min(evidence),
            "max_independent_evidence": max(evidence),
            "documents_meeting_20_evidence": sum(count >= 20 for count in evidence),
        },
        "coverage": coverage,
    }
