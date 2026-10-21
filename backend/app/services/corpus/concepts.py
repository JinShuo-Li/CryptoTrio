"""Concept coverage targets for natural cryptography prose.

Concept targets guide article generation without turning the prose into a
watermark-word checklist. The term lists are reporting cues, not synonym
groups or automatic replacement permissions.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ConceptSpec:
    concept_id: str
    label: str
    terms: tuple[str, ...]
    prompt: str


CONCEPTS = (
    ConceptSpec(
        "transport_protection", "传输保护", ("HTTPS", "TLS", "传输加密", "会话密钥"),
        "说明浏览器、服务器和旁观者之间分别能看到什么，以及连接保护的边界。",
    ),
    ConceptSpec(
        "symmetric_encryption", "对称加密", ("对称加密", "对称密码", "会话密钥"),
        "说明同一秘密如何参与加密和解密，以及双方如何面对共享秘密的保管问题。",
    ),
    ConceptSpec(
        "public_key_cryptography", "公钥密码", ("公钥密码", "非对称密码", "公钥", "私钥"),
        "区分公开信息与私有信息，说明公钥密码的类别和具体操作不能混为一谈。",
    ),
    ConceptSpec(
        "hash_integrity", "哈希与完整性", ("哈希函数", "散列函数", "哈希值", "散列值", "完整性", "校验值"),
        "说明输入如何得到摘要结果，以及比较结果能够发现什么、不能证明什么。",
    ),
    ConceptSpec(
        "digital_signature", "数字签名与证书", ("数字签名", "签名验证", "验签", "数字证书"),
        "说明签名者、验证者和可信公钥之间的关系，并区分签名、加密和证书。",
    ),
    ConceptSpec(
        "password_storage", "口令保护", ("登录口令", "登录密码", "口令", "盐值", "加盐", "密码哈希函数"),
        "区分登录口令、加密密钥和口令散列，解释盐值或专用机制解决的问题。",
    ),
    ConceptSpec(
        "message_authentication", "消息认证", ("消息认证码", "消息鉴别码", "消息认证", "防重放"),
        "说明消息内容与认证信息如何关联，并区分完整性、来源认证和防重放。",
    ),
    ConceptSpec(
        "key_management", "密钥管理", ("密钥管理", "密钥生成", "密钥派生", "密钥轮换", "密钥恢复"),
        "围绕生成、保存、恢复或轮换中的一个具体选择，说明密钥生命周期的取舍。",
    ),
    ConceptSpec(
        "commercial_algorithms", "SM2、SM3、SM4 的分工", ("SM2", "SM3", "SM4"),
        "只在需要时分别说明三类算法的用途，不把它们统称为同一种加密算法。",
    ),
)

CONCEPT_BY_ID = {concept.concept_id: concept for concept in CONCEPTS}

# Each topic gets a small, related subset. Keeping this separate from the
# prompt text makes the target auditable and lets analysis report missing
# concepts without treating every article as a glossary.
TOPIC_CONCEPTS = (
    ("transport_protection", "public_key_cryptography", "digital_signature"),
    ("symmetric_encryption", "key_management"),
    ("public_key_cryptography", "transport_protection", "key_management"),
    ("hash_integrity", "digital_signature", "public_key_cryptography"),
    ("digital_signature", "public_key_cryptography", "hash_integrity"),
    ("password_storage", "hash_integrity", "key_management"),
    ("message_authentication", "hash_integrity", "key_management"),
    ("symmetric_encryption", "key_management", "password_storage"),
    ("key_management", "password_storage", "symmetric_encryption"),
    ("commercial_algorithms", "public_key_cryptography", "symmetric_encryption", "hash_integrity"),
)


def concept_specs(concept_ids: tuple[str, ...] | list[str]) -> tuple[ConceptSpec, ...]:
    """Resolve and validate an ordered set of concept IDs."""
    if not concept_ids:
        raise ValueError("at least one concept is required")
    if len(set(concept_ids)) != len(concept_ids):
        raise ValueError("concept IDs must be unique")
    try:
        return tuple(CONCEPT_BY_ID[concept_id] for concept_id in concept_ids)
    except KeyError as exc:
        raise ValueError(f"unknown concept: {exc.args[0]}") from exc


def analyze_concept_text(text: str, concept_ids: tuple[str, ...] | None = None) -> dict[str, object]:
    """Count descriptive concept cues in one article.

    Counts are substring observations for review. They do not perform Chinese
    segmentation and do not approve a term for watermark replacement.
    """
    specs = concept_specs(concept_ids) if concept_ids else CONCEPTS
    rows = []
    for concept in specs:
        term_counts = {term: text.count(term) for term in concept.terms if text.count(term)}
        rows.append({
            "concept_id": concept.concept_id,
            "label": concept.label,
            "occurrences": sum(term_counts.values()),
            "matched_terms": term_counts,
            "covered": bool(term_counts),
        })
    return {"concepts": rows}


def concept_coverage_report(
    samples: list[tuple[str, str]],
    assignments: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, object]:
    """Summarize observed and topic-targeted concept coverage."""
    assignments = assignments or {}
    rows = []
    document_counts = Counter()
    occurrence_counts = Counter()
    documents_with_targets = 0
    documents_meeting_targets = 0
    target_ratios = []
    for sample_id, text in samples:
        target_ids = tuple(assignments.get(sample_id, ()))
        concepts = analyze_concept_text(text)["concepts"]
        observed = [row["concept_id"] for row in concepts if row["covered"]]
        for row in concepts:
            if row["covered"]:
                document_counts[row["concept_id"]] += 1
                occurrence_counts[row["concept_id"]] += row["occurrences"]
        covered = [concept_id for concept_id in target_ids if concept_id in observed]
        missing = [concept_id for concept_id in target_ids if concept_id not in covered]
        if target_ids:
            documents_with_targets += 1
            target_ratios.append(len(covered) / len(target_ids))
            if not missing:
                documents_meeting_targets += 1
        rows.append({
            "id": sample_id,
            "target_concepts": list(target_ids),
            "covered_concepts": covered,
            "missing_concepts": missing,
            "target_coverage": len(covered) / len(target_ids) if target_ids else None,
            "observed_concepts": observed,
            "details": concepts,
        })
    return {
        "version": "cryptography-concept-coverage-v1",
        "samples": rows,
        "concepts": [
            {"concept_id": concept.concept_id, "label": concept.label,
             "documents": document_counts[concept.concept_id],
             "occurrences": occurrence_counts[concept.concept_id]}
            for concept in CONCEPTS
        ],
        "targeted_documents": documents_with_targets,
        "documents_meeting_targets": documents_meeting_targets,
        "mean_target_coverage": (
            sum(target_ratios) / len(target_ratios) if target_ratios else None
        ),
    }


def prompt_concept_rows(concept_ids: tuple[str, ...]) -> list[dict[str, object]]:
    """Return a serializable prompt/catalog view of selected concepts."""
    return [asdict(concept) for concept in concept_specs(concept_ids)]
