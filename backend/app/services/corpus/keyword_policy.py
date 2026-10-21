"""Review policies for cryptography keywords, separate from carrier groups.

Candidate forms are hypotheses for contextual review. This catalogue does not
authorize automatic replacement or change watermark evidence counts.
"""

from dataclasses import dataclass


KEYWORD_POLICY_VERSION = "cryptography-keyword-review-v1"


@dataclass(frozen=True)
class KeywordPolicy:
    replacement_policy: str
    difficulty: str
    candidate_forms: tuple[str, ...]
    constraint: str


_IDENTIFIERS = frozenset(("SM2", "SM3", "SM4", "AES", "RSA", "TLS", "HTTPS", "HMAC"))
_KEY_ROLES = frozenset(("密钥", "公钥", "私钥", "会话密钥"))
_DATA_ROLES = frozenset(("明文", "密文"))
_SECURITY_GOALS = frozenset(("完整性", "消息认证", "数字签名", "数字证书"))
_DISTINCT_OPERATIONS = frozenset((
    "加密", "解密", "对称加密", "非对称加密", "对称密码", "密钥交换", "密钥协商",
    "密钥生成", "密钥派生", "密钥轮换", "密钥恢复", "加盐", "随机数",
    "随机数生成器", "暴力破解", "字典攻击", "重放攻击", "中间人攻击",
    "前向安全", "端到端加密", "传输加密", "数据加密", "篡改",
))

# The constraints distinguish alternate names from shifts in scope, grammatical
# role, metaphors, and abbreviations that first require disambiguation.
_ALIAS_FAMILIES = (
    (("哈希", "散列", "杂凑"), "medium",
     "Review the full compound and grammatical role; do not turn an operation into its output or assert cryptographic properties of a general hash."),
    (("哈希函数", "散列函数"), "medium",
     "Alternate names for a hash function; preserve any cryptographic qualification and do not substitute a digest value."),
    (("哈希算法", "散列算法"), "medium",
     "Alternate names for a hash algorithm; preserve the algorithm's scope and do not substitute a digest value or a particular standard."),
    (("密码哈希函数", "密码杂凑函数"), "medium",
     "Keep the explicit cryptographic qualification; a general hash function is a broader concept."),
    (("哈希值", "散列值"), "medium",
     "Use only for the output value, not the algorithm or a complete authentication mechanism."),
    (("消息认证码", "消息鉴别码"), "medium",
     "Use for the same MAC concept; do not substitute a plain digest, digital signature, or a specific HMAC construction."),
    (("身份认证", "身份验证"), "medium",
     "Require identity-authentication context; retain formal definitions, quotations, and explicit comparisons."),
    (("公钥密码", "非对称密码"), "medium",
     "Use only for the general cryptographic category; do not change a particular algorithm, operation, or public-key value."),
)
_CONTEXT_FORMS = {
    "口令": (("登录口令", "登录密码"), "Only consider login-password contexts; preserve source terminology in definitions and never substitute a cryptographic key."),
    "密码": (("登录口令",), "Disambiguate password from cryptography, cipher, and compounds such as 密码学 before considering a rewrite."),
    "登录口令": (("登录密码",), "Use only for the same login credential, not an encryption key."),
    "登录密码": (("登录口令",), "Use only for the same login credential, not an encryption key."),
    "摘要": (("哈希值",), "Confirm a cryptographic output value; exclude article summaries, algorithm names, and noun compounds."),
    "消息摘要": (("消息散列值",), "Confirm a computed output value; do not expand or contract an algorithm name."),
    "数字指纹": (("哈希值",), "Disambiguate a digest metaphor from biometric fingerprints or device fingerprinting; definitions may explicitly contrast them."),
    "签名验证": (("验签",), "Check noun-versus-verb grammar and preserve public-key verification semantics."),
    "验签": (("验证签名",), "Check the surrounding sentence grammar; do not replace signing with verification."),
    "MAC": (("消息认证码",), "Expand only after identifying the abbreviation's meaning; preserve protocol notation and identifiers."),
    "盐值": (("随机盐值",), "Add the qualification only when the source actually specifies random salt generation."),
}


def keyword_policy(term: str) -> KeywordPolicy:
    """Classify a recognized keyword without making it a watermark carrier."""
    if term in _IDENTIFIERS:
        return KeywordPolicy("preserve_term", "high", (),
                             "Preserve the exact algorithm or protocol identifier; related names denote different objects. Modify surrounding prose if appropriate.")
    if term in _KEY_ROLES:
        return KeywordPolicy("preserve_term", "high", (),
                             "Preserve the key's technical role. Public keys, private keys, passwords, and metaphorical physical keys are not interchangeable.")
    if term in _DATA_ROLES:
        return KeywordPolicy("preserve_term", "high", (),
                             "Preserve whether data is plaintext or ciphertext; explanation is possible but does not supply a context-free synonym.")
    if term in _SECURITY_GOALS:
        return KeywordPolicy("preserve_term", "high", (),
                             "Preserve the security property or mechanism; encryption, signatures, certificates, and message authentication have distinct roles.")
    if term in _DISTINCT_OPERATIONS:
        return KeywordPolicy("preserve_term", "high", (),
                             "No interchangeable alternative is registered. Preserve operation, scope, and prerequisites; related operations must not be merged.")
    for forms, difficulty, constraint in _ALIAS_FAMILIES:
        if term in forms:
            return KeywordPolicy("review_alias", difficulty,
                                 tuple(form for form in forms if form != term), constraint)
    if term in _CONTEXT_FORMS:
        forms, constraint = _CONTEXT_FORMS[term]
        return KeywordPolicy("review_context", "high", forms, constraint)
    return KeywordPolicy("preserve_term", "high", (),
                         "No validated replacement is registered. Keep the keyword for topic and context selection and review complete phrases separately.")
