"""Curated experimental terminology pairs; not a general synonym dictionary.

Weights are initial carrier sampling rates, not measured semantic confidence.
Context cues restrict technical readings; model or human review is still
needed to assess meaning preservation in each publication setting.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExpressionGroup:
    group_id: str
    alternatives: tuple[str, str]
    domain: str = "general"
    kind: str = "expression"
    weight: float = 1.0
    context_cues: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.alternatives) != 2 or len(set(self.alternatives)) != 2 or not all(self.alternatives):
            raise ValueError("expression groups require two distinct non-empty alternatives")
        if not 0 < self.weight <= 1:
            raise ValueError("carrier weight must be in (0, 1]")


SECURITY_CUES = ("安全", "用户", "账号", "账户", "登录", "权限", "攻击", "系统")
SOFTWARE_CUES = ("软件", "程序", "开发", "代码", "测试", "接口", "服务", "系统")
ML_CUES = ("模型", "学习", "训练", "样本", "预测", "评估", "分类", "算法")
CRYPTO_CUES = (
    "密码学", "加密", "解密", "密钥", "公钥", "私钥", "哈希", "散列",
    "摘要", "认证", "签名", "口令", "密码", "完整性", "消息", "算法",
    "SM2", "SM3", "SM4", "HTTPS", "TLS",
)

DOMAIN_GROUPS = (
    ExpressionGroup("sec01", ("身份认证", "身份验证"), "information-security", "noun", 0.90, SECURITY_CUES),
    ExpressionGroup("sec02", ("访问控制", "存取控制"), "information-security", "noun", 0.85, SECURITY_CUES),
    ExpressionGroup("sec03", ("访问权限", "存取权限"), "information-security", "noun", 0.85, SECURITY_CUES),
    ExpressionGroup("sec04", ("审计日志", "审计记录"), "information-security", "noun", 0.60, SECURITY_CUES),
    ExpressionGroup("sec05", ("恶意软件", "恶意程序"), "information-security", "noun", 0.80, SECURITY_CUES),
    ExpressionGroup("sec06", ("安全漏洞", "安全缺陷"), "information-security", "noun", 0.60, SECURITY_CUES),
    ExpressionGroup("sw01", ("软件缺陷", "软件瑕疵"), "software-engineering", "noun", 0.65, SOFTWARE_CUES),
    ExpressionGroup("sw02", ("接口文档", "接口说明文档"), "software-engineering", "noun", 0.85, SOFTWARE_CUES),
    ExpressionGroup("sw03", ("单元测试", "单元级测试"), "software-engineering", "noun", 0.90, SOFTWARE_CUES),
    ExpressionGroup("sw04", ("版本控制", "版本管理"), "software-engineering", "noun", 0.55, SOFTWARE_CUES),
    ExpressionGroup("sw05", ("调用栈", "调用堆栈"), "software-engineering", "noun", 0.90, SOFTWARE_CUES),
    ExpressionGroup("sw06", ("运行环境", "执行环境"), "software-engineering", "noun", 0.70, SOFTWARE_CUES),
    ExpressionGroup("ml01", ("训练数据集", "训练集"), "machine-learning", "noun", 0.90, ML_CUES),
    ExpressionGroup("ml02", ("验证数据集", "验证集"), "machine-learning", "noun", 0.90, ML_CUES),
    ExpressionGroup("ml03", ("测试数据集", "测试集"), "machine-learning", "noun", 0.90, ML_CUES),
    ExpressionGroup("ml04", ("特征向量", "特征矢量"), "machine-learning", "noun", 0.90, ML_CUES),
    ExpressionGroup("ml05", ("标注数据", "已标注数据"), "machine-learning", "noun", 0.70, ML_CUES),
    ExpressionGroup("ml06", ("推理阶段", "推断阶段"), "machine-learning", "noun", 0.60, ML_CUES),
    # Cryptography aliases selected for a first carrier experiment. These are
    # narrower than general prose synonyms and remain subject to review.
    ExpressionGroup("cr01", ("哈希函数", "散列函数"), "cryptography", "noun", 0.85, CRYPTO_CUES),
    ExpressionGroup("cr02", ("哈希值", "散列值"), "cryptography", "noun", 0.75, CRYPTO_CUES),
    ExpressionGroup("cr03", ("哈希算法", "散列算法"), "cryptography", "noun", 0.85, CRYPTO_CUES),
    ExpressionGroup("cr04", ("消息认证码", "消息鉴别码"), "cryptography", "noun", 0.65, CRYPTO_CUES),
    ExpressionGroup("cr05", ("公钥密码", "非对称密码"), "cryptography", "noun", 0.65, CRYPTO_CUES),
    ExpressionGroup("cr06", ("登录口令", "登录密码"), "cryptography", "noun", 0.80, CRYPTO_CUES),
)

DOMAINS = ("general", "information-security", "software-engineering", "machine-learning", "cryptography")
