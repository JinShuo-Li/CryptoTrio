"""Context-limited prose carriers and deterministic, variant-invariant guards.

These rules operate on canonical group markers, never the selected alternative.
They are conservative heuristics for cryptography prose, not semantic parsing.
"""

import re

from .domain_terms import ExpressionGroup


PROSE_RULE_VERSION = "canonical-prose-guards-v1"
PROSE_GROUPS = (
    ExpressionGroup("p01", ("如果", "假如"), kind="prose"),
    ExpressionGroup("p02", ("即使", "即便"), kind="prose"),
    ExpressionGroup("p03", ("无论", "不论"), kind="prose"),
    ExpressionGroup("p04", ("不一定", "未必"), kind="prose"),
    ExpressionGroup("p05", ("此时", "这时"), kind="prose"),
    ExpressionGroup("p06", ("随后", "接着"), kind="prose"),
    ExpressionGroup("p07", ("生成", "产生"), kind="prose"),
    ExpressionGroup("p08", ("确认", "核实"), kind="prose"),
    ExpressionGroup("p09", ("检查", "核查"), kind="prose"),
    ExpressionGroup("p10", ("核对", "比对"), kind="prose"),
    ExpressionGroup("p11", ("修改", "更改"), kind="prose"),
    ExpressionGroup("p12", ("获取", "取得"), kind="prose"),
    ExpressionGroup("p13", ("传输", "传送"), kind="prose"),
    ExpressionGroup("p14", ("发送者", "发送方"), kind="prose"),
    ExpressionGroup("p15", ("接收者", "接收方"), kind="prose"),
    ExpressionGroup("p16", ("攻击者", "攻击方"), kind="prose"),
    ExpressionGroup("p17", ("保持", "维持"), kind="prose"),
    ExpressionGroup("p18", ("说明", "表明"), kind="prose"),
)

# Marker-based patterns also protect the opposite form, including after other
# carriers in the sentence have been rewritten. Long compounds are protected
# before verb-object rules are considered.
_PROTECTED = tuple(re.compile(pattern) for pattern in (
    r"<p07>(?:算法|器|式|函数|机制|协议|方法|流程)",
    r"(?:密钥|公钥|私钥|随机数|口令|签名|证书)的?<p07>(?:算法|器|函数|机制|协议|方法|流程)",
    r"<p08>(?:消息|报文|帧|位|码|包|按钮|键)",
    r"<p09>(?:和|与)?(?:<g22>)?算法",
    r"<p09>(?:器|函数|码|算法|点|表)",
    r"<p10>(?:函数|算法|表)",
    r"<p11>(?:时间|日期|日志|记录|器)",
    r"<p12>(?:函数|算法|器)",
    r"<p13>(?:层|控制协议|协议|加密|保护|安全|方式|过程|效率|路径|线路|机制)",
    r"<g21>(?:器|空间|介质|系统|设备|过程|容量|开销|结构|格式|服务|引擎)",
    r"(?:语法|词法|静态|动态|DNS|句法|语义)<g20>",
    r"<g20>(?:器|算法|函数|表达式|树|协议|域名)",
    r"<g23>(?:程序|层|商店|软件|接口|场景)",
    r"(?:<p14>|<p15>|<p16>)(?:字段|标识符|变量|参数名)",
))

_OBJECTS = {
    "g20": ("问题", "风险", "原因", "结果", "情况", "威胁"),
    "g23": ("到", "于", "这种", "这个", "该", "这些", "技术", "方法", "算法"),
    "p08": ("对面", "对方", "身份", "来源", "文件", "公钥", "网站", "这", "消息", "发送"),
    "p09": ("文件", "内容", "完整性", "结果", "来源", "证书", "数据", "消息"),
    "p10": ("文件", "哈希值", "散列值", "校验值", "摘要", "网址", "域名", "指纹", "公钥"),
    "p11": ("文件", "内容", "数据", "消息", "配置", "参数", "设置"),
    "p12": ("文件", "数据", "密钥", "公钥", "私钥", "口令", "权限", "证书"),
    "p17": ("一致", "稳定", "不变", "同步", "相同", "完整"),
}
_ROLE_CUES = ("安全", "密钥", "公钥", "私钥", "消息", "文件", "数据", "加密", "签名", "系统", "网站", "密码", "身份")


def allows_prose_carrier(group_id: str, canonical: str, start: int, end: int) -> bool:
    """Require the same grammatical/contextual gate for both alternatives."""
    marker = "<" + group_id + ">"
    if group_id.startswith("p"):
        if re.search(re.escape(marker) + r"(?:和|与|、|或)" + re.escape(marker), canonical):
            return False
        if group_id in ("p14", "p15", "p16") and canonical.count(marker) > 1:
            return False
    for pattern in _PROTECTED:
        if any(match.start() < end and start < match.end() for match in pattern.finditer(canonical)):
            return False
    left, right = canonical[:start], canonical[end:]
    # Canonical markers in the object list must follow neighboring rewrites too.
    canonical_objects = {
        "哈希值": "<cr02>", "散列值": "<cr02>", "公钥密码": "<cr05>",
        "文件": "文件", "消息": "消息",
    }
    if group_id in _OBJECTS:
        objects = tuple(canonical_objects.get(word, word) for word in _OBJECTS[group_id])
        tail = re.sub(r"^(?:了|一下|其|该|这些|这个|这份|这段|这条|这把|的)*", "", right)
        if not tail.startswith(objects):
            return False
    if group_id == "p07":
        tail = re.sub(r"^(?:了|一下)", "", right)
        if not re.match(
            r"(?:一对|一把|一个|一段|一份)?(?:新的?|独立的?|随机的?|临时的?)*"
            r"(?:密钥|公钥|私钥|随机数|随机值|数字签名|签名|<cr02>)", tail
        ):
            return False
    if group_id == "g02" and (left.endswith("之") or right.startswith("然")):
        return False
    if group_id == "g05" and any(word in left for word in ("虽然", "尽管")):
        return False
    if group_id == "p06" and left and left[-1] not in "，,:：":
        return False
    if group_id == "p13":
        if not any(cue in left[-20:] or cue in right[:20] for cue in ("消息", "数据", "内容", "文件", "密文", "明文", "报文")):
            return False
    if group_id in ("p14", "p15", "p16"):
        if not any(cue in canonical for cue in _ROLE_CUES):
            return False
    if group_id == "p18":
        if not re.search(r"(?:这|结果|现象|事实|例子|对比|实验)(?:就|也|已经|可以|并不|并不能|不能|也不|不|只|只能|也只能|能)?$", left):
            return False
    return True
