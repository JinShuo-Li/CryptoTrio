"""Conservative authored constructions for the first Cilin semantic review.

These are experimental agent-reviewed hypotheses, not a human validation set.
Each core pair must also occur together in a cleaned dictionary entry.
"""

REVIEW_VERSION = "cilin-construction-review-v2"

# Context narrows a core sense. No rule approves the bare core globally.
CONSTRUCTIONS = (
    ("用于", "用来", "", ("加密", "签名", "验证", "检测", "保护", "存储", "传输"),
     "Purpose of an operation; preserve the following object."),
    ("疑问", "问题", "回答这个", ("",), "An explicitly answered question, not an accident or fault."),
    ("根据", "依据", "", ("规定", "要求", "规则", "约定", "结果", "证据"),
     "A stated basis for an action or conclusion."),
    ("依照", "按照", "", ("规定", "要求", "规则", "流程", "约定", "标准"),
     "Conformance to an explicit prescription."),
    ("应该", "应当", "", ("注意", "避免", "保留", "检查", "遵守", "更换", "确认"),
     "Normative advice; neither alternative weakens it to possibility."),
    ("仍然", "依然", "", ("存在", "有效", "需要", "保持", "能够", "可以"),
     "Continuation of an already established state or ability."),
    ("立刻", "立即", "", ("更换", "停止", "删除", "检查", "采取行动"),
     "An immediate action, excluding named technical operations."),
    ("逐渐", "渐渐", "", ("变化", "减少", "恢复", "消失", "增多"),
     "Gradual change; do not substitute procedural steps for elapsed change."),
    ("经常", "时常", "", ("出现", "发生", "遇到"),
     "Qualitative recurring events; quantitative frequency still needs review."),
    ("允许", "容许", "", ("访问", "读取", "修改"),
     "Permission for an operation, not agreement to an assertion."),
    ("删除", "删去", "", ("文件", "记录", "内容", "数据"),
     "Removal of the same object; preserve quoted command names."),
    ("获得", "得到", "", ("结果", "许可", "授权"),
     "Acquisition of an explicit result or permission."),
    ("识别", "辨识", "", ("身份", "来源", "特征"),
     "Recognition of the same property rather than authorization."),
    ("别人", "他人", "", ("的数据", "的文件", "的身份", "的信息", "的隐私"),
     "An unspecified other person; exclude literal names or glossary definitions."),
    ("计算机", "电脑", "使用", ("",), "Use of a computer, not a scientific discipline or component."),
    ("计算机", "电脑", "这台", ("",), "The same explicitly referenced computing device."),
    ("计算机", "电脑", "一台", ("",), "An individual computing device."),
    ("并且", "而且", "", ("可以", "能够", "不会"),
     "Additive predicates; inspect discourse emphasis in publication review."),
    ("也许", "或许", "", ("需要", "存在", "可以"),
     "Epistemic possibility, not an alternative question."),
    ("不但", "不仅", "", ("如此",), "The established additive construction."),
    ("看起来", "看上去", "", ("像", "很", "似乎"),
     "An apparent observation, not literal visual direction."),
)

DIRECT_PAIRS = (
    ("本次", "此次", "Reference to the current occurrence."),
    ("每日", "每天", "Daily recurrence; exclude identifiers and quoted labels."),
    ("两回事", "两码事", "A complete idiomatic contrast; slight register variation remains."),
)

REJECT_PAIRS = (
    ("如果", "只要", "Condition framing and logical sufficiency differ."),
    ("所以", "之所以", "Different causal constructions."),
    ("或者", "还是", "Declarative alternatives and alternative questions differ."),
    ("保管", "管理", "Custody is narrower than management."),
    ("缓解", "解决", "Mitigation does not imply resolution."),
    ("前端", "前者", "Technical endpoint and discourse referent differ."),
    ("实体", "实业", "Concrete entity and industry differ."),
    ("主机", "长机", "Computer host and lead aircraft differ."),
    ("无损", "无害", "Losslessness does not imply harmlessness."),
    ("你们", "尔等", "Modern conversational and archaic register differ."),
    ("开学", "始业", "Uncommon counterpart changes modern prose register."),
    ("对面", "对门", "Opposite position and opposite doorway differ."),
    ("事项", "须知", "An item and instructions/required knowledge differ."),
    ("同一", "相同", "Identity and similarity/equality can differ."),
    ("公开", "明文", "Disclosure and plaintext/explicit wording differ."),
    ("复旧", "复古", "Observed inside 恢复旧数据; substring rewriting corrupts the sentence."),
    ("设卡", "立卡", "Observed across the boundary in 假设卡片."),
    ("里带", "内胎", "Observed across the boundary in 名字里带; not a tire reference."),
    ("后影", "背影", "Observed across the boundary in 泄露后影响."),
    ("张力", "拉力", "Conceptual tension is not a physical tensile force."),
    ("退役", "退伍", "Key retirement is not military discharge."),
    ("存档", "归档", "Stored reference data and the act of filing differ."),
    ("教室", "讲堂", "A classroom need not be a lecture hall."),
    ("运算", "演算", "Cryptographic computation needs a narrower technical-context review."),
)


def review_proposals():
    rows = []
    for a, b, prefix, suffixes, reason in CONSTRUCTIONS:
        for suffix in suffixes:
            rows.append({"source": prefix + a + suffix, "target": prefix + b + suffix,
                         "source_core": a, "target_core": b, "prefix": prefix,
                         "suffix": suffix, "review_note": reason,
                         "review_type": "agent_reviewed_construction"})
    rows.extend({"source": a, "target": b, "source_core": a, "target_core": b,
                 "prefix": "", "suffix": "", "review_note": reason,
                 "review_type": "agent_reviewed_expression"} for a, b, reason in DIRECT_PAIRS)
    return rows
