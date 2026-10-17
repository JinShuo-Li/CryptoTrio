"""Fixed candidate groups; interchangeability still needs contextual review."""

import re
import unicodedata
from dataclasses import dataclass

LEXICON_VERSION = "zh-expressions-v2"


@dataclass(frozen=True)
class ExpressionGroup:
    group_id: str
    alternatives: tuple[str, str]


GROUPS = (
    ExpressionGroup("g01", ("提高", "提升")),
    ExpressionGroup("g02", ("因此", "所以")),
    ExpressionGroup("g03", ("此外", "另外")),
    ExpressionGroup("g04", ("例如", "比如")),
    ExpressionGroup("g05", ("然而", "但是")),
    ExpressionGroup("g06", ("总体而言", "总的来说")),
    ExpressionGroup("g07", ("换言之", "也就是说")),
    ExpressionGroup("g08", ("简而言之", "简单来说")),
    ExpressionGroup("g09", ("与此同时", "同时")),
    ExpressionGroup("g10", ("采用", "使用")),
    ExpressionGroup("g11", ("有效", "有力")),
    ExpressionGroup("g12", ("促进", "推动")),
    ExpressionGroup("g13", ("降低", "减少")),
    ExpressionGroup("g14", ("显著", "明显")),
    ExpressionGroup("g15", ("尤其", "特别")),
    ExpressionGroup("g16", ("通常", "一般")),
    # Technical-document pairs selected for stable meaning and broad usage.
    ExpressionGroup("g17", ("增加", "增添")),
    ExpressionGroup("g18", ("包含", "包括")),
    ExpressionGroup("g19", ("建立", "构建")),
    ExpressionGroup("g20", ("分析", "解析")),
    ExpressionGroup("g21", ("保存", "存储")),
    ExpressionGroup("g22", ("验证", "校验")),
    ExpressionGroup("g23", ("应用", "运用")),
    ExpressionGroup("g24", ("选择", "选用")),
)

WORD_TO_GROUP = {word: group for group in GROUPS for word in group.alternatives}
if len(WORD_TO_GROUP) != len(GROUPS) * 2:
    raise ValueError("An expression must belong to exactly one group.")

# Longest matches first, including expressions that contain another alternative.
EXPRESSION_PATTERN = re.compile(
    "|".join(re.escape(word) for word in sorted(WORD_TO_GROUP, key=lambda w: (-len(w), w)))
)
SENTENCE_PATTERN = re.compile(r"[^。！？!?；;\r\n]+")


def canonicalize(sentence: str) -> str:
    normalized = unicodedata.normalize("NFKC", sentence)
    normalized = "".join(character for character in normalized if not character.isspace())
    return EXPRESSION_PATTERN.sub(
        lambda match: "<" + WORD_TO_GROUP[match.group()].group_id + ">", normalized
    )
