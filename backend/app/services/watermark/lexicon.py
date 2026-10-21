"""Fixed candidate groups; interchangeability still needs contextual review."""

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict

from .domain_terms import DOMAIN_GROUPS, DOMAINS, ExpressionGroup
from .prose_terms import PROSE_GROUPS, PROSE_RULE_VERSION, allows_prose_carrier

LEXICON_VERSION = "zh-expressions-v5-contextual-prose"
CARRIER_POLICY_VERSION = "context-weighted-sm3-v1"
ANCHOR_WINDOW = 16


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
) + DOMAIN_GROUPS + PROSE_GROUPS

WORD_TO_GROUP = {word: group for group in GROUPS for word in group.alternatives}
if len(WORD_TO_GROUP) != len(GROUPS) * 2:
    raise ValueError("An expression must belong to exactly one group.")

# Longest matches first, including expressions that contain another alternative.
EXPRESSION_PATTERN = re.compile(
    "|".join(re.escape(word) for word in sorted(WORD_TO_GROUP, key=lambda w: (-len(w), w)))
)
SENTENCE_PATTERN = re.compile(r"[^。！？!?；;\r\n]+")


def canonicalize(sentence: str, *, catalog=None) -> str:
    pattern = EXPRESSION_PATTERN if catalog is None else catalog.EXPRESSION_PATTERN
    words = WORD_TO_GROUP if catalog is None else catalog.WORD_TO_GROUP
    normalized = unicodedata.normalize("NFKC", sentence)
    normalized = "".join(character for character in normalized if not character.isspace())
    return pattern.sub(
        lambda match: "<" + words[match.group()].group_id + ">", normalized
    )


def carrier_context(
    sentence: str,
    start: int,
    end: int,
    window: int = ANCHOR_WINDOW,
    *, catalog=None,
) -> str:
    """Canonicalize a bounded context around one candidate expression.

    A local context keeps unrelated edits elsewhere in a long sentence from
    changing the keyed target. The expression itself remains in the slice so
    canonicalization replaces it with its stable group marker.
    """
    if not 0 <= start < end <= len(sentence):
        raise ValueError("carrier span must be inside the sentence")
    if type(window) is not int or window < 1:
        raise ValueError("carrier context window must be a positive integer")
    words = WORD_TO_GROUP if catalog is None else catalog.WORD_TO_GROUP
    canonical = canonicalize(sentence, catalog=catalog)
    canonical_start = len(canonicalize(sentence[:start], catalog=catalog))
    group = words.get(sentence[start:end])
    if group is None:
        raise ValueError("carrier span must contain one known expression")
    marker = "<" + group.group_id + ">"
    left = max(0, canonical_start - window)
    right = min(len(canonical), canonical_start + len(marker) + window)
    return canonical[left:right]


def is_safe_carrier(sentence: str, start: int, end: int, *, catalog=None) -> bool:
    """Reject carrier occurrences in code-like or identifier-like contexts."""
    if not 0 <= start < end <= len(sentence):
        raise ValueError("carrier span must be inside the sentence")
    if any(marker in sentence for marker in ("http://", "https://", "```")):
        return False
    for index in (start - 1, end):
        if 0 <= index < len(sentence):
            character = sentence[index]
            if character == "_" or (character.isascii() and character.isalnum()):
                return False
    # Expressions inside quoted snippets are more likely to be literal data,
    # examples, or code than prose carriers. Handle paired and symmetric quotes.
    for opening, closing in (("“", "”"), ("‘", "’"), ('"', '"'), ("'", "'"), ("`", "`")):
        if opening == closing:
            if sentence[:start].count(opening) % 2:
                return False
        elif sentence[:start].count(opening) > sentence[:start].count(closing):
            return False
    words = WORD_TO_GROUP if catalog is None else catalog.WORD_TO_GROUP
    pattern = EXPRESSION_PATTERN if catalog is None else catalog.EXPRESSION_PATTERN
    group = words.get(sentence[start:end])
    if group is not None:
        normalized = canonicalize(sentence, catalog=catalog)
        normalized_start = len(canonicalize(sentence[:start], catalog=catalog))
        if not allows_prose_carrier(group.group_id, normalized, normalized_start,
                                   normalized_start + len("<" + group.group_id + ">")):
            return False
    if group is not None and group.kind == "noun":
        # Evaluate cues on canonical text so choosing another variant cannot
        # create or remove its own eligibility cue.
        context = canonicalize(sentence, catalog=catalog)
        if not any(cue in context for cue in group.context_cues):
            return False
        occurrences = [
            match for match in pattern.finditer(sentence)
            if words[match.group()].group_id == group.group_id
        ]
        # Repeated nouns can express contrasts or become a mixed-variant pair
        # after embedding. Skip the group regardless of its current variants.
        if len(occurrences) > 1:
            return False
        if sentence[end:end + 1] in ("率", "性", "名", "表", "库"):
            return False
    return True


def is_selected_carrier(sentence: str, start: int, end: int, *, catalog=None) -> bool:
    """Apply a public, variant-invariant sampling gate after safety filtering.

    A weight of 0.9 admits roughly 90% of diverse contexts. The gate depends
    on no secret or actual bit value, so coverage and generation can reproduce
    selection without knowing the watermark key.
    """
    if not is_safe_carrier(sentence, start, end, catalog=catalog):
        return False
    words = WORD_TO_GROUP if catalog is None else catalog.WORD_TO_GROUP
    version = LEXICON_VERSION if catalog is None else catalog.LEXICON_VERSION
    group = words[sentence[start:end]]
    if group.weight == 1:
        return True
    payload = json.dumps(
        [CARRIER_POLICY_VERSION, version, group.group_id,
         carrier_context(sentence, start, end, catalog=catalog)],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    draw = int.from_bytes(hashlib.new("sm3", payload).digest()[:8], "big") / 2 ** 64
    return draw < group.weight


def lexicon_catalog(domain: str | None = None) -> dict[str, object]:
    """Expose weights, context rules, and alternatives without a secret key."""
    if domain is not None and domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    groups = [group for group in GROUPS if domain is None or group.domain == domain]
    return {
        "lexicon_version": LEXICON_VERSION,
        "carrier_policy_version": CARRIER_POLICY_VERSION,
        "prose_rule_version": PROSE_RULE_VERSION,
        "weight_meaning": "experimental carrier sampling rate; not semantic confidence",
        "domains": list(DOMAINS),
        "groups": [asdict(group) for group in groups],
    }
