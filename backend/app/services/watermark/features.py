"""Fixed-key, feature-coded lexical baseline; no encoder or model is trained."""

import hashlib
import hmac
import json
import math
from dataclasses import asdict, dataclass
from functools import lru_cache

from .core import DetectionResult, Watermarker
from .lexicon import GROUPS, LEXICON_VERSION, ExpressionGroup, WORD_TO_GROUP
from .unihan_subset import CHARACTER_SHAPES, UNICODE_VERSION

FEATURE_ALGORITHM_VERSION = "lexical-feature-hmac-sm3-v1"
FEATURE_VERSION = "mandarin-unihan17-v1"
BASE_FEATURE_CHANNELS = ("joint", "pinyin", "strokes", "radicals")
FEATURE_CHANNELS = BASE_FEATURE_CHANNELS
ALL_FEATURE_CHANNELS = (*BASE_FEATURE_CHANNELS, "ensemble")


@dataclass(frozen=True)
class ExpressionFeatures:
    pinyin: tuple[str, ...]
    strokes: tuple[int, ...]
    radicals: tuple[tuple[str, ...], ...]


# Word-level dictionary tones, without tone sandhi. Neutral tone is 5; v
# represents umlaut u. Readings are curated for these expressions only.
_PINYIN = {
    "提高": "ti2 gao1", "提升": "ti2 sheng1",
    "因此": "yin1 ci3", "所以": "suo3 yi3",
    "此外": "ci3 wai4", "另外": "ling4 wai4",
    "例如": "li4 ru2", "比如": "bi3 ru2",
    "然而": "ran2 er2", "但是": "dan4 shi4",
    "总体而言": "zong3 ti3 er2 yan2", "总的来说": "zong3 de5 lai2 shuo1",
    "换言之": "huan4 yan2 zhi1", "也就是说": "ye3 jiu4 shi4 shuo1",
    "简而言之": "jian3 er2 yan2 zhi1", "简单来说": "jian3 dan1 lai2 shuo1",
    "与此同时": "yu3 ci3 tong2 shi2", "同时": "tong2 shi2",
    "采用": "cai3 yong4", "使用": "shi3 yong4",
    "有效": "you3 xiao4", "有力": "you3 li4",
    "促进": "cu4 jin4", "推动": "tui1 dong4",
    "降低": "jiang4 di1", "减少": "jian3 shao3",
    "显著": "xian3 zhu4", "明显": "ming2 xian3",
    "尤其": "you2 qi2", "特别": "te4 bie2",
    "通常": "tong1 chang2", "一般": "yi1 ban1",
}

EXPRESSION_FEATURES = {
    expression: ExpressionFeatures(
        pinyin=tuple(reading.split()),
        strokes=tuple(CHARACTER_SHAPES[ch][0] for ch in expression),
        radicals=tuple(CHARACTER_SHAPES[ch][1] for ch in expression),
    )
    for expression, reading in _PINYIN.items()
}
if set(EXPRESSION_FEATURES) != set(WORD_TO_GROUP):
    raise ValueError("The expression and feature catalogues must cover the same words.")
for _expression, _metadata in EXPRESSION_FEATURES.items():
    if len(_metadata.pinyin) != len(_expression):
        raise ValueError(f"Missing word-level pinyin for {_expression!r}.")


def _validate_channel(channel: str) -> None:
    if channel not in ALL_FEATURE_CHANNELS:
        raise ValueError(f"feature channel must be one of {ALL_FEATURE_CHANNELS}.")


@lru_cache(maxsize=128)
def feature_code(expression: str, channel: str = "joint") -> int:
    """Compress a public feature signature with SM3; no key enters this code.

    Hashing discards feature distance. This is a control baseline, not a claim
    that similar-looking or similar-sounding expressions have similar codes.
    """
    _validate_channel(channel)
    if channel == "ensemble":
        # Four independent public channels vote on the candidate bit.  A 2-2
        # tie uses the joint channel as a deterministic tie breaker.
        codes = [feature_code(expression, base) for base in BASE_FEATURE_CHANNELS]
        ones = sum(codes)
        return 1 if ones > len(codes) / 2 else 0 if ones < len(codes) / 2 else codes[0]
    metadata = EXPRESSION_FEATURES[expression]
    signature = asdict(metadata) if channel == "joint" else getattr(metadata, channel)
    payload = json.dumps(
        [FEATURE_VERSION, channel, signature],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.new("sm3", payload).digest()[0] & 1


def feature_groups(channel: str = "joint") -> set[str]:
    """Groups with both bit values can carry evidence; collisions are skipped."""
    _validate_channel(channel)
    return {
        group.group_id for group in GROUPS
        if {feature_code(word, channel) for word in group.alternatives} == {0, 1}
    }


def feature_catalog(channel: str = "joint") -> dict[str, object]:
    carriers = feature_groups(channel)
    return {
        "feature_version": FEATURE_VERSION,
        "unicode_version": UNICODE_VERSION,
        "channel": channel,
        "eligible_groups": sorted(carriers),
        "groups": [
            {
                "group_id": group.group_id,
                "eligible": group.group_id in carriers,
                "alternatives": [
                    {"text": word, "code": feature_code(word, channel),
                     **asdict(EXPRESSION_FEATURES[word])}
                    for word in group.alternatives
                ],
            }
            for group in GROUPS
        ],
    }


def _binomial_tail(hits: int, count: int) -> float | None:
    """P[X >= hits] for independent, fair null bits; not source probability."""
    if count == 0:
        return None
    if hits == 0:
        return 1.0
    if hits <= count // 2:
        return 1.0 - _binomial_tail(count - hits + 1, count)
    term = math.exp(
        math.lgamma(count + 1) - math.lgamma(hits + 1)
        - math.lgamma(count - hits + 1) - count * math.log(2)
    )
    terms = [term]
    for k in range(hits, count):
        term *= (count - k) / (k + 1)
        terms.append(term)
    return min(1.0, math.fsum(terms))


@dataclass(frozen=True)
class FeatureDetectionResult(DetectionResult):
    feature_version: str = FEATURE_VERSION
    channel: str = "joint"
    null_model_p_value: float | None = None
    null_model: str = "independent fair bits; key independent of unwatermarked text"


class FeatureWatermarker(Watermarker):
    """Share anchors, review, edits, and deduplication with the lexical scheme."""

    algorithm_version = FEATURE_ALGORITHM_VERSION

    def __init__(self, key: bytes, channel: str = "joint"):
        super().__init__(key)
        _validate_channel(channel)
        self.channel = channel
        self.lexicon_version = f"{LEXICON_VERSION}:{FEATURE_VERSION}:{channel}"
        self._carrier_groups = feature_groups(channel)

    def _target_for(self, group: ExpressionGroup, context: str) -> str | None:
        if group.group_id not in self._carrier_groups:
            return None
        payload = json.dumps(
            [self.algorithm_version, self.lexicon_version, group.group_id, context],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        expected = hmac.new(self._key, payload, digestmod="sm3").digest()[0] & 1
        return next(word for word in group.alternatives if feature_code(word, self.channel) == expected)

    def detect(self, text: str, threshold: float = 0.8, min_evidence: int = 20) -> FeatureDetectionResult:
        result = super().detect(text, threshold, min_evidence)
        return FeatureDetectionResult(
            **asdict(result),
            channel=self.channel,
            null_model_p_value=_binomial_tail(result.hits, result.evidence_count),
        )
