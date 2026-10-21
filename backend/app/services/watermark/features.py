"""Fixed-key, feature-coded lexical baseline; no encoder or model is trained."""

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass, field, fields
from functools import lru_cache

from .core import DetectionResult, EmbedResult, Watermarker
from .statistics import binomial_tail as _binomial_tail
from .lexicon import (
    EXPRESSION_PATTERN,
    GROUPS,
    LEXICON_VERSION,
    SENTENCE_PATTERN,
    ExpressionGroup,
    WORD_TO_GROUP,
    carrier_context,
    is_selected_carrier,
)
from .unihan_subset import CHARACTER_SHAPES, UNICODE_VERSION

FEATURE_ALGORITHM_VERSION = "lexical-feature-hmac-sm3-v2-window16"
FEATURE_VERSION = "mandarin-unihan17-v5-contextual-prose"
# Preserve the pinned public feature bits for the original expressions.
FEATURE_CODE_VERSION = "mandarin-unihan17-v2"
BASE_FEATURE_CHANNELS = ("joint", "pinyin", "strokes", "radicals")
FEATURE_CHANNELS = BASE_FEATURE_CHANNELS
ALL_FEATURE_CHANNELS = (*BASE_FEATURE_CHANNELS, "ensemble")

# These channels are deliberately kept separate in the orthogonal mode below.
# A carrier occurrence belongs to one owner, so applying one channel cannot
# overwrite a replacement made by another channel.
INDEPENDENT_FEATURE_CHANNELS = ("pinyin", "strokes", "radicals", "terminology", "lexical")
INDEPENDENT_FEATURE_VERSION = "independent-carriers-v5-contextual-prose"
LEXICAL_INDEX_CHANNELS = frozenset(("terminology", "lexical"))
INDEPENDENT_CHANNEL_GROUPS = {
    "pinyin": frozenset(("g03", "g10", "g11", "g12", "g13", "g15", "g22")),
    "strokes": frozenset(("g01", "g08", "g09", "g17", "g18", "g19", "g24")),
    "radicals": frozenset(("g04", "g06", "g07", "g14", "g16")),
    "terminology": frozenset(group.group_id for group in GROUPS if group.kind == "noun"),
    "lexical": frozenset(("g02", "g05", "g20", "g21", "g23")) | frozenset(
        group.group_id for group in GROUPS if group.kind == "prose"
    ),
}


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
    "增加": "zeng1 jia1", "增添": "zeng1 tian1",
    "包含": "bao1 han2", "包括": "bao1 kuo4",
    "建立": "jian4 li4", "构建": "gou4 jian4",
    "分析": "fen1 xi1", "解析": "jie3 xi1",
    "保存": "bao3 cun2", "存储": "cun2 chu3",
    "验证": "yan4 zheng4", "校验": "jiao4 yan4",
    "应用": "ying4 yong4", "运用": "yun4 yong4",
    "选择": "xuan3 ze2", "选用": "xuan3 yong4",
}

EXPRESSION_FEATURES = {
    expression: ExpressionFeatures(
        pinyin=tuple(reading.split()),
        strokes=tuple(CHARACTER_SHAPES[ch][0] for ch in expression),
        radicals=tuple(CHARACTER_SHAPES[ch][1] for ch in expression),
    )
    for expression, reading in _PINYIN.items()
}
if set(EXPRESSION_FEATURES) != {
    word for word, group in WORD_TO_GROUP.items() if group.kind == "expression"
}:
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
        [FEATURE_CODE_VERSION, channel, signature],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.new("sm3", payload).digest()[0] & 1


def feature_groups(channel: str = "joint") -> set[str]:
    """Groups with both bit values can carry evidence; collisions are skipped."""
    _validate_channel(channel)
    return {
        group.group_id for group in GROUPS
        if all(word in EXPRESSION_FEATURES for word in group.alternatives)
        if {feature_code(word, channel) for word in group.alternatives} == {0, 1}
    }


def independent_feature_catalog() -> dict[str, object]:
    """Describe the fixed, non-overlapping carrier ownership map.

    The map is intentionally explicit instead of assigning groups dynamically
    from feature collisions.  This makes experiments reproducible and gives
    every edit a single feature-channel owner.
    """
    return {
        "feature_version": FEATURE_VERSION,
        "independent_version": INDEPENDENT_FEATURE_VERSION,
        "channels": {
            channel: {
                "group_ids": sorted(group_ids),
                "eligible": sorted(group_ids if channel in LEXICAL_INDEX_CHANNELS
                                   else group_ids & feature_groups(channel)),
                "encoding": "lexical alternative index" if channel in LEXICAL_INDEX_CHANNELS
                            else "pinned public feature bit",
            }
            for channel, group_ids in INDEPENDENT_CHANNEL_GROUPS.items()
        },
    }


for _channel, _group_ids in INDEPENDENT_CHANNEL_GROUPS.items():
    if _channel in LEXICAL_INDEX_CHANNELS:
        continue
    _invalid_groups = _group_ids - feature_groups(_channel)
    if _invalid_groups:
        raise ValueError(
            f"Independent carrier groups are not eligible for {_channel}: "
            f"{sorted(_invalid_groups)}"
        )
if sum((len(groups) for groups in INDEPENDENT_CHANNEL_GROUPS.values()), 0) != len(
    set().union(*INDEPENDENT_CHANNEL_GROUPS.values())
):
    raise ValueError("Independent feature carrier groups must not overlap.")
if set().union(*INDEPENDENT_CHANNEL_GROUPS.values()) != {group.group_id for group in GROUPS}:
    raise ValueError("Every registered group must have an independent-channel owner.")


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
                "domain": group.domain,
                "kind": group.kind,
                "weight": group.weight,
                "alternatives": [
                    {"text": word, "code": feature_code(word, channel),
                     **asdict(EXPRESSION_FEATURES[word])}
                    if word in EXPRESSION_FEATURES else {"text": word, "code": None}
                    for word in group.alternatives
                ],
            }
            for group in GROUPS
        ],
    }


def _detection_fields(result):
    """Copy constructor fields; computed confidence is rebuilt by subclasses."""
    return {item.name: getattr(result, item.name) for item in fields(result) if item.init}


@dataclass(frozen=True)
class FeatureDetectionResult(DetectionResult):
    feature_version: str = FEATURE_VERSION
    channel: str = "joint"
    null_model_p_value: float | None = None
    null_model: str = "independent fair bits; key independent of unwatermarked text"


@dataclass(frozen=True)
class IndependentFeatureDetectionResult(DetectionResult):
    """Combined result for the orthogonal feature-channel mode."""

    feature_version: str = FEATURE_VERSION
    independent_version: str = INDEPENDENT_FEATURE_VERSION
    channel: str = "independent"
    channels: dict[str, FeatureDetectionResult] = field(default_factory=dict)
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
            **_detection_fields(result),
            channel=self.channel,
            null_model_p_value=_binomial_tail(result.hits, result.evidence_count),
        )


class IndependentFeatureWatermarker(Watermarker):
    """Embed independent feature subchannels without edit interference.

    Each eligible expression group has exactly one owner channel.  The owner
    gets a domain-separated subkey and controls that occurrence's feature bit.
    This is intentionally different from ``ensemble``: ensemble combines
    public feature codes, whereas this class gives each channel its own edits
    and its own detection score.
    """

    algorithm_version = "lexical-feature-independent-hmac-sm3-v2-window16"

    def __init__(self, key: bytes, *, lexicon=None):
        super().__init__(key, lexicon=lexicon)
        self.lexicon_version = (
            f"{self._lexicon.LEXICON_VERSION}:{FEATURE_VERSION}:{INDEPENDENT_FEATURE_VERSION}"
        )
        self._channel_keys = {
            channel: hmac.new(
                key,
                b"CryptoTrio feature channel\x00" + channel.encode("ascii"),
                digestmod="sm3",
            ).digest()
            for channel in INDEPENDENT_FEATURE_CHANNELS
        }

    @staticmethod
    def channel_for_group(group_id: str) -> str | None:
        """Return the sole owner of a carrier group, if it has one."""
        for channel, group_ids in INDEPENDENT_CHANNEL_GROUPS.items():
            if group_id in group_ids:
                return channel
        return None

    def _owner_for_group(self, group_id: str) -> str | None:
        owner = self.channel_for_group(group_id)
        if owner is None and group_id in getattr(self._lexicon, "extra_group_ids", ()):
            return "lexical"
        return owner

    def _target_for(self, group: ExpressionGroup, context: str) -> str | None:
        channel = self._owner_for_group(group.group_id)
        if channel is None:
            return None
        # The public feature code describes the candidate.  The channel
        # subkey supplies the unpredictable target bit for this sentence.
        payload = json.dumps(
            [
                self.algorithm_version,
                self.lexicon_version,
                channel,
                group.group_id,
                context,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        expected = hmac.new(
            self._channel_keys[channel], payload, digestmod="sm3"
        ).digest()[0] & 1
        if channel in LEXICAL_INDEX_CHANNELS:
            return group.alternatives[expected]
        return next(
            word
            for word in group.alternatives
            if feature_code(word, channel) == expected
        )

    def channel_edit_counts(self, result: EmbedResult) -> dict[str, int]:
        """Count applied edits by owner channel for reporting and experiments."""
        counts = {channel: 0 for channel in INDEPENDENT_FEATURE_CHANNELS}
        for edit in result.edits:
            channel = self._owner_for_group(edit.group_id)
            if channel is not None:
                counts[channel] += 1
        return counts

    def _detect_channel(
        self, text: str, channel: str, threshold: float, min_evidence: int
    ) -> FeatureDetectionResult:
        """Detect one channel while sharing the lexical anchor rules."""
        hits = 0
        occurrences = 0
        seen: set[tuple[str, str]] = set()
        for sentence_match in self._lexicon.SENTENCE_PATTERN.finditer(text):
            sentence = sentence_match.group()
            sentence_groups: set[str] = set()
            for match in self._lexicon.EXPRESSION_PATTERN.finditer(sentence):
                source = match.group()
                group = self._lexicon.WORD_TO_GROUP[source]
                if self._owner_for_group(group.group_id) != channel:
                    continue
                occurrences += 1
                if not self._lexicon.is_selected_carrier(sentence, match.start(), match.end()):
                    continue
                context = self._lexicon.carrier_context(sentence, match.start(), match.end())
                target = self._target_for(group, context)
                evidence_id = (context, group.group_id)
                if group.group_id in sentence_groups:
                    continue
                sentence_groups.add(group.group_id)
                if evidence_id in seen:
                    continue
                seen.add(evidence_id)
                hits += int(source == target)
        evidence_count = len(seen)
        hit_rate = hits / evidence_count if evidence_count else None
        if evidence_count < min_evidence:
            verdict = "insufficient_evidence"
        elif hit_rate is not None and hit_rate >= threshold:
            verdict = "watermark_supported"
        else:
            verdict = "not_detected"
        result = DetectionResult(
            verdict=verdict,
            hits=hits,
            evidence_count=evidence_count,
            candidate_occurrences=occurrences,
            hit_rate=hit_rate,
            threshold=threshold,
            min_evidence=min_evidence,
            algorithm_version=self.algorithm_version,
            lexicon_version=f"{self.lexicon_version}:{channel}",
        )
        return FeatureDetectionResult(
            **_detection_fields(result),
            channel=channel,
            null_model_p_value=_binomial_tail(hits, evidence_count),
        )

    def detect(
        self, text: str, threshold: float = 0.8, min_evidence: int = 20
    ) -> IndependentFeatureDetectionResult:
        """Return per-channel scores and an aggregate decision."""
        self._validate_text(text)
        if not 0.5 < threshold <= 1:
            raise ValueError("threshold must be greater than 0.5 and no more than 1.")
        if type(min_evidence) is not int or min_evidence < 1:
            raise ValueError("min_evidence must be a positive integer.")
        channel_results = {
            channel: self._detect_channel(text, channel, threshold, min_evidence)
            for channel in INDEPENDENT_FEATURE_CHANNELS
        }
        hits = sum(result.hits for result in channel_results.values())
        evidence_count = sum(
            result.evidence_count for result in channel_results.values()
        )
        occurrences = sum(
            result.candidate_occurrences for result in channel_results.values()
        )
        hit_rate = hits / evidence_count if evidence_count else None
        if evidence_count < min_evidence:
            verdict = "insufficient_evidence"
        elif hit_rate is not None and hit_rate >= threshold:
            verdict = "watermark_supported"
        else:
            verdict = "not_detected"
        return IndependentFeatureDetectionResult(
            verdict=verdict,
            hits=hits,
            evidence_count=evidence_count,
            candidate_occurrences=occurrences,
            hit_rate=hit_rate,
            threshold=threshold,
            min_evidence=min_evidence,
            algorithm_version=self.algorithm_version,
            lexicon_version=self.lexicon_version,
            channels=channel_results,
            null_model_p_value=_binomial_tail(hits, evidence_count),
        )
