"""Deterministic, model-free statistics for Chinese text.

These statistics are descriptive signals for calibration and analysis.  They
are deliberately not used as a standalone watermark decision: a text's topic
and author style can change these values, so a calibrated corpus is required
before turning them into a detector feature.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass

from .lexicon import WORD_TO_GROUP

_SENTENCE_END = re.compile(r"[。！？!?；;]+")
_PUNCTUATION = set("，。！？；：、,.!?;:（）()【】[]《》<>“”‘’\"'、—…-·")


def _entropy(items: list[str]) -> float:
    if not items:
        return 0.0
    counts = Counter(items)
    total = len(items)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def _is_chinese(character: str) -> bool:
    return "\u3400" <= character <= "\u9fff" or "\uf900" <= character <= "\ufaff"


@dataclass(frozen=True)
class TextFeatureVector:
    """A compact profile covering surface, diversity, and structure signals."""

    character_count: int
    non_space_count: int
    chinese_count: int
    chinese_ratio: float
    sentence_count: int
    mean_sentence_length: float
    sentence_length_stddev: float
    punctuation_count: int
    punctuation_ratio: float
    digit_count: int
    latin_count: int
    unique_character_ratio: float
    character_entropy: float
    bigram_entropy: float
    newline_count: int
    candidate_expression_count: int
    candidate_group_count: int

    def as_dict(self) -> dict[str, int | float]:
        """Return JSON-friendly values with stable floating-point precision."""
        result = asdict(self)
        for name, value in result.items():
            if isinstance(value, float):
                result[name] = round(value, 6)
        return result


def extract_text_features(text: str) -> TextFeatureVector:
    """Extract statistics without tokenizers or external model calls."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text)
    characters = [character for character in normalized if not character.isspace()]
    character_count = len(normalized)
    non_space_count = len(characters)
    chinese_count = sum(_is_chinese(character) for character in characters)
    punctuation_count = sum(character in _PUNCTUATION for character in characters)
    digit_count = sum(character.isdigit() for character in characters)
    latin_count = sum(character.isascii() and character.isalpha() for character in characters)
    sentence_lengths = [
        len(part.strip()) for part in _SENTENCE_END.split(normalized) if part.strip()
    ]
    if not sentence_lengths and characters:
        sentence_lengths = [len(characters)]
    mean = sum(sentence_lengths) / len(sentence_lengths) if sentence_lengths else 0.0
    variance = (
        sum((length - mean) ** 2 for length in sentence_lengths) / len(sentence_lengths)
        if sentence_lengths else 0.0
    )
    chinese = [character for character in characters if _is_chinese(character)]
    bigrams = ["".join(characters[index:index + 2]) for index in range(max(0, len(characters) - 1))]
    candidate_occurrences = [match.group() for match in _candidate_pattern().finditer(normalized)]
    candidate_groups = {WORD_TO_GROUP[word].group_id for word in candidate_occurrences}
    return TextFeatureVector(
        character_count=character_count,
        non_space_count=non_space_count,
        chinese_count=chinese_count,
        chinese_ratio=chinese_count / non_space_count if non_space_count else 0.0,
        sentence_count=len(sentence_lengths),
        mean_sentence_length=mean,
        sentence_length_stddev=math.sqrt(variance),
        punctuation_count=punctuation_count,
        punctuation_ratio=punctuation_count / non_space_count if non_space_count else 0.0,
        digit_count=digit_count,
        latin_count=latin_count,
        unique_character_ratio=len(set(chinese)) / len(chinese) if chinese else 0.0,
        character_entropy=_entropy(chinese),
        bigram_entropy=_entropy(bigrams),
        newline_count=normalized.count("\n"),
        candidate_expression_count=len(candidate_occurrences),
        candidate_group_count=len(candidate_groups),
    )


_CACHED_PATTERN: re.Pattern[str] | None = None


def _candidate_pattern() -> re.Pattern[str]:
    """Compile the shared candidate vocabulary once, longest expression first."""
    global _CACHED_PATTERN
    if _CACHED_PATTERN is None:
        _CACHED_PATTERN = re.compile(
            "|".join(re.escape(word) for word in sorted(WORD_TO_GROUP, key=lambda item: (-len(item), item)))
        )
    return _CACHED_PATTERN

