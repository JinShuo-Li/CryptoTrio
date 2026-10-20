"""Dual-layer marking: generation-time sampling plus lexical feature channels."""

from dataclasses import dataclass

from app.core.gm import hmac_sm3, sm3
from app.services.watermark.features import IndependentFeatureWatermarker

from .policy import LayerEvidence, fuse, generation_layer, lexical_layer

PROFILE = "dual-layer-hybrid-m30-r5-a80+independent-feature-v1"
GM_KEY_DOMAIN = b"CryptoTrio/fusion/generation/v1\x00"
LEXICAL_KEY_DOMAIN = b"CryptoTrio/fusion/lexical/v1\x00"
KEY_ID_DOMAIN = b"CryptoTrio/fusion/key-id/v1\x00"


def _key_id(key: bytes) -> str:
    return sm3(KEY_ID_DOMAIN + key)[:24]


@dataclass(frozen=True)
class MarkOutcome:
    text: str
    applied_edits: int
    candidate_occurrences: int
    channels: dict
    reviewer: str
    algorithm_version: str
    lexicon_version: str

    def as_dict(self) -> dict:
        return {
            "applied_edits": self.applied_edits,
            "candidate_occurrences": self.candidate_occurrences,
            "channels": self.channels,
            "reviewer": self.reviewer,
            "algorithm_version": self.algorithm_version,
            "lexicon_version": self.lexicon_version,
        }


class FusionMarker:
    """Derive independent layer keys from one 32-byte master key.

    The master key comes from the local identity. Generation and lexical keys
    are domain-separated, so evidence from one layer cannot be replayed as the
    other even though both use HMAC-SM3.
    """

    def __init__(self, master_key: bytes, lex_threshold: float = 0.8,
                 lex_min_evidence: int = 20):
        if not isinstance(master_key, bytes) or len(master_key) != 32:
            raise ValueError("Fusion master key must contain exactly 32 bytes.")
        if not 0.5 < lex_threshold <= 1:
            raise ValueError("lex_threshold must be greater than 0.5 and at most 1.")
        if type(lex_min_evidence) is not int or lex_min_evidence < 1:
            raise ValueError("lex_min_evidence must be a positive integer.")
        self.master_key = master_key
        self.generation_key = hmac_sm3(master_key, GM_KEY_DOMAIN)
        self.lexical_key = hmac_sm3(master_key, LEXICAL_KEY_DOMAIN)
        self.lex_threshold = lex_threshold
        self.lex_min_evidence = lex_min_evidence
        self._lexical = IndependentFeatureWatermarker(self.lexical_key)

    @property
    def master_key_id(self) -> str:
        return _key_id(self.master_key)

    @property
    def generation_key_id(self) -> str:
        return _key_id(self.generation_key)

    @property
    def lexical_key_id(self) -> str:
        return _key_id(self.lexical_key)

    def mark(self, text: str) -> MarkOutcome:
        """Apply the lexical channel on top of an existing text."""
        result = self._lexical.embed(text)
        return MarkOutcome(
            text=result.text,
            applied_edits=result.applied_edits,
            candidate_occurrences=result.candidate_occurrences,
            channels=self._lexical.channel_edit_counts(result),
            reviewer=result.reviewer,
            algorithm_version=self._lexical.algorithm_version,
            lexicon_version=self._lexical.lexicon_version,
        )

    def detect_lexical(self, text: str) -> LayerEvidence:
        return lexical_layer(
            self._lexical.detect(text, self.lex_threshold, self.lex_min_evidence))

    def detect_generation(self, token_ids, eos_token_ids, detector,
                          threshold: float | None = None) -> LayerEvidence:
        report = detector.score(token_ids, eos_token_ids)
        return generation_layer(getattr(detector, "profile", "generation"), report, threshold)

    def detect(self, text: str, *, tokenizer=None, generation_detector=None,
               gm_threshold: float | None = None) -> dict:
        lexical = self.detect_lexical(text)
        generation = None
        if tokenizer is not None and generation_detector is not None:
            ids = tokenizer.encode(text, add_special_tokens=False)
            generation = self.detect_generation(
                ids, tokenizer.all_special_ids, generation_detector, gm_threshold)
        fusion = fuse(generation, lexical)
        return {
            "profile": PROFILE,
            "text_sm3": sm3(text.encode("utf-8")),
            "characters": len(text),
            "generation": generation.as_dict() if generation is not None else None,
            "lexical": lexical.as_dict(),
            "fusion": fusion,
        }
