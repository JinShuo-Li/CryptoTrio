"""Keyed lexical embedding and blind detection with deterministic anchors."""

from dataclasses import dataclass, field

from app.core.crypto import ALGORITHM_VERSION, preferred_index, validate_key
from . import lexicon as default_lexicon
from .lexicon import (
    ExpressionGroup,
    LEXICON_VERSION,
)
from .reviewer import MechanicalReviewer, Proposal, ReviewError, Reviewer
from .statistics import DetectionConfidence, detection_confidence

MAX_TEXT_LENGTH = 20_000


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    source: str
    target: str
    group_id: str


@dataclass
class EmbedResult:
    text: str
    reviewer: str
    candidate_occurrences: int
    proposed_edits: int
    applied_edits: int
    skipped_edits: int
    algorithm_version: str = ALGORITHM_VERSION
    lexicon_version: str = LEXICON_VERSION
    edits: list[Edit] = field(default_factory=list)
    review_errors: list[dict[str, object]] = field(default_factory=list)


@dataclass(frozen=True)
class DetectionResult:
    verdict: str
    hits: int
    evidence_count: int
    candidate_occurrences: int
    hit_rate: float | None
    threshold: float
    min_evidence: int
    algorithm_version: str = ALGORITHM_VERSION
    lexicon_version: str = LEXICON_VERSION
    calibrated: bool = False
    confidence: DetectionConfidence = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "confidence",
            detection_confidence(self.hits, self.evidence_count, self.min_evidence))


class Watermarker:
    algorithm_version = ALGORITHM_VERSION
    lexicon_version = LEXICON_VERSION

    def __init__(self, key: bytes, *, lexicon=None):
        validate_key(key)
        self._key = key
        self._lexicon = default_lexicon if lexicon is None else lexicon
        if lexicon is not None:
            self.lexicon_version = lexicon.LEXICON_VERSION

    def _target_for(self, group: ExpressionGroup, context: str) -> str | None:
        return group.alternatives[
            preferred_index(self._key, group.group_id, context, self.lexicon_version)
        ]

    @staticmethod
    def _validate_text(text: str) -> None:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"Text must contain no more than {MAX_TEXT_LENGTH} characters.")

    def embed(self, text: str, reviewer: Reviewer | None = None) -> EmbedResult:
        self._validate_text(text)
        reviewer = reviewer if reviewer is not None else MechanicalReviewer()
        edits: list[Edit] = []
        errors: list[dict[str, object]] = []
        occurrences = 0
        proposed = 0
        for sentence_index, sentence_match in enumerate(self._lexicon.SENTENCE_PATTERN.finditer(text)):
            sentence = sentence_match.group()
            sentence_anchor = self._lexicon.canonicalize(sentence)
            proposals: list[Proposal] = []
            for slot_index, match in enumerate(self._lexicon.EXPRESSION_PATTERN.finditer(sentence)):
                occurrences += 1
                if not self._lexicon.is_selected_carrier(sentence, match.start(), match.end()):
                    continue
                source = match.group()
                group = self._lexicon.WORD_TO_GROUP[source]
                context = self._lexicon.carrier_context(sentence, match.start(), match.end())
                target = self._target_for(group, context)
                if target is not None and source != target:
                    proposals.append(
                        Proposal(
                            candidate_id=f"s{sentence_index}:p{slot_index}",
                            start=match.start(),
                            end=match.end(),
                            source=source,
                            target=target,
                            group_id=group.group_id,
                        )
                    )
            proposed += len(proposals)
            if not proposals:
                continue
            try:
                approved = reviewer.approve(sentence, proposals)
                expected = {item.candidate_id for item in proposals}
                if not isinstance(approved, set) or not approved.issubset(expected):
                    raise ReviewError("Reviewer returned unknown candidate IDs.")
            except ReviewError as exc:
                errors.append({"sentence_index": sentence_index, "reason": str(exc)})
                continue
            sentence_edits = [
                Edit(
                    start=sentence_match.start() + item.start,
                    end=sentence_match.start() + item.end,
                    source=item.source,
                    target=item.target,
                    group_id=item.group_id,
                )
                for item in proposals
                if item.candidate_id in approved
            ]
            # Boundary-overlapping alternatives could break blind synchronization.
            # Recheck the actual edited sentence, not only the intended replacements.
            edited_sentence = self._apply_edits(
                sentence,
                [
                    Edit(
                        item.start - sentence_match.start(),
                        item.end - sentence_match.start(),
                        item.source,
                        item.target,
                        item.group_id,
                    )
                    for item in sentence_edits
                ],
            )
            if self._lexicon.canonicalize(edited_sentence) != sentence_anchor:
                errors.append({"sentence_index": sentence_index, "reason": "Canonical anchor changed; edits skipped."})
                continue
            edits.extend(sentence_edits)
        return EmbedResult(
            text=self._apply_edits(text, edits),
            reviewer=reviewer.name,
            candidate_occurrences=occurrences,
            proposed_edits=proposed,
            applied_edits=len(edits),
            skipped_edits=proposed - len(edits),
            algorithm_version=self.algorithm_version,
            lexicon_version=self.lexicon_version,
            edits=edits,
            review_errors=errors,
        )

    @staticmethod
    def _apply_edits(text: str, edits: list[Edit]) -> str:
        parts: list[str] = []
        cursor = 0
        for edit in edits:
            if edit.start < cursor or text[edit.start:edit.end] != edit.source:
                raise ValueError("Invalid or overlapping edit offsets.")
            parts.extend((text[cursor:edit.start], edit.target))
            cursor = edit.end
        parts.append(text[cursor:])
        return "".join(parts)

    def detect(self, text: str, threshold: float = 0.8, min_evidence: int = 20) -> DetectionResult:
        self._validate_text(text)
        if not 0.5 < threshold <= 1:
            raise ValueError("threshold must be greater than 0.5 and no more than 1.")
        if type(min_evidence) is not int or min_evidence < 1:
            raise ValueError("min_evidence must be a positive integer.")
        hits = 0
        occurrences = 0
        seen: set[tuple[str, str]] = set()
        for sentence_match in self._lexicon.SENTENCE_PATTERN.finditer(text):
            sentence = sentence_match.group()
            sentence_groups: set[str] = set()
            for match in self._lexicon.EXPRESSION_PATTERN.finditer(sentence):
                occurrences += 1
                if not self._lexicon.is_selected_carrier(sentence, match.start(), match.end()):
                    continue
                source = match.group()
                group = self._lexicon.WORD_TO_GROUP[source]
                context = self._lexicon.carrier_context(sentence, match.start(), match.end())
                target = self._target_for(group, context)
                if target is None:
                    continue
                evidence_id = (context, group.group_id)
                # The same group/context cannot inflate evidence by repetition.
                if group.group_id in sentence_groups:
                    continue
                sentence_groups.add(group.group_id)
                if evidence_id in seen:
                    continue
                seen.add(evidence_id)
                hits += int(source == target)
        count = len(seen)
        rate = hits / count if count else None
        if count < min_evidence:
            verdict = "insufficient_evidence"
        elif rate is not None and rate >= threshold:
            verdict = "watermark_supported"
        else:
            verdict = "not_detected"
        return DetectionResult(
            verdict=verdict,
            hits=hits,
            evidence_count=count,
            candidate_occurrences=occurrences,
            hit_rate=rate,
            threshold=threshold,
            min_evidence=min_evidence,
            algorithm_version=self.algorithm_version,
            lexicon_version=self.lexicon_version,
        )
