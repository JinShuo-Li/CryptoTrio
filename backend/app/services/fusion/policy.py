"""Transparent dual-layer evidence fusion; no calibrated source probability."""

from dataclasses import asdict, dataclass, field

POLICY_VERSION = "dual-layer-evidence-v1"

# Status values are deliberately explicit. A raw generation score is not a
# decision unless a matching threshold is supplied.
POSITIVE = "positive"
NEGATIVE = "negative"
UNCALIBRATED = "uncalibrated"
INSUFFICIENT = "insufficient"
NOT_EVALUATED = "not_evaluated"

VERDICTS = {
    "dual_layer_confirmed": "both layers report keyed evidence",
    "generation_layer_confirmed": "generation-time layer reports keyed evidence",
    "lexical_layer_confirmed": "lexical layer reports keyed evidence",
    "uncalibrated_generation_signal": "generation signal exists but has no matching threshold",
    "partial_evidence": "one layer is insufficient or not evaluated",
    "no_evidence": "neither layer reports evidence",
}

GRADES = {
    "A": "two independent keyed layers",
    "B": "one keyed layer",
    "C": "uncalibrated signal only",
    "D": "no keyed evidence",
}


@dataclass(frozen=True)
class LayerEvidence:
    """One layer's public evidence, without secrets or raw token scores."""

    layer: str
    profile: str
    status: str
    score: float | None = None
    threshold: float | None = None
    evidence: int = 0
    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def _generation_status(status: str) -> str:
    if status == "insufficient_evidence":
        return INSUFFICIENT
    if status == "uncalibrated":
        return UNCALIBRATED
    return status


def generation_layer(profile: str, score: dict, threshold: float | None = None) -> LayerEvidence:
    """Convert a GM detector report into a policy layer."""
    status = _generation_status(str(score.get("status", INSUFFICIENT)))
    mean_g = score.get("mean_g")
    if status == UNCALIBRATED and threshold is not None and mean_g is not None:
        status = POSITIVE if mean_g > threshold else NEGATIVE
    elif status == UNCALIBRATED:
        threshold = None
    return LayerEvidence(
        layer="generation",
        profile=profile,
        status=status,
        score=mean_g,
        threshold=threshold,
        evidence=int(score.get("effective_tokens") or 0),
        detail={
            "tokens": score.get("tokens"),
            "component_mean_g": score.get("component_mean_g"),
            "score_rule": score.get("score_rule"),
            "calibrated": False,
            "threshold_source": "caller-supplied" if threshold is not None else None,
        },
    )


def lexical_layer(result) -> LayerEvidence:
    """Convert an IndependentFeatureDetectionResult into a policy layer."""
    status = {
        "watermark_supported": POSITIVE,
        "not_detected": NEGATIVE,
        "insufficient_evidence": INSUFFICIENT,
    }.get(result.verdict, INSUFFICIENT)
    channels = {
        name: {
            "verdict": item.verdict,
            "hits": item.hits,
            "evidence": item.evidence_count,
            "hit_rate": item.hit_rate,
            "p_value": item.null_model_p_value,
        }
        for name, item in (result.channels or {}).items()
    }
    return LayerEvidence(
        layer="lexical",
        profile=result.algorithm_version,
        status=status,
        score=result.hit_rate,
        threshold=result.threshold,
        evidence=result.evidence_count,
        detail={
            "hits": result.hits,
            "candidate_occurrences": result.candidate_occurrences,
            "p_value": result.null_model_p_value,
            "lexicon_version": result.lexicon_version,
            "channels": channels,
            "calibrated": False,
        },
    )


def fuse(generation: LayerEvidence | None, lexical: LayerEvidence) -> dict:
    """Combine layer statuses with a fixed, auditable rule.

    The result is a decision label and an evidence grade, never a fabricated
    probability. Grade A means two independent keyed layers agree; it does not
    mean a particular posterior probability of authorship.
    """
    g = generation.status if generation is not None else NOT_EVALUATED
    lexical_status = lexical.status
    notes: list[str] = []

    if g == POSITIVE and lexical_status == POSITIVE:
        verdict, grade = "dual_layer_confirmed", "A"
    elif g == POSITIVE:
        verdict, grade = "generation_layer_confirmed", "B"
        if lexical_status == INSUFFICIENT:
            notes.append("lexical evidence is below its minimum carrier count")
        elif lexical_status == NOT_EVALUATED:
            notes.append("lexical layer was not evaluated")
    elif lexical_status == POSITIVE:
        verdict, grade = "lexical_layer_confirmed", "B"
        if generation is None:
            notes.append("generation layer was not evaluated")
    elif g == UNCALIBRATED:
        verdict, grade = "uncalibrated_generation_signal", "C"
        notes.append("supply a matching threshold to turn the generation signal into a decision")
    elif g == NOT_EVALUATED and lexical_status == INSUFFICIENT:
        verdict, grade = "partial_evidence", "D"
        notes.append("lexical carrier coverage is too low for a decision")
    elif g == NOT_EVALUATED and lexical_status == NEGATIVE:
        verdict, grade = "no_evidence", "D"
        notes.append("only the lexical layer was evaluated")
    elif g == INSUFFICIENT and lexical_status == INSUFFICIENT:
        verdict, grade = "partial_evidence", "D"
    elif g == NEGATIVE and lexical_status == NEGATIVE:
        verdict, grade = "no_evidence", "D"
    else:
        verdict, grade = "partial_evidence", "D"

    return {
        "policy": POLICY_VERSION,
        "verdict": verdict,
        "grade": grade,
        "rule": VERDICTS[verdict],
        "grade_meaning": GRADES[grade],
        "layers": {
            "generation": generation.as_dict() if generation is not None else None,
            "lexical": lexical.as_dict(),
        },
        "notes": notes,
        "probability": None,
        "probability_note": "not a calibrated source probability",
    }
