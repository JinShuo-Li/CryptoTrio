"""Uncalibrated keyed-evidence scores under an independent fair-bit null."""

import math
from dataclasses import dataclass

SCORE_VERSION = "watermark-evidence-confidence-v1"
NULL_MODEL = "independent fair bits; key independent of unwatermarked text"
CONFIDENCE_LABELS = {
    "insufficient_evidence": "证据不足",
    "weak": "弱",
    "moderate": "中等",
    "strong": "强",
    "very_strong": "很强",
}


def binomial_log_tail(hits: int, count: int) -> float | None:
    """Compute log P[X >= hits] without underflow for large perfect matches."""
    if type(hits) is not int or type(count) is not int or not 0 <= hits <= count:
        raise ValueError("Evidence counts must be integers with 0 <= hits <= count")
    if count == 0:
        return None
    if hits == 0:
        return 0.0
    if hits <= count // 2:
        complement = binomial_log_tail(count - hits + 1, count)
        return math.log1p(-math.exp(complement))
    log_first = (math.lgamma(count + 1) - math.lgamma(hits + 1)
        - math.lgamma(count - hits + 1) - count * math.log(2))
    # Above the midpoint, successive relative terms decrease. Summing them
    # separately from the initial probability avoids probability underflow.
    term, relative = 1.0, [1.0]
    for k in range(hits, count):
        term *= (count - k) / (k + 1)
        if term == 0:
            break
        relative.append(term)
    return min(0.0, log_first + math.log(math.fsum(relative)))


def binomial_tail(hits: int, count: int) -> float | None:
    log_p = binomial_log_tail(hits, count)
    return None if log_p is None else math.exp(log_p)


@dataclass(frozen=True)
class DetectionConfidence:
    """Statistical evidence strength, never a posterior source probability."""

    level: str
    z_score: float | None
    p_value: float | None
    negative_log10_p: float | None
    evidence_sufficient: bool
    calibrated: bool = False
    method_version: str = SCORE_VERSION
    null_model: str = NULL_MODEL
    interpretation: str = "statistical evidence for the specified key; not an AI or source probability"


def detection_confidence(hits: int, count: int, min_evidence: int) -> DetectionConfidence:
    if type(min_evidence) is not int or min_evidence < 1:
        raise ValueError("min_evidence must be a positive integer")
    log_p = binomial_log_tail(hits, count)
    sufficient = count >= min_evidence
    if not sufficient:
        level = "insufficient_evidence"
    elif log_p <= math.log(1e-6):
        level = "very_strong"
    elif log_p <= math.log(1e-3):
        level = "strong"
    elif log_p <= math.log(0.05):
        level = "moderate"
    else:
        level = "weak"
    return DetectionConfidence(level=level,
        z_score=(2 * hits - count) / math.sqrt(count) if count else None,
        p_value=math.exp(log_p) if log_p is not None else None,
        negative_log10_p=-log_p / math.log(10) if log_p is not None else None,
        evidence_sufficient=sufficient)


def format_detection(result) -> str:
    """Format one result for CLI use without implying source probability."""
    confidence = result.confidence
    verdict = {"watermark_supported": "检出水印", "not_detected": "未达到当前检出阈值",
        "insufficient_evidence": "证据不足"}.get(result.verdict, result.verdict)
    rate = f"{result.hit_rate:.2%}" if result.hit_rate is not None else "无"
    lines = [f"判定：{verdict}", f"水印证据强度：{CONFIDENCE_LABELS[confidence.level]}（未经校准）",
        f"命中数/证据数：{result.hits}/{result.evidence_count}；命中率：{rate}"]
    if confidence.z_score is not None:
        p = f"{confidence.p_value:.6g}" if confidence.p_value else f"10^(-{confidence.negative_log10_p:.2f})"
        lines.append(f"Z 分数：{confidence.z_score:.3f}；公平随机模型 p 值：{p}")
    else:
        lines.append("Z 分数和 p 值：无（没有可用证据）")
    lines += [f"判定阈值：命中率 ≥ {result.threshold:.0%}，证据数 ≥ {result.min_evidence}",
        "说明：证据强度依赖公平随机模型假设，不表示文本来自 AI 或本系统的概率。"]
    return "\n".join(lines)
