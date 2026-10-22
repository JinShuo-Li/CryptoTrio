"""Method-B analytic confidence for generation-time mean-g evidence.

The detector's ``mean_g`` is the average of keyed binary PRF bits. Under the
null hypothesis (no watermark, or the wrong key) each bit is treated as an
independent fair coin, so ``mean_g`` has mean 0.5 and variance ``0.25 / N``,
where ``N`` is the number of effective bits. This module turns ``mean_g`` into
a one-sided z-score and an evidence confidence.

An unwatermarked baseline (group A) can calibrate the null mean and estimate a
quasi-binomial overdispersion factor. The per-text variance still comes from
the fair-bit model, so longer texts gain evidence faster than short ones.

This is an approximation, not a calibrated posterior. Bit dependence, the
weighted hybrid mixture, and model/text distribution shift can invalidate the
fair-coin variance. The baseline overdispersion factor is a guard against
overconfidence, not a proof of independence.
"""

import math

TOURNAMENT_PROFILE = "tournament-hmac-sm3-h4-m30-v1"
LEAGUE_PROFILE = "league-hmac-sm3-h4-r5-prototype"
HYBRID_PROFILE = "hybrid-hmac-sm3-h4-m30-r5-a80-v1"

TOURNAMENT_LAYERS = 30
LEAGUE_ROUNDS = 5
TOURNAMENT_WEIGHT = 0.8
LEAGUE_WEIGHT = 0.2

FAIR_BIT_VARIANCE = 0.25
DEFAULT_NULL_MEAN = 0.5
DEFAULT_MIN_TOKENS = 32

METHOD_VERSION = "gm-method-b-fair-bit-z-v1"
NULL_MODEL = "independent fair PRF bits; key independent of unwatermarked text"
INTERPRETATION = (
    "one-sided evidence confidence under the fair-bit null; not a posterior "
    "probability that the text is watermarked"
)

SUPPORTED_PROFILES = (TOURNAMENT_PROFILE, LEAGUE_PROFILE, HYBRID_PROFILE)


def _check_profile(profile):
    if profile not in SUPPORTED_PROFILES:
        raise ValueError("Unsupported generation watermark profile: %r" % (profile,))


def _check_effective_tokens(effective_tokens):
    if type(effective_tokens) is not int or effective_tokens < 1:
        raise ValueError("effective_tokens must be a positive integer")


def analytic_variance(profile, effective_tokens):
    """Fair-bit variance of ``mean_g`` for one text.

    ``effective_tokens`` is the detector's count of unique contexts. Each
    context contributes one bit per tournament layer or league round. Hybrid
    evidence is the fixed 0.8/0.2 weighted mean of two domain-separated PRFs,
    so its variance is the corresponding weighted sum.
    """
    _check_profile(profile)
    _check_effective_tokens(effective_tokens)
    if profile == TOURNAMENT_PROFILE:
        bits = effective_tokens * TOURNAMENT_LAYERS
    elif profile == LEAGUE_PROFILE:
        bits = effective_tokens * LEAGUE_ROUNDS
    else:
        return FAIR_BIT_VARIANCE / effective_tokens * (
            TOURNAMENT_WEIGHT ** 2 / TOURNAMENT_LAYERS
            + LEAGUE_WEIGHT ** 2 / LEAGUE_ROUNDS
        )
    return FAIR_BIT_VARIANCE / bits


def analytic_standard_error(profile, effective_tokens):
    return math.sqrt(analytic_variance(profile, effective_tokens))


def normal_survival(z):
    """One-sided standard-normal tail probability ``P(Z >= z)``."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def z_score(mean_g, effective_tokens, profile, null_mean=DEFAULT_NULL_MEAN,
            overdispersion=1.0):
    """Return the fair-bit z-score for an observed ``mean_g``."""
    if not isinstance(mean_g, (int, float)) or not math.isfinite(mean_g):
        raise ValueError("mean_g must be a finite number")
    if not 0.0 <= mean_g <= 1.0:
        raise ValueError("mean_g must lie in [0, 1]")
    if not isinstance(overdispersion, (int, float)) or not math.isfinite(overdispersion) or overdispersion <= 0:
        raise ValueError("overdispersion must be a positive finite number")
    se = analytic_standard_error(profile, effective_tokens) * math.sqrt(overdispersion)
    return (mean_g - null_mean) / se


def confidence_from_mean_g(mean_g, effective_tokens, profile, null_mean=DEFAULT_NULL_MEAN,
                           overdispersion=1.0, min_tokens=DEFAULT_MIN_TOKENS,
                           alpha=0.05):
    """Convert one detector score into method-B evidence confidence.

    Returns ``None`` confidence and ``status='insufficient_evidence'`` when the
    text is shorter than ``min_tokens`` effective contexts or ``mean_g`` is
    missing.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if min_tokens < 1:
        raise ValueError("min_tokens must be positive")
    result = {
        "method_version": METHOD_VERSION,
        "profile": profile,
        "null_model": NULL_MODEL,
        "interpretation": INTERPRETATION,
        "calibrated": False,
        "alpha": alpha,
        "mean_g": mean_g,
        "effective_tokens": effective_tokens,
        "null_mean": null_mean,
        "overdispersion": overdispersion,
        "standard_error": None,
        "z_score": None,
        "p_value": None,
        "confidence": None,
        "confidence_percent": None,
        "detected": None,
        "status": "insufficient_evidence",
    }
    if mean_g is None or effective_tokens is None or effective_tokens < min_tokens:
        return result
    if profile not in SUPPORTED_PROFILES:
        raise ValueError("Unsupported generation watermark profile: %r" % (profile,))
    se = analytic_standard_error(profile, effective_tokens) * math.sqrt(overdispersion)
    z = z_score(mean_g, effective_tokens, profile, null_mean, overdispersion)
    p = normal_survival(z)
    result.update(
        standard_error=se,
        z_score=z,
        p_value=p,
        confidence=1.0 - p,
        confidence_percent=100.0 * (1.0 - p),
        detected=p <= alpha,
        status="scored",
    )
    return result


def calibrate_baseline(scores, min_tokens=DEFAULT_MIN_TOKENS):
    """Estimate null mean and quasi-binomial overdispersion from group A.

    ``scores`` is an iterable of mappings with ``mean_g``, ``effective_tokens``
    and ``profile``. Only texts with sufficient evidence contribute. The
    overdispersion factor is ``max(1, Pearson X2 / (m - 1))``; it is never
    below one, so calibration cannot make the detector more confident than the
    fair-bit model already allows.
    """
    eligible = [
        item for item in scores
        if item.get("mean_g") is not None
        and isinstance(item.get("effective_tokens"), int)
        and item["effective_tokens"] >= min_tokens
        and item.get("profile") in SUPPORTED_PROFILES
    ]
    count = len(eligible)
    if not count:
        return {
            "method_version": METHOD_VERSION,
            "baseline_count": 0,
            "null_mean": DEFAULT_NULL_MEAN,
            "overdispersion": 1.0,
            "pearson_chi_square": None,
            "status": "no_baseline",
        }
    null_mean = sum(item["mean_g"] for item in eligible) / count
    if count == 1:
        return {
            "method_version": METHOD_VERSION,
            "baseline_count": 1,
            "null_mean": null_mean,
            "overdispersion": 1.0,
            "pearson_chi_square": None,
            "status": "single_baseline",
        }
    chi_square = 0.0
    for item in eligible:
        se = analytic_standard_error(item["profile"], item["effective_tokens"])
        chi_square += ((item["mean_g"] - null_mean) / se) ** 2
    overdispersion = max(1.0, chi_square / (count - 1))
    return {
        "method_version": METHOD_VERSION,
        "baseline_count": count,
        "null_mean": null_mean,
        "overdispersion": overdispersion,
        "pearson_chi_square": chi_square,
        "status": "calibrated",
    }


def score_records(records, baseline, alpha=0.05, min_tokens=DEFAULT_MIN_TOKENS):
    """Attach method-B confidence to every record using a calibration result."""
    if baseline.get("method_version") != METHOD_VERSION:
        raise ValueError("Baseline calibration was produced by another method version")
    null_mean = baseline["null_mean"]
    overdispersion = baseline["overdispersion"]
    results = []
    for item in records:
        evidence = confidence_from_mean_g(
            item.get("mean_g"),
            item.get("effective_tokens"),
            item.get("profile"),
            null_mean=null_mean,
            overdispersion=overdispersion,
            min_tokens=min_tokens,
            alpha=alpha,
        )
        merged = dict(item)
        merged.update(evidence)
        results.append(merged)
    return results
