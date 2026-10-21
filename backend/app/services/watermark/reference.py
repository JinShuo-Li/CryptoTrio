"""Reference-based watermark odds under an explicit beta-binomial model.

The event is a keyed target match, not model-review approval. These are
model-conditional probabilities, not empirically calibrated source claims.
"""

import hmac
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from app.core.crypto import sm3_digest, validate_key

REFERENCE_VERSION = "watermark-reference-beta-binomial-v1"


def _counts(hits, count):
    if type(hits) is not int or type(count) is not int or not 0 <= hits <= count:
        raise ValueError("Evidence counts must be integers with 0 <= hits <= count")


def key_tag(key: bytes) -> str:
    validate_key(key)
    return hmac.new(key, b"watermark-reference-key-binding-v1", digestmod="sm3").hexdigest()


def _log_beta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


@dataclass(frozen=True)
class ReferenceClass:
    hits: int
    evidence_count: int

    def __post_init__(self):
        _counts(self.hits, self.evidence_count)
        if not self.evidence_count:
            raise ValueError("Each reference class needs nonempty evidence")

    @property
    def mean(self):
        # Jeffreys Beta(1/2, 1/2) smoothing, shared by both hypotheses.
        return (self.hits + 0.5) / (self.evidence_count + 1)

    def log_predictive(self, hits, count):
        _counts(hits, count)
        if count == 0:
            return 0.0
        a, b = self.hits + 0.5, self.evidence_count - self.hits + 0.5
        combinations = math.lgamma(count + 1) - math.lgamma(hits + 1) - math.lgamma(count - hits + 1)
        return combinations + _log_beta(a + hits, b + count - hits) - _log_beta(a, b)


@dataclass(frozen=True)
class ReferenceProfile:
    algorithm_version: str
    lexicon_version: str
    key_tag: str
    article_ids: tuple[str, ...]
    review_policy: str
    plain: ReferenceClass
    watermarked: ReferenceClass
    method_version: str = REFERENCE_VERSION

    def __post_init__(self):
        if self.method_version != REFERENCE_VERSION:
            raise ValueError("Unsupported reference method version")
        if (not self.article_ids or len(set(self.article_ids)) != len(self.article_ids)
                or any(not isinstance(i, str) or not i for i in self.article_ids)):
            raise ValueError("Reference article IDs must be nonempty and unique")
        for value in (self.algorithm_version, self.lexicon_version, self.review_policy):
            if not isinstance(value, str) or not value:
                raise ValueError("Reference metadata must be nonempty strings")
        if not isinstance(self.key_tag, str) or len(self.key_tag) != 64 or any(c not in "0123456789abcdef" for c in self.key_tag):
            raise ValueError("Invalid reference key binding")
        if self.watermarked.mean <= self.plain.mean:
            raise ValueError("Watermarked references must have a higher match rate than plain references")

    @property
    def profile_id(self):
        payload = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return sm3_digest(payload.encode("utf-8")).hex()

    def validate_detection(self, detection, key):
        if not hmac.compare_digest(self.key_tag, key_tag(key)):
            raise ValueError("Reference profile was fitted for a different watermark key")
        for name in ("algorithm_version", "lexicon_version"):
            if getattr(detection, name) != getattr(self, name):
                raise ValueError("Reference profile mismatch: " + name)


def fit_reference(pairs, *, key, review_policy):
    """Fit only the supplied article pairs; callers must exclude test pairs."""
    pairs = list(pairs)
    if not pairs:
        raise ValueError("Reference training pairs must not be empty")
    versions = {(d["algorithm_version"], d["lexicon_version"])
        for p in pairs for d in (p["plain_detection"], p["reviewed_detection"])}
    if len(versions) != 1:
        raise ValueError("All references must use the same algorithm and lexicon")
    classes = []
    for name in ("plain_detection", "reviewed_detection"):
        for p in pairs:
            _counts(p[name]["hits"], p[name]["evidence_count"])
        classes.append(ReferenceClass(sum(p[name]["hits"] for p in pairs),
            sum(p[name]["evidence_count"] for p in pairs)))
    algorithm, lexicon = next(iter(versions))
    return ReferenceProfile(algorithm, lexicon, key_tag(key),
        tuple(p["article"] for p in pairs), review_policy, *classes)


def write_reference(profile, path):
    with Path(path).open("x", encoding="utf-8") as target:
        json.dump({**asdict(profile), "profile_id": profile.profile_id}, target, ensure_ascii=False, indent=2)
        target.write("\n")


def load_reference(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        expected = data.pop("profile_id")
        data["plain"] = ReferenceClass(**data["plain"])
        data["watermarked"] = ReferenceClass(**data["watermarked"])
        data["article_ids"] = tuple(data["article_ids"])
        profile = ReferenceProfile(**data)
        if profile.profile_id != expected:
            raise ValueError("Reference profile digest mismatch")
        return profile
    except (KeyError, TypeError) as exc:
        raise ValueError("Invalid reference profile schema") from exc


def reference_score(hits, count, profile, *, watermark_prior=0.5, min_evidence=20):
    """Return P(H1 | keyed counts, references, model, explicit class prior)."""
    _counts(hits, count)
    if (isinstance(watermark_prior, bool) or not isinstance(watermark_prior, (float, int))
            or not math.isfinite(watermark_prior) or not 0 < watermark_prior < 1):
        raise ValueError("watermark_prior must be finite and strictly between 0 and 1")
    if type(min_evidence) is not int or min_evidence < 1:
        raise ValueError("min_evidence must be a positive integer")
    log_bf = profile.watermarked.log_predictive(hits, count) - profile.plain.log_predictive(hits, count)
    log_odds = log_bf + math.log(watermark_prior) - math.log1p(-watermark_prior)
    # Compute both class probabilities separately to retain the small tail.
    tail = math.exp(-abs(log_odds))
    posterior, plain_probability = ((1 / (1 + tail), tail / (1 + tail)) if log_odds >= 0
        else (tail / (1 + tail), 1 / (1 + tail)))
    verdict = ("insufficient_evidence" if count < min_evidence else
        "watermark_supported" if log_odds > 0 else "not_detected")
    return {"verdict": verdict, "watermark_probability": posterior,
        "unwatermarked_probability": plain_probability, "watermark_prior": watermark_prior,
        "log_bayes_factor": log_bf, "log_posterior_odds": log_odds,
        "hits": hits, "evidence_count": count, "hit_rate": hits / count if count else None,
        "min_evidence": min_evidence, "evidence_sufficient": count >= min_evidence,
        "plain_reference_match_rate": profile.plain.mean,
        "watermarked_reference_match_rate": profile.watermarked.mean,
        "reference_articles": len(profile.article_ids), "profile_id": profile.profile_id,
        "algorithm_version": profile.algorithm_version, "lexicon_version": profile.lexicon_version,
        "review_policy": profile.review_policy, "method_version": REFERENCE_VERSION,
        "probability_calibrated": False,
        "decision_rule": "posterior odds > 1 with equal error costs; abstain below evidence floor",
        "interpretation": "probability of this key's watermark conditional on references, prior and model; not AI authorship",
        "assumptions": "pooled common match rate per class; conditionally independent keyed matches; Beta(0.5,0.5) rate priors"}


def detect_with_reference(marker, text, profile, *, watermark_prior=0.5, min_evidence=20):
    """Blindly extract evidence, then use reference odds instead of a hit-rate cutoff."""
    # The legacy extraction result's verdict is deliberately unused.
    result = marker.detect(text, min_evidence=min_evidence)
    profile.validate_detection(result, marker._key)
    return reference_score(result.hits, result.evidence_count, profile,
        watermark_prior=watermark_prior, min_evidence=min_evidence)


def format_reference(result):
    verdict = {"watermark_supported": "支持存在指定密钥的水印", "not_detected": "更支持普通未加水印文本",
        "insufficient_evidence": "证据不足，暂不判定"}[result["verdict"]]
    rate = f"{result['hit_rate']:.2%}" if result["hit_rate"] is not None else "无"
    return "\n".join([f"判定：{verdict}",
        f"水印模型条件概率：{result['watermark_probability']:.6%}（尚未完成概率校准）",
        f"未加水印模型条件概率：{result['unwatermarked_probability']:.6g}",
        f"命中数/证据数：{result['hits']}/{result['evidence_count']}；命中率：{rate}",
        f"参照命中率：普通原文 {result['plain_reference_match_rate']:.2%}；审核后水印 {result['watermarked_reference_match_rate']:.2%}",
        f"水印先验：{result['watermark_prior']:.2%}；对数贝叶斯因子：{result['log_bayes_factor']:.3f}",
        f"判定依据：后验赔率大于1，误判代价相等；至少{result['min_evidence']}条证据。",
        "说明：概率以参照数据、先验和独立命中模型为条件，不表示文本来自AI的概率。"])
