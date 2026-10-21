"""Basic Chinese text watermarking; no model is loaded at import time."""

from .core import DetectionResult, EmbedResult, Watermarker
from .audit import (
    AuditRecord, create_audit_record, sign_audit_record, verify_audit_record,
    verify_audit_signature,
)
from .features import FeatureWatermarker, IndependentFeatureWatermarker
from .text_features import TextFeatureVector, extract_text_features
from .reviewer import FluencyModelReviewer, LocalModelReviewer, MechanicalReviewer
from .reference import ReferenceProfile, detect_with_reference, fit_reference, load_reference

__all__ = [
    "DetectionResult",
    "EmbedResult",
    "AuditRecord",
    "create_audit_record",
    "sign_audit_record",
    "verify_audit_record",
    "verify_audit_signature",
    "FeatureWatermarker",
    "IndependentFeatureWatermarker",
    "LocalModelReviewer",
    "FluencyModelReviewer",
    "MechanicalReviewer",
    "ReferenceProfile",
    "detect_with_reference",
    "fit_reference",
    "load_reference",
    "Watermarker",
    "TextFeatureVector",
    "extract_text_features",
]
