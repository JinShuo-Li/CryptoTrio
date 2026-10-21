"""Dual-layer generation-time and lexical watermark fusion."""

from .card import render_card
from .passport import PASSPORT_SCHEMA, publish_passport, verify_passport
from .pipeline import PROFILE, FusionMarker, MarkOutcome
from .policy import LayerEvidence, fuse, generation_layer, lexical_layer

__all__ = [
    "FusionMarker",
    "LayerEvidence",
    "MarkOutcome",
    "PASSPORT_SCHEMA",
    "PROFILE",
    "fuse",
    "generation_layer",
    "lexical_layer",
    "publish_passport",
    "render_card",
    "verify_passport",
]
