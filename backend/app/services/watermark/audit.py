"""Tamper-evident generation records for the watermark pipeline.

The record stores digests and operational metadata rather than raw prompts.
Its integrity tag is purpose-separated HMAC-SM3, so the watermark key is not
used directly as an audit MAC key.  This is an integrity record, not a
replacement for an SM2 signature; an SM2-backed signer can be added at the
service boundary without changing the record schema.
"""

from __future__ import annotations

import hmac
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from app.core.crypto import sm3_digest, validate_key
from app.core.sm2 import DEFAULT_USER_ID, sign as sm2_sign, verify as sm2_verify

from .core import DetectionResult, EmbedResult
from .text_features import extract_text_features

AUDIT_VERSION = "audit-hmac-sm3-v1"
_AUDIT_KEY_CONTEXT = b"CryptoTrio audit MAC key\x00" + AUDIT_VERSION.encode("ascii")


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sm3_hex(text: str) -> str:
    """Hash UTF-8 text with SM3 for stable audit references."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return sm3_digest(text.encode("utf-8")).hex()


@dataclass(frozen=True)
class AuditRecord:
    schema_version: str
    record_id: str
    created_at: str
    model_name: str
    prompt_sm3: str | None
    input_text_sm3: str
    output_text_sm3: str
    algorithm_version: str
    lexicon_version: str
    reviewer: str
    applied_edits: int
    detection_verdict: str
    detection_confidence: float | None
    output_features: dict[str, int | float]
    integrity_mac: str
    sm2_signature: str | None = None

    def unsigned_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.pop("integrity_mac")
        result.pop("sm2_signature")
        return result

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mac(key: bytes, payload: bytes) -> str:
    validate_key(key)
    audit_key = hmac.new(key, _AUDIT_KEY_CONTEXT, digestmod="sm3").digest()
    return hmac.new(audit_key, payload, digestmod="sm3").hexdigest()


def create_audit_record(
    original_text: str,
    result: EmbedResult,
    detection: DetectionResult,
    key: bytes,
    *,
    model_name: str = "unknown",
    prompt: str | None = None,
    created_at: str | None = None,
) -> AuditRecord:
    """Create a deterministic, JSON-serializable record for one embedding."""
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")
    timestamp = created_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    # Validate caller-provided timestamps early so records sort correctly.
    datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    unsigned = {
        "schema_version": AUDIT_VERSION,
        "record_id": "",
        "created_at": timestamp,
        "model_name": model_name,
        "prompt_sm3": sm3_hex(prompt) if prompt is not None else None,
        "input_text_sm3": sm3_hex(original_text),
        "output_text_sm3": sm3_hex(result.text),
        "algorithm_version": result.algorithm_version,
        "lexicon_version": result.lexicon_version,
        "reviewer": result.reviewer,
        "applied_edits": result.applied_edits,
        "detection_verdict": detection.verdict,
        "detection_confidence": detection.hit_rate,
        "output_features": extract_text_features(result.text).as_dict(),
    }
    unsigned["record_id"] = sm3_digest(_canonical(unsigned)).hex()[:32]
    payload = _canonical(unsigned)
    return AuditRecord(**unsigned, integrity_mac=_mac(key, payload))


def sign_audit_record(record: AuditRecord, private_key: bytes,
                      user_id: bytes = DEFAULT_USER_ID) -> AuditRecord:
    """Attach an SM2 signature over the canonical unsigned record payload."""
    signature = sm2_sign(_canonical(record.unsigned_dict()), private_key, user_id)
    encoded = _encode_signature(signature)
    return AuditRecord(**record.unsigned_dict(), integrity_mac=record.integrity_mac,
                       sm2_signature=encoded)


def verify_audit_signature(record: AuditRecord | dict[str, Any], public_key: bytes,
                           user_id: bytes = DEFAULT_USER_ID) -> bool:
    """Verify the optional public-key signature independently of the MAC."""
    try:
        if isinstance(record, dict):
            record = AuditRecord(**record)
        if not record.sm2_signature:
            return False
        signature = _decode_signature(record.sm2_signature)
        return sm2_verify(_canonical(record.unsigned_dict()), signature, public_key, user_id)
    except (TypeError, ValueError, KeyError):
        return False


def _encode_signature(signature: tuple[int, int]) -> str:
    return signature[0].to_bytes(32, "big").hex() + signature[1].to_bytes(32, "big").hex()


def _decode_signature(encoded: str) -> tuple[int, int]:
    if not isinstance(encoded, str) or len(encoded) != 128:
        raise ValueError("SM2 audit signatures must contain 128 hexadecimal characters")
    raw = bytes.fromhex(encoded)
    return int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")


def verify_audit_record(record: AuditRecord | dict[str, Any], key: bytes) -> bool:
    """Verify the HMAC-SM3 integrity tag without exposing key material."""
    try:
        if isinstance(record, dict):
            record = AuditRecord(**record)
        payload = _canonical(record.unsigned_dict())
        expected = _mac(key, payload)
        return hmac.compare_digest(expected, record.integrity_mac)
    except (TypeError, ValueError, KeyError, RuntimeError):
        return False


def write_audit_record(record: AuditRecord, filename: str) -> None:
    """Write one record without overwriting an existing audit file."""
    from pathlib import Path

    path = Path(filename)
    with path.open("x", encoding="utf-8", newline="") as target:
        json.dump(record.as_dict(), target, ensure_ascii=False, sort_keys=True, indent=2)
        target.write("\n")

