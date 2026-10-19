"""Use OpenSSL's SM3 through the Python standard library."""

import hashlib
import hmac
import json
import secrets

KEY_SIZE = 32
ALGORITHM_VERSION = "lexical-hmac-sm3-v2-window16"


def generate_key() -> bytes:
    return secrets.token_bytes(KEY_SIZE)


def sm3_digest(data: bytes) -> bytes:
    """Return an SM3 digest using the OpenSSL implementation in hashlib."""
    try:
        return hashlib.new("sm3", data).digest()
    except ValueError as exc:
        raise RuntimeError(
            "This Python/OpenSSL build does not support SM3. "
            "Use a Python build linked to OpenSSL with SM3 support."
        ) from exc


def validate_key(key: bytes) -> None:
    if not isinstance(key, bytes) or len(key) != KEY_SIZE:
        raise ValueError("Watermark keys must contain exactly 32 bytes.")
    try:
        hashlib.new("sm3")
    except ValueError as exc:
        raise RuntimeError(
            "This Python/OpenSSL build does not support SM3. "
            "Use a Python build linked to OpenSSL with SM3 support."
        ) from exc


def preferred_index(key: bytes, group_id: str, context: str, lexicon_version: str) -> int:
    # Structured framing prevents collisions between concatenated fields.
    message = json.dumps(
        [ALGORITHM_VERSION, lexicon_version, group_id, context],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hmac.new(key, message, digestmod="sm3").digest()
    return digest[0] & 1
