"""Dependency-free SM2 signing primitives for audit-record signatures.

The implementation follows the recommended SM2 curve and the standard ZA
user-ID binding. It exposes raw 64-byte public keys and integer ``(r, s)``
signatures so the audit layer can choose its own JSON representation.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from .crypto import sm3_digest

P = int("FFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF00000000FFFFFFFFFFFFFFFF", 16)
A = int("FFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF00000000FFFFFFFFFFFFFFFC", 16)
B = int("28E9FA9E9D9F5E344D5A9E4BCF6509A7F39789F515AB8F92DDBCBD414D940E93", 16)
N = int("FFFFFFFEFFFFFFFFFFFFFFFFFFFFFFFF7203DF6B21C6052B53BBF40939D54123", 16)
GX = int("32C4AE2C1F1981195F9904466A39C9948FE30BBFF2660BE1715A4589334C74C7", 16)
GY = int("BC3736A2F4F6779C59BDCEE36B692153D0A9877CC62A474002DF32E52139F0A0", 16)

Point = tuple[int, int] | None
GENERATOR: Point = (GX, GY)
DEFAULT_USER_ID = b"1234567812345678"


def _inverse(value: int, modulus: int) -> int:
    if value % modulus == 0:
        raise ZeroDivisionError("inverse does not exist")
    return pow(value, -1, modulus)


def _add(left: Point, right: Point) -> Point:
    if left is None:
        return right
    if right is None:
        return left
    x1, y1 = left
    x2, y2 = right
    if x1 == x2 and (y1 + y2) % P == 0:
        return None
    if left == right:
        slope = (3 * x1 * x1 + A) * _inverse(2 * y1, P) % P
    else:
        slope = (y2 - y1) * _inverse(x2 - x1, P) % P
    x3 = (slope * slope - x1 - x2) % P
    return x3, (slope * (x1 - x3) - y1) % P


def _multiply(scalar: int, point: Point = GENERATOR) -> Point:
    result: Point = None
    addend = point
    scalar %= N
    while scalar:
        if scalar & 1:
            result = _add(result, addend)
        addend = _add(addend, addend)
        scalar >>= 1
    return result


def _encode(value: int) -> bytes:
    return value.to_bytes(32, "big")


def _private_value(private_key: bytes) -> int:
    if not isinstance(private_key, bytes) or len(private_key) != 32:
        raise ValueError("SM2 private keys must contain exactly 32 bytes")
    value = int.from_bytes(private_key, "big")
    if not 1 <= value < N:
        raise ValueError("SM2 private key is outside the valid range")
    return value


def generate_private_key() -> bytes:
    return _encode(secrets.randbelow(N - 1) + 1)


def public_key_from_private(private_key: bytes) -> bytes:
    point = _multiply(_private_value(private_key))
    if point is None:  # pragma: no cover - impossible for a valid key
        raise ValueError("invalid SM2 private key")
    return _encode(point[0]) + _encode(point[1])


def _decode_public_key(public_key: bytes) -> Point:
    if not isinstance(public_key, bytes) or len(public_key) not in (64, 65):
        raise ValueError("SM2 public keys must contain 64 bytes or an 04 prefix")
    if len(public_key) == 65:
        if public_key[0] != 4:
            raise ValueError("only uncompressed SM2 public keys are supported")
        public_key = public_key[1:]
    point = int.from_bytes(public_key[:32], "big"), int.from_bytes(public_key[32:], "big")
    x, y = point
    if x >= P or y >= P or (y * y - (x * x * x + A * x + B)) % P:
        raise ValueError("SM2 public key is not on the configured curve")
    return point


def _za(public_key: bytes, user_id: bytes) -> bytes:
    point = _decode_public_key(public_key)
    if not isinstance(user_id, bytes) or len(user_id) > 8191:
        raise ValueError("SM2 user ID must be bytes no longer than 8191 bytes")
    entl = (len(user_id) * 8).to_bytes(2, "big")
    payload = entl + user_id + _encode(A) + _encode(B) + _encode(GX) + _encode(GY)
    payload += _encode(point[0]) + _encode(point[1])
    return sm3_digest(payload)


def _digest(message: bytes, public_key: bytes, user_id: bytes) -> int:
    if not isinstance(message, bytes):
        raise TypeError("message must be bytes")
    return int.from_bytes(sm3_digest(_za(public_key, user_id) + message), "big")


def sign(message: bytes, private_key: bytes, user_id: bytes = DEFAULT_USER_ID) -> tuple[int, int]:
    """Sign a message and return the SM2 ``(r, s)`` integer pair."""
    private = _private_value(private_key)
    public = public_key_from_private(private_key)
    e = _digest(message, public, user_id)
    inverse = _inverse(1 + private, N)
    while True:
        k = secrets.randbelow(N - 1) + 1
        point = _multiply(k)
        if point is None:
            continue
        r = (e + point[0]) % N
        if r == 0 or r + k == N:
            continue
        s = inverse * (k - r * private) % N
        if s:
            return r, s


def verify(message: bytes, signature: tuple[int, int], public_key: bytes,
           user_id: bytes = DEFAULT_USER_ID) -> bool:
    """Verify an SM2 signature, returning ``False`` for malformed input."""
    try:
        r, s = signature
        if not (isinstance(r, int) and isinstance(s, int) and 1 <= r < N and 1 <= s < N):
            return False
        point = _decode_public_key(public_key)
        e = _digest(message, public_key, user_id)
        t = (r + s) % N
        if t == 0:
            return False
        combined = _add(_multiply(s), _multiply(t, point))
        return combined is not None and (e + combined[0]) % N == r
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return False


@dataclass(frozen=True)
class SM2KeyPair:
    private_key: bytes
    public_key: bytes

    @classmethod
    def generate(cls) -> "SM2KeyPair":
        private = generate_private_key()
        return cls(private, public_key_from_private(private))

