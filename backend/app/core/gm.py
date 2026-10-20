"""Research SM2/SM3/SM4 primitives using OpenSSL and cryptography.

No custom elliptic-curve or block-cipher implementation is used here.
"""

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile

from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

SM2_ID = "CryptoTrio-Research-v1"
SEAL_VERSION = "sm4-cbc-hmac-sm3-etm-v1"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def sm3(data):
    return hashlib.new("sm3", data).hexdigest()


def hmac_sm3(key, data):
    if len(key) != 32:
        raise ValueError("Expected a 32-byte HMAC-SM3 key")
    return hmac.new(key, data, "sm3").digest()


def openssl_path():
    path = os.environ.get("CRYPTOTRIO_OPENSSL") or shutil.which("openssl")
    if not path:
        raise RuntimeError("OpenSSL 3 with SM2 support is required; set CRYPTOTRIO_OPENSSL")
    return str(Path(path).resolve())


def _run(arguments, data=None, cwd=None, check=True):
    result = subprocess.run([openssl_path(), *arguments], input=data, cwd=cwd,
                            capture_output=True, timeout=30)
    if check and result.returncode:
        # Do not include key material, plaintext, or subprocess arguments in errors.
        raise RuntimeError("OpenSSL operation failed: " + result.stderr.decode("utf-8", errors="replace")[:300])
    return result


def generate_sm2():
    private = _run(["genpkey", "-algorithm", "SM2"]).stdout
    public = _run(["pkey", "-pubout"], private).stdout
    return private.decode("ascii").replace("\r\n", "\n"), public.decode("ascii").replace("\r\n", "\n")


def public_id(public_pem):
    der = _run(["pkey", "-pubin", "-outform", "DER"], public_pem.encode("ascii")).stdout
    return sm3(der)


def sign_sm2(private_pem, message):
    # Relative ASCII filenames also work when the workspace path contains Chinese.
    with tempfile.TemporaryDirectory(prefix="cryptotrio-sm2-") as directory:
        key = Path(directory) / "key.pem"
        key.write_text(private_pem, encoding="ascii")
        key.chmod(0o600)
        (Path(directory) / "message.bin").write_bytes(message)
        return _run(["pkeyutl", "-sign", "-rawin", "-digest", "sm3",
                     "-inkey", "key.pem", "-in", "message.bin",
                     "-pkeyopt", "distid:" + SM2_ID], cwd=directory).stdout


def verify_sm2(public_pem, message, signature):
    with tempfile.TemporaryDirectory(prefix="cryptotrio-sm2-") as directory:
        for name, data in (("key.pem", public_pem.encode("ascii")),
                           ("message.bin", message), ("signature.der", signature)):
            (Path(directory) / name).write_bytes(data)
        result = _run(["pkeyutl", "-verify", "-pubin", "-rawin", "-digest", "sm3",
                       "-inkey", "key.pem", "-in", "message.bin", "-sigfile", "signature.der",
                       "-pkeyopt", "distid:" + SM2_ID], cwd=directory, check=False)
        return result.returncode == 0


def _seal_header(iv, ciphertext, aad):
    return {"version": SEAL_VERSION, "iv": iv.hex(),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"), "aad": aad}


def seal(sm4_key, mac_key, plaintext, aad):
    if len(sm4_key) != 16:
        raise ValueError("Expected a 16-byte SM4 key")
    iv = secrets.token_bytes(16)
    padder = padding.PKCS7(128).padder()
    padded = padder.update(plaintext) + padder.finalize()
    encryptor = Cipher(algorithms.SM4(sm4_key), modes.CBC(iv)).encryptor()
    header = _seal_header(iv, encryptor.update(padded) + encryptor.finalize(), aad)
    return {**header, "tag": hmac_sm3(mac_key, canonical(header)).hex()}


def unseal(sm4_key, mac_key, envelope, aad):
    try:
        if set(envelope) != {"version", "iv", "ciphertext", "aad", "tag"}:
            raise ValueError("Invalid encrypted envelope")
        header = {k: v for k, v in envelope.items() if k != "tag"}
        expected = hmac_sm3(mac_key, canonical(header)).hex()
        if (envelope["version"] != SEAL_VERSION or envelope["aad"] != aad
                or not hmac.compare_digest(expected, envelope["tag"])):
            raise ValueError("Authentication failed")
        # Authenticate before decryption and padding checks.
        iv = bytes.fromhex(envelope["iv"])
        ciphertext = base64.b64decode(envelope["ciphertext"], validate=True)
        decryptor = Cipher(algorithms.SM4(sm4_key), modes.CBC(iv)).decryptor()
        padded = decryptor.update(ciphertext) + decryptor.finalize()
        unpadder = padding.PKCS7(128).unpadder()
        return unpadder.update(padded) + unpadder.finalize()
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Encrypted metadata authentication failed") from exc


def load_identity(path):
    path = Path(path)
    if not path.exists():
        private, public = generate_sm2()
        identity = {"version": "cryptotrio-local-identity-v1", "private_pem": private,
                    "public_pem": public, "watermark_key": secrets.token_hex(32),
                    "sm4_key": secrets.token_hex(16), "mac_key": secrets.token_hex(32)}
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(identity, stream, indent=2)
    identity = json.loads(path.read_text(encoding="utf-8"))
    if identity.get("version") != "cryptotrio-local-identity-v1":
        raise ValueError("Unsupported identity format")
    for field in ("private_pem", "public_pem"):
        identity[field] = identity[field].replace("\r\n", "\n")
    for name, size in (("watermark_key", 32), ("sm4_key", 16), ("mac_key", 32)):
        if len(bytes.fromhex(identity[name])) != size:
            raise ValueError("Invalid identity key size")
    # Ensure that a mismatched/corrupt private key is not used with another issuer.
    derived = _run(["pkey", "-pubout"], identity["private_pem"].encode("ascii")).stdout.decode("ascii")
    if public_id(derived) != public_id(identity["public_pem"]):
        raise ValueError("SM2 key pair mismatch")
    return identity
