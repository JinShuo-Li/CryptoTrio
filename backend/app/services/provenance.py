"""Local signed content records with authenticated SM4 prompt storage."""

import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid

from app.core.gm import (
    SM2_ID, canonical, hmac_sm3, public_id, seal, sign_sm2, sm3, unseal, verify_sm2,
)

SCHEMA = "cryptotrio-proof-sm2-sm3-v1"


def verify_proof(text, proof, trusted_public_keys):
    """Trust comes from the caller's registry, never an embedded public key."""
    result = {"signature_valid": False, "trusted_source": False,
              "body_matches_claim": False, "integrity": "unverified",
              "record_id": None, "error": None}
    try:
        if set(proof) != {"payload", "public_key_pem", "signature_der_base64"}:
            raise ValueError("Unsupported proof envelope")
        payload = proof["payload"]
        if not isinstance(payload, dict) or not isinstance(proof["public_key_pem"], str):
            raise ValueError("Invalid proof field types")
        expected_fields = {"schema", "record_id", "created_utc", "body_sm3", "issuer_id",
                           "signature_algorithm", "sm2_id", "private_metadata_sm3", "origin", "watermark"}
        if set(payload) != expected_fields or not isinstance(payload["record_id"], str):
            raise ValueError("Invalid signed payload fields")
        if payload["schema"] != SCHEMA or payload["sm2_id"] != SM2_ID:
            raise ValueError("Unsupported proof profile")
        if payload["signature_algorithm"] != "SM2-with-SM3":
            raise ValueError("Unsupported signature algorithm")
        issuer = public_id(proof["public_key_pem"])
        if issuer != payload["issuer_id"]:
            raise ValueError("Issuer fingerprint mismatch")
        trusted_ids = {public_id(pem) for pem in trusted_public_keys}
        signature = base64.b64decode(proof["signature_der_base64"], validate=True)
        valid = verify_sm2(proof["public_key_pem"], canonical(payload), signature)
        result.update(signature_valid=valid, trusted_source=valid and issuer in trusted_ids,
                      body_matches_claim=sm3(text.encode("utf-8")) == payload["body_sm3"],
                      record_id=payload["record_id"])
        if result["trusted_source"]:
            result["integrity"] = "authenticated_match" if result["body_matches_claim"] else "modified_since_signed"
    except (KeyError, ValueError, TypeError, UnicodeError) as exc:
        result["error"] = str(exc)
    return result


class RecordStore:
    def __init__(self, path, identity):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.identity = identity
        self.mac_key = bytes.fromhex(identity["mac_key"])
        with self.connect() as database:
            database.executescript("""
                CREATE TABLE IF NOT EXISTS records (
                    record_id TEXT PRIMARY KEY, text TEXT NOT NULL,
                    proof TEXT NOT NULL, encrypted_metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit (
                    sequence INTEGER PRIMARY KEY, event TEXT NOT NULL,
                    previous_tag TEXT NOT NULL, tag TEXT NOT NULL
                );
            """)

    @contextmanager
    def connect(self):
        database = sqlite3.connect(self.path, timeout=10)
        try:
            with database:
                yield database
        finally:
            database.close()

    def _audit(self, database, event):
        last = database.execute("SELECT sequence,tag FROM audit ORDER BY sequence DESC LIMIT 1").fetchone()
        sequence, previous = (last[0] + 1, last[1]) if last else (1, "0" * 64)
        data = canonical({"sequence": sequence, "event": event, "previous_tag": previous})
        tag = hmac_sm3(self.mac_key, b"CryptoTrio/audit/v1\x00" + data).hex()
        database.execute("INSERT INTO audit VALUES (?,?,?,?)", (sequence, canonical(event).decode(), previous, tag))

    def publish(self, text, prompt, watermark, origin):
        if origin not in {"local_model_generated", "user_imported"}:
            raise ValueError("Unsupported origin declaration")
        if not text.strip() or len(text) > 200000 or len(prompt) > 200000:
            raise ValueError("Empty or oversized content")
        # Metadata is an explicit allowlist: watermark secrets can never be signed/exported.
        allowed = {"profile", "key_id", "model_id", "model_revision", "tokenizer_sm3", "sampling"}
        if set(watermark) - allowed:
            raise ValueError("Unexpected watermark metadata field")
        record = str(uuid.uuid4())
        aad = {"record_id": record, "purpose": "private-prompt-v1"}
        encrypted = seal(bytes.fromhex(self.identity["sm4_key"]), self.mac_key,
                         canonical({"prompt": prompt}), aad)
        payload = {
            "schema": SCHEMA, "record_id": record,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "body_sm3": sm3(text.encode("utf-8")), "issuer_id": public_id(self.identity["public_pem"]),
            "signature_algorithm": "SM2-with-SM3", "sm2_id": SM2_ID,
            "private_metadata_sm3": sm3(canonical(encrypted)), "origin": origin,
            "watermark": watermark,
        }
        proof = {"payload": payload, "public_key_pem": self.identity["public_pem"],
                 "signature_der_base64": base64.b64encode(sign_sm2(self.identity["private_pem"], canonical(payload))).decode()}
        if verify_proof(text, proof, [self.identity["public_pem"]])["integrity"] != "authenticated_match":
            raise RuntimeError("Publication signature self-check failed")
        with self.connect() as database:
            database.execute("BEGIN IMMEDIATE")
            database.execute("INSERT INTO records VALUES (?,?,?,?)",
                             (record, text, canonical(proof).decode(), canonical(encrypted).decode()))
            self._audit(database, {"operation": "publish", "record_id": record, "body_sm3": payload["body_sm3"]})
        return proof

    def get(self, record_id):
        with self.connect() as database:
            row = database.execute("SELECT text,proof,encrypted_metadata FROM records WHERE record_id=?", (record_id,)).fetchone()
            if row is not None:
                self._audit(database, {"operation": "query", "record_id": record_id})
        if row is None:
            raise KeyError("Unknown record")
        return {"text": row[0], "proof": json.loads(row[1]), "encrypted_metadata": json.loads(row[2])}

    def verify(self, text, proof, trusted_public_keys):
        result = verify_proof(text, proof, trusted_public_keys)
        with self.connect() as database:
            database.execute("BEGIN IMMEDIATE")
            self._audit(database, {"operation": "verify", "record_id": result["record_id"],
                                   "signature_valid": result["signature_valid"],
                                   "trusted_source": result["trusted_source"], "integrity": result["integrity"]})
        return result

    def recover_prompt(self, record_id):
        record = self.get(record_id)
        proof, encrypted = record["proof"], record["encrypted_metadata"]
        verification = verify_proof(record["text"], proof, [self.identity["public_pem"]])
        if verification["integrity"] != "authenticated_match" or sm3(canonical(encrypted)) != proof["payload"]["private_metadata_sm3"]:
            raise ValueError("Stored record authentication failed")
        plaintext = unseal(bytes.fromhex(self.identity["sm4_key"]), self.mac_key, encrypted,
                           {"record_id": record_id, "purpose": "private-prompt-v1"})
        return json.loads(plaintext)["prompt"]

    def audit_status(self):
        with self.connect() as database:
            rows = database.execute("SELECT sequence,event,previous_tag,tag FROM audit ORDER BY sequence").fetchall()
        previous = "0" * 64
        for expected_sequence, (sequence, raw_event, claimed_previous, tag) in enumerate(rows, 1):
            try:
                data = canonical({"sequence": sequence, "event": json.loads(raw_event), "previous_tag": claimed_previous})
                expected_tag = hmac_sm3(self.mac_key, b"CryptoTrio/audit/v1\x00" + data).hex()
                if sequence != expected_sequence or claimed_previous != previous or tag != expected_tag:
                    return {"valid": False, "entries": len(rows), "first_invalid_sequence": sequence}
            except (ValueError, TypeError):
                return {"valid": False, "entries": len(rows), "first_invalid_sequence": sequence}
            previous = tag
        return {"valid": True, "entries": len(rows), "tail_protection": "no external anchor; tail deletion is not detectable"}
