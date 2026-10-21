"""Signed dual-layer evidence passports built on the GM provenance store."""

from datetime import datetime, timezone

from app.core.gm import canonical, sm3
from app.services.provenance import verify_proof

from .pipeline import PROFILE, FusionMarker
from .policy import POLICY_VERSION, LayerEvidence, fuse

PASSPORT_SCHEMA = "cryptotrio-dual-watermark-passport-v1"


def evidence_bundle(report: dict) -> dict:
    """The exact layer evidence covered by the signed digest."""
    return {"generation": report.get("generation"), "lexical": report.get("lexical")}


def evidence_digest(report: dict) -> str:
    return sm3(canonical(evidence_bundle(report)))


def publish_passport(marker: FusionMarker, text: str, prompt: str, report: dict,
                     identity: dict, store, *, origin: str,
                     model_id: str | None = None,
                     model_revision: str | None = None,
                     tokenizer_sm3: str | None = None) -> dict:
    """Sign the text and a digest of both layers' evidence.

    Only public layer summaries and the evidence digest enter the signed
    payload. Raw token scores remain in the passport for display and can be
    checked against the digest with `verify_passport`.
    """
    fusion = report["fusion"]
    digest = evidence_digest(report)
    watermark = {
        "profile": PROFILE,
        "key_id": marker.master_key_id,
        "sampling": {
            "fusion": {
                "policy": POLICY_VERSION,
                "verdict": fusion["verdict"],
                "grade": fusion["grade"],
                "evidence_sm3": digest,
                "generation_key_id": marker.generation_key_id,
                "lexical_key_id": marker.lexical_key_id,
            }
        },
    }
    if model_id is not None:
        watermark["model_id"] = model_id
    if model_revision is not None:
        watermark["model_revision"] = model_revision
    if tokenizer_sm3 is not None:
        watermark["tokenizer_sm3"] = tokenizer_sm3
    proof = store.publish(text, prompt, watermark, origin)
    return {
        "schema": PASSPORT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "profile": PROFILE,
        "verdict": fusion["verdict"],
        "grade": fusion["grade"],
        "evidence_sm3": digest,
        "report": report,
        "proof": proof,
    }


def verify_passport(text: str, passport: dict, trusted_public_keys: list[str]) -> dict:
    """Verify the SM2 proof and that the displayed layer evidence is intact."""
    result = {
        "schema": PASSPORT_SCHEMA,
        "passport_valid": False,
        "evidence_matches": False,
        "verdict": None,
        "grade": None,
        "signature_valid": False,
        "trusted_source": False,
        "body_matches_claim": False,
        "integrity": "unverified",
        "record_id": None,
        "error": None,
    }
    try:
        if not {"schema", "report", "proof", "evidence_sm3", "verdict", "grade"} <= set(passport):
            raise ValueError("Incomplete passport envelope")
        if passport["schema"] != PASSPORT_SCHEMA:
            raise ValueError("Unsupported passport schema")
        report = passport["report"]
        recomputed = evidence_digest(report)
        if recomputed != passport["evidence_sm3"]:
            raise ValueError("Displayed layer evidence changed")
        signed = passport["proof"]["payload"]["watermark"]["sampling"]["fusion"]
        if signed["evidence_sm3"] != recomputed:
            raise ValueError("Signed evidence digest does not match the displayed report")
        generation = report.get("generation")
        expected = fuse(
            LayerEvidence(**generation) if generation is not None else None,
            LayerEvidence(**report["lexical"]),
        )
        if report["fusion"] != expected:
            raise ValueError("Displayed fusion result does not match the layer evidence")
        for field in ("policy", "verdict", "grade"):
            if signed[field] != expected[field]:
                raise ValueError("Signed fusion result does not match the layer evidence")
        if any(passport[field] != expected[field] for field in ("verdict", "grade")):
            raise ValueError("Passport summary does not match the signed fusion result")
        verification = verify_proof(text, passport["proof"], trusted_public_keys)
        result.update({
            "signature_valid": verification["signature_valid"],
            "trusted_source": verification["trusted_source"],
            "body_matches_claim": verification["body_matches_claim"],
            "integrity": verification["integrity"],
            "record_id": verification["record_id"],
        })
        result["evidence_matches"] = (result["error"] is None)
        result["verdict"] = report.get("fusion", {}).get("verdict")
        result["grade"] = report.get("fusion", {}).get("grade")
        result["passport_valid"] = (
            result["error"] is None
            and verification["integrity"] == "authenticated_match"
        )
    except (KeyError, TypeError, ValueError, UnicodeError) as exc:
        result["error"] = str(exc)
    return result
