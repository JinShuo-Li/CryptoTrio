"""CPU-only tests for dual-layer marking, fusion policy and signed passports."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

AVAILABLE = (importlib.util.find_spec("cryptography") is not None
             and shutil.which("openssl") is not None)
if AVAILABLE:
    from app.core.gm import load_identity
    from app.services.fusion import (
        FusionMarker, publish_passport, render_card, verify_passport,
    )
    from app.services.fusion.policy import LayerEvidence, fuse
    from app.services.provenance import RecordStore

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = (ROOT / "backend/examples/sample.txt").read_text(encoding="utf-8")


def layer(name, status, score=None, threshold=None, evidence=0):
    return LayerEvidence(name, f"{name}-profile", status, score, threshold, evidence)


@unittest.skipUnless(AVAILABLE, "Optional cryptography/OpenSSL dependencies required")
class FusionPolicyTests(unittest.TestCase):
    def test_dual_positive_is_grade_a(self):
        result = fuse(layer("generation", "positive", 0.55, 0.52, 40),
                      layer("lexical", "positive", 0.9, 0.8, 30))
        self.assertEqual(result["verdict"], "dual_layer_confirmed")
        self.assertEqual(result["grade"], "A")
        self.assertIsNone(result["probability"])

    def test_single_layer_is_grade_b(self):
        generation = fuse(layer("generation", "positive", 0.55, 0.52, 40),
                          layer("lexical", "negative", 0.5, 0.8, 30))
        lexical = fuse(layer("generation", "negative", 0.49, 0.52, 40),
                       layer("lexical", "positive", 0.9, 0.8, 30))
        self.assertEqual(generation["verdict"], "generation_layer_confirmed")
        self.assertEqual(generation["grade"], "B")
        self.assertEqual(lexical["verdict"], "lexical_layer_confirmed")
        self.assertEqual(lexical["grade"], "B")

    def test_uncalibrated_and_empty_cases(self):
        uncalibrated = fuse(layer("generation", "uncalibrated", 0.54, None, 40),
                            layer("lexical", "negative", 0.5, 0.8, 30))
        empty = fuse(layer("generation", "negative", 0.49, 0.52, 40),
                     layer("lexical", "negative", 0.5, 0.8, 30))
        short = fuse(None, layer("lexical", "insufficient", None, 0.8, 3))
        self.assertEqual(uncalibrated["verdict"], "uncalibrated_generation_signal")
        self.assertEqual(uncalibrated["grade"], "C")
        self.assertEqual(empty["verdict"], "no_evidence")
        self.assertEqual(empty["grade"], "D")
        self.assertEqual(short["verdict"], "partial_evidence")


@unittest.skipUnless(AVAILABLE, "Optional cryptography/OpenSSL dependencies required")
class FusionMarkerTests(unittest.TestCase):
    def test_keys_are_deterministic_and_domain_separated(self):
        first = FusionMarker(bytes(range(32)))
        second = FusionMarker(bytes(range(32)))
        self.assertEqual(first.generation_key, second.generation_key)
        self.assertEqual(first.lexical_key, second.lexical_key)
        self.assertNotEqual(first.generation_key, first.lexical_key)
        self.assertNotEqual(first.master_key_id, first.generation_key_id)

    def test_lexical_mark_and_detect_roundtrip(self):
        marker = FusionMarker(bytes(range(32)))
        outcome = marker.mark(SAMPLE)
        self.assertGreater(outcome.applied_edits, 0)
        report = marker.detect(outcome.text)
        self.assertEqual(report["lexical"]["status"], "positive")
        self.assertIsNone(report["generation"])
        self.assertEqual(report["fusion"]["verdict"], "lexical_layer_confirmed")

    def test_wrong_key_does_not_confirm(self):
        marker = FusionMarker(bytes(range(32)))
        marked = marker.mark(SAMPLE)
        wrong = FusionMarker(bytes(reversed(range(32))))
        report = wrong.detect(marked.text)
        self.assertEqual(report["lexical"]["status"], "negative")
        self.assertNotEqual(report["fusion"]["grade"], "A")

    def test_short_text_abstains(self):
        report = FusionMarker(bytes(range(32))).detect("你好。")
        self.assertEqual(report["lexical"]["status"], "insufficient")
        self.assertEqual(report["fusion"]["grade"], "D")


@unittest.skipUnless(AVAILABLE, "Optional cryptography/OpenSSL dependencies required")
class PassportTests(unittest.TestCase):
    def _make(self, directory):
        identity = load_identity(Path(directory) / "identity.json")
        store = RecordStore(Path(directory) / "records.sqlite3", identity)
        marker = FusionMarker(bytes.fromhex(identity["watermark_key"]), lex_min_evidence=10)
        outcome = marker.mark(SAMPLE)
        report = marker.detect(outcome.text)
        passport = publish_passport(
            marker, outcome.text, SAMPLE, report, identity, store,
            origin="user_imported")
        return identity, outcome, report, passport

    def test_signed_passport_verifies_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            identity, outcome, report, passport = self._make(directory)
            result = verify_passport(outcome.text, passport, [identity["public_pem"]])
            self.assertTrue(result["passport_valid"])
            self.assertTrue(result["evidence_matches"])
            self.assertEqual(result["integrity"], "authenticated_match")
            self.assertEqual(result["verdict"], "lexical_layer_confirmed")

            passport["report"]["lexical"]["score"] = 0.0
            tampered = verify_passport(outcome.text, passport, [identity["public_pem"]])
            self.assertFalse(tampered["evidence_matches"])
            self.assertFalse(tampered["passport_valid"])

    def test_displayed_fusion_claims_must_match_signed_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            identity, outcome, _, passport = self._make(directory)
            trust = [identity["public_pem"]]
            for target, field, replacement in (
                ("envelope", "verdict", "dual_layer_confirmed"),
                ("envelope", "grade", "A"),
                ("fusion", "verdict", "dual_layer_confirmed"),
                ("fusion", "grade", "A"),
                ("fusion", "policy", "unknown-policy"),
                ("fusion", "probability", 1.0),
            ):
                changed = copy.deepcopy(passport)
                destination = changed if target == "envelope" else changed["report"]["fusion"]
                destination[field] = replacement
                with self.subTest(target=target, field=field):
                    checked = verify_passport(outcome.text, changed, trust)
                    self.assertFalse(checked["passport_valid"])
                    self.assertFalse(checked["evidence_matches"])

    def test_incomplete_passport_fails_closed(self):
        for passport in ({}, {"schema": "unknown", "extra": True},
                         {"schema": "unknown", "report": {}, "proof": {}}):
            with self.subTest(passport=passport):
                self.assertFalse(verify_passport("text", passport, [])["passport_valid"])

    def test_card_renders_verdict_and_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            identity, outcome, _, passport = self._make(directory)
            verification = verify_passport(outcome.text, passport, [identity["public_pem"]])
            card = render_card(passport, verification, use_color=False)
            self.assertIn("Dual-Layer Watermark Passport", card)
            self.assertIn("LEXICAL LAYER CONFIRMED", card)
            self.assertIn("SM2-with-SM3", card)
            self.assertIn("digest matches", card)

    def test_cli_mark_and_verify(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            identity = Path(directory) / "identity.json"
            database = Path(directory) / "records.sqlite3"
            env = {**os.environ, "PYTHONPATH": str(ROOT / "backend")}
            mark = subprocess.run(
                [sys.executable, "-m", "app.services.fusion", "mark",
                 "--input", str(ROOT / "backend/examples/sample.txt"),
                 "--output", str(output), "--identity", str(identity),
                 "--database", str(database), "--lex-min-evidence", "10"],
                cwd=ROOT, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(mark.returncode, 0, mark.stderr)
            self.assertTrue((output / "passport.json").is_file())
            verify = subprocess.run(
                [sys.executable, "-m", "app.services.fusion", "verify",
                 "--input", str(output / "marked.txt"),
                 "--passport", str(output / "passport.json"),
                 "--trusted-public-key", str(output / "issuer-public.pem")],
                cwd=ROOT, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(verify.returncode, 0, verify.stderr)
            self.assertTrue(json.loads(verify.stdout)["passport_valid"])


if __name__ == "__main__":
    unittest.main()
