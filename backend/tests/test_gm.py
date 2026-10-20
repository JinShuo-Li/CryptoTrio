"""GM primitive vectors and adversarial provenance checks."""

import base64
import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest

AVAILABLE = importlib.util.find_spec("cryptography") is not None and shutil.which("openssl") is not None
if AVAILABLE:
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from app.core.gm import canonical, load_identity, seal, sm3, unseal, verify_sm2
    from app.services.provenance import RecordStore, verify_proof


@unittest.skipUnless(AVAILABLE, "Optional cryptography/OpenSSL dependencies required")
class GMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.identity = load_identity(Path(cls.directory.name) / "identity.json")
        cls.other = load_identity(Path(cls.directory.name) / "other.json")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = RecordStore(Path(self.temp.name) / "records.sqlite3", self.identity)

    def test_sm3_known_vector(self):
        self.assertEqual(sm3(b"abc"), "66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0")

    def test_single_mode_preserves_existing_paired_schedule(self):
        import sys
        scripts = Path(__file__).resolve().parents[2] / "scripts"
        sys.path.insert(0, str(scripts))
        from gm_reproduce import generation_modes
        self.assertEqual(generation_modes("paired", 0), ("plain", "watermarked"))
        self.assertEqual(generation_modes("paired", 1), ("watermarked", "plain"))
        for index in (0, 1, 60):
            self.assertEqual(generation_modes("plain", index), ("plain",))
            self.assertEqual(generation_modes("watermarked", index), ("watermarked",))
        with self.assertRaises(ValueError):
            generation_modes("invalid", 0)

    def test_sm4_known_vector(self):
        value = bytes.fromhex("0123456789abcdeffedcba9876543210")
        encryptor = Cipher(algorithms.SM4(value), modes.ECB()).encryptor()
        self.assertEqual((encryptor.update(value) + encryptor.finalize()).hex(), "681edf34d206965e86b3e94f536e4246")

    def test_hmac_sm3_matches_openssl(self):
        import subprocess
        from app.core.gm import hmac_sm3, openssl_path
        # Public test key only, not a deployment secret.
        key = bytes(range(32))
        result = subprocess.run([openssl_path(), "dgst", "-sm3", "-mac", "HMAC",
                                 "-macopt", "hexkey:" + key.hex(), "-binary"],
                                input=b"CryptoTrio test vector", capture_output=True, check=True)
        self.assertEqual(hmac_sm3(key, b"CryptoTrio test vector"), result.stdout)

    def test_authenticated_encryption_rejects_all_changed_fields(self):
        key, mac, aad = bytes(range(16)), bytes(range(32)), {"record": "one"}
        envelope = seal(key, mac, "私有提示词".encode(), aad)
        self.assertEqual(unseal(key, mac, envelope, aad).decode(), "私有提示词")
        self.assertNotEqual(envelope["iv"], seal(key, mac, b"same", aad)["iv"])
        for field in ("iv", "ciphertext", "tag", "version", "aad"):
            modified = copy.deepcopy(envelope)
            modified[field] = "changed"
            with self.subTest(field=field), self.assertRaises(ValueError):
                unseal(key, mac, modified, aad)
        with self.assertRaises(ValueError):
            unseal(key, mac, envelope, {"record": "two"})

    def publish(self):
        return self.store.publish("生成的公开中文正文。", "private-prompt-never-export-20261018",
                                  {"profile": "test-only"}, "local_model_generated")

    def test_signed_original_modified_and_wrong_trust(self):
        proof = self.publish()
        trust = [self.identity["public_pem"]]
        original = verify_proof("生成的公开中文正文。", proof, trust)
        self.assertEqual(original["integrity"], "authenticated_match")
        modified = verify_proof("生成的公开中文正文。增加一句。", proof, trust)
        self.assertTrue(modified["signature_valid"])
        self.assertEqual(modified["integrity"], "modified_since_signed")
        unknown = verify_proof("生成的公开中文正文。", proof, [self.other["public_pem"]])
        self.assertTrue(unknown["signature_valid"])
        self.assertFalse(unknown["trusted_source"])
        self.assertEqual(unknown["integrity"], "unverified")

    def test_signed_metadata_and_signature_tampering(self):
        proof = self.publish()
        for field in ("origin", "body_sm3", "watermark", "record_id", "issuer_id"):
            changed = copy.deepcopy(proof)
            changed["payload"][field] = "changed"
            with self.subTest(field=field):
                self.assertFalse(verify_proof("生成的公开中文正文。", changed, [self.identity["public_pem"]])["signature_valid"])
        changed = copy.deepcopy(proof)
        changed["signature_der_base64"] = base64.b64encode(b"bad signature").decode()
        self.assertFalse(verify_proof("生成的公开中文正文。", changed, [self.identity["public_pem"]])["signature_valid"])

    def test_hybrid_sampling_ratio_is_signed(self):
        text = "混合机制测试正文。"
        watermark = {"profile": "hybrid-hmac-sm3-h4-m30-r5-a80-v1",
                     "sampling": {"hybrid": {"tournament_weight": .8, "league_weight": .2}}}
        proof = self.store.publish(text, "test prompt", watermark, "local_model_generated")
        trust = [self.identity["public_pem"]]
        self.assertEqual(verify_proof(text, proof, trust)["integrity"], "authenticated_match")
        changed = copy.deepcopy(proof)
        changed["payload"]["watermark"]["sampling"]["hybrid"]["tournament_weight"] = .5
        self.assertFalse(verify_proof(text, changed, trust)["signature_valid"])
        self.assertEqual(self.store.recover_prompt(proof["payload"]["record_id"]), "test prompt")

    def test_encrypted_storage_and_record_binding(self):
        proof = self.publish()
        record_id = proof["payload"]["record_id"]
        self.assertEqual(self.store.recover_prompt(record_id), "private-prompt-never-export-20261018")
        self.assertNotIn(b"private-prompt-never-export-20261018", self.store.path.read_bytes())
        public = canonical(proof)
        for field in ("watermark_key", "sm4_key", "mac_key", "private_pem"):
            self.assertNotIn(self.identity[field].encode(), public)
        encrypted = self.store.get(record_id)["encrypted_metadata"]
        encrypted["ciphertext"] = base64.b64encode(b"x" * 16).decode()
        with self.store.connect() as database:
            database.execute("UPDATE records SET encrypted_metadata=? WHERE record_id=?", (json.dumps(encrypted), record_id))
        with self.assertRaises(ValueError):
            self.store.recover_prompt(record_id)

    def test_audit_change_detected(self):
        self.publish()
        self.assertTrue(self.store.audit_status()["valid"])
        with self.store.connect() as database:
            database.execute("UPDATE audit SET event='{}' WHERE sequence=1")
        self.assertFalse(self.store.audit_status()["valid"])

    def test_identity_reuse_and_unknown_origin(self):
        self.assertEqual(self.identity, load_identity(Path(self.directory.name) / "identity.json"))
        with self.assertRaises(ValueError):
            self.store.publish("text", "prompt", {}, "human-proven")

    def test_verification_and_query_are_audited(self):
        proof = self.publish()
        self.store.verify("modified", proof, [self.identity["public_pem"]])
        self.store.get(proof["payload"]["record_id"])
        with self.store.connect() as database:
            events = [json.loads(row[0])["operation"] for row in database.execute("SELECT event FROM audit ORDER BY sequence")]
        self.assertEqual(events, ["publish", "verify", "query"])
        self.assertTrue(self.store.audit_status()["valid"])

    def test_malformed_proof_fails_closed(self):
        for proof in ({}, {"payload": [], "public_key_pem": 123, "signature_der_base64": None}):
            with self.subTest(proof=proof):
                self.assertFalse(verify_proof("text", proof, [self.identity["public_pem"]])["signature_valid"])

    def test_cli_does_not_normalize_changed_line_endings(self):
        import subprocess
        import sys
        text = "第一行\n第二行"
        proof = self.store.publish(text, "prompt", {}, "user_imported")
        directory = Path(self.temp.name)
        (directory / "proof.json").write_bytes(canonical(proof))
        (directory / "trusted.pem").write_text(self.identity["public_pem"], encoding="ascii")
        script = Path(__file__).resolve().parents[2] / "scripts/gm_reproduce.py"
        arguments = [sys.executable, "-X", "utf8", str(script), "verify",
                     "--input", str(directory / "text.txt"), "--proof", str(directory / "proof.json"),
                     "--trusted-public-key", str(directory / "trusted.pem")]
        for encoded, code in ((text.encode(), 0), (text.replace("\n", "\r\n").encode(), 2)):
            (directory / "text.txt").write_bytes(encoded)
            result = subprocess.run(arguments, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, code, result.stderr.decode(errors="replace"))


if __name__ == "__main__":
    unittest.main()
