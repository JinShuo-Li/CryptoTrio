import unittest

from app.services.watermark import Watermarker
from app.core.sm2 import SM2KeyPair
from app.services.watermark.audit import (
    create_audit_record, sign_audit_record, verify_audit_record,
    verify_audit_signature,
)
from app.services.watermark.cli import _demo_text


class AuditTests(unittest.TestCase):
    def test_record_is_keyed_and_tamper_evident(self):
        key = bytes(range(32))
        marker = Watermarker(key)
        original = _demo_text()
        result = marker.embed(original)
        detection = marker.detect(result.text)
        record = create_audit_record(
            original, result, detection, key,
            model_name="demo-model", prompt="请介绍数据处理。",
            created_at="2026-10-15T00:00:00+00:00",
        )
        self.assertTrue(verify_audit_record(record, key))
        self.assertFalse(verify_audit_record(record, bytes(reversed(key))))
        tampered = record.as_dict()
        tampered["model_name"] = "other-model"
        self.assertFalse(verify_audit_record(tampered, key))
        self.assertEqual(len(record.input_text_sm3), 64)
        self.assertEqual(len(record.output_text_sm3), 64)
        self.assertEqual(len(record.prompt_sm3), 64)

    def test_optional_sm2_signature_is_publicly_verifiable(self):
        watermark_key = bytes(range(32))
        marker = Watermarker(watermark_key)
        original = _demo_text()
        result = marker.embed(original)
        record = create_audit_record(original, result, marker.detect(result.text), watermark_key,
                                     created_at="2026-10-15T00:00:00+00:00")
        pair = SM2KeyPair.generate()
        signed = sign_audit_record(record, pair.private_key)
        self.assertTrue(verify_audit_record(signed, watermark_key))
        self.assertTrue(verify_audit_signature(signed, pair.public_key))
        self.assertFalse(verify_audit_signature(signed, SM2KeyPair.generate().public_key))


if __name__ == "__main__":
    unittest.main()
