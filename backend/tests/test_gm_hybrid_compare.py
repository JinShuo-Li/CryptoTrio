"""Synthetic report checks only; no model, GPU, identity or private database."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from compare_gm_hybrid import PROFILES, compare, digest, markdown
from evaluate_gm_scale import evaluate
from test_gm_scale_eval import row


class HybridComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.batch = Path(self.temp.name)
        self.prompts = [{"id": id_, "split": split, "family": split, "prompt": id_} for id_, split in
                        (("c1", "calibration"), ("c2", "calibration"), ("e1", "evaluation"), ("e2", "evaluation"))]
        self.manifest = self.batch / "prompts.jsonl"
        self.manifest.write_text("\n".join(json.dumps(p) for p in self.prompts), encoding="utf-8")
        for name, profile in PROFILES.items():
            directory = self.batch / name
            directory.mkdir()
            shift = .1 if name == "hybrid" else 0
            rows = []
            for p in self.prompts:
                for mode in ("plain", "watermarked"):
                    item = row(p["id"], p["split"], mode, (.49 if mode == "plain" else .55) + shift)
                    item["text_detection"]["profile"] = profile
                    item["text"] = p["id"] + mode
                    rows.append(item)
            (directory / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            meta = {"profile": profile, "prompt_count": 4, "prompts_sm3": digest(self.manifest),
                    "model": "synthetic", "sampling": {"max_new_tokens": 512, "seed": 1},
                    "tokenizer_sm3": "synthetic", "watermark_key_id": "synthetic", "source_sm3": {},
                    "hybrid": {"tournament_weight": .8, "league_weight": .2}}
            self.write(directory / "metadata.json", meta)
            report = evaluate(rows, self.prompts, 512)
            report.update(profile=profile, samples_sm3=digest(directory / "samples.jsonl"),
                          metadata_sm3=digest(directory / "metadata.json"), prompts_sm3=digest(self.manifest))
            self.write(directory / "evaluation.json", report)
            summary = {"planned": 8, "attempted": 8, "completed": 8, "failures": [], "audit": {"valid": True}}
            summary.update({k: 8 for k in ("authenticated_originals", "modified_bodies_flagged",
                                          "forged_metadata_rejected", "encrypted_prompts_recovered")})
            self.write(directory / "summary.json", summary)

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_separate_thresholds_and_render(self):
        result = compare(self.batch, self.manifest)
        self.assertEqual(result["profiles"]["tournament"]["threshold"], .49)
        self.assertEqual(result["profiles"]["hybrid"]["threshold"], .59)
        self.assertEqual(result["paired_marked_outcomes"]["original"]["both"], 2)
        self.assertIn("| hybrid | 8 | 2/2 | 0/2", markdown(result))
        self.assertFalse(result["accuracy_advantage_established"])

    def test_changed_sample_file_rejected(self):
        with (self.batch / "hybrid/samples.jsonl").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            compare(self.batch, self.manifest)

    def test_tuned_threshold_rejected(self):
        path = self.batch / "hybrid/evaluation.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["threshold"] = 0
        self.write(path, report)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            compare(self.batch, self.manifest)

    def test_failed_crypto_or_audit_rejected(self):
        path = self.batch / "hybrid/summary.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["encrypted_prompts_recovered"] = 7
        self.write(path, report)
        with self.assertRaisesRegex(ValueError, "crypto"):
            compare(self.batch, self.manifest)
        report["encrypted_prompts_recovered"] = 8
        report["audit"]["valid"] = False
        self.write(path, report)
        with self.assertRaisesRegex(ValueError, "audit"):
            compare(self.batch, self.manifest)


if __name__ == "__main__":
    unittest.main()
