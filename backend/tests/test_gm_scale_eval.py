"""Check the held-out detector evaluation cannot tune on evaluation scores."""

import importlib.util
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location(
    "evaluate_gm_scale", Path(__file__).resolve().parents[2] / "scripts/evaluate_gm_scale.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(id_, split, mode, score):
    evidence = {"status": "uncalibrated", "mean_g": score, "effective_tokens": 40}
    return {"id": id_, "split": split, "mode": mode,
            "text_detection": evidence, "wrong_key_detection": evidence,
            "deletion_10pct": {"detection": evidence},
            "prefix_scores": {"64": evidence},
            "generation_seconds": 1, "detection_seconds": .01,
            "publication_seconds": .02,
            "characters": 50, "token_ids": list(range(50)), "token_roundtrip_equal": True,
            "verification": {"integrity": "authenticated_match"},
            "modified_text_verification": {"integrity": "modified_since_signed"},
            "forged_metadata_verification": {"signature_valid": False},
            "prompt_recovery_matches": True}


class ScaleEvaluationTests(unittest.TestCase):
    def test_threshold_frozen_on_calibration_plain_only(self):
        prompts = [{"id": id_, "split": split} for id_, split in
                   (("c1", "calibration"), ("c2", "calibration"), ("e1", "evaluation"))]
        rows = [row("c1", "calibration", "plain", .49), row("c1", "calibration", "watermarked", .56),
                row("c2", "calibration", "plain", .51), row("c2", "calibration", "watermarked", .57),
                row("e1", "evaluation", "plain", .52), row("e1", "evaluation", "watermarked", .55)]
        result = MODULE.evaluate(rows, prompts)
        self.assertEqual(result["threshold"], .51)
        self.assertEqual(result["splits"]["evaluation"]["plain"]["positive"], 1)
        self.assertEqual(result["splits"]["evaluation"]["watermarked"]["positive"], 1)
        self.assertEqual(result["splits"]["evaluation"]["score_separation"]["auc_eligible"], 1)
        rows[-1]["text_detection"] = {"status": "uncalibrated", "mean_g": .1, "effective_tokens": 40}
        self.assertEqual(MODULE.evaluate(rows, prompts)["threshold"], .51)


if __name__ == "__main__":
    unittest.main()
