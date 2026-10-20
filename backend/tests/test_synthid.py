"""Optional research tests, including CPU/GPU and token-boundary checks."""

import importlib.util
import tempfile
from pathlib import Path
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))
if AVAILABLE:
    import torch
    from app.services.synthid.core import (
        MeanDetector, PROFILE, load_or_create_key, validate_config, watermark_config,
    )


def fixture():
    # Public deterministic test-only keys; never used by the experiment runner.
    return {"profile": PROFILE, "keys": list(range(1, 31)), "ngram_len": 5,
            "sampling_table_seed": 42, "sampling_table_size": 65536,
            "context_history_size": 1024, "skip_first_ngram_calls": True}


@unittest.skipUnless(AVAILABLE, "Optional SynthID research dependencies not installed")
class SynthIDTests(unittest.TestCase):
    def test_tournament_distribution_matches_two_candidate_enumeration(self):
        processor = watermark_config(fixture()).construct_processor(3, "cpu")
        probabilities = torch.tensor([[0.2, 0.3, 0.5]])
        g = torch.tensor([[[0], [1], [0]]])
        actual = processor.update_scores(probabilities.log(), g).exp()[0]
        expected = torch.zeros(3)
        for a in range(3):
            for b in range(3):
                mass = probabilities[0, a] * probabilities[0, b]
                if g[0, a, 0] == g[0, b, 0]:
                    expected[a] += mass / 2
                    expected[b] += mass / 2
                else:
                    expected[a if g[0, a, 0] > g[0, b, 0] else b] += mass
        self.assertTrue(torch.allclose(actual, expected))
        self.assertAlmostEqual(float(actual.sum()), 1.0, places=6)

    def test_short_response_abstains_and_eos_excludes_suffix(self):
        detector = MeanDetector(fixture())
        self.assertIsNone(detector.score([1, 2, 3, 4])["mean_g"])
        prefix = list(range(10, 80))
        self.assertEqual(detector.score(prefix), detector.score(prefix + [999, 123, 456], [999]))
        self.assertFalse(detector.score(prefix)["calibrated"])

    def test_repeated_context_does_not_multiply_evidence(self):
        score = MeanDetector(fixture()).score([7] * 100)
        self.assertEqual(score["effective_tokens"], 1)
        self.assertEqual(score["status"], "insufficient_evidence")

    def test_generation_and_detection_hashes_align_after_four_tokens(self):
        config = watermark_config(fixture())
        processor = config.construct_processor(128, "cpu")
        prompt = torch.tensor([[99, 100, 101]])
        response = [11, 22, 33, 44, 55]
        scores = torch.zeros(1, 128)
        for i in range(5):
            ids = torch.cat((prompt, torch.tensor([response[:i]], dtype=torch.long)), dim=1)
            updated = processor(ids, scores.clone())
            if i < 4:
                self.assertTrue(torch.equal(scores, updated))
        keys, _ = processor._compute_keys(processor.state.context, torch.tensor([[55]]))
        sampled = processor.sample_g_values(keys)
        recomputed = processor.compute_g_values(torch.tensor([response]))
        self.assertTrue(torch.equal(sampled, recomputed))

    def test_key_reuse_and_invalid_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "key.json"
            first = load_or_create_key(path)
            self.assertEqual(first, load_or_create_key(path))
            self.assertEqual(len(set(first["keys"])), 30)
        invalid = fixture()
        invalid["profile"] = "other"
        with self.assertRaises(ValueError):
            validate_config(invalid)

    def test_scores_match_across_devices(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        tokens = list(range(1, 100))
        cpu = MeanDetector(fixture()).score(tokens)
        gpu = MeanDetector(fixture(), device="cuda").score(tokens)
        self.assertEqual(cpu["effective_tokens"], gpu["effective_tokens"])
        self.assertAlmostEqual(cpu["mean_g"], gpu["mean_g"], places=6)

    def test_extreme_distribution_remains_finite(self):
        processor = watermark_config(fixture()).construct_processor(3, "cpu")
        scores = torch.tensor([[0.0, -float("inf"), -float("inf")]])
        g = torch.tensor([[[0, 1], [1, 0], [1, 1]]])
        result = processor.update_scores(scores, g).softmax(-1)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.allclose(result, torch.tensor([[1.0, 0.0, 0.0]])))


if __name__ == "__main__":
    unittest.main()
