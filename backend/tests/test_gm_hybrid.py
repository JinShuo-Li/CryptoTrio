"""CPU-only probability and detector checks; no model loading or generation."""

import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "cryptography"))
if AVAILABLE:
    import torch
    from app.services.synthid.gm import GMDetector, GMProcessor, g_bits, tournament_probabilities
    from app.services.synthid.league import LeagueDetector, league_bits, league_probabilities
    from app.services.synthid.hybrid import (
        HybridDetector, HybridProcessor, PROFILE, hybrid_bits, hybrid_probabilities,
    )


@unittest.skipUnless(AVAILABLE, "Optional research dependencies required")
class HybridTests(unittest.TestCase):
    def setUp(self):
        self.key = bytes(range(32))

    def test_same_input_convex_mixture_not_serial(self):
        p = torch.tensor([.1, .2, .3, .4], dtype=torch.float64)
        bits = torch.tensor([hybrid_bits(self.key, (1, 2, 3, 4), t) for t in range(4)])
        original = p.clone()
        t = tournament_probabilities(p, bits[:, :30])
        l = league_probabilities(p, bits[:, 30:])
        expected = .8 * t + .2 * l
        actual = hybrid_probabilities(p, bits)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-12))
        self.assertTrue(torch.equal(p, original))
        self.assertFalse(torch.allclose(actual, league_probabilities(t, bits[:, 30:])))

    def test_normalization_support_and_low_entropy(self):
        rng = torch.Generator().manual_seed(20261020)
        for scale in (1, 20, 100):
            for _ in range(10):
                p = (torch.randn(40, generator=rng) * scale).softmax(-1)
                p[0] = 0
                p /= p.sum()
                bits = torch.randint(0, 2, (40, 35), generator=rng)
                q = hybrid_probabilities(p, bits)
                self.assertTrue(torch.isfinite(q).all())
                self.assertTrue((q >= 0).all())
                self.assertEqual(float(q[0]), 0)
                self.assertAlmostEqual(float(q.sum()), 1, places=6)

    def test_processor_from_filtered_plain_distribution(self):
        ids = torch.tensor([[99, 1, 2, 3, 4]])
        logits = torch.linspace(-3, 3, 20).reshape(1, -1)
        plain = GMProcessor(self.key, 1, enabled=False, top_k=12, top_p=.85)(ids, logits).softmax(-1)[0]
        bits = torch.tensor([hybrid_bits(self.key, (1, 2, 3, 4), t) for t in range(20)])
        processor = HybridProcessor(self.key, 1, top_k=12, top_p=.85)
        actual = processor(ids, logits).softmax(-1)[0]
        self.assertTrue(torch.allclose(actual, hybrid_probabilities(plain, bits), atol=1e-6))
        self.assertEqual(processor.marked_steps, 1)
        # Repeated contexts are skipped exactly as in the baseline.
        self.assertTrue(torch.allclose(processor(ids, logits).softmax(-1)[0], plain))
        self.assertEqual(processor.repeated_steps, 1)

    def test_plain_and_warmup_match_baseline(self):
        logits = torch.linspace(-3, 3, 20).reshape(1, -1)
        for length in range(8):
            ids = torch.tensor([[99] + list(range(length))])
            plain = GMProcessor(self.key, 1, enabled=False)(ids, logits)
            self.assertTrue(torch.equal(HybridProcessor(self.key, 1, enabled=False)(ids, logits), plain))
            if length < 4:
                self.assertTrue(torch.equal(HybridProcessor(self.key, 1)(ids, logits), plain))

    def test_detector_matches_independent_components_and_stop_policy(self):
        detector = HybridDetector(self.key)
        ids = list(range(1, 80)) + [1, 2, 3, 4, 5]
        result = detector.score(ids)
        t = GMDetector(self.key).score(ids)
        l = LeagueDetector(self.key).score(ids)
        self.assertEqual(result["profile"], PROFILE)
        self.assertEqual(result["effective_tokens"], t["effective_tokens"])
        self.assertAlmostEqual(result["mean_g"], .8 * t["mean_g"] + .2 * l["mean_g"])
        self.assertAlmostEqual(result["component_mean_g"]["league"], l["mean_g"])
        self.assertEqual(result, detector.score(ids + [999, 123], [999]))
        self.assertFalse(result["calibrated"])
        self.assertIsNone(result["source_probability"])
        self.assertIsNone(detector.score([1, 2, 3, 4])["mean_g"])
        self.assertEqual(detector.score([1] * 100)["status"], "insufficient_evidence")

    def test_validation_and_existing_prf_domains(self):
        bits = hybrid_bits(self.key, (1, 2, 3, 4), 5)
        self.assertEqual(bits[:30], g_bits(self.key, (1, 2, 3, 4), 5))
        self.assertEqual(bits[30:], league_bits(self.key, (1, 2, 3, 4), 5))
        self.assertNotEqual(bits, hybrid_bits(bytes(reversed(self.key)), (1, 2, 3, 4), 5))
        for p, g in ((torch.tensor([.2, .3]), torch.zeros(2, 35)),
                     (torch.tensor([.2, .8]), torch.zeros(2, 34)),
                     (torch.tensor([.2, .8]), torch.full((2, 35), .5))):
            with self.assertRaises(ValueError):
                hybrid_probabilities(p, g)


if __name__ == "__main__":
    unittest.main()
