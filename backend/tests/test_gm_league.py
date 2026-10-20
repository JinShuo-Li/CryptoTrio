"""Validate the proposed league marginal before any language-model ablation."""

import importlib.util
import itertools
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "cryptography"))
if AVAILABLE:
    import torch
    from app.services.synthid.league import league_bits, league_probabilities
    from app.services.synthid.gm import g_bits, tournament_probabilities


@unittest.skipUnless(AVAILABLE, "Optional research dependencies required")
class LeagueTests(unittest.TestCase):
    def test_generation_and_detection_share_profile(self):
        from app.services.synthid.league import LeagueDetector, LeagueProcessor, PROFILE
        from app.services.synthid.gm import GMProcessor
        key = bytes(range(32))
        ids = torch.tensor([[9, 1, 2, 3, 4]])
        scores = torch.arange(12, dtype=torch.float32).reshape(1, -1) / 10
        processor = LeagueProcessor(key, 1, top_k=12, top_p=1)
        plain = GMProcessor(key, 1, enabled=False, top_k=12, top_p=1)(ids, scores).softmax(-1)[0]
        bits = torch.tensor([league_bits(key, (1, 2, 3, 4), t) for t in range(12)])
        self.assertTrue(torch.allclose(processor(ids, scores).softmax(-1)[0], league_probabilities(plain, bits)))
        evidence = LeagueDetector(key).score([1, 2, 3, 4, 5])
        self.assertEqual(evidence['profile'], PROFILE)
        self.assertEqual(evidence['mean_g'], sum(league_bits(key, (1, 2, 3, 4), 5)) / 5)
        self.assertFalse(evidence['calibrated'])

    def test_one_round_special_case_matches_tournament(self):
        p = torch.tensor([.2, .3, .5])
        bits = torch.tensor([[0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]])
        actual = league_probabilities(p, bits)
        expected = tournament_probabilities(p, bits[:, :1].float())
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_normalization_on_cpu_and_cuda(self):
        generator = torch.Generator().manual_seed(4105)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for _ in range(20):
                p = torch.randn(40, generator=generator).softmax(-1).to(device)
                bits = torch.randint(0, 2, (40, 5), generator=generator).to(device)
                q = league_probabilities(p, bits)
                self.assertTrue(torch.isfinite(q).all())
                self.assertTrue((q >= 0).all())
                self.assertAlmostEqual(float(q.sum()), 1, places=5)

    def test_key_average_for_single_bit_exchangeable_scores(self):
        p = torch.tensor([.7, .2, .1], dtype=torch.float64)
        average = torch.zeros_like(p)
        for bits in itertools.product((0, 1), repeat=3):
            scores = torch.tensor(bits).reshape(3, 1).repeat(1, 5)
            average += league_probabilities(p, scores) / 8
        self.assertTrue(torch.allclose(average, p, atol=1e-12))

    def test_domain_separated_keyed_scores(self):
        key = bytes(range(32))
        context = (1, 2, 3, 4)
        self.assertEqual(league_bits(key, context, 5), league_bits(key, context, 5))
        self.assertNotEqual(league_bits(key, context, 5), league_bits(key, context, 6))
        self.assertNotEqual(league_bits(key, context, 5), g_bits(key, context, 5)[:5])


if __name__ == "__main__":
    unittest.main()
