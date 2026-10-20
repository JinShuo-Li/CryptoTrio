"""Check the GM tournament independently of model generation."""

import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "transformers", "cryptography"))
if AVAILABLE:
    import torch
    from app.services.synthid.gm import GMDetector, GMProcessor, g_bits, tournament_probabilities


@unittest.skipUnless(AVAILABLE, "Optional research dependencies required")
class GMTournamentTests(unittest.TestCase):
    def test_two_competitor_marginal(self):
        p = torch.tensor([0.2, 0.3, 0.5])
        bits = torch.tensor([[0.], [1.], [0.]])
        result = tournament_probabilities(p, bits)
        self.assertTrue(torch.allclose(result, torch.tensor([0.14, 0.51, 0.35])))
        self.assertAlmostEqual(float(result.sum()), 1.0, places=6)

    def test_deep_low_entropy_probabilities_stay_valid(self):
        generator = torch.Generator().manual_seed(9018)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for scale in (1.0, 20.0, 100.0):
                for _ in range(20):
                    p = (torch.randn(40, generator=generator) * scale).softmax(-1).to(device)
                    bits = torch.randint(0, 2, (40, 30), generator=generator).float().to(device)
                    result = tournament_probabilities(p, bits)
                    self.assertTrue(torch.isfinite(result).all())
                    self.assertTrue((result >= 0).all())
                    self.assertAlmostEqual(float(result.sum()), 1.0, places=5)
                    torch.multinomial(result, 1)

    def test_sm3_bits_key_and_context_separation(self):
        key = bytes(range(32))
        bits = g_bits(key, (1, 2, 3, 4), 5)
        self.assertEqual(len(bits), 30)
        self.assertEqual(bits, g_bits(key, (1, 2, 3, 4), 5))
        self.assertNotEqual(bits, g_bits(bytes(reversed(key)), (1, 2, 3, 4), 5))
        self.assertNotEqual(bits, g_bits(key, (1, 2, 3, 6), 5))

    def test_generator_detector_share_exact_bits(self):
        key = bytes(range(32))
        processor = GMProcessor(key, 2, top_k=6, top_p=1.0, temperature=1.0)
        scores = torch.zeros(1, 6)
        prompt_response = torch.tensor([[100, 101, 1, 2, 3, 4]])
        actual = processor(prompt_response, scores).softmax(-1)[0]
        _, candidates = torch.topk(scores[0], 6)
        bits = torch.tensor([g_bits(key, (1, 2, 3, 4), token) for token in candidates.tolist()], dtype=torch.float32)
        expected = tournament_probabilities(torch.ones(6) / 6, bits)
        self.assertTrue(torch.allclose(actual[candidates], expected))
        report = GMDetector(key, min_tokens=1).score([1, 2, 3, 4, 5])
        self.assertAlmostEqual(report["mean_g"], sum(g_bits(key, (1, 2, 3, 4), 5)) / 30)
        self.assertFalse(report["calibrated"])

    def test_repetition_eos_and_short_text(self):
        detector = GMDetector(bytes(range(32)))
        self.assertEqual(detector.score([1] * 100)["effective_tokens"], 1)
        self.assertIsNone(detector.score([1, 2, 3, 4])["mean_g"])
        ids = list(range(1, 80))
        self.assertEqual(detector.score(ids), detector.score(ids + [999, 123], [999]))

    def test_plain_and_first_four_tokens_have_same_sampling(self):
        key = bytes(range(32))
        plain = GMProcessor(key, 2, enabled=False)
        marked = GMProcessor(key, 2)
        scores = torch.linspace(-2, 2, 100).reshape(1, -1)
        for length in range(4):
            ids = torch.tensor([[100, 101] + list(range(length))])
            self.assertTrue(torch.equal(plain(ids, scores), marked(ids, scores)))


if __name__ == "__main__":
    unittest.main()
