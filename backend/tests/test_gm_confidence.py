"""Method-B fair-bit confidence checks; no torch, model, or key required."""

import math
import unittest

from app.services.synthid.confidence import (
    HYBRID_PROFILE,
    LEAGUE_PROFILE,
    METHOD_VERSION,
    TOURNAMENT_PROFILE,
    analytic_standard_error,
    analytic_variance,
    calibrate_baseline,
    confidence_from_mean_g,
    normal_survival,
    score_records,
    z_score,
)


class MethodBTests(unittest.TestCase):
    def test_tournament_variance_matches_fair_bits(self):
        self.assertAlmostEqual(analytic_variance(TOURNAMENT_PROFILE, 100), 0.25 / 3000)
        self.assertAlmostEqual(
            analytic_standard_error(TOURNAMENT_PROFILE, 100),
            math.sqrt(0.25 / 3000),
        )

    def test_league_variance_uses_five_rounds(self):
        self.assertAlmostEqual(analytic_variance(LEAGUE_PROFILE, 100), 0.25 / 500)

    def test_hybrid_variance_uses_weighted_domains(self):
        expected = 0.25 / 100 * (0.8 ** 2 / 30 + 0.2 ** 2 / 5)
        self.assertAlmostEqual(analytic_variance(HYBRID_PROFILE, 100), expected)
        self.assertAlmostEqual(
            z_score(0.6, 100, HYBRID_PROFILE),
            (0.6 - 0.5) / math.sqrt(expected),
        )

    def test_z_is_zero_at_null_mean(self):
        self.assertAlmostEqual(z_score(0.5, 64, TOURNAMENT_PROFILE), 0.0)

    def test_confidence_is_monotonic_and_bounded(self):
        low = confidence_from_mean_g(0.5, 100, TOURNAMENT_PROFILE)
        mid = confidence_from_mean_g(0.55, 100, TOURNAMENT_PROFILE)
        high = confidence_from_mean_g(0.65, 100, TOURNAMENT_PROFILE)
        self.assertAlmostEqual(low["confidence"], 0.5)
        self.assertLess(low["confidence"], mid["confidence"])
        self.assertLess(mid["confidence"], high["confidence"])
        self.assertTrue(0.0 <= high["confidence"] <= 1.0)
        self.assertTrue(high["detected"])
        self.assertEqual(high["status"], "scored")
        self.assertFalse(high["calibrated"])

    def test_longer_text_has_more_evidence(self):
        short = confidence_from_mean_g(0.55, 50, TOURNAMENT_PROFILE)
        long = confidence_from_mean_g(0.55, 500, TOURNAMENT_PROFILE)
        self.assertGreater(long["z_score"], short["z_score"])
        self.assertGreater(long["confidence"], short["confidence"])

    def test_insufficient_evidence_abstains(self):
        result = confidence_from_mean_g(0.9, 10, TOURNAMENT_PROFILE)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIsNone(result["confidence"])
        self.assertIsNone(result["z_score"])
        self.assertIsNone(confidence_from_mean_g(None, 100, TOURNAMENT_PROFILE)["confidence"])

    def test_overdispersion_inflates_standard_error(self):
        base = confidence_from_mean_g(0.55, 100, TOURNAMENT_PROFILE)
        inflated = confidence_from_mean_g(0.55, 100, TOURNAMENT_PROFILE, overdispersion=4.0)
        self.assertAlmostEqual(inflated["standard_error"], 2 * base["standard_error"])
        self.assertLess(inflated["z_score"], base["z_score"])

    def test_baseline_calibration_recovers_mean_and_overdispersion(self):
        records = [
            {"mean_g": 0.50, "effective_tokens": 100, "profile": TOURNAMENT_PROFILE},
            {"mean_g": 0.52, "effective_tokens": 100, "profile": TOURNAMENT_PROFILE},
            {"mean_g": 0.48, "effective_tokens": 100, "profile": TOURNAMENT_PROFILE},
        ]
        baseline = calibrate_baseline(records)
        self.assertEqual(baseline["status"], "calibrated")
        self.assertEqual(baseline["baseline_count"], 3)
        self.assertAlmostEqual(baseline["null_mean"], 0.5)
        self.assertGreaterEqual(baseline["overdispersion"], 1.0)

    def test_baseline_ignores_short_texts(self):
        records = [
            {"mean_g": 0.5, "effective_tokens": 100, "profile": TOURNAMENT_PROFILE},
            {"mean_g": 0.9, "effective_tokens": 4, "profile": TOURNAMENT_PROFILE},
        ]
        baseline = calibrate_baseline(records)
        self.assertEqual(baseline["baseline_count"], 1)
        self.assertEqual(baseline["status"], "single_baseline")
        self.assertAlmostEqual(baseline["null_mean"], 0.5)

    def test_empty_baseline_falls_back_to_fair_null(self):
        baseline = calibrate_baseline([])
        self.assertEqual(baseline["status"], "no_baseline")
        self.assertAlmostEqual(baseline["null_mean"], 0.5)
        self.assertEqual(baseline["overdispersion"], 1.0)

    def test_score_records_uses_baseline(self):
        baseline = calibrate_baseline([
            {"mean_g": 0.5, "effective_tokens": 100, "profile": TOURNAMENT_PROFILE},
            {"mean_g": 0.5, "effective_tokens": 100, "profile": TOURNAMENT_PROFILE},
        ])
        rows = score_records([
            {"id": "x", "group": "B", "mean_g": 0.6, "effective_tokens": 100,
             "profile": TOURNAMENT_PROFILE},
        ], baseline)
        self.assertEqual(rows[0]["id"], "x")
        self.assertEqual(rows[0]["group"], "B")
        self.assertEqual(rows[0]["status"], "scored")
        self.assertEqual(rows[0]["method_version"], METHOD_VERSION)
        self.assertAlmostEqual(rows[0]["null_mean"], 0.5)

    def test_normal_survival_known_values(self):
        self.assertAlmostEqual(normal_survival(0.0), 0.5)
        self.assertAlmostEqual(normal_survival(1.959963984540054), 0.025, places=6)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            analytic_variance("unknown", 10)
        with self.assertRaises(ValueError):
            analytic_variance(TOURNAMENT_PROFILE, 0)
        with self.assertRaises(ValueError):
            z_score(1.5, 10, TOURNAMENT_PROFILE)
        with self.assertRaises(ValueError):
            confidence_from_mean_g(0.5, 10, TOURNAMENT_PROFILE, alpha=1.0)


if __name__ == "__main__":
    unittest.main()
