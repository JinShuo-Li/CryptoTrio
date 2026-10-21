"""Check predictive odds, paired holdouts, profile binding and the real CLI."""

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from app.services.watermark.cli import _demo_text, main
from app.services.watermark.core import Watermarker
from app.services.watermark.features import FeatureWatermarker, IndependentFeatureWatermarker
from app.services.watermark.reference import (
    ReferenceClass, ReferenceProfile, detect_with_reference, fit_reference,
    key_tag, load_reference, reference_score, write_reference,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from cilin_reference_experiment import split_pairs


class ReferenceDetectionTests(unittest.TestCase):
    key = bytes(range(32))

    def profile(self, marker=None):
        marker = marker or Watermarker(self.key)
        return ReferenceProfile(marker.algorithm_version, marker.lexicon_version, key_tag(self.key),
            ("training-article",), "test-review", ReferenceClass(500, 1000), ReferenceClass(800, 1000))

    def test_predictive_probability_normalizes_and_one_trial_matches_posterior_mean(self):
        for hits, count in ((0, 10), (5, 10), (10, 10)):
            reference = ReferenceClass(hits, count)
            self.assertAlmostEqual(math.exp(reference.log_predictive(1, 1)), reference.mean, places=12)
            self.assertEqual(reference.log_predictive(0, 0), 0)
            for n in (1, 5, 20):
                self.assertAlmostEqual(sum(math.exp(reference.log_predictive(k, n)) for k in range(n + 1)), 1, places=11)

    def test_matches_direct_bayes_formula_and_prior_changes_only_odds(self):
        profile = self.profile()
        l0 = math.exp(profile.plain.log_predictive(7, 10))
        l1 = math.exp(profile.watermarked.log_predictive(7, 10))
        for prior in (0.01, 0.1, 0.5):
            score = reference_score(7, 10, profile, watermark_prior=prior)
            expected = prior * l1 / (prior * l1 + (1 - prior) * l0)
            self.assertAlmostEqual(score["watermark_probability"], expected, places=12)
            self.assertAlmostEqual(score["log_posterior_odds"], math.log(l1 / l0) + math.log(prior / (1 - prior)))
            self.assertFalse(score["probability_calibrated"])

    def test_sub_eighty_percent_support_is_compared_to_references(self):
        profile = self.profile()
        result = reference_score(75, 100, profile)
        self.assertEqual(result["verdict"], "watermark_supported")
        self.assertGreater(result["watermark_probability"], 0.99)
        # The same observations can favor plain text under different controls.
        higher_plain = replace(profile, plain=ReferenceClass(750, 1000), watermarked=ReferenceClass(950, 1000))
        self.assertEqual(reference_score(75, 100, higher_plain)["verdict"], "not_detected")

    def test_no_evidence_returns_prior_and_short_text_abstains(self):
        empty = reference_score(0, 0, self.profile(), watermark_prior=0.1)
        self.assertAlmostEqual(empty["watermark_probability"], 0.1)
        self.assertEqual(empty["log_bayes_factor"], 0)
        self.assertEqual(empty["verdict"], "insufficient_evidence")
        self.assertIsNone(empty["hit_rate"])
        self.assertEqual(reference_score(19, 19, self.profile())["verdict"], "insufficient_evidence")

    def test_numerical_extremes_keep_log_odds_and_json_finite(self):
        for hits in (0, 2500, 5000):
            result = reference_score(hits, 5000, self.profile())
            self.assertTrue(math.isfinite(result["log_posterior_odds"]))
            self.assertTrue(0 <= result["watermark_probability"] <= 1)
            self.assertAlmostEqual(result["watermark_probability"] + result["unwatermarked_probability"], 1)
            json.dumps(result, allow_nan=False)

    def test_invalid_counts_priors_and_reversed_reference_classes_are_rejected(self):
        for hits, count in ((-1, 2), (3, 2), (True, 2), (0.5, 2)):
            with self.assertRaises(ValueError):
                reference_score(hits, count, self.profile())
        for prior in (0, 1, True, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                reference_score(1, 2, self.profile(), watermark_prior=prior)
        with self.assertRaises(ValueError):
            replace(self.profile(), plain=ReferenceClass(900, 1000))

    def test_profile_roundtrip_and_accidental_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            profile = self.profile()
            write_reference(profile, path)
            self.assertEqual(load_reference(path), profile)
            with self.assertRaises(FileExistsError):
                write_reference(profile, path)
            document = json.loads(path.read_text())
            document["plain"]["hits"] += 1
            path.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, "digest"):
                load_reference(path)

    def test_profiles_bind_real_detector_key_and_catalog_across_three_schemes(self):
        for marker_class in (Watermarker, FeatureWatermarker, IndependentFeatureWatermarker):
            marker = marker_class(self.key)
            profile = self.profile(marker)
            text = marker.embed(_demo_text()).text
            result = detect_with_reference(marker, text, profile)
            self.assertEqual(result["hits"], marker.detect(text).hits)
            self.assertEqual(result["verdict"], "watermark_supported")
            with self.assertRaisesRegex(ValueError, "different watermark key"):
                detect_with_reference(marker_class(bytes(reversed(self.key))), text, profile)
            with self.assertRaisesRegex(ValueError, "lexicon_version"):
                detect_with_reference(marker, text, replace(profile, lexicon_version="different"))

    def test_article_and_domain_folds_exclude_both_counterparts_and_fit_only_training(self):
        profile = self.profile()
        pairs = [{"article": name, "domain": domain,
            "plain_detection": {**asdict(profile.plain), "algorithm_version": profile.algorithm_version,
                "lexicon_version": profile.lexicon_version},
            "reviewed_detection": {**asdict(profile.watermarked), "algorithm_version": profile.algorithm_version,
                "lexicon_version": profile.lexicon_version}}
            for name, domain in (("a-short", "a"), ("a-medium", "a"), ("b-short", "b"))]
        train, test = split_pairs(pairs, "a", by_domain=True)
        self.assertEqual([p["article"] for p in train], ["b-short"])
        self.assertEqual(len(test), 2)
        train, test = split_pairs(pairs, "a-short")
        fitted = fit_reference(train, key=self.key, review_policy="test-review")
        self.assertNotIn(test[0]["article"], fitted.article_ids)
        self.assertEqual(fitted.plain.evidence_count, 2000)
        self.assertEqual(fitted.watermarked.hits, 1600)
        with self.assertRaises(ValueError):
            fit_reference(train + train, key=self.key, review_policy="test-review")

    def test_cli_reference_output_has_no_hit_rate_threshold_and_rejects_conflicting_flags(self):
        def run(arguments):
            output, errors = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = main(arguments)
            return code, output.getvalue(), errors.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            key_file, profile_file = root / "key", root / "reference.json"
            key_file.write_bytes(self.key)
            write_reference(self.profile(), profile_file)
            marker = Watermarker(self.key)
            args = ["detect", "--text", marker.embed(_demo_text()).text, "--key-file", str(key_file),
                "--reference-file", str(profile_file), "--watermark-prior", "0.1"]
            code, output, errors = run(args)
            self.assertEqual(code, 0, errors)
            result = json.loads(output)
            self.assertEqual(result["watermark_prior"], 0.1)
            self.assertEqual(result["verdict"], "watermark_supported")
            self.assertNotIn("threshold", result)
            code, output, errors = run(args + ["--format", "text"])
            self.assertEqual(code, 0, errors)
            self.assertIn("模型条件概率", output)
            self.assertNotIn("80%", output)
            self.assertEqual(run(args + ["--threshold", "0.8"])[0], 1)
            self.assertEqual(run(["detect", "--text", "测试", "--key-file", str(key_file),
                "--watermark-prior", "0.1"])[0], 1)


if __name__ == "__main__":
    unittest.main()
