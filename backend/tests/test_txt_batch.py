"""Exercise the real folder pipeline and its statistical/editing boundaries."""

import contextlib
import csv
import io
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import watermark_txt_batch as batch
from app.services.watermark.experiment import (
    aggregate, apply_patches, attack_plan, auc, combined_p, empirical_p,
    levenshtein, sentence_spans, sm3, validate_patch,
)
from app.services.watermark.features import IndependentFeatureWatermarker
from app.services.watermark.reference import ReferenceClass, ReferenceProfile, key_tag, write_reference


class ExperimentProtocolTests(unittest.TestCase):
    def test_sentence_partition_preserves_quotes_newlines_and_decimal_numbers(self):
        text = ' 他说：“价格是3.5元！”\r\n然后离开。 末尾没有标点\r\n'
        spans = sentence_spans(text)
        self.assertEqual("".join(text[a:b] for a, b in spans), text)
        self.assertEqual(len(spans), 3)
        self.assertTrue(text[slice(*spans[0])].endswith('！”'))

    def test_nested_positions_and_contiguous_excerpts_are_precommitted(self):
        text = "".join(f"这是第{i}个完整的实验句子。" for i in range(23))
        plan = attack_plan(text, 42)
        self.assertEqual(plan, attack_plan(text, 42))
        previous_delete, previous_wording, previous_excerpt = set(), set(), set(range(23))
        for cell in plan["cells"]:
            self.assertLessEqual(previous_delete, set(cell["delete_indices"]))
            self.assertLessEqual(previous_wording, set(cell["wording_indices"]))
            self.assertLessEqual(set(cell["excerpt_indices"]), previous_excerpt)
            indices = cell["excerpt_indices"]
            self.assertEqual(indices, list(range(indices[0], indices[-1] + 1)))
            previous_delete, previous_wording, previous_excerpt = map(set, (cell["delete_indices"], cell["wording_indices"], indices))

    def test_explicit_local_offsets_allow_repeated_words_and_protect_facts(self):
        text = "今天使用新方案，明天使用旧方案，随后我们还会认真比较各自效果。"
        offset = text.index("使用", text.index("使用") + 2)
        obj = {"sentence_id": "s0001", "edit": {"start": offset, "end": offset + 2, "source": "使用", "target": "采用"}}
        edit = validate_patch(text, json.dumps(obj), 0)
        self.assertEqual(apply_patches(text, {0: edit}).count("采用"), 1)
        self.assertTrue(apply_patches(text, {0: edit}).startswith("今天使用"))
        obj["edit"].update(start=0, end=2, source="今天", target="明天")
        with self.assertRaises(ValueError):
            validate_patch(text, json.dumps({"sentence_id": "s0002", "edit": obj["edit"]}), 0)
        sentence = "这个设备需要使用3.5小时，之后必须关闭电源并检查连接情况。"
        start = sentence.index("3.5")
        obj["edit"] = {"start": start, "end": start + 3, "source": "3.5", "target": "4.5"}
        with self.assertRaisesRegex(ValueError, "numbers"):
            validate_patch(sentence, json.dumps(obj), 0)

    def test_exact_distance_calibration_ties_and_union(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("今天使用方案", "今天采用方案"), 1)
        self.assertEqual(empirical_p(2, [1, 2, 2, 3]), 0.8)
        self.assertEqual(empirical_p(None, [1, 2]), 1)
        self.assertEqual(combined_p([0.02, 0.8]), 0.04)
        self.assertEqual(combined_p([0.02]), 0.02)
        self.assertAlmostEqual(auc([1, 2], [2, 3]), 0.125)

    def test_fast_distance_matches_independent_dynamic_programming(self):
        rng = random.Random(42)
        for _ in range(200):
            left = "".join(rng.choices("今天方案😀\r\n", k=rng.randrange(30)))
            right = "".join(rng.choices("今天方案😀\r\n", k=rng.randrange(30)))
            previous = list(range(len(left) + 1))
            for i, b in enumerate(right, 1):
                current = [i]
                for j, a in enumerate(left, 1):
                    current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
                previous = current
            self.assertEqual(levenshtein(left, right), previous[-1])

    def test_metrics_keep_failed_and_insufficient_positive_denominators(self):
        base = {"theme": "生活", "length_band": "S", "condition": "clean", "decision_configured": True}
        rows = [dict(base, id="p", topic_family_id="p", group="C", detected=True, ranking_score=1),
            dict(base, id="q", topic_family_id="q", group="C", detected=False, verdict="insufficient_evidence", ranking_score=0),
            dict(base, id="r", topic_family_id="r", group="C", detected=None, execution_status="error"),
            dict(base, id="a", topic_family_id="a", group="A", detected=False, ranking_score=0),
            dict(base, id="b", topic_family_id="b", group="A", detected=None)]
        result = aggregate(rows, bootstrap=20)
        positive = next(r for r in result if r["group"] == "C" and r["stratum"] == "all")
        negative = next(r for r in result if r["group"] == "A" and r["stratum"] == "all")
        self.assertAlmostEqual(positive["tpr_end_to_end"], 1/3)
        self.assertAlmostEqual(positive["tpr_on_completed"], 0.5)
        self.assertEqual(negative["fpr_observed"], 0)
        self.assertEqual(negative["fpr_missing_bounds"], [0, 0.5])

    def test_two_detector_union_uses_empirical_scores_and_bonferroni(self):
        experiment = object.__new__(batch.Experiment)
        experiment.args = SimpleNamespace(min_evidence=20, gm_min_evidence=32, alpha=0.05)
        experiment.reference, experiment.mode, experiment.gm, experiment.detectors = None, "empirical", object(), 2
        experiment.controls = {"post": [0] * 108, "generation": [0.5] * 108}
        experiment.extract = lambda text: {"post_raw": {"evidence_count": 30, "hits": 20, "hit_rate": 2/3, "candidate_occurrences": 30},
            "post_score": 0, "reference": None, "generation": {"effective_tokens": 100, "mean_g": 0.8}}
        row = experiment.score("一个独立的测试句子。")
        self.assertEqual(row["p_post"], 1)
        self.assertAlmostEqual(row["p_generation"], 1 / 109)
        self.assertAlmostEqual(row["p_any"], 2 / 109)
        self.assertTrue(row["detected"])
        self.assertEqual(row["generation_score"], 0.8)
        self.assertIsNone(row["post_probability_percent"])


class FolderPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        environment = patch.dict(os.environ, {"DEEPSEEK_API_KEY": "offline-test-key"})
        environment.start()
        self.addCleanup(environment.stop)
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.key = self.root / "key.bin"
        self.key.write_bytes(bytes(range(32)))
        self.text = "".join(f"在第{i}次比较中，我们希望提高方案的实际效果，但是仍然需要充分分析当前问题。\r\n" for i in range(12))
        for name in ("one/article.txt", "two/article.TXT"):
            path = self.inputs / name
            path.parent.mkdir()
            path.write_bytes(self.text.encode())
        marker = IndependentFeatureWatermarker(self.key.read_bytes())
        self.reference = self.root / "reference.json"
        write_reference(ReferenceProfile(marker.algorithm_version, marker.lexicon_version,
            key_tag(self.key.read_bytes()), ("external-training",), "mechanical",
            ReferenceClass(500, 1000), ReferenceClass(950, 1000)), self.reference)

    def args(self, output, attacks="full"):
        return ["--input-dir", str(self.inputs), "--output-dir", str(output), "--key-file", str(self.key),
            "--reference-file", str(self.reference), "--reviewer", "mechanical", "--attacks", attacks,
            "--bootstrap", "20", "--workers", "2", "--env-file", str(self.root / "absent.env")]

    def run_cli(self, command, args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as errors:
            result = batch.main([command, *args])
        self.assertEqual(result, 0, errors.getvalue())

    @staticmethod
    def fake_edit(_client, _system, prompt, **kwargs):
        obj = json.loads(prompt.split("句子数据：", 1)[1])
        sentence = obj["sentence"]
        start = sentence.find("提高")
        return json.dumps({"sentence_id": obj["sentence_id"], "edit": None if start < 0 else
            {"start": start, "end": start + 2, "source": "提高", "target": "提升"}}, ensure_ascii=False)

    def test_real_pipeline_writes_all_twenty_states_per_input_and_resumes_without_calls(self):
        output = self.root / "result"
        with patch.object(batch.ChatClient, "request", self.fake_edit):
            self.run_cli("run", self.args(output))
        rows = [json.loads(line) for line in (output / "detections.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({(r["id"], r["group"], r["condition"]) for r in rows}), 40)
        self.assertTrue(all(r["text_path"] for r in rows))
        self.assertEqual(len({r["id"] for r in rows}), 2)
        self.assertEqual((self.inputs / "one/article.txt").read_bytes(), self.text.encode())
        self.assertEqual((output / "originals/one/article.txt").read_bytes(), self.text.encode())
        with patch.object(batch.ChatClient, "request", side_effect=AssertionError("Must resume without requests")):
            self.run_cli("run", self.args(output))
        manifest = json.loads((output / "manifest.json").read_bytes())
        for a in manifest["articles"]:
            plan = json.loads((output / "documents" / a["storage_id"] / "attack_plan.json").read_bytes())
            self.assertEqual(plan["sentence_count"], 12)

    def test_plan_never_calls_api_and_overlap_is_rejected_before_execution(self):
        output = self.root / "planned"
        with patch.object(batch.ChatClient, "request", side_effect=AssertionError("Plan cannot call API")):
            self.run_cli("plan", self.args(output))
        self.assertFalse((output / "api_calls").exists())
        args = self.args(self.root / "bad", "none") + ["--calibration-dir", str(self.inputs)]
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(batch.main(["run", *args]), 1)
        self.assertIn("overlap", errors.getvalue())

    def test_changed_inputs_and_wrong_reference_keys_cannot_resume(self):
        output = self.root / "result"
        self.run_cli("run", self.args(output, "none"))
        (self.inputs / "one/article.txt").write_bytes((self.text + "追加内容。").encode())
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(batch.main(["run", *self.args(output, "none")]), 1)
        self.assertIn("Frozen run changed", errors.getvalue())
        self.key.write_bytes(bytes(reversed(range(32))))
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(batch.main(["plan", *self.args(self.root / "wrong", "none")]), 1)
        self.assertIn("different watermark key", errors.getvalue())

    def test_uncalibrated_run_does_not_invent_detection_rate_or_probability(self):
        output = self.root / "uncalibrated"
        args = self.args(output, "none")
        pos = args.index("--reference-file")
        del args[pos:pos + 2]
        self.run_cli("run", args)
        data = json.loads((output / "metrics.json").read_bytes())
        self.assertTrue(all(r["tpr_end_to_end"] is None for r in data["summaries"]))
        rows = [json.loads(line) for line in (output / "detections.jsonl").read_text().splitlines()]
        self.assertTrue(all(r["detected"] is None and r["post_probability_percent"] is None for r in rows))

    def test_independent_calibration_produces_reproducible_evidence_percentages(self):
        calibration = self.root / "controls"
        calibration.mkdir()
        for i in range(20):
            (calibration / f"control-{i}.txt").write_text(self.text + f"独立校准记录编号{i}。", encoding="utf-8")
        output = self.root / "calibrated"
        self.run_cli("run", self.args(output, "none") + ["--calibration-dir", str(calibration)])
        scores = json.loads((output / "calibration.json").read_bytes())["post"]
        rows = [json.loads(line) for line in (output / "detections.jsonl").read_text().splitlines()]
        for row in rows:
            expected = empirical_p(row["post_score"] if row["post_evidence_count"] >= 20 else None, scores)
            self.assertEqual(row["p_any"], expected)
            self.assertEqual(row["confidence_percent"], 100 * (1 - expected))
            self.assertEqual(row["detected"], expected <= 0.05)
            self.assertNotIn("threshold", row["post_raw"])
        self.assertTrue(all(row["post_probability_percent"] is not None for row in rows))

    def test_fluency_review_integrates_one_candidate_per_request_and_logs_decisions(self):
        marker = IndependentFeatureWatermarker(self.key.read_bytes())
        reference = self.root / "fluency-reference.json"
        write_reference(ReferenceProfile(marker.algorithm_version, marker.lexicon_version,
            key_tag(self.key.read_bytes()), ("external-training",), batch.FLUENCY_REVIEW_VERSION,
            ReferenceClass(500, 1000), ReferenceClass(950, 1000)), reference)
        args = self.args(self.root / "fluency", "none")
        args[args.index("--reviewer") + 1] = "model-fluency"
        args[args.index("--reference-file") + 1] = str(reference)
        calls = []
        def approve(client, system, prompt, **kwargs):
            data = json.loads(prompt)
            self.assertEqual(len(data["proposals"]), 1)
            calls.append(data)
            return json.dumps({"decisions": [{"candidate_id": data["proposals"][0]["candidate_id"], "acceptable": True}]})
        with patch.object(batch.ChatClient, "request", approve):
            self.run_cli("run", args)
        self.assertTrue(calls)
        result = json.loads((self.root / "fluency/metrics.json").read_bytes())
        self.assertGreater(result["embedding"]["applied_edits"], 0)
        self.assertEqual(result["embedding"]["review_acceptance_rate"], 1)

    def test_four_group_reports_merge_and_blind_reviews_hide_group_labels(self):
        plain, generation, merged = (self.root / name for name in ("plain", "generation", "merged"))
        self.run_cli("run", self.args(plain, "none"))
        self.run_cli("run", self.args(generation, "none") + ["--input-group", "generation"])
        args = ["--output-dir", str(merged), "--runs", str(plain), str(generation), "--bootstrap", "20"]
        self.run_cli("report", args)
        metrics = json.loads((merged / "metrics.json").read_bytes())
        self.assertEqual(metrics["completed_text_states"], 8)
        self.assertEqual({r["group"] for r in metrics["summaries"]}, {"A", "B", "C", "D"})
        self.assertEqual({r["comparison"] for r in metrics["paired_comparisons"]}, {"B-A", "C-A", "D-B", "D-C"})
        with (merged / "human_review_template.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertNotIn("group", reader.fieldnames)
            ratings = list(reader)
        self.assertTrue(ratings)
        for rating in ratings:
            self.assertNotIn("/documents/", rating["text_path"])
            if rating["kind"] == "text":
                rating["fluency_1to5"] = "5" if rating["rater_id"] == "reviewer_1" else "3"
            else:
                rating["semantic_change_0to2"] = "0"
                rating["severe_error_0or1"] = "0"
        filled = merged / "completed_review.csv"
        batch.write_csv(filled, ratings)
        self.run_cli("report", args + ["--human-review-file", str(filled)])
        review = json.loads((merged / "metrics.json").read_bytes())["human_review"]
        self.assertEqual(review["inter_rater_absolute_difference"]["fluency_1to5"]["median"], 2)
        self.assertEqual(review["paired_quality_changes"]["C-A:fluency_1to5"]["mean"], 0)
        self.assertEqual(review["severe_error_documents"], 0)

    def test_failed_local_editor_keeps_planned_states_and_actual_zero_edits(self):
        output = self.root / "failed-editor"
        with patch.object(batch.ChatClient, "request", side_effect=batch.ReviewError("offline failure")):
            self.run_cli("run", self.args(output))
        rows = [json.loads(line) for line in (output / "detections.jsonl").read_text().splitlines()]
        wording = [r for r in rows if r["attack_method"] == "wording"]
        self.assertEqual(len(wording), 12)
        self.assertTrue(all(r["execution_status"] == "partial_failure" and r["actual_sentence_rate"] == 0 for r in wording))
        self.assertEqual(len(rows), 40)

    def test_sm2_proofs_verify_and_reject_changed_text_or_evidence(self):
        output = self.root / "signed"
        self.run_cli("run", self.args(output, "none") + ["--sm2-private-key", str(self.key)])
        proof_path = next(output.glob("documents/*/C/proof.json"))
        record = json.loads(proof_path.read_bytes())
        text = proof_path.with_name("clean.txt").read_bytes().decode("utf-8")
        self.assertTrue(batch.verify_proof(record, text, self.key.read_bytes()))
        with self.assertRaisesRegex(ValueError, "mismatch"):
            batch.verify_proof(record, text + "改动")
        record["detection"]["post_score"] += 1
        with self.assertRaisesRegex(ValueError, "evidence"):
            batch.verify_proof(record, text)

    def test_optional_sm4_encrypts_and_detects_envelope_tampering(self):
        try:
            from app.core.gm import unseal
        except ImportError:
            self.skipTest("Optional cryptography dependency is unavailable")
        output, cipher_key = self.root / "encrypted", self.root / "sm4.bin"
        cipher_key.write_bytes(bytes(range(16)))
        self.run_cli("run", self.args(output, "none") + ["--sm4-key-file", str(cipher_key), "--sm4-mac-key-file", str(self.key)])
        encrypted_path = next(output.glob("documents/*/C/encrypted.sm4.json"))
        envelope = json.loads(encrypted_path.read_bytes())
        self.assertEqual(unseal(cipher_key.read_bytes(), self.key.read_bytes(), envelope, envelope["aad"]), encrypted_path.with_name("clean.txt").read_bytes())
        envelope["tag"] = "00" * 32
        with self.assertRaisesRegex(ValueError, "authentication"):
            unseal(cipher_key.read_bytes(), self.key.read_bytes(), envelope, envelope["aad"])

    def test_missing_api_key_fails_before_embedding_and_plan_remains_available(self):
        output = self.root / "missing-api-key"
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            self.run_cli("plan", self.args(output))
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(batch.main(["run", *self.args(output)]), 1)
            self.assertIn("DEEPSEEK_API_KEY", errors.getvalue())
        self.assertFalse(list(output.glob("documents/*/embedding.json")))


if __name__ == "__main__":
    unittest.main()
