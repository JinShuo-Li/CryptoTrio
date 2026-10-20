"""Synthetic confirmation pipeline tests; no model, production keys or GPU."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import gm_confirmation as confirmation
from test_gm_scale_eval import row


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.batch = Path(self.directory.name) / "confirmation"
        self.real_root = confirmation.ROOT
        fake_root = Path(self.directory.name) / "repo"
        for name in confirmation.SOURCE_FILES:
            path = fake_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("synthetic source fixture\n", encoding="utf-8")
        topics = "backend/examples/gm-confirmation-topics.json"
        (fake_root / topics).write_bytes((self.real_root / topics).read_bytes())
        (fake_root / "models").mkdir()
        confirmation.write(fake_root / "models/model-lock.json",
                           {"model_id": "Qwen/Qwen3.5-9B", "local_path": "unused-test-fixture"})
        root_patch = patch.object(confirmation, "ROOT", fake_root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        confirmation.prepare(self.batch, 20261021, 512)
        self.plan, self.prompts = confirmation.check_plan(self.batch)

    def synthetic_run(self, stage):
        plain = stage == "plain"
        mechanism = "tournament" if plain else stage
        expected = self.prompts if plain else self.prompts[:20]
        mode = "plain" if plain else "watermarked"
        directory = self.batch / stage
        directory.mkdir()
        rows = []
        for prompt in expected:
            item = row(prompt["id"], prompt["split"], mode, .49 if plain else .55)
            item.update(family=prompt["family"], text=prompt["id"])
            item["text_detection"]["profile"] = confirmation.PROFILES[mechanism]
            rows.append(item)
        (directory / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        meta = {
            "model": self.plan["model"], "profile": confirmation.PROFILES[mechanism],
            "generation_mode": mode, "prompt_count": len(rows), "source_sm3": self.plan["source_sm3"],
            "prompts_sm3": self.plan["prompts_sm3"], "watermark_key_id": "synthetic-test-only",
            "tokenizer_sm3": "synthetic-test-only",
            "sampling": {"seed": 20261021, "max_new_tokens": 512, "temperature": .8,
                         "top_k": 40, "top_p": .95, "thinking": False},
            "started_utc": (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat(),
        }
        confirmation.write(directory / "metadata.json", meta)
        summary = {k: len(rows) for k in ("planned", "attempted", "completed",
                   "authenticated_originals", "modified_bodies_flagged",
                   "forged_metadata_rejected", "encrypted_prompts_recovered")}
        summary.update(failures=[], audit={"valid": True})
        confirmation.write(directory / "summary.json", summary)
        return rows

    def freeze_synthetic(self):
        class Tokenizer:
            all_special_ids = []
            def encode(self, text, **_):
                return [1 if "calibration" in text else 2]

        class Detector:
            def score(self, ids, stops):
                return {"mean_g": .50 if ids == [1] else .49,
                        "status": "uncalibrated", "effective_tokens": 200}

        with patch.object(confirmation, "detector_runtime",
                          return_value=(Tokenizer(), {n: Detector() for n in confirmation.PROFILES})):
            confirmation.calibrate(self.batch)

    def test_complete_shared_control_pipeline(self):
        self.synthetic_run("plain")
        self.freeze_synthetic()
        for name in confirmation.PROFILES:
            self.synthetic_run(name)
        result = confirmation.evaluate_batch(self.batch)
        self.assertEqual(result["completed_outputs"], 140)
        for report in result["profiles"].values():
            self.assertEqual(report["plain"]["total"], 20)
            self.assertEqual(report["plain"]["positive"], 0)
            self.assertEqual(report["watermarked"]["positive"], 20)
        self.assertIn("| hybrid | 20/20 | 0/20", confirmation.render(result))

    def test_threshold_excludes_evaluation_and_positives(self):
        rows = [row(str(i), "calibration", "plain", .50 + i / 10000) for i in range(60)]
        rows += [row("eval", "evaluation", "plain", .999),
                 row("marked", "calibration", "watermarked", .999)]
        self.assertEqual(confirmation.freeze_threshold(rows), .5059)
        rows[-2]["text_detection"]["mean_g"] = .1
        self.assertEqual(confirmation.freeze_threshold(rows), .5059)
        with self.assertRaisesRegex(ValueError, "60 eligible"):
            confirmation.freeze_threshold(rows[1:])

    def test_cannot_freeze_after_marked_generation(self):
        self.synthetic_run("plain")
        (self.batch / "hybrid").mkdir()
        with self.assertRaisesRegex(ValueError, "before starting"):
            self.freeze_synthetic()

    def test_changed_plan_source_rejected(self):
        path = self.batch / "plan.json"
        plan = confirmation.read(path)
        plan["source_sm3"]["scripts/gm_reproduce.py"] = "changed"
        path.write_text(json.dumps(plan), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Code changed"):
            confirmation.check_plan(self.batch)

    def test_failed_sample_checks_rejected(self):
        self.synthetic_run("plain")
        path = self.batch / "plain/samples.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["prompt_recovery_matches"] = False
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            confirmation.validate_run(self.batch, "plain")

    def test_fixed_seed_alignment_and_fresh_manifest(self):
        self.assertEqual(len(self.prompts), 80)
        self.assertTrue(all(p["split"] == "evaluation" for p in self.prompts[:20]))
        old = set()
        for filename in ("gm-scale-prompts.jsonl", "gm-hybrid-pilot-prompts.jsonl"):
            old.update(json.loads(line)["prompt"] for line in
                       (self.real_root / "backend/examples" / filename).read_text(encoding="utf-8").splitlines())
        self.assertFalse(old & {p["prompt"] for p in self.prompts})


if __name__ == "__main__":
    unittest.main()
