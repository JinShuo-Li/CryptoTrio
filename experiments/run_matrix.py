"""Drive the frozen A/C watermark robustness matrix from one config file.

This is a thin orchestrator around ``watermark_txt_batch``. It expands
``experiments/config/*.json`` into the exact arguments of the batch runner so the
matrix can be planned, executed, and reported without retyping long paths. All
relative paths in the configuration are resolved against this directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import watermark_txt_batch as batch

DEFAULT_CONFIG = HERE / "config" / "matrix-a-c.json"


def resolve(config, value):
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else (HERE / path)


def build_arguments(config, command, output_dir, runs):
    corpus, assets, policy, outputs = (config["corpus"], config["assets"],
        config["policy"], config["outputs"])
    common = ["--key-file", str(resolve(config, assets["key_file"])),
        "--lexicon-file", str(resolve(config, assets["lexicon_file"])),
        "--reference-file", str(resolve(config, assets["reference_file"]))]
    calibration = config.get("calibration", {})
    if calibration.get("dir"):
        common += ["--calibration-dir", str(resolve(config, calibration["dir"]))]
    detector = config.get("detectors", {})
    if detector.get("gm_model"):
        common += ["--gm-model", str(resolve(config, detector["gm_model"])),
            "--gm-key-file", str(resolve(config, detector["gm_key_file"])),
            "--gm-profile", detector.get("gm_profile", "hybrid"),
            "--gm-min-evidence", str(detector.get("gm_min_evidence", 32))]
    if command == "report":
        run_dirs = [resolve(config, p) for p in runs] if runs else [resolve(config, outputs["run_dir"])]
        report_dir = resolve(config, output_dir) if output_dir else resolve(config, outputs["report_dir"])
        return ["--output-dir", str(report_dir), "--runs", *[str(p) for p in run_dirs],
            "--bootstrap", str(policy["bootstrap"]), *common]
    target = resolve(config, output_dir) if output_dir else resolve(config, outputs["run_dir"])
    return ["--input-dir", str(resolve(config, corpus["input_dir"])), "--output-dir", str(target),
        "--metadata-file", str(resolve(config, corpus["input_metadata"])),
        "--input-group", policy["input_group"], "--reviewer", policy["reviewer"],
        "--attacks", policy["attacks"], "--seed", str(policy["seed"]), "--alpha", str(policy["alpha"]),
        "--prior", str(policy["prior"]), "--min-evidence", str(policy["min_evidence"]),
        "--bootstrap", str(policy["bootstrap"]), "--workers", str(policy["workers"]),
        "--timeout", str(policy["timeout"]), *common]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("plan", "run", "report"))
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--output-dir", type=Path,
        help="Override the run directory (plan/run) or report directory (report).")
    p.add_argument("--runs", type=Path, nargs="+", help="Run directories to merge for report.")
    p.add_argument("--print-arguments", action="store_true",
        help="Print the resolved batch-runner arguments without executing.")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    config_path = args.config if args.config.is_absolute() else (Path.cwd() / args.config)
    if not config_path.is_file():
        print("Error: configuration not found: " + str(config_path), file=sys.stderr)
        return 1
    config = json.loads(config_path.read_text(encoding="utf-8"))
    arguments = build_arguments(config, args.command, args.output_dir, args.runs)
    if args.print_arguments:
        print(json.dumps([args.command, *arguments], ensure_ascii=False, indent=2))
        return 0
    return batch.main([args.command, *arguments])


if __name__ == "__main__":
    raise SystemExit(main())
