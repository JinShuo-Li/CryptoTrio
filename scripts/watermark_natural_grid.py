"""Run a breadth-by-edit-intensity grid for sentence-scoped local edits."""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from app.services.corpus.generator import (  # noqa: E402
    DEFAULT_BASE_URL, DEFAULT_MODEL, CorpusGenerationError, DeepSeekCorpusGenerator,
)
from cryptography_corpus import load_api_environment  # noqa: E402
from watermark_natural_edit import (  # noqa: E402
    PROFILES, SYSTEM_PROMPT, _code_digests, _key_fingerprint, _load_baseline,
    _marker, _read_key, _sentence_spans, _sm3, _unique_json_object, _write_json,
    _write_jsonl, validate_edits,
)
from watermark_robustness import _aggregate, _percent  # noqa: E402


SCHEMA_VERSION = "natural-edit-grid-v1-breadth-intensity"
BREADTHS = {
    "B0": 0.00,
    "B1": 0.02,
    "B2": 0.05,
    "B3": 0.08,
    "B4": 0.20,
}
INTENSITIES = {
    "I1": {"min_changed": 1, "max_changed": 2, "max_span": 8,
           "instruction": "只改一个词或极短表达，实际变化 1 到 2 个字符。"},
    "I2": {"min_changed": 3, "max_changed": 5, "max_span": 16,
           "instruction": "只改一个短语，实际变化 3 到 5 个字符。"},
    "I3": {"min_changed": 6, "max_changed": 10, "max_span": 24,
           "instruction": "只调整一个较长短语或局部语序，实际变化 6 到 10 个字符。"},
    "I4": {"min_changed": 11, "max_changed": 20, "max_span": 40,
           "instruction": "只做较深的局部改写，实际变化 11 到 20 个字符；保留原句结构。"},
}


def _candidate_indices(original, paired):
    left = _sentence_spans(original)
    right = _sentence_spans(paired)
    if len(left) != len(right):
        raise ValueError("original and watermarked article sentence counts differ")
    return [index for index, (a, b) in enumerate(zip(left, right))
            if len(original[a[0]:a[1]].strip(" \t。！？!?")) >= 12
            and len(paired[b[0]:b[1]].strip(" \t。！？!?")) >= 12]


def nested_sentence_sets(original, paired, seed):
    """Return deterministic nested sentence sets for all nonzero breadths."""
    candidates = _candidate_indices(original, paired)
    if not candidates:
        raise ValueError("article has no jointly editable sentences")
    ranked = sorted(candidates, key=lambda index: _sm3(f"{seed}:{index}".encode()))
    selected = {}
    previous = 0
    for level, proportion in BREADTHS.items():
        count = 0 if proportion == 0 else max(1, round(len(candidates) * proportion))
        count = max(previous, min(len(ranked), count))
        selected[level] = ranked[:count]
        previous = count
    return selected


def build_grid_prompt(text, intensity, sentence_index, breadth, step, total):
    policy = INTENSITIES[intensity]
    spans = _sentence_spans(text)
    if not 0 <= sentence_index < len(spans):
        raise ValueError("sentence index is outside the article")
    left, right = spans[sentence_index]
    target = text[left:right]
    previous = text[spans[sentence_index - 1][0]:spans[sentence_index - 1][1]] if sentence_index else "（无）"
    following = text[spans[sentence_index + 1][0]:spans[sentence_index + 1][1]] if sentence_index + 1 < len(spans) else "（无）"
    return f"""请把下面文章当作已经基本定稿的密码学科普文章，模拟一次受控的局部编辑。

本轮是广度 {breadth} 的第 {step}/{total} 个指定句子；本请求只能编辑目标句子中的一处。
力度要求：{policy['instruction']}

必须遵守：
1. 只能修改编号为 {sentence_index} 的目标句子，不能修改前后文。
2. 只能返回一个 source/target 替换，不得返回数组、多个编辑或整句重写。
3. source 和 target 都必须是目标句子中的连续短片段；二者最长 {policy['max_span']} 字符。
4. source 在目标句子内必须唯一；如果词语重复，用少量不变上下文一起定位，并在 target 中保留上下文。
5. 实际变化字符必须在 {policy['min_changed']} 到 {policy['max_changed']} 个之间；定位上下文不计入变化。
6. 不改变句子边界、事实、数字、英文标识、专业术语、否定条件和因果关系。
7. 如果无法在指定力度内保持自然和原意，返回 edit:null；不要输出解释、正文或 Markdown。

只输出 JSON：
{{"sentence_index":{sentence_index},"edit":{{"source":"目标句子中的片段","target":"修改后的片段"}}}}
或：{{"sentence_index":{sentence_index},"edit":null}}

目标句子（编号 {sentence_index}）：
{json.dumps(target, ensure_ascii=False)}

只读上下文：
前一句：{json.dumps(previous, ensure_ascii=False)}
后一句：{json.dumps(following, ensure_ascii=False)}"""


def validate_grid_edit(text, content, intensity, sentence_index):
    """Apply the common validator, then enforce the grid's actual intensity band."""
    after, edits, metrics = validate_edits(text, content, "local-polish", sentence_index)
    if not edits:
        return after, edits, metrics
    policy = INTENSITIES[intensity]
    edit = edits[0]
    if max(len(edit["source"]), len(edit["target"])) > policy["max_span"]:
        raise ValueError(f"intensity {intensity} span exceeds {policy['max_span']} characters")
    changed = edit["changed_characters"]
    if not policy["min_changed"] <= changed <= policy["max_changed"]:
        raise ValueError(
            f"intensity {intensity} requires {policy['min_changed']}-{policy['max_changed']} changed characters; got {changed}"
        )
    return after, edits, metrics


def _load_grid_plan(directory, verify_code=True):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if _sm3((directory / "plan.json").read_bytes()) != manifest["plan_sm3"]:
        raise ValueError("plan digest mismatch")
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or plan.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported grid protocol; create a new plan")
    if verify_code and manifest["code_sm3"] != _code_digests():
        raise ValueError("code changed; use the saved code_snapshot")
    return plan


def create_plan(args):
    load_api_environment(args.env_file)
    model = args.model or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
    base_url = args.base_url or os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL
    DeepSeekCorpusGenerator(api_key="plan-validation", model=model, base_url=base_url)
    manifest, rows = _load_baseline(args.baseline_dir)
    current = _code_digests()
    frozen_backend = {name: digest for name, digest in manifest["code_sm3"].items() if name.startswith("backend/app/")}
    if frozen_backend != {name: digest for name, digest in current.items() if name.startswith("backend/app/")}:
        raise ValueError("baseline backend changed; freeze a new baseline with the current detector")
    selected = []
    for profile in sorted({str(row.get("length_profile")) for row in rows}):
        selected.extend([row for row in rows if str(row.get("length_profile")) == profile][:args.per_profile])
    branches, jobs = [], []
    for row in selected:
        seed = int(_sm3(f"{args.seed}:{row['id']}".encode())[:8], 16)
        sets = nested_sentence_sets(row["original_text"], row["watermarked_text"], seed)
        for breadth, sentence_indices in sets.items():
            for intensity in INTENSITIES:
                for side in ("original", "watermarked"):
                    text = row[f"{side}_text"]
                    branch_id = f"{row['id']}--{breadth}--{intensity}--{side}"
                    branch = {"branch_id": branch_id, "article_id": row["id"],
                              "length_profile": row.get("length_profile"), "side": side,
                              "breadth": breadth, "breadth_fraction": BREADTHS[breadth],
                              "intensity": intensity, "sentence_indices": sentence_indices,
                              "source_text": text, "clean_detection": row[f"{side}_detection"],
                              "seed": seed}
                    branches.append(branch)
                    for step, index in enumerate(sentence_indices, 1):
                        jobs.append({"job_id": f"{branch_id}--step-{step:02d}", "branch_id": branch_id,
                                     "article_id": row["id"], "length_profile": row.get("length_profile"),
                                     "side": side, "breadth": breadth, "intensity": intensity,
                                     "step": step, "total_steps": len(sentence_indices),
                                     "sentence_index": index, "seed": seed,
                                     "planned_prompt": build_grid_prompt(text, intensity, index, breadth, step, len(sentence_indices))})
    plan = {"schema_version": SCHEMA_VERSION, "stage": "parameter-pilot", "breadths": BREADTHS,
            "intensities": INTENSITIES, "branches": branches, "jobs": jobs, "policies": PROFILES,
            "system_prompt": SYSTEM_PROMPT, "model": model, "base_url": base_url, "temperature": 0.3,
            "max_response_chars": 1600, "max_attempts": args.max_attempts,
            "baseline_manifest": manifest, "selected_articles": len(selected)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(args.output_dir / "plan.json", plan)
    prompts = ["# Saved breadth-intensity grid prompts", "", SYSTEM_PROMPT]
    for job in jobs:
        prompts += ["", f"## {job['job_id']}", "", job["planned_prompt"]]
    (args.output_dir / "prompts.md").write_text("\n".join(prompts) + "\n", encoding="utf-8")
    _write_json(args.output_dir / "manifest.json", {
        "created_at": datetime.now(timezone.utc).isoformat(), "schema_version": SCHEMA_VERSION,
        "plan_sm3": _sm3((args.output_dir / "plan.json").read_bytes()), "code_sm3": current,
        "source_baseline": str(args.baseline_dir.resolve()), "maximum_api_requests": len(jobs) * args.max_attempts,
        "planned_api_requests": len(jobs), "grid_cells": len(BREADTHS) * len(INTENSITIES),
    })
    for relative in current:
        target = args.output_dir / "code_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    print(f"已保存 {len(branches)} 个分支、{len(jobs)} 个单句任务，覆盖 {len(BREADTHS)}×{len(INTENSITIES)} 个实验格：{args.output_dir}")


def _build_marker(plan, key_file):
    baseline = plan["baseline_manifest"]
    key = _read_key(key_file)
    if _key_fingerprint(key) != baseline["key_fingerprint_sm3"]:
        raise ValueError("key fingerprint does not match the frozen baseline")
    marker = _marker(baseline["scheme"], key, baseline.get("feature_channel", "joint"))
    for branch in plan["branches"]:
        expected = branch["clean_detection"]
        actual = marker.detect(branch["source_text"], baseline["threshold"], baseline["min_evidence"])
        if asdict(actual) != expected:
            raise ValueError("clean baseline detection changed")
    return marker


def run_grid(args):
    plan = _load_grid_plan(args.output_dir)
    _build_marker(plan, args.key_file)
    load_api_environment(args.env_file)
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("DEEPSEEK_API_KEY is missing; no API calls were made")
    client = DeepSeekCorpusGenerator(api_key=key, model=plan["model"], base_url=plan["base_url"], timeout=args.timeout)
    jobs_by_branch = defaultdict(list)
    for job in plan["jobs"]:
        jobs_by_branch[job["branch_id"]].append(job)
    request_count = 0
    for branch in plan["branches"]:
        branch_dir = args.output_dir / "branches" / branch["branch_id"]
        branch_dir.mkdir(parents=True, exist_ok=True)
        state_path = branch_dir / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"current": branch["source_text"], "completed_steps": []}
        current = state["current"]
        completed = set(state["completed_steps"])
        for job in jobs_by_branch[branch["branch_id"]]:
            if job["step"] in completed:
                continue
            job_dir = branch_dir / f"step-{job['step']:02d}"
            job_dir.mkdir(parents=True, exist_ok=True)
            reason = ""
            for attempt in range(1, plan["max_attempts"] + 1):
                prefix = job_dir / f"attempt-{attempt:02d}"
                validation_path = prefix.with_suffix(".validation.json")
                response_path = prefix.with_suffix(".response.txt")
                if validation_path.exists():
                    reason = json.loads(validation_path.read_text())["error"]
                    continue
                prompt = build_grid_prompt(current, job["intensity"], job["sentence_index"], job["breadth"], job["step"], job["total_steps"])
                if reason:
                    prompt += f"\n上次输出失败：{reason}。请严格按本力度档重新提出一处修改，无法满足时返回 edit:null。"
                request = {"model": plan["model"], "system_prompt": plan["system_prompt"], "prompt": prompt,
                           "seed": job["seed"] + job["step"], "temperature": plan["temperature"],
                           "max_response_chars": plan["max_response_chars"], "sentence_index": job["sentence_index"],
                           "breadth": job["breadth"], "intensity": job["intensity"], "step": job["step"]}
                if not response_path.exists():
                    if args.max_requests is not None and request_count >= args.max_requests:
                        print("已到本次请求上限；可用相同命令继续。")
                        return
                    _write_json(prefix.with_suffix(".request.json"), request)
                    request_count += 1
                    try:
                        content = client.request_text(prompt, max_chars=plan["max_response_chars"], temperature=plan["temperature"],
                                                      seed=request["seed"], system_prompt=plan["system_prompt"])
                    except CorpusGenerationError as exc:
                        reason = str(exc)
                        _write_json(validation_path, {"error": reason, "kind": "api_error"})
                        continue
                    response_path.write_text(content, encoding="utf-8")
                else:
                    content = response_path.read_text(encoding="utf-8")
                try:
                    after, edits, metrics = validate_grid_edit(current, content, job["intensity"], job["sentence_index"])
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    reason = str(exc)
                    _write_json(validation_path, {"error": reason, "kind": "constraint_failure"})
                    continue
                (job_dir / "before.txt").write_text(current, encoding="utf-8")
                (job_dir / "after.txt").write_text(after, encoding="utf-8")
                diff = difflib.unified_diff(current.splitlines(True), after.splitlines(True), fromfile="before", tofile="after")
                (job_dir / "changes.diff").write_text("".join(diff), encoding="utf-8")
                _write_json(job_dir / "result.json", {"status": "accepted" if edits else "no_op", "attempt": attempt,
                    "response_sm3": _sm3(response_path.read_bytes()), "before_sm3": _sm3(current.encode()),
                    "after_sm3": _sm3(after.encode()), "edits": edits, "metrics": metrics})
                current = after
                completed.add(job["step"])
                _write_json(state_path, {"current": current, "completed_steps": sorted(completed), "current_sm3": _sm3(current.encode())})
                print(f"{job['job_id']} {job['intensity']}: {metrics['edit_count']} 处，改动 {metrics['changed_characters']} 字符", flush=True)
                break
            else:
                _write_json(job_dir / "result.json", {"status": "failed", "error": reason})
                completed.add(job["step"])
                _write_json(state_path, {"current": current, "completed_steps": sorted(completed), "current_sm3": _sm3(current.encode())})


def create_report(args):
    plan = _load_grid_plan(args.output_dir, verify_code=False)
    marker = _build_marker(plan, args.key_file)
    baseline = plan["baseline_manifest"]
    branch_results, pair_rows = [], []
    counts = Counter()
    for branch in plan["branches"]:
        directory = args.output_dir / "branches" / branch["branch_id"]
        state_path = directory / "state.json"
        current = json.loads(state_path.read_text(encoding="utf-8"))["current"] if state_path.exists() else branch["source_text"]
        step_results = []
        for step in range(1, len(branch["sentence_indices"]) + 1):
            result_path = directory / f"step-{step:02d}" / "result.json"
            result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {"status": "pending"}
            counts[result["status"]] += 1
            step_results.append(result)
        detection = asdict(marker.detect(current, baseline["threshold"], baseline["min_evidence"]))
        branch_results.append({**{key: branch[key] for key in ("branch_id", "article_id", "length_profile", "side", "breadth", "intensity", "sentence_indices")},
                              "planned_edits": len(branch["sentence_indices"]), "accepted_edits": sum(r.get("status") == "accepted" for r in step_results),
                              "no_op_edits": sum(r.get("status") == "no_op" for r in step_results), "failed_edits": sum(r.get("status") == "failed" for r in step_results),
                              "status": "complete" if len(step_results) == sum(r.get("status") in {"accepted", "no_op", "failed"} for r in step_results) else "pending",
                              "clean_detection": branch["clean_detection"], "detection": detection,
                              "before_chars": len(branch["source_text"]), "after_chars": len(current)})
    by_key = {(row["article_id"], row["breadth"], row["intensity"]): {} for row in branch_results}
    for row in branch_results:
        by_key[(row["article_id"], row["breadth"], row["intensity"])][row["side"]] = row
    for (article_id, breadth, intensity), sides in by_key.items():
        if set(sides) != {"original", "watermarked"}:
            continue
        original, watermarked = sides["original"], sides["watermarked"]
        pair_rows.append({"id": article_id, "breadth": breadth, "intensity": intensity,
                          "original_detection": original["detection"], "watermarked_detection": watermarked["detection"],
                          "baseline_watermarked_verdict": watermarked["clean_detection"]["verdict"],
                          "baseline_watermarked_evidence": watermarked["clean_detection"]["evidence_count"],
                          "baseline_watermarked_hit_rate": watermarked["clean_detection"]["hit_rate"],
                          "watermarked_chars": watermarked["before_chars"], "attacked_watermarked_chars": watermarked["after_chars"],
                          "planned_edits": watermarked["planned_edits"], "accepted_original": original["accepted_edits"],
                          "accepted_watermarked": watermarked["accepted_edits"], "failed_jobs": original["failed_edits"] + watermarked["failed_edits"]})
    grouped = {}
    for breadth in BREADTHS:
        for intensity in INTENSITIES:
            rows = [row for row in pair_rows if row["breadth"] == breadth and row["intensity"] == intensity]
            actual_rows = [row for row in rows if row["accepted_original"] > 0 and row["accepted_watermarked"] > 0]
            if breadth == "B0":
                actual_rows = rows
            grouped[f"{breadth}-{intensity}"] = {"breadth": breadth, "intensity": intensity,
                                                 "aggregate": _aggregate(rows),
                                                 "actual_aggregate": _aggregate(actual_rows),
                                                 "actual_pair_count": len(actual_rows),
                                                 "planned_edits_mean": sum(r["planned_edits"] for r in rows) / len(rows) if rows else None,
                                                 "accepted_edits_mean": sum(r["accepted_watermarked"] for r in rows) / len(rows) if rows else None,
                                                 "accepted_edit_fraction": (1.0 if breadth == "B0" else sum(r["accepted_watermarked"] for r in rows) / sum(r["planned_edits"] for r in rows)) if rows and sum(r["planned_edits"] for r in rows) else None,
                                                 "failed_jobs": sum(r["failed_jobs"] for r in rows)}
    summary = {"schema_version": SCHEMA_VERSION, "job_counts": dict(counts), "planned_jobs": len(plan["jobs"]),
               "planned_pairs": len(plan["branches"]) // 2, "pair_count": len(pair_rows), "cells": grouped}
    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=False)
    _write_json(report_dir / "summary.json", summary)
    _write_jsonl(report_dir / "branch_results.jsonl", branch_results)
    _write_jsonl(report_dir / "article_results.jsonl", pair_rows)
    with (report_dir / "cells.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["breadth", "intensity", "sample_count", "actual_pair_count", "baseline_supported_count", "watermarked_detection_rate", "conditional_survival_rate", "mean_evidence_retention", "accepted_edits_mean", "accepted_edit_fraction", "failed_jobs"])
        writer.writeheader()
        for key, cell in grouped.items():
            aggregate = cell["aggregate"]
            actual = cell["actual_aggregate"]
            writer.writerow({"breadth": cell["breadth"], "intensity": cell["intensity"], "sample_count": aggregate["sample_count"],
                             "actual_pair_count": cell["actual_pair_count"], "baseline_supported_count": actual["baseline_supported_count"],
                             "watermarked_detection_rate": actual["watermarked_detection_rate"], "conditional_survival_rate": actual["conditional_survival_rate"],
                             "mean_evidence_retention": actual["mean_evidence_retention"], "accepted_edits_mean": cell["accepted_edits_mean"],
                             "accepted_edit_fraction": cell["accepted_edit_fraction"], "failed_jobs": cell["failed_jobs"]})
    lines = ["# Breadth × edit-intensity parameter pilot", "", "Each request edits one planned sentence once. B0 is the unedited baseline.", "The table reports conditional survival only on pairs where both sides actually accepted at least one planned edit; `N/A` means the cell did not produce enough paired edits. See `cells.csv` for intent-to-treat results and coverage.", "",
             "| Breadth | I1 | I2 | I3 | I4 |", "| --- | ---: | ---: | ---: | ---: |"]
    for breadth in BREADTHS:
        values = []
        for intensity in INTENSITIES:
            metric = grouped[f"{breadth}-{intensity}"]["actual_aggregate"]["conditional_survival_rate"]
            values.append(_percent(metric))
        lines.append(f"| {breadth} ({BREADTHS[breadth]:.0%}) | " + " | ".join(values) + " |")
    lines += ["", "The cells report conditional survival among texts whose clean watermarked counterpart was supported. See summary.json for detection rate, evidence retention, accepted edits, failures, and sample counts.", ""]
    (report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    _write_json(report_dir / "manifest.json", {"plan_sm3": _sm3((args.output_dir / "plan.json").read_bytes()),
                                                "results_sm3": _sm3((report_dir / "article_results.jsonl").read_bytes()),
                                                "planned_code_sm3": json.loads((args.output_dir / "manifest.json").read_text())["code_sm3"],
                                                "report_code_sm3": _code_digests(),
                                                "code_changed_after_plan": json.loads((args.output_dir / "manifest.json").read_text())["code_sm3"] != _code_digests()})
    print(f"已报告 {len(pair_rows)} 个文章-条件配对：{report_dir / 'report.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run", "report"):
        child = sub.add_parser(command)
        child.add_argument("--output-dir", type=Path, required=True)
    plan = sub.choices["plan"]
    plan.add_argument("--baseline-dir", type=Path, required=True)
    plan.add_argument("--per-profile", type=int, default=2)
    plan.add_argument("--seed", type=int, default=42)
    plan.add_argument("--env-file", type=Path, default=ROOT / ".env")
    plan.add_argument("--model")
    plan.add_argument("--base-url")
    plan.add_argument("--max-attempts", type=int, default=2)
    run = sub.choices["run"]
    run.add_argument("--env-file", type=Path, default=ROOT / ".env")
    run.add_argument("--timeout", type=float, default=120)
    run.add_argument("--max-requests", type=int)
    for command in ("run", "report"):
        sub.choices[command].add_argument("--key-file", type=Path)
    sub.choices["report"].add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        for name in ("per_profile", "max_attempts", "max_requests"):
            if getattr(args, name, None) is not None and getattr(args, name) < 1:
                raise ValueError(f"{name} must be positive")
        {"plan": create_plan, "run": run_grid, "report": create_report}[args.command](args)
        return 0
    except (OSError, ValueError, KeyError, TypeError, CorpusGenerationError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
