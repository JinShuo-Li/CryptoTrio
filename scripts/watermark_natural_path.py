"""Build validated per-sentence edit paths, then replay a breadth × path-depth grid."""

from __future__ import annotations

import argparse
import csv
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
    SYSTEM_PROMPT, _code_digests, _key_fingerprint, _load_baseline, _marker,
    _read_key, _sentence_spans, _sm3, _write_json, _write_jsonl, validate_edits,
)
from watermark_natural_grid import BREADTHS, nested_sentence_sets  # noqa: E402
from watermark_robustness import _aggregate, _percent  # noqa: E402


SCHEMA_VERSION = "natural-edit-path-v1-nested-prefix"
MAX_OPERATIONS = 4
ATOM_MAX_CHANGED = 5
ATOM_MAX_SPAN = 16


def build_path_prompt(text, sentence_index, step, total_steps):
    spans = _sentence_spans(text)
    if not 0 <= sentence_index < len(spans):
        raise ValueError("sentence index is outside the article")
    left, right = spans[sentence_index]
    target = text[left:right]
    previous = text[spans[sentence_index - 1][0]:spans[sentence_index - 1][1]] if sentence_index else "（无）"
    following = text[spans[sentence_index + 1][0]:spans[sentence_index + 1][1]] if sentence_index + 1 < len(spans) else "（无）"
    return f"""你是谨慎的中文密码学科普文章编辑。本句已经经过 {step - 1} 次独立的小幅修改；本轮是第 {step}/{total_steps} 次。

只在编号 {sentence_index} 的目标句子中做一处新的局部修改。每次只改一个词或短语，实际变化 1 到 {ATOM_MAX_CHANGED} 个字符，source/target 最长 {ATOM_MAX_SPAN} 字符。必须保持事实、数字、英文标识、密码学专名、否定条件、句子边界和原意。不要重复之前已经完成的修改，不要整句重写。

只输出 JSON，不要解释：
{{"sentence_index":{sentence_index},"edit":{{"source":"目标句子中的连续片段","target":"局部修改后的片段"}}}}
无法提出自然且等义的新修改时输出 {{"sentence_index":{sentence_index},"edit":null}}。

目标句子：
{json.dumps(target, ensure_ascii=False)}

只读上下文：
前一句：{json.dumps(previous, ensure_ascii=False)}
后一句：{json.dumps(following, ensure_ascii=False)}"""


def validate_path_edit(text, content, sentence_index):
    after, edits, metrics = validate_edits(text, content, "local-polish", sentence_index)
    if not edits:
        return after, edits, metrics
    edit = edits[0]
    if edit["changed_characters"] > ATOM_MAX_CHANGED:
        raise ValueError(f"atomic edit exceeds {ATOM_MAX_CHANGED} changed characters")
    if max(len(edit["source"]), len(edit["target"])) > ATOM_MAX_SPAN:
        raise ValueError(f"atomic edit span exceeds {ATOM_MAX_SPAN} characters")
    return after, edits, metrics


def _load_plan(directory, verify_code=True):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if _sm3((directory / "plan.json").read_bytes()) != manifest["plan_sm3"]:
        raise ValueError("plan digest mismatch")
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION or plan.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported path protocol")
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
    articles, jobs = [], []
    for row in selected:
        seed = int(_sm3(f"{args.seed}:{row['id']}".encode())[:8], 16)
        sets = nested_sentence_sets(row["original_text"], row["watermarked_text"], seed)
        sentence_indices = sets["B4"]
        for side in ("original", "watermarked"):
            branch_id = f"{row['id']}--{side}"
            article = {"branch_id": branch_id, "article_id": row["id"], "length_profile": row.get("length_profile"),
                       "side": side, "seed": seed, "sentence_indices": sentence_indices,
                       "source_text": row[f"{side}_text"], "clean_detection": row[f"{side}_detection"]}
            articles.append(article)
            for sentence_index in sentence_indices:
                for step in range(1, MAX_OPERATIONS + 1):
                    jobs.append({"job_id": f"{branch_id}--sentence-{sentence_index:03d}--step-{step:02d}",
                                 "branch_id": branch_id, "article_id": row["id"], "side": side,
                                 "sentence_index": sentence_index, "step": step, "total_steps": MAX_OPERATIONS,
                                 "seed": seed + sentence_index * 100 + step,
                                 "planned_prompt": build_path_prompt(row[f"{side}_text"], sentence_index, step, MAX_OPERATIONS)})
    plan = {"schema_version": SCHEMA_VERSION, "stage": "parameter-pilot-path", "breadths": BREADTHS,
            "max_operations": MAX_OPERATIONS, "atom_max_changed": ATOM_MAX_CHANGED, "atom_max_span": ATOM_MAX_SPAN,
            "articles": articles, "jobs": jobs, "system_prompt": SYSTEM_PROMPT, "model": model,
            "base_url": base_url, "temperature": 0.3, "max_response_chars": 1600,
            "max_attempts": args.max_attempts, "baseline_manifest": manifest, "selected_articles": len(selected)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(args.output_dir / "plan.json", plan)
    _write_json(args.output_dir / "manifest.json", {"created_at": datetime.now(timezone.utc).isoformat(),
        "schema_version": SCHEMA_VERSION, "plan_sm3": _sm3((args.output_dir / "plan.json").read_bytes()),
        "code_sm3": current, "source_baseline": str(args.baseline_dir.resolve()),
        "planned_api_requests": len(jobs), "maximum_api_requests": len(jobs) * args.max_attempts})
    for relative in current:
        target = args.output_dir / "code_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    print(f"已保存 {len(articles)} 个最大路径分支、{len(jobs)} 个单句原子任务：{args.output_dir}")


def _build_marker(plan, key_file):
    baseline = plan["baseline_manifest"]
    key = _read_key(key_file)
    if _key_fingerprint(key) != baseline["key_fingerprint_sm3"]:
        raise ValueError("key fingerprint does not match the frozen baseline")
    marker = _marker(baseline["scheme"], key, baseline.get("feature_channel", "joint"))
    for article in plan["articles"]:
        if asdict(marker.detect(article["source_text"], baseline["threshold"], baseline["min_evidence"])) != article["clean_detection"]:
            raise ValueError("clean baseline detection changed")
    return marker


def run_paths(args):
    plan = _load_plan(args.output_dir)
    _build_marker(plan, args.key_file)
    load_api_environment(args.env_file)
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError("DEEPSEEK_API_KEY is missing; no API calls were made")
    client = DeepSeekCorpusGenerator(api_key=key, model=plan["model"], base_url=plan["base_url"], timeout=args.timeout)
    jobs = defaultdict(list)
    for job in plan["jobs"]:
        jobs[(job["branch_id"], job["sentence_index"])].append(job)
    requests = 0
    for article in plan["articles"]:
        for sentence_index in article["sentence_indices"]:
            path_dir = args.output_dir / "paths" / article["branch_id"] / f"sentence-{sentence_index:03d}"
            path_dir.mkdir(parents=True, exist_ok=True)
            state_path = path_dir / "state.json"
            state = json.loads(state_path.read_text()) if state_path.exists() else {"current": article["source_text"], "completed": 0, "operations": []}
            current, completed = state["current"], state["completed"]
            for job in jobs[(article["branch_id"], sentence_index)]:
                if job["step"] <= completed:
                    continue
                # Once an operation cannot be generated, later prefixes cannot be valid.
                if job["step"] != completed + 1:
                    break
                job_dir = path_dir / f"step-{job['step']:02d}"
                job_dir.mkdir(parents=True, exist_ok=True)
                # A failed step is terminal for this sentence path.  Keep it as a
                # recorded prefix boundary when a batched run is resumed, rather
                # than spending the same requests again on every invocation.
                saved_result = job_dir / "result.json"
                if saved_result.exists():
                    saved = json.loads(saved_result.read_text())
                    if saved.get("status") == "failed":
                        break
                    if saved.get("status") in {"accepted", "no_op"}:
                        completed = job["step"]
                        continue
                reason = ""
                for attempt in range(1, plan["max_attempts"] + 1):
                    prefix = job_dir / f"attempt-{attempt:02d}"
                    validation_path = prefix.with_suffix(".validation.json")
                    response_path = prefix.with_suffix(".response.txt")
                    if validation_path.exists():
                        reason = json.loads(validation_path.read_text())["error"]
                        continue
                    prompt = build_path_prompt(current, sentence_index, job["step"], MAX_OPERATIONS)
                    if reason:
                        prompt += f"\n上次输出未通过：{reason}。请提出更小的一处新修改，或返回 edit:null。"
                    request = {"model": plan["model"], "system_prompt": plan["system_prompt"], "prompt": prompt,
                               "seed": job["seed"], "temperature": plan["temperature"], "max_response_chars": plan["max_response_chars"],
                               "sentence_index": sentence_index, "step": job["step"]}
                    if not response_path.exists():
                        if args.max_requests is not None and requests >= args.max_requests:
                            print("已到本次请求上限；可用相同命令继续。")
                            return
                        _write_json(prefix.with_suffix(".request.json"), request)
                        requests += 1
                        try:
                            content = client.request_text(prompt, max_chars=plan["max_response_chars"], temperature=plan["temperature"], seed=job["seed"], system_prompt=plan["system_prompt"])
                        except CorpusGenerationError as exc:
                            reason = str(exc); _write_json(validation_path, {"error": reason, "kind": "api_error"}); continue
                        response_path.write_text(content, encoding="utf-8")
                    else:
                        content = response_path.read_text(encoding="utf-8")
                    try:
                        after, edits, metrics = validate_path_edit(current, content, sentence_index)
                    except (ValueError, TypeError, json.JSONDecodeError) as exc:
                        reason = str(exc); _write_json(validation_path, {"error": reason, "kind": "constraint_failure"}); continue
                    _write_json(job_dir / "result.json", {"status": "accepted" if edits else "no_op", "attempt": attempt,
                        "before_sm3": _sm3(current.encode()), "after_sm3": _sm3(after.encode()), "edits": edits, "metrics": metrics})
                    (job_dir / "before.txt").write_text(current, encoding="utf-8"); (job_dir / "after.txt").write_text(after, encoding="utf-8")
                    current = after; completed = job["step"]
                    if edits: state["operations"].extend(edits)
                    state.update({"current": current, "completed": completed, "current_sm3": _sm3(current.encode())}); _write_json(state_path, state)
                    print(f"{job['job_id']}: step {job['step']} {'accepted' if edits else 'no-op'}", flush=True)
                    break
                else:
                    _write_json(job_dir / "result.json", {"status": "failed", "error": reason})
                    break


def _apply_operations(text, operations, sentence_index, count):
    current = text
    applied = 0
    for operation in operations[:count]:
        content = json.dumps({"sentence_index": sentence_index, "edit": {"source": operation["source"], "target": operation["target"]}}, ensure_ascii=False)
        current, edits, _ = validate_edits(current, content, "local-polish", sentence_index)
        if not edits:
            break
        applied += 1
    return current, applied


def create_report(args):
    plan = _load_plan(args.output_dir, verify_code=False)
    marker = _build_marker(plan, args.key_file)
    baseline = plan["baseline_manifest"]
    path_data = {}
    for article in plan["articles"]:
        for index in article["sentence_indices"]:
            state_path = args.output_dir / "paths" / article["branch_id"] / f"sentence-{index:03d}" / "state.json"
            state = json.loads(state_path.read_text()) if state_path.exists() else {"operations": []}
            path_data[(article["branch_id"], index)] = state.get("operations", [])
    pairs = []
    for row in plan["articles"]:
        counterpart = next(x for x in plan["articles"] if x["article_id"] == row["article_id"] and x["side"] != row["side"])
        if row["side"] != "original":
            continue
        sets = nested_sentence_sets(row["source_text"], counterpart["source_text"], row["seed"])
        for breadth, indices in sets.items():
            for depth in range(MAX_OPERATIONS + 1):
                texts = {}
                coverage = {}
                for article in (row, counterpart):
                    current = article["source_text"]; total = 0
                    for index in indices:
                        current, applied = _apply_operations(current, path_data[(article["branch_id"], index)], index, depth)
                        total += applied
                    texts[article["side"]] = current; coverage[article["side"]] = total
                detections = {side: asdict(marker.detect(text, baseline["threshold"], baseline["min_evidence"])) for side, text in texts.items()}
                pairs.append({"id": row["article_id"], "breadth": breadth, "depth": depth,
                              "original_detection": detections["original"], "watermarked_detection": detections["watermarked"],
                              "baseline_watermarked_verdict": counterpart["clean_detection"]["verdict"],
                              "baseline_watermarked_evidence": counterpart["clean_detection"]["evidence_count"],
                              "baseline_watermarked_hit_rate": counterpart["clean_detection"]["hit_rate"],
                              "watermarked_chars": len(counterpart["source_text"]), "attacked_watermarked_chars": len(texts["watermarked"]),
                              "applied_original": coverage["original"], "applied_watermarked": coverage["watermarked"],
                              "planned_operations": len(indices) * depth})
    cells = {}
    for breadth in BREADTHS:
        for depth in range(MAX_OPERATIONS + 1):
            rows = [x for x in pairs if x["breadth"] == breadth and x["depth"] == depth]
            cells[f"{breadth}-E{depth}"] = {"breadth": breadth, "depth": depth, "aggregate": _aggregate(rows),
                "sample_count": len(rows), "mean_applied_watermarked": sum(x["applied_watermarked"] for x in rows) / len(rows) if rows else None,
                "path_coverage": sum(x["applied_watermarked"] for x in rows) / sum(x["planned_operations"] for x in rows) if rows and sum(x["planned_operations"] for x in rows) else 1.0}
    report_dir = args.report_dir; report_dir.mkdir(parents=True, exist_ok=False)
    _write_json(report_dir / "summary.json", {"schema_version": SCHEMA_VERSION, "planned_path_jobs": len(plan["jobs"]), "pair_count": len(pairs), "cells": cells})
    _write_jsonl(report_dir / "article_results.jsonl", pairs)
    with (report_dir / "cells.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["breadth", "depth", "sample_count", "path_coverage", "watermarked_detection_rate", "conditional_survival_rate", "mean_evidence_retention"]); writer.writeheader()
        for cell in cells.values():
            a = cell["aggregate"]; writer.writerow({"breadth": cell["breadth"], "depth": cell["depth"], "sample_count": cell["sample_count"], "path_coverage": cell["path_coverage"], "watermarked_detection_rate": a["watermarked_detection_rate"], "conditional_survival_rate": a["conditional_survival_rate"], "mean_evidence_retention": a["mean_evidence_retention"]})
    lines = ["# Nested edit-path parameter pilot", "", "Each sentence has a validated sequential edit path. E-depth replays its prefix; B4 is the maximum nested sentence set.", "", "| Breadth | E0 | E1 | E2 | E3 | E4 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for breadth in BREADTHS:
        lines.append(f"| {breadth} ({BREADTHS[breadth]:.0%}) | " + " | ".join(_percent(cells[f'{breadth}-E{d}']['aggregate']['conditional_survival_rate']) for d in range(MAX_OPERATIONS + 1)) + " |")
    lines += ["", "`path_coverage` reports how many planned atomic operations were available after API validation. Detection metrics are paired by article and include clean-supported conditional survival.", ""]
    (report_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    _write_json(report_dir / "manifest.json", {"plan_sm3": _sm3((args.output_dir / "plan.json").read_bytes()), "results_sm3": _sm3((report_dir / "article_results.jsonl").read_bytes()), "report_code_sm3": _code_digests()})
    print(f"已报告 {len(pairs)} 个文章-条件配对：{report_dir / 'report.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "run", "report"):
        child = sub.add_parser(command); child.add_argument("--output-dir", type=Path, required=True)
    plan = sub.choices["plan"]; plan.add_argument("--baseline-dir", type=Path, required=True); plan.add_argument("--per-profile", type=int, default=1); plan.add_argument("--seed", type=int, default=42); plan.add_argument("--env-file", type=Path, default=ROOT / ".env"); plan.add_argument("--model"); plan.add_argument("--base-url"); plan.add_argument("--max-attempts", type=int, default=2)
    run = sub.choices["run"]; run.add_argument("--env-file", type=Path, default=ROOT / ".env"); run.add_argument("--timeout", type=float, default=120); run.add_argument("--max-requests", type=int)
    for command in ("run", "report"): sub.choices[command].add_argument("--key-file", type=Path)
    sub.choices["report"].add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        for name in ("per_profile", "max_attempts", "max_requests"):
            if getattr(args, name, None) is not None and getattr(args, name) < 1: raise ValueError(f"{name} must be positive")
        {"plan": create_plan, "run": run_paths, "report": create_report}[args.command](args); return 0
    except (OSError, ValueError, KeyError, TypeError, CorpusGenerationError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr); return 1


if __name__ == "__main__":
    raise SystemExit(main())
