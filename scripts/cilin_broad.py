"""Build a broad, explicitly experimental Cilin catalog and readable exports."""

import argparse
import html
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from cilin_expand import ROOT, read_jsonl
from cilin_inventory import sm3, write_csv, write_json, write_jsonl
from cilin_review_rules import REJECT_PAIRS
from app.services.watermark.catalog import catalog_document, group_for_pair
from app.services.watermark.lexicon import GROUPS, WORD_TO_GROUP

BUILD_VERSION = "cilin-broad-disjoint-pairs-v1"
HAN = re.compile(r"[\u4e00-\u9fff]{2,16}")
# These forms previously matched across actual word boundaries in trial texts.
BOUNDARY_FAILURES = frozenset(("复旧", "设卡", "里带", "后影"))


def build_broad(entries, senses):
    """Keep polysemy and larger families, but assign one owner per expression.

    Pairing uses source order and a soft length preference, never evaluation
    corpus counts. No graph-component merging across dictionary senses occurs.
    """
    denied = {frozenset((a, b)) for a, b, _ in REJECT_PAIRS}
    used, groups, rows, audits = set(WORD_TO_GROUP), [], [], []
    for entry in entries:
        if entry["relation"] != "=":
            continue
        words = [w for w in entry["words"] if HAN.fullmatch(w) and w not in BOUNDARY_FAILURES]
        # Earlier dictionary alternatives are preferred as a reproducible
        # heuristic, not as a claim that they are frequent or equivalent.
        ranked = sorted(combinations(enumerate(words), 2), key=lambda pair: (
            max(pair[0][0], pair[1][0]), abs(len(pair[0][1]) - len(pair[1][1])), pair[0][0]))
        accepted = []
        for (_, first), (_, second) in ranked:
            if first in used or second in used or frozenset((first, second)) in denied:
                continue
            group = group_for_pair(first, second)
            groups.append(group)
            used.update(group.alternatives)
            accepted.append(group.group_id)
            risks = ["context_not_reviewed"]
            if any(len(senses.get(w, ())) > 1 for w in group.alternatives):
                risks.append("multiple_dictionary_memberships")
            if len(first) != len(second):
                risks.append("unequal_length")
            if len(entry["words"]) > 2:
                risks.append("pair_from_larger_family")
            if entry["code"].startswith(("K", "L")):
                risks.append("register_or_function_context")
            rows.append({"group_id": group.group_id, "source": group.alternatives[0],
                "target": group.alternatives[1], "code": entry["code"],
                "entry_id": entry["entry_id"], "family": entry["words"], "risks": risks,
                "source_memberships": len(senses.get(group.alternatives[0], ())),
                "target_memberships": len(senses.get(group.alternatives[1], ()))})
        audits.append({"entry_id": entry["entry_id"], "code": entry["code"],
            "accepted_groups": accepted,
            "unassigned_words": [w for w in words if w not in used],
            "excluded_forms": [w for w in entry["words"] if w not in words]})
    return groups, rows, audits


def readable_rows(groups, rows, headers):
    labels = {row["code"]: " / ".join(row["words"]) for row in headers}
    result = []
    for group in GROUPS:
        result.append({"编号": group.group_id, "类别": "基础词表", "表达一": group.alternatives[0],
            "表达二": group.alternatives[1], "来源编码": "base", "原同义词组": "",
            "词义条目数": "", "待审核事项": "沿用基础词表规则"})
    for row in rows:
        result.append({"编号": row["group_id"], "类别": labels.get(row["code"][:1], row["code"][:1]),
            "表达一": row["source"], "表达二": row["target"], "来源编码": row["code"],
            "原同义词组": "、".join(row["family"]),
            "词义条目数": f"{row['source_memberships']} / {row['target_memberships']}",
            "待审核事项": "；".join({"context_not_reviewed": "尚未逐句审核",
                "multiple_dictionary_memberships": "含多义词候选", "unequal_length": "长度不同",
                "pair_from_larger_family": "从多词组配对", "register_or_function_context": "注意语气或搭配"}[risk]
                for risk in row["risks"])})
    return result


def export_readable(output, rows):
    fields = ("编号", "类别", "表达一", "表达二", "来源编码", "原同义词组", "词义条目数", "待审核事项")
    write_csv(output / "词表.csv", rows, fields)
    lines = ["# 当前扩展实验词表", "", f"共 **{len(rows):,} 组**。每行是一对实际启用的替换表达，两个方向均可使用。",
        "", "新增词对来自词林同一同义词条目，保留多义词和多词组配对；尚未逐句做语义审核。",
        "固定配对用于保持嵌入与检测一致，不代表所有上下文都可以互换。实际是否替换由密钥和共享规则决定。",
        "", "CSV 包含原同义词组和风险标记；网页支持搜索。", ""]
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["类别"]].append(row)
    for category, bucket in buckets.items():
        lines += [f"## {category}（{len(bucket)} 组）", "", "| 表达一 | 表达二 | 编码 | 待审核事项 |",
                  "| --- | --- | --- | --- |"]
        lines += [f"| {r['表达一']} | {r['表达二']} | {r['来源编码']} | {r['待审核事项']} |" for r in bucket]
        lines.append("")
    (output / "词表.md").write_text("\n".join(lines), encoding="utf-8")
    serialized = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>扩展实验词表</title>
<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 20px;color:#223}
input,select{padding:10px;font-size:16px;margin:8px 12px 16px 0}input{width:360px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:10px;border-bottom:1px solid #ddd}
th{position:sticky;top:0;background:#edf3fb}td:nth-child(3),td:nth-child(4){font-weight:600;color:#164879}
.note{background:#fff4d6;padding:16px;border-radius:8px}button{padding:8px;margin:12px}</style>
<h1>当前扩展实验词表</h1><p class="note">每行是一对已启用的替换表达。保留多义词候选；新增词对尚未逐句做语义审核。
词义条目数表示词在词林中的条目数量，不等于实际词义数量。页面仅展示当前数据，不会修改词表。</p>
<input id="q" placeholder="搜索词语、来源编码、原同义词组"><select id="category"><option value="">全部类别</option></select>
<label><input id="poly" type="checkbox" style="width:auto">仅含多义词候选</label><p id="count"></p>
<table><thead><tr>HEADERS</tr></thead><tbody id="body"></tbody></table>
<button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button>
<script>const rows=DATA;const fields=FIELDS;let page=0,filtered=rows;const size=100;
const $=id=>document.getElementById(id);for(const c of new Set(rows.map(r=>r['类别']))){const o=document.createElement('option');o.value=c;o.textContent=c;$('category').append(o)}
function draw(){const query=$('q').value.trim();filtered=rows.filter(r=>(!query||Object.values(r).some(v=>String(v).includes(query)))&&(!$('category').value||r['类别']===$('category').value)&&(!$('poly').checked||r['待审核事项'].includes('含多义词')));
page=Math.max(0,Math.min(page,Math.ceil(filtered.length/size)-1));$('body').replaceChildren();for(const r of filtered.slice(page*size,(page+1)*size)){const tr=document.createElement('tr');for(const f of fields){const td=document.createElement('td');td.textContent=r[f];tr.append(td)}$('body').append(tr)}
$('count').textContent=`共 ${rows.length} 组，当前匹配 ${filtered.length} 组`;$('page').textContent=`${page+1} / ${Math.max(1,Math.ceil(filtered.length/size))}`;$('prev').disabled=page===0;$('next').disabled=(page+1)*size>=filtered.length}
for(const id of ['q','category','poly'])$(id).addEventListener('input',()=>{page=0;draw()});$('prev').onclick=()=>{page--;draw()};$('next').onclick=()=>{page++;draw()};draw();</script></html>'''
    page = page.replace("HEADERS", "".join(f"<th>{html.escape(f)}</th>" for f in fields))
    page = page.replace("FIELDS", json.dumps(fields, ensure_ascii=False)).replace("DATA", serialized)
    (output / "词表.html").write_text(page, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        parser.error("Output directory already exists; choose a new directory")
    entries = read_jsonl(args.inventory_dir / "synonyms.jsonl")
    senses = json.loads((args.inventory_dir / "word_senses.json").read_text())
    groups, rows, audits = build_broad(entries, senses)
    document = catalog_document(groups, review_status="broad_experimental_context_unreviewed")
    readable = readable_rows(groups, rows, read_jsonl(args.inventory_dir / "headers.jsonl"))
    args.output_dir.mkdir(parents=True)
    write_json(args.output_dir / "broad.lexicon.json", document)
    write_jsonl(args.output_dir / "pairs.jsonl", rows)
    write_jsonl(args.output_dir / "audit.jsonl", audits)
    export_readable(args.output_dir, readable)
    stats = {"total_groups": len(GROUPS) + len(groups), "extra_pairs": len(groups),
        "dictionary_families_used": len({r['entry_id'] for r in rows}),
        "risks": dict(Counter(risk for row in rows for risk in row["risks"])),
        "categories": dict(Counter(row["code"][:1] for row in rows))}
    write_json(args.output_dir / "statistics.json", stats)
    write_json(args.output_dir / "manifest.json", {"build_version": BUILD_VERSION,
        "input_sm3": {name: sm3((args.inventory_dir / name).read_bytes()) for name in (
            "synonyms.jsonl", "word_senses.json", "headers.jsonl")},
        "catalog_sm3": document["catalog_sm3"],
        "code_sm3": {str(p.relative_to(ROOT)): sm3(p.read_bytes()) for p in (
            Path(__file__), ROOT / "scripts/cilin_review_rules.py", ROOT / "backend/app/services/watermark/catalog.py")},
        "selection_policy": "dictionary order; disjoint pairs inside one synonym entry; no evaluation corpus used",
        "statistics": stats})
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
