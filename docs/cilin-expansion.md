# Experimental Cilin lexicon expansion

The expansion imports all 9,981 cleaned synonym groups into an audit pool, then
separates structural screening from phrase/construction review. It provides
explicitly loadable experimental lexicons for embedding and blind detection.
The default 66-group lexicon and its versions remain unchanged.

Read [the cleaning workflow](cilin-discovery.md) first. Generated dictionary
exports, local trial records and experimental lexicons live under ignored
`outputs/`; they are not bundled as redistributable runtime data.

## Build and audit

From the repository root, after creating `outputs/cilin-discovery-v1`:

```bash
python3 scripts/cilin_expand.py \
  --inventory-dir outputs/cilin-discovery-v1 \
  --output-dir outputs/cilin-expansion-v3
```

Choose a new output directory on each run. The script imports every clean
synonym group into `imported_groups.jsonl`. It writes per-group removed words
and rejection/defer reasons to `group_audit.jsonl`. It does not delete source
data, call an API, or download a model. Corpus inputs are recovered from the
previous manifest and checked against their recorded SM3 digests.

The broad screening excludes multiple dictionary memberships, unsupported
length/script, base-lexicon overlaps, nonbinary source families, unequal-length
unconstrained words, register-sensitive classes, known semantic failures and
nested experimental expressions. Membership in one dictionary record is only
a structural heuristic; it does not establish a unique real-world meaning.

The second profile uses authored constructions in
`scripts/cilin_review_rules.py`. Examples include `用于加密 / 用来加密`,
`回答这个疑问 / 回答这个问题`, and `应该注意 / 应当注意`. The two cores must occur
in the same cleaned synonym entry. A polysemous core may be accepted within a
reviewed construction without globally enabling the bare word. Each complete
expression has a single owner. Reviewed constructions are agent-reviewed
experimental hypotheses, not human-certified equivalents.

## What the first trial rejected

Trial v1 exposed failures even after removing multiply registered words:

| Raw candidate | Observed input | Failure |
| --- | --- | --- |
| 复旧 / 复古 | 恢复旧数据 | A substring spans the boundary after 恢 |
| 设卡 / 立卡 | 假设卡片 | A substring spans the boundary after 假 |
| 里带 / 内胎 | 名字里带 | A tire word is matched across a clause fragment |
| 后影 / 背影 | 泄露后影响 | A substring spans two different words |
| 张力 / 拉力 | 保密性和可恢复性之间的张力 | Conceptual tension differs from physical force |
| 退役 / 退伍 | 让旧密钥退役 | Key retirement differs from military discharge |

Version 2 adds these and other explicit rejections. The original v1 run remains
available locally for audit. No automated Cilin word segmenter is introduced;
unseen boundary failures remain possible in the broad profile. Complete phrases
reduce this risk but do not prove grammaticality or equivalence in all contexts.

## Result on the development collection

The final run uses version-2 review rules and imported 9,981 synonym groups. Broad screening retained 1,233 extra
pairs; 8,748 groups were rejected or deferred. Per-reason counts overlap because
one group can fail several checks. Phrase/construction review retained 80 extra
pairs, producing a 146-group experimental lexicon.

The comparison used the same 60 cryptography/security articles, four public
experimental keys, a fixed 0.8 hit-rate threshold and minimum evidence of 20.
Each profile re-embedded original texts. All 720 profile/article/key cases were
checked for idempotence; none changed on a second embedding. No sentence was
rejected for a changed canonical anchor. Existing technical guards are shared
between default and experimental embedding/detection.

| Profile | Total groups | Marked positives | Plain positives | Insufficient evidence | Mean evidence/article |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 66 | 144/240 (60%) | 1/240 | 96/240 | 22.32 |
| Broad screening | 1,299 | 156/240 (65%) | 1/240 | 84/240 | 23.68 |
| Phrase/construction review | 146 | 156/240 (65%) | 1/240 | 84/240 | 23.03 |

The 240 observations per profile repeat the same 60 articles across keys; they
are not 240 independent documents. Catalog versions enter the keyed target,
so variant choices change between profiles. These are lexicon-development
measurements with uncalibrated thresholds, not held-out detection or false
positive estimates. No robustness attack evaluation was added in this step.

The smaller reviewed lexicon reached the same marked-positive count as the
broad profile on this collection. This supports prioritizing common contextual
carriers for the next trial; it does not show that the two profiles perform
equally on other domains. Only 11 of the 80 reviewed pairs were actually edited
in this collection, producing 71 new-pair edits across all key trials. The other
69 have dictionary support and agent review but no trial edit evidence.

## Use the reviewed experimental lexicon

From the repository root:

```bash
PYTHONPATH=backend python3 -m app.services.watermark init-key \
  --output .watermark-cilin.key

PYTHONPATH=backend python3 -m app.services.watermark embed \
  --scheme feature-channels \
  --lexicon-file outputs/cilin-expansion-v3/reviewed.lexicon.json \
  --key-file .watermark-cilin.key \
  --input backend/examples/sample.txt \
  --output outputs/cilin-expansion-v3/sample-marked.txt

PYTHONPATH=backend python3 -m app.services.watermark detect \
  --scheme feature-channels \
  --lexicon-file outputs/cilin-expansion-v3/reviewed.lexicon.json \
  --key-file .watermark-cilin.key \
  --input outputs/cilin-expansion-v3/sample-marked.txt
```

Embedding and detection must use the same lexicon file. Files are not
overwritten. The file records its pinned base version and a full SM3 digest
over the actual carrier configuration; changing alternatives changes the
version and stale digests are rejected. Instances keep their own catalog, so
multiple lexicon versions can coexist in one process without global mutation.

`--lexicon-file` supports `lexical` and `feature-channels` schemes on the
standalone CLI. New groups belong to the independent lexical channel; no
invented pinyin or character-shape metadata is added. The `features` scheme
requires its existing curated public feature metadata and rejects custom files.
The standalone fusion CLI retains its own configured baseline.

The larger `rule_screened.lexicon.json` is also loadable for explicit comparisons,
but remains marked `rules_only_unapproved`; prefer the reviewed profile for
manual naturalness evaluation. Neither profile is automatically promoted.

The public keys used by the trial are reproducible from its manifest and must
not be used for publication. The command above creates a separate private key.

## Further review

- `pair_review.csv` / `.json`: each reviewed complete expression and its
  supporting source entries.
- `semantic_rejections.json`: explicitly rejected core pairs and reasons.
- `reviewed_edit_examples.json`: actual source contexts for new-pair edits.
- `trial_records.jsonl`: per-article/key detections, marked texts and exact edits.
- `comparison.json`, `statistics.json`, `manifest.json`, `report.md`: recounts,
  input/code digests and interpretation limits.

Review additional real contexts, record counterexamples and add object-specific
constructions. Expand to other domains before claiming generalization. Calibrate
thresholds on a separate plain set, then evaluate detection, naturalness and
edit robustness on held-out originals. Increasing dictionary size alone is not
evidence that coverage or robustness improved.
