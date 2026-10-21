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

## Broad dictionary and cross-domain pilot

The broad profile relaxes the earlier structural exclusions. It retains
multiple dictionary memberships, unequal-length forms, function-expression
classes, and pairs selected from larger synonym families. It uses only clean
`=` entries, normalized Han expressions of 2–16 characters, explicit known
failure exclusions, and unique exact-expression ownership. Each expression is
assigned to one pair inside one source entry, in dictionary order with a soft
length preference. This avoids joining unrelated senses through transitive
graph components. Pair selection does not use the evaluation corpus.

This produces **18,455 extra pairs / 18,521 total groups** from 8,586 source
families. Among the extra pairs, 4,958 contain multiply registered words,
4,381 have unequal lengths and 16,118 come from larger families; these counts
overlap. The original family and risk flags remain available for review.
Nesting is allowed; the existing sentence-level canonical-anchor check rejects
an edit batch if its actual match structure changes. This is a synchronization
check, not a word segmenter or a semantic guarantee.

Build the broad catalog and all readable exports:

```bash
python3 scripts/cilin_broad.py \
  --inventory-dir outputs/cilin-discovery-v1 \
  --output-dir outputs/cilin-broad-v1
```

`outputs/cilin-broad-v1/词表.html` is a standalone searchable, paginated viewer;
`词表.csv` is a UTF-8 BOM spreadsheet export; `词表.md` lists all pairs by
dictionary category. The exports include the base 66 groups. Dictionary
membership counts are not validated word-sense counts. The corresponding
machine-readable catalog is `broad.lexicon.json`; pass that file through
`--lexicon-file` to both embedding and detection.

The cross-domain pilot freezes the four catalogs before making generation
requests: baseline 66, reviewed 146, screened 1,299 and broad 18,521. It requests
18 articles: daily life, fictional news, education, travel/culture, sports and
consumer technology, each at three requested lengths. Each prompt asks for
natural prose without carrier examples or evidence quotas. Fictional news is
explicitly labeled and is not presented as actual reporting. One API request
is made per article; responses are saved immediately and reused on resume.
Length deviations are recorded without resampling. No model is downloaded.

```bash
python3 scripts/cilin_cross_domain.py plan \
  --output-dir outputs/cilin-cross-domain-v1 \
  --broad-lexicon outputs/cilin-broad-v1/broad.lexicon.json
python3 scripts/cilin_cross_domain.py generate \
  --output-dir outputs/cilin-cross-domain-v1
python3 scripts/cilin_cross_domain.py evaluate \
  --output-dir outputs/cilin-cross-domain-v1
```

Generation uses the same root `.env` settings as `cryptography_corpus.py`.
The plan contains exact prompts and frozen catalog file SM3 digests; saved
articles record model, date, prompt/text digests and actual lengths, never API
credentials. Evaluation reuses four public experimental keys, threshold 0.8
and minimum evidence 20. It reports per-domain detection and plain positives,
evidence, edit density, canonical rejections and idempotence failures. Full
original/marked text and edit contexts are saved for semantic inspection.
Four observations of one article are not four independent documents.

Generated Chinese-language review exports are local experimental artifacts,
not redistributed source dictionaries. The broad profile is the coverage
experiment; the smaller profiles provide comparisons. No semantic model
review is applied yet. These generated cross-domain samples cannot establish
human-text false-positive control, semantic quality or attack robustness.

### Observed cross-domain result

The saved `outputs/cilin-cross-domain-v1` run contains 18 DeepSeek articles,
20,374 characters, actual lengths 538–1,797. All six planned long articles
were shorter than requested and were retained without resampling. Four keys
produce 72 repeated article/key observations per profile:

| Profile | Marked positives | Plain positives | Mean evidence | Edits / 1,000 characters |
| --- | ---: | ---: | ---: | ---: |
| Base 66 | 0/72 | 0/72 | 1.28 | 0.60 |
| Reviewed 146 | 0/72 | 0/72 | 1.61 | 0.75 |
| Screened 1,299 | 0/72 | 0/72 | 5.83 | 2.55 |
| Broad 18,521 | 72/72 | 0/72 | 174.72 | 75.81 |

The three smaller catalogs lacked sufficient evidence in every case. All 18
articles were detected with all four keys using the broad catalog; 1,235 extra
pairs were actually edited. Its evidence range was 77–348 and marked hit rates
were 93.61%–100%. The canonical-anchor check rejected 37 sentence edit batches,
covering 18 distinct source sentences across repeated keys. All 288
profile/article/key cases were idempotent.

Spot inspection found actual semantic and boundary failures: `习惯 / 习气`
in a verb construction, `拿手 / 擅长` inside `拿手机`, `负责 / 较真` for
household responsibilities, and `折中 / 扭断` for reaching a compromise.
These observations are documented with source contexts in the local
`evaluation/观察与结论.md`; they are not a semantic-error-rate estimate.
Coverage improved substantially on this collection, while naturalness remains
unvalidated. Keep the broad candidate pool for the next context-review trial.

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
