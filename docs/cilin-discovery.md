# Cilin cleaning and contextual replacement discovery

This workflow prepares a local copy of the expanded Chinese synonym forest for
lexicon development. It does not enable substitutions, change the watermark
version, or establish improved detection or semantic quality. The dictionary
and generated exports remain local; the upstream copy has no explicit license
file, so redistribution permissions have not been inferred.

The subsequent [experimental expansion and audit](cilin-expansion.md) imports
all cleaned groups, rejects known ambiguity patterns, and provides explicitly
loadable experimental lexicons with development-trial results.

## Reproduce the first inventory

From the repository root, with the dictionary in the sibling `task2-cilin`
directory:

```bash
python3 scripts/cilin_inventory.py \
  --source ../task2-cilin/new_cilin.txt \
  --input-corpus \
    outputs/cryptography-pilot/corpus.jsonl \
    outputs/cryptography-pilot-concept-v2/corpus.jsonl \
    outputs/cryptography-pilot-concept-v3/corpus.jsonl \
    outputs/cryptography-length-standard-v1/corpus.jsonl \
    outputs/cryptography-length-extended-v1/corpus.jsonl \
    outputs/cryptography-length-long-v1/corpus.jsonl \
  --output-dir outputs/cilin-discovery-v1
```

The script uses only the standard library and the existing local inventory
loader. It makes no API requests and leaves the source file unchanged. Output
directories must be new; reruns should use a different directory. Omit
`--input-corpus` for cleaning alone. The default encoding is strict GBK;
`--encoding` can select a different known input encoding.

The manifest records SM3 digests of the input, script, corpus loader and corpus
files, the existing lexicon alternatives, and discovery limits. Documents with
`target_groups` are excluded from natural-prose discovery. Identical original
texts are deduplicated using SM3. Select original corpora explicitly: an attacked
or watermarked file without provenance labels cannot be recognized automatically.

## Cleaning policy and first-run results

The local source contains 23,575 lines, including hierarchy headings. Normalize
tokens with NFKC, remove repeated tokens within a row while preserving order,
and retain original lines and line-based entry IDs for traceability. This run
normalized 24 word tokens and removed 292 repeated word tokens across all rows.

| Atomic relation | Raw records | Clean records | Candidate use |
| --- | ---: | ---: | --- |
| `=` synonym | 9,995 | 9,981 | Contextual review only |
| `#` related | 3,447 | 3,447 | Excluded from pairing |
| `@` standalone | 4,375 | 4,373 | Excluded from pairing |
| Total | 17,817 | 17,801 | |

Eight codes each have two conflicting records. All 16 records are quarantined;
they are neither merged nor repaired by guessing. For example, `Ga05A01=` is
used for both a discouraged-emotion group and a planning group. Exact duplicate
records, when encountered, are collapsed with all source lines retained. The
first source has no exact duplicate atomic records. A conflicting hierarchy
heading also quarantines its descendants.

Keep distinct sense entries separate. The word index includes quarantined
senses, so removing a corrupt record cannot falsely make a word look
unambiguous. There are 77,464 distinct atomic words and 8,681 words in multiple
distinct atomic records, across all three relation types. A shared word does
not authorize merging synonym groups transitively.

Do not use the upstream `result.txt` for synonym discovery: its `main.py`
extracts narrower/broader concept relations rather than interchangeable pairs.

## Test the content-phrase and function-expression hypotheses

The dictionary supports a useful two-route review strategy, but does not
provide universal replacement rules or reliable word-level POS annotations.

| Review route | Clean `=` groups | Interpretation |
| --- | ---: | --- |
| Content classes A-J | 9,678 | Review phrases and argument/object context |
| Kb/Kc | 64 | Review prepositional/conjunctive constructions |
| Other K | 217 | Mixed adverbs, particles, interjections and sound imitation |
| L | 22 | Review honorifics and register |

These are class-based queues, not verified grammatical labels. In particular,
K is labeled `助语` in this source and should not be treated as a POS-tagged list
of freely interchangeable function words. Content classes can also contain
polyfunctional words.

For content words, attach a fixed collocation to narrow the intended sense.
The initial implementation mines 2-4 adjacent Han characters on either side
of a candidate core. These are **unsegmented context windows**, not parsed or
approved phrases. They can end inside a word. Longer strings alone do not
guarantee disambiguation, and both observed forms can still differ in meaning.

For function expressions, check the entire grammatical construction and logical
scope. Examples below are authored diagnostic sentences; their dictionary
membership was checked against the cleaned source:

| Same dictionary group | Diagnostic | Implication |
| --- | --- | --- |
| 所以 / 之所以 | 因为密钥泄露，所以需要更换。 | Substituting 之所以 breaks the construction |
| 或者 / 还是 | 可以选择文件或者目录。 | Substituting 还是 changes the sentence construction |
| 如果 / 只要 | 如果密钥泄露，就需要更换。 | Condition framing and sufficiency need review |
| 虽然 / 尽管 | 虽然成本较高，但是仍可实施。 | Plausible in this construction; inspect other senses of 尽管 |

Counterexamples disprove universal interchangeability. This inventory does not
estimate what fraction of function-word pairs are safe.

## Discovery on existing articles

The six original corpora contain 60 unique articles. They mainly concern
cryptography and security, so they cannot establish cross-domain generalization.
Counts use literal dictionary substrings, not a Chinese word segmenter or a
general-language frequency database. No word-frequency resource has been
downloaded or incorporated in this step.

Pair discovery uses 2-6 character Han forms from the same clean `=` record,
requiring presence in at least two articles across either form. The run found
14,986 eligible pair/route combinations and exported 4,389, capped at 2,000 per
route. This includes 439 Kb/Kc candidates. An unobserved alternative is allowed
as a proposal and has an explicit zero observed count. Source/target order in
the export is lexical order, not a claim of valid one-way replacement.

The selected content pairs yielded 84,639 recurring context-window proposals;
510 have both forms observed in the corpora. The export retains 2,000 windows,
ranking two-sided observations first. Counts are conditional on the pair
shortlist and window length limits; they are not exhaustive dictionary capacity.

Examples from the actual window inventory illustrate why further review matters:

| Proposed phrase pair | Documents with either form | Assessment |
| --- | ---: | --- |
| 用于加密 / 用来加密 | 11 | Promising purpose construction; review complete sentences |
| 回答这个疑问 / 回答这个问题 | 10 | More constrained than 疑问 / 问题 alone |
| 密钥保管 / 密钥管理 | 34 | Both occur, but management has broader scope |
| 缓解这个问题 / 解决这个问题 | 7 | Both occur, but the strength of the result differs |

No row in this table is automatically approved. Presence of both phrases in
different documents does not establish equivalence in the same sentence.

## Outputs and next step

- `cleaned_entries.jsonl`, `headers.jsonl`: normalized, traceable entries.
- `synonyms.jsonl`, `related.jsonl`, `standalone.jsonl`: separated relations.
- `quarantine.jsonl`, `duplicate_records.jsonl`: conflict and duplicate audits.
- `word_senses.json`: all known atomic senses, including quarantined senses.
- `word_observations.json`: actual substring counts and source examples.
- `pair_candidates.csv` / `.jsonl`: review queue with ambiguity and existing
  lexicon overlap flags.
- `phrase_windows.csv` / `.jsonl`: window proposals, actual counts for each form,
  source examples, and explicit missing counterparts.
- `hypothesis_checks.json`, `statistics.json`, `manifest.json`, `report.md`:
  hypothesis probes, recounts and provenance.

Next, review complete phrase boundaries, meaning, grammar, modality and register
in both replacement directions; record accepted examples and counterexamples.
Fixed phrase pairs or canonicalized contextual gates can then become runtime
carriers. Resolve repeated-word ownership and overlapping spans first. Broader
coverage also requires new domains and a general-language frequency source.
Keep calibration/evaluation texts separate from these development articles.
Any runtime expansion must version the lexicon and measure naturalness,
incremental deduplicated evidence, false positives and robustness.

Run the workflow tests with:

```bash
python3 -m unittest discover -s backend/tests -p test_cilin_inventory.py -v
```
