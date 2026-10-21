# CryptoTrio Watermark Research Summary

This document summarizes the current development path of the CryptoTrio
Chinese-text watermark, the design of the natural-edit robustness experiment,
the full 30-article result, and the next research steps. It is intended as a
discussion document for the project team.

## 1. Project objective

The competition task is to establish trusted provenance for AIGC Chinese
text. The system should answer three related questions:

1. Does a text carry a watermark generated under a particular secret key?
2. Has the text or its audit metadata been modified after generation?
3. Can the system provide reproducible evidence for the provenance decision?

The project therefore combines two layers:

- A **key-driven Chinese-text watermark** embedded in ordinary prose while
  preserving meaning and readability.
- A **Chinese commercial cryptography layer** for integrity and provenance:
  SM3 for digests and HMAC-style keyed derivation, SM2 for optional public
  signatures, and SM4 for future protected storage or transport paths.

The watermark is not a replacement for a digital signature. The watermark is
an implicit signal carried by the text; SM3/SM2/SM4 protect explicit records,
keys, and audit metadata.

## 2. Development path

### 2.1 Initial lexical watermark

The first working prototype used fixed Chinese expression groups. Each group
contains two alternatives with approximately preserved meaning, for example
`提高/提升`, `因此/所以`, or `采用/使用`. A secret key determines which
alternative is expected at each eligible occurrence.

This gave a complete embed/detect loop with no model dependency:

1. scan the article for registered expression groups;
2. apply safety and context rules;
3. derive the expected alternative from the key;
4. replace selected occurrences;
5. detect the expected alternatives from the final text and the same key.

The mechanical version was useful as a deterministic control, but it could
produce unnatural wording. It was therefore treated as a baseline rather than
as the final human-facing editing method.

### 2.2 Feature channels and independent ownership

The prototype was extended with public linguistic feature channels. The
current independent mode has five owners:

- pinyin;
- character strokes;
- radicals;
- domain terminology;
- contextual lexical prose.

Each registered carrier group has exactly one owner. This prevents two channel
decisions from trying to edit the same occurrence and makes channel-level
coverage and detection measurable. The public feature value describes the
candidate alternatives; the secret keyed bit still determines which candidate
is expected.

The current frozen baseline uses the independent feature-channel scheme with
the contextual prose lexicon. The detector uses a threshold of `0.8` and a
minimum of `20` independent evidence items.

### 2.3 Natural corpus and frozen baseline

The experiment corpus contains 30 DeepSeek-generated Chinese cryptography
articles:

- 10 standard-length articles;
- 10 extended-length articles;
- 10 long articles.

For every article, both the original text and its watermarked counterpart are
stored. The baseline records the source corpus digest, detector version,
lexicon version, key fingerprint, clean detection results, and code digests.
This prevents later implementation changes from silently changing the meaning
of an old experiment.

The clean watermarked baseline supports detection for **23 of 30 articles
(76.7%)**. The other seven articles abstain because they do not reach the
minimum evidence requirement. This baseline rate is the denominator context
for all later robustness results; it should not be interpreted as the success
rate of a new attack.

### 2.4 First breadth × intensity grid

The first experiment tried to ask the API for an edit in a prescribed
character-change interval in one response. The intended intensity bands were
small, medium, and large local changes. In practice, the model often returned
valid but weaker edits, or `edit: null`, instead of making a large enough
change.

This produced many under-covered cells. Those cells could not distinguish
“the watermark survived a strong edit” from “the strong edit was never
performed”. The result was an important methodological lesson: edit coverage
must be reported separately from watermark survival, and the API should not be
asked to make a large rewrite in one response.

### 2.5 Nested edit paths

The current experiment uses a path construction:

1. Fix a maximum set of sentence positions in advance.
2. Ask the API for one small local edit at one fixed sentence position.
3. Continue with another independent edit in the same sentence.
4. Stop the path at the first terminal failure.
5. Replay valid prefixes offline to obtain lower-intensity conditions.

This implements the project hypothesis in a controlled way: if a sentence has
four validated local edits, its first one, first two, and first three edits are
also available as exact prefixes. The protocol therefore never invents a
lower-intensity text by making a second independent API call with a different
sentence selection.

## 3. What “replacement” means in this project

There are two different replacement operations. They should be kept separate
in technical discussions.

### 3.1 Watermark carrier replacement

Watermark embedding replaces one registered expression with its paired
alternative. The replacement is deterministic for a fixed key, algorithm
version, lexicon version, carrier group, and local canonical context.

For the ordinary lexical watermarker, the expected bit is conceptually:

```text
bit = first_bit(
    HMAC-SM3(
        key,
        [algorithm_version, lexicon_version, group_id, canonical_context]
    )
)
```

The first bit selects one of the two alternatives. In the independent feature
scheme, the key is first separated into a domain-specific subkey for the
carrier owner. The keyed bit is then matched against the public feature code
of the alternatives:

- for pinyin, strokes, or radicals, the selected alternative is the one whose
  public feature bit equals the keyed bit;
- for terminology and lexical prose, the alternative index directly carries
  the keyed bit.

The local context is canonicalized and limited to a 16-character window. The
carrier itself is represented by a stable group marker. This means an unrelated
edit far away in the article does not normally change the target selected for a
carrier.

Before an occurrence is eligible, the system checks:

- it is not inside a URL, code-like identifier, or protected quoted text;
- the contextual rule for the group is satisfied;
- a domain noun is not repeated in an ambiguous way;
- a public SM3 sampling gate accepts the context when the group has a weight;
- the replacement preserves the sentence's canonical anchor.

The sampling weight is a public coverage-control parameter. It is not a
confidence score and does not multiply detection evidence.

### 3.2 DeepSeek natural-edit replacement

The robustness experiment does not ask DeepSeek to perform watermark
embedding. It asks DeepSeek to simulate a small human-style edit to an already
watermarked or unwatermarked article.

Each API request is restricted to:

```json
{
  "sentence_index": 12,
  "edit": {
    "source": "one consecutive source fragment",
    "target": "one local replacement"
  }
}
```

An explicit `"edit": null` is also valid. The runner applies the replacement
only inside the planned sentence. It does not search the entire article and
does not require `source` to be unique in other sentences. If the same phrase
appears twice in the target sentence, the response must include enough local
unchanged context to identify the intended occurrence.

The path protocol imposes these atomic limits:

- one sentence per request;
- one source/target pair per request;
- at most five changed characters per atomic edit;
- source and target spans no longer than 16 characters;
- at most four sequential atomic edits per selected sentence.

The validator rejects wrong sentence indices, multiple edits, whole-sentence
rewrites, sentence-boundary changes, changes to numbers or English identifiers,
oversized patches, repeated local sources, and malformed JSON. Structural
validation does not prove semantic equivalence; semantic quality still needs
human review.

## 4. How changed characters are calculated

The experiment uses a fixed alignment rule rather than an informal “number of
words changed” description. For each accepted source/target pair, Python's
`difflib.SequenceMatcher` is run with `autojunk=False`. For every non-equal
opcode, the cost is:

```text
max(number_of_deleted_characters, number_of_inserted_characters)
```

The patch's changed-character count is the sum of those costs. Its article
ratio is:

```text
change_ratio = changed_characters / total_article_characters
```

This is an alignment budget. It is not claimed to be exact Levenshtein
distance, semantic distance, or perceptual edit distance.

For the path experiment, the API is not required to hit a global article-level
ratio. Instead, breadth and path depth define the experimental condition:

- **B0:** 0% of the eligible sentence set;
- **B1:** 2%;
- **B2:** 5%;
- **B3:** 8%;
- **B4:** 20%.

The sentence sets are deterministic and nested. `E0` through `E4` replay zero
through four validated atomic edits per selected sentence. Thus, breadth is
the fraction of sentences touched, while depth is the number of sequential
local edits applied to each touched sentence.

## 5. Why the experiment is designed this way

The two-dimensional design separates two effects that are otherwise mixed:

- **breadth:** how many sentences are changed;
- **intensity:** how many local changes accumulate in each changed sentence.

The paired original/watermarked design uses the same fixed sentence positions
on both sides. This controls for article length, topic, sentence location, and
the general difficulty of asking the model for an edit. Detection is performed
after the edits, without giving the detector the edit history.

The nested path is preferable to independent random attacks for this stage
because it makes the conditions comparable. A B4-E2 text is built from the
same validated path as B4-E4, with only the first two edits replayed. API
validation failures are recorded as coverage failures and are not silently
converted into successful watermark trials.

## 6. Detection calculation

Detection scans the edited text using the same carrier rules and key-derived
target function as embedding. For each eligible occurrence:

1. derive the expected alternative from the key and local context;
2. count a hit if the observed alternative equals the expected one;
3. deduplicate repeated evidence from the same group/context;
4. calculate `hit_rate = hits / evidence_count`.

The current aggregate decision is:

```text
watermark_supported
    if evidence_count >= 20 and hit_rate >= 0.8
otherwise insufficient_evidence or not_detected
```

The main robustness metric is **conditional survival**. It counts only the 23
articles that were supported by the clean watermarked baseline, then measures
the fraction still supported after editing. This avoids treating a clean
baseline abstention as an attack-induced failure. The raw detection rate is
also reported over all 30 articles and is useful for deployment-oriented
planning, but it combines baseline abstentions with attack outcomes.

## 7. Full 30-article experiment

The full nested-path experiment used all existing articles:

- 30 articles and 60 original/watermarked branches;
- 218 fixed B4 sentence positions;
- 1,744 planned atomic jobs (`218 × 2 sides × 4 steps`);
- 1,759 API responses, including retries;
- 1,712 accepted edits, 5 no-ops, and 8 terminal failures;
- later steps after a terminal failure were intentionally skipped;
- the B4-E4 watermarked-side path coverage was 98.5%.

The table below reports conditional survival among the 23 clean-supported
watermarked articles:

| Breadth | E0 | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 (0%) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B1 (2%) | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| B2 (5%) | 100.0% | 100.0% | 100.0% | 100.0% | 95.7% |
| B3 (8%) | 100.0% | 100.0% | 100.0% | 100.0% | 91.3% |
| B4 (20%) | 100.0% | 95.7% | 100.0% | 91.3% | 87.0% |

The raw watermarked detection rate over all 30 articles was:

| Breadth | E0 | E1 | E2 | E3 | E4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B0 (0%) | 76.7% | 76.7% | 76.7% | 76.7% | 76.7% |
| B1 (2%) | 76.7% | 76.7% | 76.7% | 76.7% | 76.7% |
| B2 (5%) | 76.7% | 76.7% | 76.7% | 76.7% | 73.3% |
| B3 (8%) | 76.7% | 76.7% | 76.7% | 76.7% | 70.0% |
| B4 (20%) | 76.7% | 73.3% | 76.7% | 70.0% | 66.7% |

The most relevant operating point is B4-E4: the edit reaches 20% of the
eligible sentences and up to four local changes per selected sentence, while
20 of 30 articles remain detected. Among the 23 articles that were supported
cleanly, 20 remain supported, giving 87.0% conditional survival.

The evidence-retention ratio at B4-E4 is approximately 1.023. This is close to
one and can be slightly above one because a natural edit can expose a new
eligible carrier. It should not be interpreted as increased watermark strength.

The matrix is not required to be numerically monotone. The construction is
monotone in the text prefix sense, but the detector uses discrete evidence
deduplication and a threshold. One extra replacement can remove one carrier,
expose another, or move a borderline article across the threshold. Therefore,
the table should be interpreted as an empirical response surface rather than a
mathematical monotonicity theorem.

## 8. What the result currently supports

The experiment provides several useful conclusions for the competition:

1. The sentence-scoped API contract is workable. Restricting each response to
   one sentence and one `source/target` pair makes validation and replay
   reliable.
2. Fixed nested sentence positions make breadth comparisons reproducible and
   prevent sentence-selection differences from being mistaken for watermark
   robustness.
3. The watermark is highly stable under small local edits in this corpus. At
   2% breadth, all tested path depths retained the clean-supported decision.
4. The first clear degradation appears only when both breadth and accumulated
   local intensity are high. B3-E4 retains 91.3%; B4-E4 retains 87.0%.
5. The path method solves the coverage problem of the first direct intensity
   grid. It is more informative to have a slightly weaker but validated edit
   path than to label an unperformed large edit as a robustness result.

These are strong parameter-pilot results, but they are not yet a deployment
guarantee. The corpus is generated project data, the experiment key is a
public demonstration key, and the threshold is not calibrated on an
independent production corpus.

## 9. Current limitations

- **Corpus independence:** the 30 articles are not an independent held-out
  benchmark. They were generated for lexicon and robustness development.
- **Baseline abstentions:** seven clean watermarked articles do not meet the
  minimum evidence threshold, so conditional survival and raw detection rate
  answer different questions.
- **Semantic quality:** the validator proves scope and structural constraints,
  not that a replacement is perfectly natural or meaning-preserving.
- **Attack coverage:** the current path attack is local model editing. It does
  not yet represent aggressive paraphrasing, sentence deletion, reordering,
  translation, summarization, or adversarial editing.
- **Statistical calibration:** the analytical null-model p-value and the
  `0.8/20` decision rule are engineering controls, not calibrated source
  probabilities or confidence intervals.
- **Security model:** the current experiment does not fully test an attacker
  who knows the carrier lexicon, observes many watermarked texts, or actively
  optimizes edits against the detector.

## 10. Recommended next steps

### Short term: validate the current conclusion

1. Manually review every accepted B4-E4 edit for meaning preservation and
   naturalness, with at least two independent reviewers.
2. Add bootstrap confidence intervals and per-length-profile tables to the
   report.
3. Repeat the same frozen protocol with a fresh article set and a fresh secret
   key. Keep the current 30-article result as development evidence only.
4. Compare several DeepSeek model versions or editing temperatures while
   keeping the sentence plan fixed.

### Medium term: broaden robustness testing

1. Add controlled sentence deletion, punctuation changes, local synonym
   substitution, paragraph insertion, sentence reordering, and model-based
   paraphrasing.
2. Keep the same paired-control and conditional-survival reporting for every
   attack family.
3. Study whether synchronization anchors and local context normalization keep
   carrier identities stable after sentence movement or deletion.
4. Measure naturalness separately from watermark survival instead of using
   detection as a proxy for quality.

### Long term: make the watermark competition-ready

1. Calibrate thresholds and false-positive rates on independent unwatermarked
   corpora, with confidence intervals and held-out evaluation.
2. Add synchronization and error-correcting codes so a small number of lost or
   changed carriers does not erase the provenance decision.
3. Evaluate key separation, wrong-key behavior, collusion, adaptive attacks,
   and prompt leakage.
4. Integrate the text watermark with the explicit provenance path: SM3 digest,
   SM2 signature, optional SM4-protected metadata, and an auditable API record.
5. Freeze algorithm, lexicon, feature ownership, and version identifiers for
   the competition submission so old watermarks remain reproducible.

## 11. Reproducibility artifacts

The complete result is stored in:

- `outputs/natural-edit-path-full-v1/plan.json` — fixed articles, sentence
  indices, prompts, and protocol parameters;
- `outputs/natural-edit-path-full-v1/paths/` — raw requests, responses,
  validation records, and accepted path steps;
- `outputs/natural-edit-path-full-v1/report-v1/report.md` — compact matrix;
- `outputs/natural-edit-path-full-v1/report-v1/cells.csv` — machine-readable
  cell metrics;
- `outputs/natural-edit-path-full-v1/report-v1/summary.json` — complete
  aggregate results.

The experiment runner is
`scripts/watermark_natural_path.py`, and the editing contract is documented in
`docs/natural-edit-evaluation.md`.
