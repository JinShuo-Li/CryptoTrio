# Keyed Chinese text watermark prototype

This prototype applies local expression substitutions to existing API output and detects the watermark using only the final text and a secret key. The pipeline is fixed expression groups → HMAC-SM3 target selection → optional model review → local replacements → blind detection.

It uses the Python standard library, with no third-party runtime dependencies. Python 3.10 or newer and an OpenSSL build supporting SM3 are required. Python 3.13 has been verified locally. After migration to CryptoTrio, the module is `app.services.watermark`; the installed `aigc-watermark` command remains available.

## 1. Run without installation

From the repository root:

```bash
cd backend
python3 -m app.services.watermark demo
```

The demo uses a temporary random key, does not write a key file, and makes no network requests. It shows the original text, watermarked text, intact-sentence excerpt detection, and wrong-key detection. It uses mechanical replacements without AI semantic review, so it does not guarantee semantic quality.

For your own text, run these commands from `backend/`:

```bash
python3 -m app.services.watermark init-key
python3 -m app.services.watermark embed --input examples/sample.txt --output watermarked.txt
python3 -m app.services.watermark detect --input watermarked.txt
```

`init-key` creates `.watermark.key` with 32 random bytes and POSIX permissions `0600`. Retain the key to detect previously processed texts. Commands refuse to overwrite existing keys or output files; choose a new output filename for subsequent runs. Override the key path with `--key-file [key-file-path]`. Input must be UTF-8, with at most 20,000 characters per call; `--input -` reads standard input.

`analyze` extracts descriptive statistics without changing the text. It
reports Chinese-character ratio, sentence-length variation, punctuation and
number ratios, character diversity, character/bigram entropy, and candidate
expression counts. These values are calibration features and are not treated
as a source probability by themselves.

Optional installation in your own virtual environment:

```bash
python3 -m pip install -e ./backend
aigc-watermark demo
```

Run the installation command from the repository root. Build tooling requires setuptools; the watermark runtime itself has no third-party dependencies.

## 2. Read the output

`embed` prints JSON containing applied edits, skipped edits, review errors, and detection of the final text. When `--output` is supplied, that file contains only the text; the JSON report remains on standard output. `detect` needs no original text, edit positions, prompt, generation history, or model.

| Field | Meaning |
| --- | --- |
| `verdict` | Detection decision, described below |
| `hits` | Effective evidence matching the key rule |
| `evidence_count` | Effective evidence after deduplication |
| `candidate_occurrences` | All candidate occurrences, including repetitions |
| `hit_rate` | `hits / evidence_count`, or `null` if there is no evidence |
| `confidence` | Continuous statistical evidence and a descriptive strength level; see below |
| `calibrated` | Currently `false`: thresholds have not been calibrated on a dataset |

### Reference-based watermark probability

`detect --reference-file [profile.json]` compares a text with actual
unwatermarked and reviewed-watermarked references. It replaces the legacy
hit-rate cutoff in this mode; `--threshold` is rejected when a reference is
supplied. Without references, the legacy detector remains available for
reproducing earlier experiments. Embedding and signed audit formats are
unchanged. The fusion service also retains its separate existing policy.

One Bernoulli observation is a deduplicated carrier matching the key's target,
not the model reviewer approving an edit. For each class H0 (unwatermarked)
and H1 (watermarked under the reference review policy), pool training hits h
and evidence n. A common Jeffreys Beta(1/2,1/2) rate prior gives
`a = h + 1/2`, `b = n - h + 1/2`. For a test text with k hits out of N:

```text
L_j = C(N,k) * B(k+a_j, N-k+b_j) / B(a_j,b_j)
posterior odds = [pi / (1-pi)] * [L_1 / L_0]
P(H1 | counts, references, model) = pi*L_1 / (pi*L_1 + (1-pi)*L_0)
```

The predictive likelihood is the
[beta-binomial mass](https://mc-stan.org/docs/functions-reference/beta-binomial-distribution.html).
It integrates uncertainty in the fitted match rate. The default class prior
`pi = 0.5` is an explicit symmetric experimental assumption, not a measured
watermark prevalence; set `--watermark-prior 0.1`, for example. The
Beta rate prior and the class prior serve different purposes.

The new JSON report includes `watermark_probability`,
`unwatermarked_probability`, `watermark_prior`, `log_bayes_factor`,
`log_posterior_odds`, both reference match rates and the profile digest.
It reports `probability_calibrated: false`. With equal false-positive and
false-negative costs, the decision is positive when posterior odds exceed
one and at least `--min-evidence` items are available. A tie is negative.
With no evidence the posterior equals the prior; short texts abstain.
Probabilities may round to zero or one, so finite log odds are retained.

Profiles bind the algorithm, lexicon and watermark key through a
domain-separated HMAC-SM3 key tag. They store aggregate counts, article IDs
and the review policy; they contain no secret key or API token. A profile
SM3 digest detects accidental changes and is not a signature. Only load
trusted profiles. Rebuild references when the review policy changes, and
validate again for new domains, lengths or attacks. The detector cannot
infer a text's actual review policy from the text itself.

Reproduce the paired offline experiment from the repository root after the
short and medium fluency pilots have completed:

```bash
PYTHONPATH=backend python3 scripts/cilin_reference_experiment.py \
  --output-dir outputs/cilin-reference-v1
PYTHONPATH=backend python3 -m app.services.watermark detect \
  --scheme feature-channels \
  --lexicon-file outputs/cilin-broad-v1/broad.lexicon.json \
  --key-file outputs/cilin-reference-v1/public-experiment.key \
  --input outputs/cilin-reference-v1/example-marked.txt \
  --reference-file outputs/cilin-reference-v1/example-held-out-profile.json \
  --watermark-prior 0.5 --format text
```

The saved experiment re-extracted identical counts from all 24 texts. Ordinary
originals had 796/1,580 matches (50.38%); reviewed watermarks had 1,262/1,580
(79.87%). Leave-one-article-pair-out fits 11 pairs and tests the remaining
original and watermark together. Leave-one-domain-out fits 10 pairs and tests
both pairs from the remaining domain. Both protocols detected 12/12 marked
texts with 0/12 ordinary positives, at each predeclared prior of 1%, 10% and
50%. The previous 80% rule detected 6/12 marked texts with 0/12 ordinary
positives. At the 50% prior, article-holdout marked probabilities ranged from
99.9396% to nearly 100%; the highest original probability was 0.0333%.

See the generated `outputs/cilin-reference-v1/参照概率实验报告.md`,
`held-out-results.json` and `逐篇概率.csv`. Each held-out record lists its
training article IDs. The exported `reference-profile.json` fits all 12 pairs
for future independent texts and is not used to report held-out performance.
The example profile excludes the example's original and watermark together.
All keys in this experiment are public and unsuitable for production.

These are probabilities conditional on a pooled common-rate model with
conditionally independent keyed matches, an explicit prior, and a small
reference collection. Integrating the rate does not automatically model
sentence correlations or domain heterogeneity. The 12 originals are
unwatermarked DeepSeek output, not independently collected human text.
The pilot holdouts are exploratory, not an independent final test, and 0/12
false positives does not establish a population false-positive rate of zero.
Freeze the profile, prior and rule before testing additional independent
controls, human text, multiple keys and attacked texts. Check probability
calibration on these additional data. A high model probability is not a
measured accuracy guarantee, AI-authorship probability or cryptographic proof.

For Python callers, `fit_reference(pairs, key=..., review_policy=...)` accepts
saved plain/reviewed detection pairs; `detect_with_reference(marker, text,
profile, watermark_prior=0.5)` performs blind extraction and key/version
checks before scoring. Training callers must exclude all test counterparts.

### Fresh fiction generalization pilot

`scripts/cilin_generalization.py` tests a fresh narrative genre using three
independently generated stories about an umbrella repairer and a courier.
The same theme is used at short, medium and long lengths. The 12-pair
reference profile, 18,521-group catalog, public trial-0 key, review policy,
50% class prior and evidence floor are frozen before generation. Test
articles are never added to the reference fit. No lexicon hints or evidence
quotas enter the writing prompt, and there is no resampling for length or
detection results.

From the repository root:

```bash
PYTHONPATH=backend python3 scripts/cilin_generalization.py plan \
  --output-dir outputs/cilin-generalization-fiction-v1
PYTHONPATH=backend python3 scripts/cilin_generalization.py generate \
  --output-dir outputs/cilin-generalization-fiction-v1
PYTHONPATH=backend python3 scripts/cilin_generalization.py review \
  --output-dir outputs/cilin-generalization-fiction-v1
PYTHONPATH=backend python3 scripts/cilin_generalization.py report \
  --output-dir outputs/cilin-generalization-fiction-v1
```

`generate` and `review` make paid DeepSeek requests using the root `.env`;
`plan` and `report` are offline. Generation saves each response immediately.
Review uses one candidate per request, persists successful judgments, and
reuses completed article records. The frozen plan checks input and code
digests on later stages. The report independently re-extracts blind counts
and checks every review span and constructed replacement sentence.

| Band | Actual characters | Evidence | Applied edits | Original hit rate | Reviewed hit rate | Reference decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Short | 570 | 64 | 19 | 48.44% | 78.12% | Supported |
| Medium | 1,142 | 119 | 38 | 46.22% | 78.15% | Supported |
| Long | 2,497 | 265 | 77 | 48.68% | 77.74% | Supported |

All three original controls were negative. At 1%, 10% and 50% class priors,
all three reviewed texts remained positive under the frozen reference.
The legacy 80% rule would reject all three reviewed texts. There were 233
valid review decisions, 95 rejections, 134 applied edits, one sentence batch
skipped for a changed canonical anchor, and no request/schema errors.
The long article missed its requested 2,500-character lower bound by three
characters and was retained unchanged.

The generated `outputs/cilin-generalization-fiction-v1/泛化实验报告.md`
contains both full texts, actual edits, judgments and a summary table;
`逐篇数据.csv` and `trial_records.jsonl` preserve detailed numeric results.
This is one sample per length, one generator and one key. It tests a new
topic and narrative genre with a fixed reference, but cannot establish
general population performance or a causal effect of length. Accepted
edits still include meaning changes such as `塑料` to `酚醛塑料`; review
approval is not a semantic-quality label, and detection success does not
validate readability or meaning preservation.

### Confidence and evidence strength

Every lexical, feature and independent-channel detection now includes a
`confidence` object, including each independent subchannel. The default CLI
output remains JSON. Add `--format text` to `detect` for a readable Chinese
summary with the verdict, evidence strength, hit rate, Z score and p-value:

```bash
PYTHONPATH=backend python3 -m app.services.watermark detect \
  --scheme feature-channels \
  --lexicon-file outputs/cilin-broad-v1/broad.lexicon.json \
  --key-file .watermark.key --input outputs/fluency-marked.txt --format text
```

For `h` hits out of `n` deduplicated evidence items, the reference model is
independent fair bits with expected match rate 0.5:

- `z_score = (h - n/2) / sqrt(n/4)`: larger positive values indicate a stronger
  departure above random matching; zero means matching the null expectation.
- `p_value = P[Binomial(n, 0.5) >= h]`: the probability of at least this many
  matches under that reference model. Smaller values indicate stronger
  evidence, not the probability that the reference model or source is true.
- `negative_log10_p = -log10(p_value)`: a continuous evidence score kept finite
  even when the numerical p-value underflows to zero. For example, 6 means a
  reference tail probability of approximately one in a million.
- `evidence_sufficient`: whether `n` reaches the configured evidence floor.
- `level`: `insufficient_evidence` below that floor; otherwise `very_strong`
  for p ≤ 1e-6, `strong` for p ≤ 1e-3, `moderate` for p ≤ 0.05, and `weak`
  otherwise. These are descriptive reference-model bands, not calibrated
  operating thresholds.

With no evidence, all numeric scores are `null`. With too little evidence,
numeric scores remain available but the strength level is always
`insufficient_evidence`. All confidence objects carry `calibrated: false`,
the method version and null-model assumptions. Do not convert `1 - p` into an
authorship probability or label the hit rate as an AI probability.

The existing `verdict`, hit-rate threshold and minimum evidence rule remain
unchanged. A result may have a strong statistical signal while missing the
legacy 0.8 hit-rate threshold; the two fields answer different questions.
Lexical extensions, contextual dependence and model review still require
separate null calibration before statistical bands become operational
false-positive guarantees. Existing feature `null_model_p_value` fields are
retained and match `confidence.p_value`.

The signed audit schema is preserved: its legacy `detection_confidence` field
still stores the hit rate. Use the detection result's `confidence` object for
the new evidence summary.

Embedding also emits an audit record. The record contains SM3 digests of the
input and output text, model name, timestamp, algorithm versions, reviewer
status, detection summary, and a text-statistics profile. Its integrity tag is
purpose-separated HMAC-SM3; raw prompts are never stored, only an optional
prompt digest. Write the record to a new file with:

```bash
python3 -m app.services.watermark embed \
  --input examples/sample.txt --key-file .watermark.key \
  --model-name [model-name] --audit-output [audit.json]
```

The audit MAC proves that a holder of the watermark key created the record and
that it was not modified. For public verification, create a separate SM2 key
pair and pass `--audit-sm2-private-key` to `embed`; verify the resulting record
with `verify-audit`. The watermark key and SM2 signing key have different
purposes and must not be reused as one another.

```bash
python3 -m app.services.watermark init-sm2-key
python3 -m app.services.watermark verify-audit \
  --input [audit.json] --key-file .watermark.key \
  --public-key-file .audit.sm2.pub
```

| Verdict | Meaning |
| --- | --- |
| `watermark_supported` | Meets the prototype's support threshold |
| `not_detected` | Enough evidence, but below threshold; does not prove a different origin |
| `insufficient_evidence` | Too little text, expression coverage, or independent evidence |

Defaults require a hit rate of at least `0.8` and at least `20` effective evidence items. These are prototype parameters, not a verified false-positive rate or a source probability. Override them with:

```bash
python3 -m app.services.watermark detect --input watermarked.txt --threshold 0.9 --min-evidence 30
```

## 3. Optional model review

`LocalModelReviewer` uses HTTP to reach a model service supporting `/v1/chat/completions`. The model sees the original sentence and proposed substitutions and returns acceptance decisions. The program only applies specified replacements from the fixed groups; it does not accept full-text rewrites. Watermark keys never enter the prompt. Each sentence requiring edits makes at most one request.

If vLLM is already installed in your GPU environment, you can optionally start a service there:

```bash
vllm serve [local-Chinese-instruction-model-directory] --served-model-name watermark-editor --host 127.0.0.1 --port 8000
```

From `backend/`, in an environment that can reach that service:

```bash
python3 -m app.services.watermark embed --input examples/sample.txt --output watermarked-ai.txt --reviewer local-model --model watermark-editor --base-url http://127.0.0.1:8000/v1
```

`127.0.0.1` refers to the machine running the watermark program. Use a reachable address for a service on another machine. If authentication is required, export `WATERMARK_MODEL_API_KEY` in the process environment. See [`.env.example`](../.env.example); the CLI does not automatically load `.env` files. vLLM is an optional service, not a dependency of the algorithm.

Required model response:

```json
{"decisions": [{"candidate_id": "s0:p0", "acceptable": true}]}
```

Each candidate must have exactly one decision. Request failures, omissions, unknown IDs, or malformed responses leave the sentence unchanged and populate `review_errors`. The command still produces a report: callers must inspect review errors and the final detection result. No training or fine-tuning is required for initial experiments; compare naturalness, rejection rate, and detection rate before deciding whether training is necessary.

### Permissive fluency review

`--reviewer model-fluency` selects a separate, permissive policy. It checks
whether the specified substitution leaves the sentence basically fluent and
readable. Mild differences in meaning, degree, tone and register are allowed;
strict semantic equivalence and fact checking are outside this policy. The
existing `local-model` policy keeps its stricter semantic-preservation prompt.
The default `mechanical` mode still makes no model requests.

Each fluency request contains exactly one candidate, the current sentence,
zero-based Unicode character offsets with an exclusive end, `source`, `target`,
and the exact `edited_sentence` constructed by the program. Repeated words are
located by their supplied offsets. Candidates are processed from left to right;
later requests see previous approvals already applied and offsets adjusted for
length changes. A rejection leaves the current sentence unchanged. The model
returns only the existing boolean decision schema, never a rewritten sentence.
The final combined sentence still passes the shared canonical-anchor check.

From the repository root, with an existing private key:

```bash
PYTHONPATH=backend python3 -m app.services.watermark embed \
  --scheme feature-channels \
  --lexicon-file outputs/cilin-broad-v1/broad.lexicon.json \
  --key-file .watermark.key --input backend/examples/sample.txt \
  --output outputs/fluency-marked.txt \
  --reviewer model-fluency --model [model-name] \
  --base-url [compatible-API-base-URL] \
  --review-cache outputs/fluency-review-cache.jsonl
```

The optional cache stores the current/edited sentences and decisions, so keep
it in local ignored outputs. Cache identities use SM3 and include the full
request, policy prompt/version, model and endpoint; API credentials and
watermark keys are excluded. Successful judgments are reusable across runs;
malformed or failed responses are never cached as approvals. This cache is a
local reproducibility aid, not a signed proof of model execution.
The CLI's `review_summary` separates accepted/rejected judgments and cache
hits; accepted judgments may exceed applied edits when a subsequent request
fails or the sentence-level anchor check rejects a batch.

The model receives only fluency questions. Blind detection continues to use
the original text-and-key algorithm, including positions whose proposed edits
were refused. Review can therefore lower the final hit rate. Re-evaluate the
marked text at the existing threshold before drawing any accuracy conclusion.
Fluency approval does not establish semantic preservation.

For a six-domain, one-public-key pilot using the already generated short
articles and root `.env` DeepSeek settings:

```bash
python3 scripts/cilin_fluency_pilot.py \
  --output-dir outputs/cilin-fluency-pilot-v2
```

Choose a new directory for a different configuration. The script persists
per-position judgments and completed articles, and exports the marked texts,
before/after detections, acceptance counts and a readable review report.

The saved `cilin-fluency-pilot-v2` DeepSeek run returned 321 valid judgments:
191 accepted (59.5%) and 130 rejected (40.5%). Applied edits changed from 316
mechanical edits to 188 reviewed edits. One sentence batch failed the canonical
anchor check; there were no model request/schema errors. Detection changed
from 6/6 to 3/6 at the original threshold, with plain positives 0/6. Reviewed
hit rates ranged from 73.0% to 87.0%, with 77–146 evidence items per article.
Known failures such as `拿手 / 擅长` inside `拿手机` and `负责 / 较真` were
rejected in the life article. These are six short articles with one public key;
model decisions are not human quality labels. The local Chinese report is
`outputs/cilin-fluency-pilot-v2/审核实验报告.md`.

The runner also accepts `--length-band medium` or `long`. For the saved
six-domain medium-length continuation and an offline comparison:

```bash
python3 scripts/cilin_fluency_pilot.py --length-band medium \
  --output-dir outputs/cilin-fluency-medium-v1
python3 scripts/cilin_fluency_compare.py \
  --output-dir outputs/cilin-fluency-comparison-v1
```

The medium continuation reused six previously generated 1,021–1,236-character
articles and the same lexicon, prompt, model name, public key and thresholds.
It returned 474 valid judgments: 282 accepted and 192 rejected (40.5%). Actual
edits changed from 465 to 281, detection from 6/6 to 3/6, and pooled hit rate
from 99.08% to 80.75%. Reviewed Z scores ranged from 7.00 to 8.64 and p-values
from 7.56e-20 to 3.64e-13. One sentence batch failed the canonical-anchor
check; there were no model request/schema errors. All six reviewed texts had
very strong reference-model evidence despite three missing the 0.8 hit-rate
cutoff. Do not treat these scores as calibrated source probabilities.

Across both pilots, 322/795 judgments were rejected, actual edits changed from
781 to 469 and detection from 12/12 to 6/12; plain positives were 0/12. Topic
and length both differ between the two batches, so their differences cannot
be attributed to length alone. The comparison exports a readable report and
spreadsheet with per-article scores. Model judgments are not human quality
labels. Future threshold calibration needs separate plain and wrong-key
controls, rather than simply lowering the hit-rate cutoff after this trial.

## 4. Integrate with existing API output

From the backend Python environment:

```python
from pathlib import Path
from app.services.watermark import LocalModelReviewer, Watermarker

def add_watermark(api_text: str) -> str:
    marker = Watermarker(Path(".watermark.key").read_bytes())
    reviewer = LocalModelReviewer(
        model="watermark-editor",
        base_url="http://127.0.0.1:8000/v1",
    )
    result = marker.embed(api_text, reviewer)
    if result.review_errors:
        raise RuntimeError("Model review failed; check the service and response schema.")
    detection = marker.detect(result.text)
    if detection.verdict != "watermark_supported":
        raise RuntimeError("Watermark evidence is insufficient or below the publishing threshold.")
    return result.text
```

Omit `reviewer` for the mechanical offline baseline. Detection uses `marker.detect(text)` and stores no generation history.

## 5.1 Human-readable showcase

To display one generated prompt, its original article, the watermarked article,
and both detection results, run this from the repository root:

```bash
python3 scripts/watermark_showcase.py \
  --plan outputs/cryptography-pilot-concept-v2/plan.json \
  --article-id crypto-04 \
  --scheme feature-channels \
  --min-evidence 20 \
  --save-dir outputs/watermark-showcase-crypto-04
```

The default mode reuses the saved article and does not call the API. Add
`--generate` to use the plan prompt for a fresh DeepSeek response; the script
then reads `DEEPSEEK_API_KEY` from the environment. The saved report contains
the prompt, both texts, edit counts, aggregate detection, and per-channel
results. When `--key-file` is omitted, a temporary in-memory key is generated
and never printed or saved.

The showcase displays statistical evidence strength, Z score and p-value
separately from the prototype's `hit_rate`. None is a calibrated probability
that a text came from this system. The default evidence floor remains 20;
an article can show a 100% hit rate while still receiving
`insufficient_evidence` if it has fewer than 20 evidence items. Use a lower
`--min-evidence` only for a small demonstration, not for final evaluation.

## 5. Implementation and limits

| Module | Responsibility |
| --- | --- |
| `backend/app/services/watermark/lexicon.py` | 24 expression groups plus 24 domain nouns in four experimental domains, shared carrier selection, local anchors, normalization |
| `backend/app/services/watermark/domain_terms.py` | Domain noun alternatives, experimental sampling weights, and context cues |
| `backend/app/core/crypto.py` | Random keys and OpenSSL-backed HMAC-SM3 |
| `backend/app/services/watermark/core.py` | Candidates, embedding, blind detection, evidence deduplication |
| `backend/app/services/watermark/reviewer.py` | Mechanical baseline and model HTTP adapter |
| `backend/app/services/watermark/cli.py` | CLI and offline example |

Key selection uses the algorithm version, lexicon version, group ID, and a
canonicalized 16-character context window around each carrier. Canonicalization
replaces equivalent expressions with group markers and normalizes Unicode
compatibility characters and whitespace. The same local context is rebuilt at
detection time, so edits far from a carrier do not change its keyed target.
Proposed edits are computed before application, and the resulting sentence's
canonical anchor is checked again. Detection takes only the first occurrence of
each group per sentence, then deduplicates group/local-context pairs throughout
the document. Repeating the same HMAC input adds no evidence. Carrier occurrences inside URLs, code spans, quoted snippets, or
ASCII identifiers are filtered by the shared carrier policy.

Domain nouns additionally use context cues and deterministic weighted sampling;
see [the domain terminology experiment](domain-lexicon.md). Accepted evidence
still contributes one bit each.

The local-anchor change increments the algorithm version. Text embedded with
the earlier full-sentence algorithm must be regenerated before it is detected
with this version.

Intact-sentence excerpts, deletions, and edits outside the local context are
supported by the lexical prototype. Changes inside or near a carrier window,
full rewrites, changed sentence boundaries, and translation are not guaranteed
to remain detectable. Semantic watermarking is not implemented.

Fixed expressions are not a full Chinese segmenter and are not always interchangeable. Model review can also be wrong; human checks and quality experiments remain necessary. Review can only reject replacements, not add evidence to texts lacking suitable expressions.

SM2 signing is available for lexical audit records. The separate optional
`app.services.provenance` module provides signed content records, SM4-encrypted
prompts, and record lookup; it uses a different proof/key format. See
[the integration boundaries](watermark-integration.md). A watermark
decision is not an unforgeable source proof and does not establish factual
correctness, integrity, or AI authorship. Evaluate human texts, unwatermarked
model texts, wrong keys, and attacked texts with separate validation and test
datasets; unit tests do not replace those experiments.

## 6. Tests

From `backend/`:

```bash
python3 -m unittest discover -s tests -v
```

Tests cover an SM3 known digest, independent blind detection, equivalent-expression synchronization, unequal-length substitutions, intact-sentence excerpts, deduplication, wrong keys, short-text abstention, review failure behavior, key protection, and CLI file handling. Model tests mock HTTP responses; they do not download models or call paid APIs. Real-service compatibility and semantic quality still need separate validation.

## 7. Experimental fixed-key feature baseline

`FeatureWatermarker(key, channel="joint")` uses the same review, canonical
anchors, edits, and evidence deduplication as the lexical scheme. It adds public
SM3 codes for pinyin, per-character stroke counts, and Unihan radical indices.
The key is still a persistent, random 32-byte secret; no VAE or style classifier
is trained. The original CLI remains the default.

From `backend/`:

```bash
python3 -m app.services.watermark feature-catalog
python3 -m app.services.watermark demo --scheme features
python3 -m app.services.watermark.evaluate --seed 42 --trials 4
```

The `ensemble` feature channel combines `joint`, `pinyin`, `strokes`, and
`radicals` candidate bits with a deterministic majority rule. Select it with
`--feature-channel ensemble`. It remains experimental until calibrated on an
unwatermarked corpus.

See [the feature baseline guide](feature-watermark.md) for persistent-key use,
feature ablations, data provenance, evaluation inputs, and the limits of future
style-conditioned keys. Feature thresholds remain uncalibrated. The additional
`null_model_p_value` assumes independent fair null bits and is neither an
empirical false-positive rate nor a probability of system origin.
