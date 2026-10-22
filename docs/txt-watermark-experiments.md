# Folder-based watermark experiments

Run `experiments/watermark_txt_batch.py` from the repository root. It recursively
reads UTF-8 `.txt` files (including `.TXT`), preserves their exact bytes, embeds
the existing independent lexical watermark, evaluates the original and marked
versions, and exports the robustness matrix and study metrics. It does not
generate articles or load Qwen model weights.

The runner, the frozen A/C corpus, and a config-driven matrix wrapper live under
`experiments/`. Use `experiments/run_matrix.py plan|run|report` to drive the
matrix from `experiments/config/matrix-a-c.json`; the raw runner commands below
remain the reference for calibration, B/D, and optional detectors. See
[experiments/README.md](../experiments/README.md).

## Scope and groups

| Input declaration | Imported group | Postprocessed group |
| --- | --- | --- |
| `--input-group plain` (default) | A: no watermark treatment | C: lexical watermark |
| `--input-group generation` | B: generation watermark | D: generation plus lexical watermark |

The declaration is experimental ground truth supplied by the operator. Passing
`generation` does not insert a generation watermark into an existing TXT.
For 36 inputs and `--attacks full`, one run creates 72 clean versions and 648
edited versions: **720 text states**. Merging matching A/C and B/D runs gives
the study's 144 clean versions plus 1,296 edited versions: **1,440 states**.
Both active detectors score every completed state.

Plain DeepSeek articles can test the lexical layer. They are a different-model
baseline from unmarked Qwen articles; report this difference explicitly when
comparing them with Qwen-watermarked articles.

## Run the current 36-article corpus

First freeze a plan without making API calls:

```bash
python3 experiments/watermark_txt_batch.py plan \
  --input-dir outputs/deepseek-study-plain-v1/articles \
  --metadata-file outputs/deepseek-study-plain-v1/index.csv \
  --output-dir outputs/txt-watermark-study-plan-v2 \
  --key-file outputs/cilin-reference-v1/public-experiment.key \
  --lexicon-file outputs/cilin-broad-v1/broad.lexicon.json \
  --reference-file outputs/cilin-reference-v1/reference-profile.json
```

Change `plan` to `run`, retaining the remaining arguments, to execute it.
This calls DeepSeek for permissive sentence-position fluency review and local
wording attacks. The script reads `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, and
`DEEPSEEK_BASE_URL` from the environment or the ignored `.env` file. Explicit
`--model`, `--base-url`, and `--env-file` override their defaults. Keys and
authorization headers are never written to the output.

The named public watermark key is **only an experiment key**. It is needed to
match the existing reference profile; do not use it for protected production
content. The broad lexicon and reference are generated local artifacts, not
bundled dependencies. Supply equivalent files if they are absent in another
checkout. Key, lexicon version, algorithm, and review policy must all match.

The existing reference profile enables a model-conditional posterior and a
declared posterior-above-50% decision. It does **not** establish a fixed 5%
false-positive operating point. Use independent calibration below for the
preregistered main result. Choose calibration and detector arguments before
the initial plan; changing them requires a new output directory.

`execution_plan.json` reports state counts and the upper bound on wording
requests. For the current corpus the plan has 720 states and at most 3,672
wording requests, plus one review request per proposed lexical substitution
that is not cached. A plan does not predict token cost or runtime.

## Independent calibration and two-detector comparison

For the study's primary decision, add `--calibration-dir [ordinary-text-dir]`
to both `plan` and `run`. Use independent, clean ordinary texts matching the
baseline generator and length distribution; the protocol recommends 108.
These must not be the 36 test articles, their other lengths, or their edited
derivatives. Exact duplicates, shared test digests, and inferred shared task
families are rejected. This mechanical check cannot detect every paraphrase
or shared prompt: the operator must keep task sets separate.

To enable the generation-time detector as well, add:

```text
--gm-model [local-Qwen-tokenizer-directory]
--gm-key-file [actual-generation-watermark-key-file]
--gm-profile hybrid
```

The optional research environment must provide Transformers, PyTorch, and its
existing cryptography dependencies. The tokenizer loads locally; the script
does not download models. The key/profile/tokenizer must match generation.
If generation derived a subkey from a master key, pass that actual subkey.
`hybrid`, `tournament`, and `league` are supported. Hybrid scores are calibrated
as continuous scores; they are not treated as ordinary binomial counts.
Tokenizer configuration digests are recorded for reproducibility.

Both the A/C and B/D runs must enable the same two detectors, calibration set,
lexicon, key, review policy, reference, attack mode, and seed. For the B/D run,
use its TXT directory and metadata, a separate output directory, and
`--input-group generation`. Reuse the original task IDs (for example
`DL01-S`) so comparisons can be paired. Metadata digests must describe the
actual B texts, not the A texts.

Merge without repeating any API requests:

```bash
python3 experiments/watermark_txt_batch.py report \
  --runs [A-C-run-directory] [B-D-run-directory] \
  --output-dir outputs/four-group-txt-report-v1
```

Mismatched policies/code versions and duplicate task/group/condition IDs are
rejected. Without A, AUROC against A and false-positive summaries remain
unavailable until the matching A/C results are included.

## Scores and decision rules

The score is the reference log Bayes factor when `--reference-file` is
available, or the existing lexical z-score otherwise. Generation uses its
existing `mean_g`. Calibration is frozen on ordinary clean texts and reused
unchanged under attacks.

For each layer, with `m` calibration articles:

```text
p_j = (1 + number of ordinary calibration scores >= test score) / (m + 1)
C_j = 100 * (1 - p_j)
```

An evidence-insufficient test receives `p_j=1`. Insufficient calibration scores
are assigned a fixed low score, and remain in the calibration denominator.
With two active detectors:

```text
p_any = min(1, 2 * min(p_generation, p_post))
C_any = 100 * (1 - p_any)
detected = p_any <= alpha       # alpha defaults to 0.05
```

The dual intersection table uses `alpha/2` for each layer. Separate single-layer
rates at `alpha` are also exported and explicitly named. With only the lexical
detector, `p_any=p_post`; this is a single-layer experiment.

`C_any`, `C_G`, and `C_P` are **evidence percentages, not probabilities that
an article is watermarked**. The reference Beta-binomial posterior is separately
exported as `post_probability_percent`, with `probability_calibrated=false` and
the supplied prior (default 0.5). Its Brier score/reliability bins describe the
postprocessing label (C/D versus A/B), not an any-watermark label. A joint
posterior is not fitted or fabricated. No decision uses an 80% lexical hit-rate
cutoff.

Three modes are explicit:

| Inputs | Primary decision | Evidence percentage | Conditional posterior |
| --- | --- | --- | --- |
| Independent calibration | Empirical `p_any <= alpha` | Available | Only with a reference profile |
| Reference profile only | Sufficient evidence and posterior > 0.5 | Unavailable | Available, uncalibrated |
| Neither | No binary decision or claimed TPR/FPR | Unavailable | Unavailable |

Finite calibration gives discrete percentages; the smallest single-layer
p-value is `1/(m+1)`. A nominal alpha is not a guarantee that the measured FPR
equals alpha, especially across generators or after editing.

## Editing matrix and actual modification counts

Default `--attacks full` applies the following nine conditions to each clean
version. Every tier starts from that version, not from a previously edited tier.

| Method | Light | Medium | Heavy |
| --- | --- | --- | --- |
| Whole-sentence deletion | Delete approximately 10% | 30% | 50% |
| Local wording | Attempt one edit in 10% of sentences | 30% | 50% |
| Centered contiguous excerpt | Keep approximately 90% | 70% | 50% |

Sentence boundaries use Chinese full stops and question/exclamation marks,
preserving closing quotes, decimals, whitespace, and exact original bytes.
Deletion retains at least one sentence. Counts use nearest-integer rounding
for deletion/wording (at least one attempted sentence) and ceiling for excerpt
retention. Tiny texts therefore cannot attain every nominal percentage.

A task-specific seed fixes nested sentence sets. A/C or B/D share indices;
matching task IDs across runs also share the plan. Deletion and wording have
independent seeded orders. Excerpts are nested centered windows. All plans are
saved before the attack requests.

For wording, only the heavy set requests edits. Each request contains one
fixed sentence ID; the response has exactly one local `start/end/source/target`
patch or `edit:null`. Unicode offsets disambiguate repeated words. Each span
is at most 12 characters and 20% of the sentence. Boundaries, recognized
numbers/units/identifiers, and common negation/obligation phrases are protected.
There are at most two attempts per position. Accepted patches are reused in
lighter subsets; failed positions are never replaced with easier sentences.
These checks do not prove preservation of names, causal relations, or meaning.

`actual_sentence_rate` counts successfully changed sentences divided by the
clean version's sentence count; for excerpts it is the removed sentence share.
`character_edit_rate` is exact Unicode Levenshtein distance divided by the
larger original/result length. `character_retention_rate` is result/original
length, including punctuation and whitespace, and can exceed one after insertions.
Embedding changes and attack changes are separately recorded.

`--attacks none` runs only clean baselines. `--attacks deterministic` runs
deletion/excerpt and leaves all wording cells explicitly `not_requested`.
`--reviewer mechanical --attacks none` performs no API calls, but is a different
review policy and cannot use the existing fluency-reviewed reference profile.

## Files and metrics

| Output | Contents |
| --- | --- |
| `manifest.json`, `execution_plan.json` | Frozen inputs/digests, policy, code versions, runtime environment, concurrency, state counts |
| `originals/` | Exact imported TXT copies with original relative paths |
| `documents/*/embedding.json` | Proposed/applied replacements, review decisions/errors, cache hits, time |
| `documents/*/attack_plan.json` | Fixed sentence indices for all severities |
| `documents/*/{A,B,C,D}/` | Clean/attacked TXT, wording responses and accepted patches, clean integrity proof |
| `api_calls/` | Exact requests, raw successful HTTP bodies, responses, returned model names, token usage, latency, sanitized errors |
| `results.csv`, `detections.jsonl` | Per-state raw scores, percentages, posterior, evidence counts, modifications, verdict/status, timing |
| `metrics.csv`, `metrics.json` | Overall/theme/length detection rates, FPR, AUROC, score distributions, robustness loss, evidence insufficiency, costs |
| `paired_comparisons.csv` | B-A, C-A, D-B, D-C changes and paired cluster intervals; generation-score change after postprocessing |
| `report.md` | Readable experiment summary and limitations |
| `human_review_template.csv`, `human_review/texts/` | Anonymous clean texts and two-rater quality/pair assessment forms |
| `human_review_master.csv` | Organizer-only mapping; never distribute to blind raters |

TPR uses all planned positive articles, including insufficient evidence and
technical failures. Completed-decision and sufficient-evidence TPR, effective
attack TPR, no-op counts, missing decisions, and failures are separately reported.
Missing A decisions are excluded from observed FPR and produce explicit
best/worst missing-data bounds. AUROC uses completed scores; no score is invented
for a missing text. Cluster bootstrap uses title families, with 2,000 repetitions
by default, instead of treating lengths/attacks as independent articles.

Rates are fractions in machine-readable files; confidence/posterior fields ending
in `_percent` and fields ending in `_percentage_points` are already percentages.
The paired `positive_rate_delta_cluster_interval_95` is in fraction units.
Score distributions include count, mean, median, and quartiles. Raw rows remain
available for plotting. Candidate occurrences per 1,000 Han characters measure
carrier coverage, separately from detection rate.

Generation time/tokens cannot be recovered from imported TXT and stay missing.
API token totals and review cache hits are recorded. To estimate cost, supply
`--input-price-per-million`, `--output-price-per-million`, and optionally
`--cached-input-price-per-million` to `run` or `report`, all in the same currency.
No prices are hard-coded; missing usage makes total estimated cost unavailable.
API latency on a cache reuse describes the saved request, not a new paid call.

## Human quality and numerical accuracy

Before looking at scores, the exporter selects one task per theme/length,
alternating the two title IDs. A complete four-group study produces 72 anonymous
clean texts, each rated twice, plus 36 A/C or B/D pairs rated twice. Forms contain
no group or detection score. Give raters only anonymous texts and their forms;
retain the master mapping privately. `kind=text` rows request fluency, coherence,
and task fit (1–5). `kind=pair` rows show original then modified text and request
semantic change (0–2) and severe errors (0/1). Keep same-task samples apart when
distributing batches, and do not discuss the master mapping with raters.

Combine completed forms into one CSV and summarize:

```bash
python3 experiments/watermark_txt_batch.py report \
  --runs [A-C-run-directory] [B-D-run-directory] \
  --output-dir outputs/four-group-txt-report-v1 \
  --human-review-file [completed-ratings.csv]
```

Blank ratings remain missing. Summaries include distributions/histograms, paired
quality changes, absolute inter-rater differences, and severe-error document
counts. Numerical-token preservation is only a mechanical diagnostic: deletion
can legitimately remove numbers, and matching tokens cannot prove correct
number-to-object association. Human review and the protocol's two numerical
articles remain necessary. Place supplementary articles in a separate run so
their different task design is not silently pooled with the main 36 tasks.

## Optional SM2 signatures and SM4 encryption

Every clean text gets an SM3/HMAC-SM3 audit sidecar binding input/output digests,
detection evidence, and policy. Add `--sm2-private-key [raw-32-byte-SM2-key]` for
publicly verifiable SM2 signatures. This uses the existing raw-key SM2 module;
it does not accept a PEM identity. Keep the expected issuer's public key
separately trusted. A self-contained signature alone does not establish identity.

Add both `--sm4-key-file [raw-16-byte-SM4-key]` and
`--sm4-mac-key-file [independent-raw-32-byte-MAC-key]` for SM4-CBC/HMAC-SM3
authenticated clean-text envelopes. This requires the project's optional
`gm` dependency (`cryptography`); no dependency is installed automatically.
Clean encryption/decryption is checked immediately; signature/encryption counts
and crypto time are reported. Keys are never included in output artifacts.

Watermarking and encryption are separate operations. Detection uses plaintext;
encrypted envelopes are additional artifacts. Edited text is not re-signed:
`original_signature_body_match` compares it to the original clean signed body.
The pipeline does not claim that a robust watermark makes an edited digital
signature valid. Resume verifies the HMAC when the watermark key is available;
`report` verifies hashes and any SM2 signature, but cannot authenticate an
unsigned HMAC sidecar without its secret key. Reports are evaluation artifacts,
not a replacement for the existing fusion passport/trust API.

## Resume and validation

Repeat the same `run` command after interruption. Finished articles are reused,
and model responses/review decisions are cached. Changed input, policy, lexicon,
reference, tokenizer configuration, or core source files cannot reuse a frozen
run: choose a new output directory. Completed no-ops or failed attack positions
remain part of the recorded result; rerunning does not silently select new edits
or retry them until detection looks better. Inspect `execution_status`, review
errors, and no-effective-embedding flags before treating a run as complete.

Input TXT files must be nonempty UTF-8, at most 20,000 Unicode characters each,
and cannot be symlinks. Output must be outside the input/calibration trees.
Metadata accepts the corpus `index.csv` or JSONL and checks provided SM3 hashes.
Stable task IDs are essential for four-group pairing; folder structure alone
cannot recover the original generation settings.

Tests (including mocked model requests, with no paid calls):

```bash
cd backend
python3 -m unittest discover -s tests -p test_txt_batch.py -v
python3 -m unittest discover -s tests -q
```
