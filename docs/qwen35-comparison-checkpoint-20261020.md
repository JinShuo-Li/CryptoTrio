# Qwen3.5-9B tournament and league checkpoint

## Main finding

The current tournament profile performs better than the current league
prototype on the recorded held-out Chinese prompts. This is a pilot result,
not proof that tournament mechanisms generally dominate league mechanisms.
Keep tournament as the baseline; no league accuracy improvement is established.

The user ran the original 80-output batch; an explicitly authorized scheduled
follow-up ran 160 outputs. Analysis here uses the follow-up only:
`outputs/manual-20261020-070119-165/{tournament,league}`.
Each profile has 40 prompts with plain/marked responses: 20 calibration
prompts and 20 evaluation prompts in disjoint topic families. Each profile's
threshold is the maximum calibration plain score; detection uses strict `>`.
This gives the same calibration protocol, not a proven population FPR target.

## Held-out results

| Metric | Tournament | League prototype |
| --- | ---: | ---: |
| Threshold | 0.5114695341 | 0.5225433526 |
| Original marked detection | 20/20 (100%) | 15/20 (75%) |
| Plain false positives | 0/20 | 0/20 |
| Original score AUC | 1.0000 | 0.9475 |
| Marked detection after 10% character deletion | 14/20 (70%) | 5/20 (25%) |
| Wrong-key positives on marked text | 1/20 | 0/20 |
| Marked 64-token prefix detection using full-response threshold | 19/20 | 13/20 |
| Plain 64-token prefix false positives using full-response threshold | 2/20 | 5/20 |
| Marked generation median | 46.95 s | 47.41 s |
| Detector median, CPU wall time | 1.43 ms | 0.96 ms |
| Signed publication median | 99.34 ms | 97.60 ms |

For original detection, the recorded Wilson 95% intervals are 83.9–100% and
53.1–88.8%. Zero false positives in 20 negatives still has a Wilson upper
bound of 16.1%; it does not establish a zero or 1% population FPR. Wrong-key
runs use different random wrong keys, so their rates are not a controlled
comparison of key resistance. Mean-g scores use different numbers of bits
and must not be compared directly across profiles.

The 64-token rows reuse full-response thresholds. They diagnose threshold
transfer problems; they are not separately calibrated short-text performance.
The deletion attack removes a seeded 10% random subset of characters. It is
not a synonym/paraphrase evaluation, and the edited texts are not guaranteed
to remain grammatical. No human blind study was performed.

## Topic differences after deletion

Each row contains four held-out marked texts per mechanism:

| Topic | Tournament detected | League detected |
| --- | ---: | ---: |
| Arts and reading | 3/4 | 0/4 |
| Food culture | 3/4 | 1/4 |
| Nature observation | 4/4 | 2/4 |
| Teamwork | 0/4 | 2/4 |
| Urban transport | 4/4 | 0/4 |

The teamwork exception is an exploratory clue, not an established advantage.
Use new held-out examples before making topic-specific claims.

## What was verified

- Both runs contain 80 complete distinct ID/mode records, no failures and no
  missing evaluation samples. Sample and metadata SM3 receipts match the
  recorded evaluation receipts.
- Each run records 80/80 authenticated originals, modified-body detections,
  forged-metadata rejections and encrypted-prompt recoveries. Audit summaries
  report valid chains. This analysis checks saved results and receipts; it
  does not rerun every SM2 verification or certify a commercial-crypto product.
- Model revision, quantization profile, seed, prompts, tokenizer and correct
  watermark key ID match between mechanisms. Plain texts match 40/40.
- The first and repeated tournament runs match in text 80/80. These repeats
  do not increase the effective sample size. The follow-up has 160 records
  but 120 unique text strings because 40 plain controls are shared.

## Limits of the implementation and comparison

The tournament applies 30 sequential binary layers. The league prototype is
one two-draw comparator using a five-round majority score, with ties worth
half a win. It is not a multi-candidate round-robin champion. Strength and bit
budgets differ; fewer bits can contribute to more variable detector scores,
but this batch does not isolate the cause of the performance difference.
Do not report this as an equal-budget algorithm comparison.

All texts ended before the 512-token cap. Visible response lengths range
171–269 tokens for tournament and 177–274 for league, with medians 201.5 and
204.5. This is roughly 300–400 Chinese characters, not a 512/1024-token
long-text study. Timing includes full decoding and processor overhead, not
isolated watermark runtime; laptop sequential runs do not establish speed
superiority.

All 160 records flag non-identical token roundtrips. Qwen3.5 can emit
`<|im_end|>`, a newline, then `<|endoftext|>`. The raw detector stops at the
first special token, while visible-text decoding retains the newline. This
explains observed trailing differences; token segmentation can differ too.
All 160 decoded raw bodies match their visible text after stripping trailing
whitespace, as checked with the downloaded tokenizer on CPU.
The reported table consistently uses re-tokenized visible-text scores.
Maximum absolute raw/visible score differences are 0.00660 and 0.01514.
Investigate completion-boundary handling before future batches and preserve
these historical results. Do not label the roundtrip flag as 160 generation
failures.

Spot checks show fluent Chinese but also unsupported details and instruction
violations: a marked campus notice invented a date despite a prompt asking
not to invent one; its plain counterpart also invented scheduling details.
No causal attribution to watermarking or quality equivalence is warranted.

## Recommended next work

1. Freeze this checkpoint. Treat the evaluation topics as exposed development
   material for further tuning; reserve a new final held-out set.
2. Fix response-boundary accounting, then calibrate thresholds by effective
   text length, with an explicit insufficient-evidence decision for short text.
3. Compare one-layer tournament against the five-round league comparator,
   then repeated league blocks against the existing 30-layer baseline.
   Define matched strength/quality constraints before experiments, use multiple
   seeds and watermark keys, and calibrate each profile independently.
4. Test cropped excerpts, local rewriting, character cleanup and copy/paste
   under frozen attack protocols; add human-authored and other-model negatives.
5. Conduct randomized human naturalness/quality review and finish the
   signed-publication, verification, query and audit interface.

Long model runs remain user-started. This checkpoint was produced only by
reading existing records and CPU analysis, with no new generation.
