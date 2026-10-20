# Deterministic watermark robustness experiments

This workflow freezes the implementation, generated articles, watermarked texts,
and detector settings before running attacks. It uses the standard library and
makes no API calls. This experiment does not change embedding or detection logic.

For edits resembling human proofreading and local wording changes, see the
[bounded natural-edit evaluation](natural-edit-evaluation.md). Its prompts forbid
major rewriting and its runner enforces local edit budgets before reporting.

## Freeze a clean baseline

Run from the repository root after generating the batches described in
[cryptography-corpus.md](cryptography-corpus.md):

```bash
python3 scripts/watermark_robustness.py baseline \
  --input-corpus \
    outputs/cryptography-length-standard-v1/corpus.jsonl \
    outputs/cryptography-length-extended-v1/corpus.jsonl \
    outputs/cryptography-length-long-v1/corpus.jsonl \
  --output-dir outputs/robustness-v1/baseline
```

Defaults are `feature-channels`, `threshold=0.8`, `min_evidence=20`, and the public
experiment key `bytes(range(32))`. This key is for reproducibility only. To use a
private 32-byte key, pass `--key-file` at both stages; only its SM3 fingerprint
is recorded. The key itself is not copied.

The baseline directory contains:

- `baseline.jsonl`: source metadata, both texts, embedding edits, and complete
  aggregate and channel detection results.
- `samples/`: readable original and watermarked text files.
- `sources/`: each corpus and its available plan, manifest, and prompt copies.
- `code_snapshot/`: the backend application and experiment scripts used.
- `manifest.json`: source/code SM3 digests, baseline digest, Git revision,
  Python version, UTC creation time, key fingerprint, and settings.
- `summary.json`: clean detection and abstention metrics.

Article IDs receive a batch-index prefix to avoid collisions between profiles.
Character counts use Python `len`, including whitespace and punctuation. Existing
output directories are refused. Use a new path, such as `outputs/robustness-v2`,
for another experiment. Outputs are git-ignored and remain local. The saved SM3
digests detect accidental changes; they are not authenticated notarization.

## Independent attack scripts

Each script accepts `--input`, `--output-dir`, and `--seed`. For example:

```bash
python3 scripts/attacks/delete_sentences.py \
  --input outputs/robustness-v1/baseline/samples/02--crypto-04.watermarked.txt \
  --output-dir outputs/robustness-single-delete-v1 \
  --seed 42
```

Standalone attacks save the source, each variant, operation metadata in
`variants.jsonl`, and a manifest. The runner below adds paired detection.

| Script under `scripts/attacks/` | Configurations |
| --- | --- |
| `replace.py` | Flip 10%, 30%, 60% of public carrier-alternative matches; separately substitute 10%, 30%, 60% of general-context dictionary matches |
| `delete_sentences.py` | Randomly delete about 10%, 20%, 35% of complete sentence chunks; retain at least one content chunk |
| `layout.py` | Collapse whitespace; put each sentence on a line; add punctuation spaces; hard wrap at 40 characters |
| `punctuation.py` | Convert Chinese punctuation to ASCII; delete 30% or 60% of commas, colons, and list separators |
| `reorder.py` | Shuffle about 35%, 60%, 100% of sentence chunks within each paragraph |
| `insert.py` | Insert a fixed neutral sentence after every 4, 2, or 1 chunks |

There are 22 configurations. Replacement fractions refer to dictionary matches,
not all words in the article. Public carrier replacement is a stronger attack
using the public lexicon; it never receives a key or keyed targets. General
replacements use a separate dictionary to exercise context sensitivity.

Sentence splitting recognizes semicolons and newlines as well as sentence-ending
punctuation. Punctuation deletion preserves full stops. Hard wrapping can split
words and sentences. Reordering skips paragraphs with fewer than three chunks.
Insertion adds sentences without intended carrier terms; it is not a test of
carrier-rich unrelated-text dilution.

Fractions are rounded, with at least one eligible match changed when possible.
No-match inputs may produce no-op attacks; actual operation counts are retained.
Severity labels are meaningful within a type, not comparable across types.
Heuristic replacement, deletion, and reordering can alter naturalness or meaning;
no semantic-quality review is performed.

## Evaluate the attacks

```bash
python3 scripts/watermark_robustness.py evaluate \
  --baseline-dir outputs/robustness-v1/baseline \
  --output-dir outputs/robustness-v1/evaluation \
  --seed 42 --trials 3
```

The runner imports each attack script's `generate_variants` function. Each attack
starts from the frozen clean text, without chaining. Both original and watermarked
sides are attacked and blindly detected. Seeds depend deterministically on master
seed, article ID, and trial. Paired texts use the same seed but operate on their
own content; operation counts are saved to expose any alignment differences.

The runner checks baseline digest, key fingerprint, exact code digests, and clean
detection results before attacking. Changed code is refused: replay using
`code_snapshot/scripts/watermark_robustness.py`, or freeze a new baseline into a
new directory. For future algorithm comparisons, reuse the frozen source corpora
and retain the same attack seeds and explicit detector settings.

Thirty articles, 22 configurations, and three trials produce 1,980 paired outcomes
and 3,960 attacked text files. Deterministic layout and insertion variants repeat
across trials; these are not independent new articles.

| Evaluation file | Contents |
| --- | --- |
| `report.md` | Clean baseline by length profile and a table of all exact attacks |
| `summary.json`, `summary.csv` | Overall, family, family/severity, exact-attack, profile, and profile/attack aggregates |
| `article_results.csv` | Per-article decisions, evidence, hit rates, p-values, and calibration flags |
| `attack_results.jsonl` | Complete scores, channel results, operations, seeds, text digests, lengths, and clean comparison fields |
| `texts/` | All attacked original and watermarked texts, separated by attack and trial |
| `manifest.json` | Baseline/code/result digests, settings, seed, and trial count |

## Metric interpretation

- **Detection rate:** supported watermarked outcomes / all watermarked outcomes.
  Insufficient-evidence outcomes remain in the denominator.
- **False-positive rate:** supported original outcomes / all original outcomes.
- **Abstention rate:** insufficient-evidence outcomes / all corresponding outcomes.
- **Conditional survival:** supported attacked outcomes with a clean-supported
  counterpart / all attacked outcomes with a clean-supported counterpart. It is
  `null` when there are no clean positives. Counts and distinct clean-positive
  article counts are included.
- **Mean hit rate:** mean of per-article hits/evidence, excluding zero-evidence
  results. This is an uncalibrated score, not source probability or detection rate.
- **Mean evidence:** mean deduplicated count, including zero-evidence results.
- **Evidence retention:** mean attacked/clean count ratio, excluding clean texts
  with no evidence. New contexts can make this exceed 100%.
- **Hit-rate change:** mean attacked minus clean hit rate when both exist.

Individual fair-bit null-model p-values and channel results are retained. Their
assumptions are not empirically calibrated; mean p-values are descriptive only.
This small lexicon-development corpus and one fixed key do not establish a
deployment false-positive rate or performance on general-domain texts.

## Initial experiment: robustness-v1

All 30 clean watermarked articles had a hit rate of 100%, but only 5/30 were
supported: 0/10 standard, 3/10 extended, 2/10 long. The other 25 abstained because
they had fewer than 20 independent evidence items. No clean original was supported.

| Attack | Conditional survival | Mean attacked hit rate | Main observation |
| --- | ---: | ---: | --- |
| Whitespace collapse, sentence-boundary newlines, punctuation spaces, ASCII punctuation | 100% | 100% | Stable under these format changes |
| Sentence reordering; neutral whole-sentence insertion | 100% | 100% | Complete sentence contexts survive |
| Delete 10% / 20% / 35% of sentences | 53.3% / 33.3% / 6.7% | 100% at all levels | Matching evidence remains, but counts fall below the floor |
| Replace 10% / 30% / 60% of carrier matches | 100% / 0% / 0% | 89.4% / 68.7% / 41.5% | Direct replacement flips encoded choices |
| Replace 10% / 30% / 60% of general-context matches | 100% / 86.7% / 86.7% | 99.6% / 96.9% / 94.3% | Some nearby context edits alter targets |
| Hard wrap at 40 characters | 0% | 69.3% | Newline creates a detector sentence boundary |
| Delete 30% / 60% of selected punctuation | 60% / 13.3% | 80.2% / 67.2% | Punctuation participates in keyed local context |

None of the 1,980 attacked original outcomes were supported. Conditional survival
uses only five distinct clean-positive articles, three trials each per attack.
Use these results to prioritize implementation work, not as broad accuracy claims.

The next priorities are newline/punctuation handling, increasing the clean
evidence margin before deletion, and then redundancy against carrier replacement.
Keep this baseline intact when changing the detector.
