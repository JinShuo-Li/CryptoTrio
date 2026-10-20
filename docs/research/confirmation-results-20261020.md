# Completed three-profile confirmation: 2026-10-20

The local Qwen3.5-9B confirmation completed all **140 planned responses**:
80 shared plain controls (60 calibration, 20 evaluation), plus 20 marked
evaluation responses for each mechanism. The held-out topic families differ
from calibration families. This is 80 distinct prompts, not 140 independent
prompts; the three detectors reuse the same 20 plain evaluation responses.

Source run: `outputs/confirmation-20261020-171236-198`. No generation was
started to prepare this publication. The original frozen checkout and all raw
results remain local. Source validation and metric recalculation matched the
saved `confirmation.json` exactly, including successful recorded crypto/audit
checks for every response. Signatures were not independently reverified here.

## Held-out results

| Metric | Tournament | Five-round league comparator | Fixed 80:20 hybrid |
| --- | ---: | ---: | ---: |
| Original marked detection | 20/20 | 15/20 | 20/20 |
| Plain false positives | 1/20 | 0/20 | 0/20 |
| Detection after seeded 10% character deletion | 10/20 | 5/20 | 9/20 |
| Wrong-key positives | 0/20 | 1/20 | 1/20 |
| Score AUC | 1.0000 | 0.9925 | 1.0000 |
| Frozen threshold | 0.5116743472 | 0.5344398340 | 0.5126417704 |
| Detection median | 2.21 ms | 2.03 ms | 5.37 ms |
| Signed publication median | 104.12 ms | 101.82 ms | 98.49 ms |

Each threshold is the maximum of that detector's 60 calibration plain scores;
the decision uses strict greater-than. Hybrid retains the tournament's original
detection count with one fewer plain false positive, but detects one fewer
deleted response. These differences do not establish statistical or overall
superiority. The league comparator again has lower original/deletion detection
at the recorded thresholds. Mechanisms have unequal bit and compute budgets.

The earlier hybrid pilot's 4/6 false positives remains recorded. This new
0/20 result uses different prompts and a larger calibration set; their effects
are confounded, and it is not a controlled estimate of a calibration-size gain.
Zero positives in 20 negatives still has a Wilson 95% upper bound of about
16.1%. A 20/20 detection interval is approximately 83.9%-100%. Grouped topics,
one embedding key and one seed further limit generalization. No human-written
or other-model negative corpus, blind quality study or paraphrase attack was
included. Wrong-key probes use one different random key per run.

AUC 1.0 can coexist with a false positive: test positive/negative ranking is
distinct from a decision at the independently frozen calibration threshold.

## Published data and recount

`confirmation-20261020/` contains `bundle.json` plus four `*.samples.jsonl`
files with 80/20/20/20 generated-response records. The plain file stores all
three profile-specific detections in `profile_detections`; it does not duplicate
the generated controls. Marked files contain matching profile scores, wrong-key
and deletion evidence. Common fields include ID/family/split/mode, lengths,
timings, generation token **count**, and recorded crypto booleans. Neither raw
token sequences nor text, keys, proof envelopes or local private paths are
published. The bundle includes model/sampling/tokenizer provenance, original
input fingerprints, export hashes, thresholds, results with Wilson intervals,
and throughput totals. It records numerical evidence, not independent keyed
score reproduction or commercial-crypto certification.

Run from the repository root; standard-library Python is sufficient:

```powershell
python scripts/check_research_evidence.py
# Only this confirmation:
python scripts/confirmation_evidence.py check
```

The checker verifies sample hashes, counts, paired IDs, profiles, calibration
maxima, throughput and all published result fields against numerical rows.
It never loads a model, tokenizer or keys. To export again from the unchanged
original checkout, choose a new directory:

```powershell
python scripts/confirmation_evidence.py export --source-root PATH_TO_ORIGINAL_CHECKOUT --output NEW_DIRECTORY
```

The exporter checks the original checkout against its frozen plan and refuses
overwrite. Packaging fixes in the handoff checkout need not match that original
checkout; generation fingerprints are retained rather than rewritten.

## Observed generation throughput

| Stage | Responses | Generated tokens | Generation wall seconds | Aggregate token/s | Response median seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 80 | 18,283 | 4,987.27 | 3.666 | 62.24 |
| Tournament | 20 | 4,429 | 1,225.79 | 3.613 | 61.41 |
| League | 20 | 4,593 | 1,290.58 | 3.559 | 63.39 |
| Hybrid | 20 | 4,666 | 1,287.33 | 3.625 | 62.63 |

Throughput is total saved generated token count (including generated special
tokens) divided by total `generate` wall time. Timing synchronizes CUDA and
includes prefill/decoding/processors, but excludes model loading, later
text detection and publication. It is not isolated steady-state decoding or
Chinese characters/s. The 512-token setting is a cap, not actual output length.

The recorded runtime is RTX 5060 Laptop CUDA, NF4 double quantization with
BF16 compute. The frozen loader places decoder layers, normalization and output
head on CUDA, with embeddings on CPU. Logs report missing `causal_conv1d` and
`flash-linear-attention` optimized kernels and fallback to reference PyTorch
implementations. Fallback does not mean the entire model ran on CPU. Offload,
quantization execution, Python HMAC and synchronization are possible overheads;
no profiler or utilization trace was recorded to assign their proportions.
Plain generation is similarly slow, so this is not evidence that hybrid alone
causes the low throughput. Comparing a teammate's CPU tokens/s requires matching
model, quantization, backend, input/output lengths and timing definition.

Sequential laptop runs and unequal outputs do not establish a watermark speed
overhead or algorithm-speed ranking. Optimize in a separate environment and
preserve the current experiment; any future inference backend must retain
custom probability processing and be validated before reusing these claims.
