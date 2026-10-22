# Data inventory and interpretation

All raw local experiments, including failed and historical runs, are retained
outside Git under `outputs/` or the documented historical archive. Model
weights, identities, SQLite records, local logs and raw generated texts
are not published by the historical contributions described below. The explicitly
requested [2026-10-21 B-group corpus](four-group-b-20261021.md) is a separate,
scoped exception: it publishes 18 raw TXT outputs and frozen reproduction code,
with generation metadata and token IDs, but no private keys or model weights.

## Committed evidence

`docs/research/evidence/` contains four metadata JSON files and four numerical
sample JSONL files. They were exported from complete runs only, after checking
source sample/metadata SM3 fingerprints against their saved evaluations.

| Evidence prefix | Model / protocol | Records | Calibration / evaluation prompts |
| --- | --- | ---: | --- |
| `qwen35-tournament` | 9B tournament comparison | 80 | 20 / 20 |
| `qwen35-league` | 9B league comparison | 80 | 20 / 20 |
| `hybrid-pilot-tournament` | 9B small hybrid control | 24 | 6 / 6 |
| `hybrid-pilot-hybrid` | 9B fixed 80:20 hybrid | 24 | 6 / 6 |

This historical evidence directory has **208 numerical records**, not 208 independent prompts. Each prompt
has plain/marked responses. The first comparison has 40 identical plain
responses across mechanisms; the small pilot has 12. The earlier 80-output
tournament repetition was not exported again because its texts matched the
later tournament run exactly. Do not pool these repeated controls to inflate
sample size.

Each evidence metadata file records model ID/revision/loading, sampling,
tokenizer and prompt fingerprints, original run filenames, original input
fingerprints, generation-code fingerprints, threshold and the exported
JSONL fingerprint. Model paths and personal runtime paths are omitted.

Each sample row contains:

- Prompt ID/family/split, mode, length, generation/detection/publication times.
- Correct-key and wrong-key score summaries, effective tokens, status.
- Prefix scores, seeded 10% character-deletion score, deletion count.
- Token roundtrip diagnostic and recorded crypto-check booleans.

It contains no generated text, token sequence, signed proof, secret key,
decrypted prompt or private database. A reviewer can recount rates and
uncertainty from these scores **without a GPU or keys**:

```powershell
python scripts/check_research_evidence.py
```

This is numerical reproducibility, not independent reconstruction of keyed
scores. To independently rerun generation, teammates create their own private
identity and execute the pinned code/model protocol; new keys produce new text
and new thresholds. Historical raw data and the original matching identity
remain local and must not be committed. Signature verification of an exchanged
public text/proof needs an independently trusted issuer public key.

## Results that can be cited

Each threshold is the maximum of that profile's calibration plain scores;
positive means strictly greater. All rates below use evaluation samples only.

| Run | Original detection | Plain false positives | Deletion detection | Wrong-key positives |
| --- | --- | --- | --- | --- |
| Main tournament | 20/20 | 0/20 | 14/20 | 1/20 |
| Main league | 15/20 | 0/20 | 5/20 | 0/20 |
| Pilot tournament | 6/6 | 2/6 | 6/6 | 4/6 |
| Pilot hybrid | 6/6 | 4/6 | 6/6 | 4/6 |

All four runs record successful original authentication, modification
detection, forged metadata rejection and encrypted-prompt recovery for every
sample, and valid audit summaries. These are saved software checks.

The two experiments use different prompts and calibration sizes. Their rates
must not be treated as a controlled before/after improvement. The hybrid's
80:20 weight and heuristic weighted detector have no demonstrated superiority.
The low thresholds in the small pilot yield high detection and high false
positives together; never present detection alone. The completed 140-output
confirmation with 60 calibration negatives and 20 held-out prompts is exported
separately in `confirmation-20261020/`; see
[its results and schema](confirmation-results-20261020.md). It contains 80 shared
plain responses and three sets of 20 marked responses, not three independent
negative sets. Across both evidence directories there are 348 generated-response
records; that total is not a count of independent prompts.

The main 9B outputs are approximately 300–400 Chinese characters. A 512-token
cap is not evidence that each sample is 512 tokens long. Per-profile timing
includes decoding and processor work; sequential laptop timing is not an
isolated algorithm-speed comparison. Prefix tests reuse full-text thresholds.
No human blind quality study or general paraphrase benchmark is complete.
Zero positives among 20 negatives does not substantiate a population FPR of 1%.

## Full local run schema

| File | Contents / role |
| --- | --- |
| `metadata.json` | Model/config/library/source/prompt/tokenizer fingerprints; local device details |
| `samples.jsonl` | One completed response per line, raw IDs/text, evidence, attack text, timing and verification |
| `summary.json` | Planned/attempted/completed/failed, crypto totals, audit status |
| `evaluation.json` | Frozen threshold, split metrics, missing rows, uncertainty, input fingerprints |
| `*.txt`, `*.proof.json`, `issuer-public.pem` | Exact body and public signature artifacts |
| Confirmation `plan.json`, `calibration.json` | Frozen 140-output protocol and pre-marked-generation calibration |

Public prompt manifests are in `backend/examples/`. Family separation and
prompt hashes must be checked before scoring. Human-readable IDs are keys for
joining prompt manifests to rows; never join different runs by row position.
Failure rows and incomplete output folders remain useful debugging evidence
and should not be silently removed or counted as successful generations.

The exporter is an explicit projection:
`scripts/export_research_evidence.py --source-outputs LOCAL_OUTPUTS --output NEW_DIRECTORY`.
It selects the four named completed runs and refuses overwrite. For future
results, review the run protocol and projection before extending the exporter.
