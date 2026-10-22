# A/C robustness matrix — result summary

Run date: 2026-10-22. Corpus: 36 DeepSeek plain articles (group A), lexical
watermark applied in-run (group C). Attack matrix: nine conditions (delete /
wording / centered excerpt at 10% / 30% / 50%). One detector (lexical
postprocessing); decision mode `reference` (uncalibrated reference posterior
> 0.5).

## Provenance

| Field | Value |
| --- | --- |
| Runner | `experiments/watermark_txt_batch.py` (`txt-watermark-experiment-v1`) |
| Protocol | `txt-study-edits-v1` |
| Configuration | `experiments/config/matrix-a-c.json` |
| Policy id | `a9adae66a501fbf1e386452a9e80744c1f306424098f5911e8a49c0bc85141c8` |
| Watermark key tag | `34d0608b12d45830d6e6bd927f8549d841f62cb3508432f0740a330b00f9f17b` |
| Reference profile id | `83eb5bdc58cfae61c598a80f129f71bc0edb2b795c62776dfa7fb0d34584e112` |
| Algorithm | `lexical-feature-independent-hmac-sm3-v2-window16` |
| Reviewer / model | `model-fluency` via `deepseek-chat` (returned `deepseek-flash`) |
| Seed / alpha / prior / min evidence | 42 / 0.05 / 0.5 / 20 |
| Environment | Python 3.13.10, macOS-26.5.2-arm64 |

The frozen manifest with per-file code digests (`code_sm3`) and the exact
configuration is `../runs/a-c-matrix-v1/manifest.json`.

## Headline results

All 720 planned text states completed; 0 failed articles. FPR is on the 36 group
A clean versions; TPR is end-to-end over all 36 group C states per condition.

| Condition | A false positives | C detected | C TPR | AUROC vs A |
| --- | --- | --- | --- | --- |
| clean | 0/36 | 36/36 | 100.00% | 1.000 |
| delete-10 | 0/36 | 36/36 | 100.00% | 1.000 |
| delete-30 | 0/36 | 36/36 | 100.00% | 1.000 |
| delete-50 | 0/36 | 36/36 | 100.00% | 1.000 |
| excerpt-10 | 0/36 | 36/36 | 100.00% | 1.000 |
| excerpt-30 | 0/36 | 36/36 | 100.00% | 1.000 |
| excerpt-50 | 0/36 | 35/36 | 97.22% | 0.999 |
| wording-10 | 0/36 | 36/36 | 100.00% | 1.000 |
| wording-30 | 0/36 | 36/36 | 100.00% | 1.000 |
| wording-50 | 0/36 | 36/36 | 100.00% | 1.000 |

- Only miss: `ED01-S` under `excerpt-50` (retains ~47% of sentences; posterior
  9.3%, below the 0.5 threshold).
- Largest group A posterior across all conditions: 17.2%. Largest detected-C
  posterior floor: 61.0%. The reference posterior is model-conditional and not
  empirically calibrated, so these margins are not a 5% false-positive guarantee.

## Attack and embedding effectiveness

- Embedding: 3678 accepted substitutions of 6166 proposed; reviewer accepted
  3744/6165 candidates; 21 skipped on "canonical anchor changed".
- Local wording attack: 684 accepted patches, 1088 `invalid_patch`, 64
  `valid_noop` across 72 article-bodies. One body (`ED02-S`) ended with zero
  effective wording edits.
- 211 of 720 rows are `partial_failure` (at least one failed wording position in
  that cell); every state still produced a decision, so no planned denominator is
  missing.

## API usage

- 8893 successful requests, 3 error attempts (1 transient `URLError`), 0 missing
  usage records, 0 failed articles.
- Tokens: 3,160,699 prompt (1,506,532 cached), 222,013 completion, 3,382,712 total.
- Wording attack wall time: 2367 s. No unit prices supplied, so cost is not
  estimated.

## Files

Tracked summary (this directory): `report.md`, `metrics.csv`, `metrics.json`
(full per-stratum distributions and cluster intervals), `paired_comparisons.csv`,
`execution_plan.json`.

Full raw run (git-ignored, on disk): `../runs/a-c-matrix-v1/` — per-state
`detections.jsonl` / `results.csv`, per-article `documents/*/{A,C}/` texts and
plans, anonymous `human_review/`, and every `api_calls/` request/response.

## Limitations

- The reference posterior is not calibrated against an independent ordinary-text
  set; report rates as reference-conditional, not fixed-FPR operating points.
- The corpus is a single generator (DeepSeek) and 36 tasks; per theme/length
  cells have two samples, so subgroup numbers are exploratory.
- The local wording attack is weaker than intended: ~59% of requested positions
  returned an invalid patch and were dropped, so wording robustness is measured
  against the accepted edits only.
- Text quality, factual fidelity, and semantic preservation still require the
  blind human review exported in `human_review_template.csv`.
