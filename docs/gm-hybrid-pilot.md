# Fixed-probability hybrid pilot

Status: the user completed this exploratory pilot in
`outputs/manual-20261020-115247-119`. Original detection was 6/6 for both
profiles, with plain false positives 2/6 for tournament and 4/6 for hybrid.
No accuracy advantage is established. See the newer
[three-profile confirmation plan](gm-confirmation.md). The user selected hybrid
as the research design and direct CLI default; the chat still uses tournament.

## Mechanism

The profile is `hybrid-hmac-sm3-h4-m30-r5-a80-v1`. At each eligible generation
step, the existing temperature (0.8), top-k (40), and top-p (0.95) filters first
produce a probability vector `p`. Both branches independently receive this `p`:

```text
q_t = tournament_30_layers(p, tournament_HMAC_SM3_bits)
q_l = league_5_round_majority(p, league_HMAC_SM3_bits)
q_h = normalize(0.8 * q_t + 0.2 * q_l)
next_token ~ q_h
```

This is a mixture of two probability distributions, not a serial composition,
not a split between portions of the text, and not 80%/20% of the layer counts.
The ratio is fixed before looking at the new results. Each branch retains its
existing domain-separated HMAC-SM3 scores. No new watermark key is created.
Both branches are computed per eligible token, so this costs more than either
branch alone. It does not require a second model or twice the model memory.
The first four response tokens and repeated-context policy match the baseline.

The hybrid detector reports its two component mean bit scores and the fixed
statistic `0.8 * tournament_mean + 0.2 * league_mean` as `mean_g`. Its 35 raw
`layer_means` are ordered tournament first, league second; their unweighted
average is **not** the hybrid statistic. This rule is a simple prespecified
heuristic, not an optimal likelihood ratio or a source probability. It retains
the minimum-effective-token rule, EOS handling, and abstentions. Standalone
detection remains uncalibrated.

The hybrid profile and weights are included in signed watermark metadata
(`sampling.hybrid`). The existing SM2-with-SM3 signature, SM3 body digest,
SM4-CBC + HMAC-SM3 encrypted prompt, and authenticated audit paths are reused.
Unit tests verify that changing the signed mixture weight invalidates the
signature. This is software verification, not commercial-crypto certification.

## Small comparison plan

`backend/examples/gm-hybrid-pilot-prompts.jsonl` freezes 12 new prompts:

- Six calibration prompts: indoor plants, textile care, home organization.
- Six evaluation prompts: stargazing, board games, sound recording.
- Two prompts per topic; calibration and evaluation topic families are disjoint.

The pilot runs tournament and hybrid sequentially. Each generates plain and
watermarked responses for every prompt: **24 outputs per profile, 48 total**.
Plain controls are deliberately regenerated to verify the paired pipeline.
They must match across profiles; they are not independent extra samples.
Each profile has just six held-out plain and six held-out marked responses.
The token cap is 512, not a minimum length. No pure-league batch is included.

Each profile sets its own threshold to the maximum of its six calibration
plain scores, with a strict greater-than decision. Evaluation samples never
set thresholds or the mixture ratio. The old 9B thresholds are not reused.
Both profiles share prompts, seed (20261020), model lock, tokenizer, and key.
Scores use published text re-tokenization, as in the previous comparison.
The existing raw/visible-token round-trip diagnostic remains recorded.

The report includes original detection, plain false positives, deletion of
10% of characters, wrong-key evidence, 64-token prefixes, timings, abstentions,
Wilson intervals and paired successes/misses. Prefix results reuse the
full-text threshold and are exploratory, not length-calibrated guarantees.
Raw scores should not be ranked across different profiles.

## Manual commands

Close the local chat/model service and any other batch, connect AC power and
keep the computer awake. From the repository directory:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-gm-hybrid-pilot.ps1 -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-gm-hybrid-pilot.ps1
```

The first command only prints the plan. The second performs the experiment.
It uses the active Qwen3.5-9B environment. Based on the previous roughly
47-second completions, allow about 40–70 minutes; CPU offload, longer responses,
temperature/power limits or competing processes can increase this considerably.
The terminal prints `[completed/24]` within each profile. Every completed sample
is flushed. Ctrl+C preserves finished samples; there is no automatic resume.
Do not edit code, the manifest or the active model while the batch runs.

The script creates a fresh `outputs/manual-<timestamp>/` with:

```text
tournament/metadata.json, samples.jsonl, summary.json, evaluation.json
hybrid/metadata.json, samples.jsonl, summary.json, evaluation.json
tournament.log, tournament-evaluation.log
hybrid.log, hybrid-evaluation.log
comparison.json, comparison.md, comparison.log
```

Each profile also contains public text/proof files. The comparison rejects
incomplete runs, changed evaluation inputs, mismatched settings/plain controls,
failed recorded crypto checks, and an invalid recorded audit chain. It does not
reverify every signature or establish external audit anchoring. Outputs are
never overwritten. `comparison.md` is the short readable summary.

`run-gm-batch.ps1 -Mechanism both` still means tournament plus league with the
original 40-prompt manifest (160 outputs). **Use the new pilot command for this
48-output experiment.** Direct generation/detection also accept
`--mechanism hybrid`; their current default is hybrid. Explicitly select
`--mechanism tournament` or `--mechanism league` for historical profiles.

## Decision and limits

Inspect false positives and abstentions before interpreting detection gains.
Compare original and deletion results at the separately calibrated thresholds,
then review the paired text examples for quality. With six held-out samples,
one response changes a rate by 16.7 percentage points; even zero false positives
is weak evidence about the population. Do not tune the ratio repeatedly on
this evaluation set and continue calling it held out. A promising result needs
a fresh confirmation set and blind naturalness review. A weak result is reason
to retain the existing tournament baseline for delivery.

Validation: 35 CPU-only GM tests passed, including six hybrid probability and
detector tests, four synthetic comparison tests, and signed-ratio tampering.
PowerShell 5.1 dry-run resolved the active 9B environment and exactly 48 planned
outputs. No model generation, training, or batch experiment was started.
