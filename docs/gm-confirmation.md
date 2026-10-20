# Three-profile confirmation of the selected hybrid design

The selected research design is the fixed 80:20 probability mixture. Direct
`gm_reproduce.py generate` and `detect` commands now default to `hybrid`.
Historical experiments must explicitly select their recorded profile when
rescoring. The chat demo still uses its existing tournament implementation.
Selecting the hybrid design does not establish an accuracy advantage.

Update: this 140-output confirmation completed on 2026-10-20. See the
[results and numerical evidence](research/confirmation-results-20261020.md).
The frozen protocol below is retained for reproducibility.

## Evidence so far

The completed 48-output pilot is
`outputs/manual-20261020-115247-119`. On six held-out prompts per mechanism:

| Metric | Tournament | Hybrid |
| --- | --- | --- |
| Original marked positives | 6/6 | 6/6 |
| Plain false positives | 2/6 | 4/6 |
| Marked positives after 10% character deletion | 6/6 | 6/6 |
| Wrong-key positives on marked text | 4/6 | 4/6 |
| Original score AUC | 1.0 | 1.0 |

This exposes an inadequate small-sample threshold calibration. It does not
establish that the generator lacks watermark signal or that hybrid is better.
The high deletion detection must be interpreted alongside the high plain false
positives. Preserve this pilot as exploratory evidence; do not rewrite its
thresholds retrospectively.

## Frozen confirmation plan

The new script generates **140 responses**, all with the current local model:

1. 60 plain calibration responses and 20 plain evaluation responses.
2. CPU tokenizer/detector scoring of these shared texts under each profile.
3. Freeze each profile's maximum calibration-plain score as its threshold.
4. Generate 20 marked evaluation responses for each of tournament, league and
   hybrid, using the same evaluation prompts and per-prompt generation seeds.
5. Write a three-profile report with strict `score > threshold` decisions.

Only calibration plain scores determine thresholds. Evaluation plain responses
are generated in the same shared-control stage but excluded from threshold
selection. Calibration is saved before any marked stage begins. The 80-prompt
manifest places the 20 evaluation prompts first so `--limit 20` in each marked
stage preserves their exact `seed + index` alignment with the shared controls.

The 60 calibration prompts use ten topic families with six aspects per topic;
the 20 evaluation prompts use ten other topic families with two aspects each.
The prompts are new relative to the previous two manifests. Topic variants are
clustered observations, not 60 fully unrelated domains. All ask for about 300
Chinese characters; the 512-token setting is a cap, not a long-text guarantee.

The model lock, source files, sampling settings, prompt manifest and hybrid
ratio are frozen in `plan.json`. Code changes between stages cause validation to
fail. Calibration and reports are never overwritten. Historical outputs remain
separate. The plain text generation runs once; shared controls do not count as
three independent negative sets. This saves 160 generated responses compared
with regenerating all 80 plain controls for each mechanism and generating the
60 marked responses (300 outputs).

## Run manually

From the repository root, connect AC power, close other model jobs and prevent
sleep. Use the dry run to confirm the plan, then the actual command:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-gm-confirmation.ps1 -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-gm-confirmation.ps1
```

The default seed is 20261021 and token cap is 512. The first stage prints
`[1/80]` through `[80/80]`; each subsequent mechanism prints `[1/20]` through
`[20/20]`. Four successive model loads are expected. Only one model process is
used at a time; no additional model weights are downloaded.

Allow roughly 2–4 hours based on the earlier 47–85 seconds per response, plus
loading time. CPU offload and power/thermal conditions can make this longer.
Ctrl+C preserves completed records; there is no automatic partial-stage resume.
Do not edit experiment code or change the active model during the run.

Outputs go to a new `outputs/confirmation-<timestamp>/`:

- `plan.json`, `prompts.jsonl`: frozen protocol and prompts.
- `plain/`: 80 plain responses and their public proofs/records.
- `calibration.json`: per-profile plain scores and frozen thresholds.
- `tournament/`, `league/`, `hybrid/`: 20 marked responses each.
- `confirmation.md`, `confirmation.json`: readable and structured results.
- Individual stage logs.

Calibration imports the tokenizer and detector modules but never constructs
the language model and disables CUDA in that child process. Subsequent model
generation processes still use the configured GPU loader.

## Reporting

The final report includes held-out original detection, plain false positives,
character-deletion detection, wrong-key positives, AUC, abstentions, Wilson
intervals and median generation/detection/publication times. It validates all
recorded original/modification/forgery/prompt-recovery and audit checks before
producing a successful report. These are recorded checks, not fresh external
signature re-verification.

The larger calibration set may yield more stable thresholds, but it does not
guarantee a population false-positive rate or remove topic shift. Twenty
held-out negatives remain insufficient to substantiate a 1% false-positive
claim. Wrong-key probes use different single random keys per stage. The fixed
weighted hybrid detector remains a heuristic, and the three mechanisms have
unequal compute and PRF-bit budgets.

Use the results to characterize the selected hybrid design honestly. If it
trades some detection performance for another measured benefit, report the
tradeoff. If it shows no benefit, retain that finding rather than claiming a
superior algorithm. Human naturalness, human-authored/other-model negatives,
synonym replacement and paraphrase attacks are still needed for broader claims.

Validation before handoff: 42 CPU-only GM tests passed, including the synthetic
140-output pipeline, rejection of changed plans/failed crypto checks, threshold
exclusion of evaluation scores, and single-mode seed ordering. PowerShell
dry-run confirmed 140 planned outputs. No model experiment was run by the agent.
