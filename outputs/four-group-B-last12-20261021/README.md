# B-group generation: final two themes

This run covers consumer technology and explanation/commentary: four question
families, each with the original short, medium and long prompts, for 12 outputs.

The user explicitly requested no length validation for this run. Each prompt is
submitted once, using its original base seed. Every output is retained without
length-based filtering, quality-based selection, regeneration, continuation,
truncation or rewriting. Length labels describe the input prompt conditions;
they do not certify the actual output length. This overrides the length-check
and retry policy of the original study for this run only.

Prompts are exact JSONL rows from
`../four-group-last18-20261021/last18-prompts-v4.jsonl`, including their original
length guidance. The previous A-run prompts, code and outputs remain untouched.
Sampling, model revision, tokenizer, CUDA NF4/BF16 loading, output budgets,
disabled thinking and exact BF16 CPU embedding lookup remain the same.

Group B enables the existing `hybrid-hmac-sm3-h4-m30-r5-a80-v1` generation-time
watermark using the existing local private watermark key. No lexical watermark
is applied. Only the key identifier is recorded; the secret key is never exported.
Per-output metadata records actual watermark-marked and repeated-context steps.
No detector scores are used to select or regenerate outputs.

The base seeds match the first A attempts. Previously exported A texts may use
later retries and different seeds, so those selected A outputs are not all
matched to these B outputs. The other computer's B run remains outside this run.

`texts/` contains body-only UTF-8 TXT files. `records/` retains raw token IDs
and per-output metadata. `prompts.jsonl`, `protocol.json`, `runtime.json`,
`summary.json` and `generation.log` preserve the run's audit trail. After all
12 tasks finish, packaging verifies exact prompt, source, seed, raw-token decode
and SM3 matches, then writes a ZIP and `article-index.csv`. Detector calibration
and formal blind human quality evaluation are separate future work.

From the repository root:

```powershell
. .\private\activate-experiment.ps1
python -u outputs/four-group-B-last12-20261021/run_b_last12.py generate
python outputs/four-group-B-last12-20261021/run_b_last12.py package
```

## Completed result

All 12 tasks completed on 2026-10-21, with one generation per task and no
regenerations. Every output ended at EOS and recorded positive Hybrid
watermark-marked steps. No actual length counts or length eligibility decisions
were computed. All original prompt rows, source digests, base seeds, saved raw
token decodes and body SM3 digests passed export verification.

`B组_后两主题_12篇_生成水印.zip` contains exactly 12 unchanged TXT bodies.
The same files are available in `texts/`; `article-index.csv` records the
prompt-condition labels, seeds, watermark profile/key identifier and marked
steps. `verification.json` records the completed export checks. No calibrated
watermark detection decision or formal human quality judgment is claimed.
