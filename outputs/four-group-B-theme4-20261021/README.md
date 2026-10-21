# B-group generation: fourth theme

This run continues the preceding B batch with theme 4, culture/travel:
`old-street` and `local-museum`, each with its original short, medium and long
prompt, for six outputs. Prompts are exact unchanged JSONL rows from
`../four-group-last18-20261021/last18-prompts-v4.jsonl`.

The user's no-length-validation instruction remains in effect. Each prompt
is submitted once with its original base seed. Every output is kept without
length checks, candidate selection, regeneration, continuation, truncation or
rewriting. Length labels describe prompt conditions and do not certify actual
output length. Prior A and B batches remain untouched.

Model revision, tokenizer, CUDA NF4/BF16 loading, sampling, output budgets,
disabled thinking, CPU embedding lookup and the existing private watermark
key match the preceding B run. The existing
`hybrid-hmac-sm3-h4-m30-r5-a80-v1` generation watermark is enabled; lexical
watermarking is disabled. Only the key identifier is recorded. Metadata records
actual watermark-marked steps. No detection scores select the outputs.

The base seeds correspond to the first A attempts; selected A outputs may use
later retries. The other computer's run is separate and has not been verified.

`texts/` holds body-only UTF-8 TXT files. `records/` holds raw token IDs and
metadata. Prompts, frozen protocol, runtime, summary and generation log preserve
the audit trail. Packaging checks the source and prompt hashes, unchanged base
seeds, raw-token decoding and body SM3 digests before creating the six-TXT ZIP
and CSV index. Detector calibration and formal blind human review are separate.

From the repository root:

```powershell
. .\private\activate-experiment.ps1
python -u outputs/four-group-B-theme4-20261021/run_b_theme4.py generate
python outputs/four-group-B-theme4-20261021/run_b_theme4.py package
```

## Completed result

All six tasks completed on 2026-10-21, with one generation per prompt and no
regenerations. Every output ended naturally at EOS and recorded positive
Hybrid watermark-marked steps. Actual length counts and length eligibility
decisions were not computed. Original prompt rows, frozen source hashes,
base seeds, raw-token decodes and body SM3 digests passed export verification.

`B组_第四主题_6篇_生成水印.zip` contains the six unchanged TXT bodies from
`texts/`. `article-index.csv` records their generation and watermark metadata;
`verification.json` records the completed checks. No calibrated detection
decision or formal human quality judgment is claimed.
