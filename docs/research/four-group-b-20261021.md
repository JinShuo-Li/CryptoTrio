# Published B-group corpus: three themes

This corpus contains 18 original B-group TXT outputs generated on 2026-10-21.
They cover themes 4–6 of the four-group study plan, not all six planned themes.
The user explicitly requested committing these texts and their related code;
this is a scoped exception to the usual policy of retaining raw outputs locally.
Only the selected corpus files and frozen dependencies are tracked under the
otherwise ignored `outputs/` directories. Model weights, private identities,
credentials, databases, logs, caches and the A-group bodies remain local.

| Theme | Question families | Outputs | Directory |
| --- | --- | ---: | --- |
| Culture/travel | Old street; local museum | 6 | `outputs/four-group-B-theme4-20261021/texts/` |
| Consumer technology | Headphone choice; smart home | 6 | `outputs/four-group-B-last12-20261021/texts/` |
| Explanation/commentary | Community library; quiet public spaces | 6 | `outputs/four-group-B-last12-20261021/texts/` |

Each family has the original short, medium and long prompt condition. The user
overrode length validation for these B runs: each prompt was submitted once,
and every output was retained without checking actual length or regenerating.
Labels describe prompt conditions; they do not certify actual output lengths.
Texts were not continued, truncated, concatenated or rewritten. All 18 outputs
ended naturally at EOS and recorded positive generation-watermark sampling steps.
No detector-based selection, calibrated detection decision or blind human quality
evaluation was performed.

## Model and watermark

The checkpoint is `Qwen/Qwen3.5-9B`, revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, with text-only CUDA NF4 double
quantization and BF16 computation. Sampling uses temperature 0.8, top-k 40,
top-p 0.95 and repetition penalty 1.0, with thinking disabled. Maximum output
budgets remain 1100, 3000 and 5500 tokens; no minimum-token constraint is used.
Exact BF16 input-embedding lookup runs on CPU and copies activations to CUDA;
lookup parity probes are recorded in each runtime file.

Generation uses the fixed `hybrid-hmac-sm3-h4-m30-r5-a80-v1` profile and the
same local private watermark key in both batches. The repository records only
its identifier, never the secret key. Lexical watermarking is disabled.
The CUDA loader fix includes the untied output head in NF4 conversion, while
Intel XPU retains its separate unquantized, chunked output-head route.

## Files and verification

Each B directory preserves its exact runner, prompts, protocol, runtime,
summary, CSV index, verification record, TXT bodies and per-output metadata
and raw token IDs. The minimal frozen dependencies in
`outputs/four-group-last18-20261021/` are the shared runner, original prompt
manifest, shared-runner checks and the A protocol used to pin model/sampling
settings. No A-generated text is included. ZIP copies and runtime logs are
omitted because the individual TXT bodies are tracked directly.

Check all 18 bodies, prompts, seeds, watermark counters and source fingerprints
without a GPU, model files or secret keys:

```powershell
python scripts/check_four_group_b.py
```

To additionally decode the saved token IDs with the already downloaded tokenizer:

```powershell
. .\.venv-qwen35\Scripts\Activate.ps1
python scripts/check_four_group_b.py --tokenizer models/Qwen3.5-9B
```

`--git-index` checks staged bytes and can be combined with `--tokenizer`.
Git attributes preserve corpus and frozen-runner bytes exactly. Historical
shared-source fingerprints used Windows CRLF files; the verifier accepts LF
checkouts only when conversion back to CRLF reproduces the saved fingerprint.
TXT bodies and archived runner hashes always require exact byte matches.

The original runners retain their frozen local paths and hash guards. Replaying
the same keyed experiment requires the pinned local model environment and the
original private key, which is deliberately excluded. New keys produce a new
experiment and must receive a new output directory and protocol. See
[model setup](setup.md) for environment preparation. The local activation helper
under `private/` is not part of this published corpus.

The base seeds match A's first attempts. Previously selected A outputs may use
later retry seeds, so these B outputs are not all paired with those selected A
texts. The other computer's B run has not been inspected. These 18 texts alone
do not constitute the full four-group study or establish detection accuracy.
