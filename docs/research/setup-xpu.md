# Intel XPU setup for the local Qwen research stack

This guide installs and validates the generation-time watermark path
(`services.synthid`, `core.gm`, `services.provenance`) on an Intel GPU instead
of CUDA. It does not change the watermark algorithm, the pinned model revision,
or any recorded evidence. The model is still the official
`Qwen/Qwen3.5-9B` checkpoint at revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`; 4-bit is produced locally at load
time with bitsandbytes NF4 double quantization, exactly as the
`bnb-nf4-double-bf16` profile does on CUDA.

## Tested configuration

| Item | Value |
| --- | --- |
| Host | Ubuntu 24.04.4 LTS on WSL2, Intel Core Ultra 9 285H |
| GPU | Integrated Intel Arc (device `0x7D51`, 128 EU, Level Zero) |
| XPU memory | 16,758 MiB, shared with the 15 GiB system RAM |
| PyTorch | `2.14.0+xpu` |
| Transformers | `5.20.1` |
| bitsandbytes | `0.50.2` (XPU backend, NF4 kernels) |
| Accelerate | `1.15.0` |
| SM3/SM2/SM4 | OpenSSL 3.6.2 on `PATH` |
| 9B NF4 peak | 7.44 GiB of shared XPU memory |

The loader selects `cuda`, then `xpu`, then `cpu`. All CUDA-only calls in
`scripts/local_model.py`, `scripts/gm_reproduce.py`,
`scripts/validate_qwen35.py`, `scripts/gpu_witness.py` and
`scripts/run_synthid_pilot.py` were replaced with device-neutral helpers, and
`--cpu` still forces the CPU path.

## Environment

Cloning an existing working XPU environment is the least fragile option,
because the XPU PyTorch wheel is not on PyPI:

```bash
conda create -y -n cryptotrio --clone eco
conda activate cryptotrio
python -m pip install -r requirements-xpu.txt
```

`eco` is only an example name; use any environment that already has a working
`torch` with `torch.xpu.is_available() == True`. A fresh install is also
possible:

```bash
conda create -y -n cryptotrio python=3.12
conda activate cryptotrio
python -m pip install torch==2.14.0+xpu --index-url https://download.pytorch.org/whl/xpu
python -m pip install -r requirements-xpu.txt
```

Verify the accelerator before downloading weights:

```bash
python -c "import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.get_device_name(0))"
```

## Model weights

Use the pinned official checkpoint; do not substitute a third-party
pre-quantized repository. Published 4-bit uploads do not preserve the pinned
revision, the safetensors index, or the evidence fingerprints.

```bash
python scripts/download_qwen35_model.py     # about 18 GB, writes models/Qwen3.5-9B
python scripts/check_qwen35_files.py        # offline shard structure check
```

Loading applies NF4 double quantization with BF16 compute on XPU. The decoder
layers and norm are placed on `xpu:0`; peak usage for the 9B model is about
7.44 GiB of the shared XPU memory. The CPU fallback is still refused when no
accelerator is present.

### Why the vocabulary tensors are chunked

WSL exposes this integrated GPU through Level Zero, and a **single allocation
above roughly 1 GiB fails** even when the device reports 16 GiB free (tested:
1.0 GiB succeeds, 1.05 GiB raises `XPU out of memory`). The 9B embedding and
untied output head are each about 1.89 GiB in BF16, so loading them as single
tensors cannot work.

`load_local_model` therefore materializes both on CPU, then
`install_chunked_io` splits them into three bounded parts (about 0.63 GiB each)
on the XPU and replaces `model.embed_tokens` and `lm_head` with
`ChunkedEmbedding` / `ChunkedLinear`. The decoder remains ordinary NF4
`Linear4bit`; the head is intentionally not quantized on XPU. This is a
WSL/driver workaround, not a change to the watermark algorithm. On CUDA the
original placement and quantized head are unchanged.

## Validation and activation

`validate_qwen35.py` loads the candidate, generates three short replies
(plain, tournament, league), scores them, and writes
`outputs/qwen35-loading-check.json`. It accepts a `Linear4bit` head (CUDA) or a
`ChunkedLinear` head (XPU); the 9B checkpoint is untied, so the CUDA path still
quantizes it. `activate_qwen35.py` then verifies the report, the shard files and
the loader hash before writing `models/model-lock.json`.

```bash
python scripts/validate_qwen35.py
python scripts/activate_qwen35.py
```

This is the same gate used on CUDA. It creates `private/gm-identity.json` on
first use (mode 0600) with the SM2, SM4, MAC and watermark keys.

## Running

```bash
# Paired plain/watermarked generation with hybrid, then evaluation.
python -B -X utf8 scripts/gm_reproduce.py generate \
  --mechanism hybrid --prompts backend/examples/synthid-prompts.jsonl \
  --limit 1 --max-new-tokens 64 --output outputs/manual-xpu-smoke

python -B -X utf8 scripts/evaluate_gm_scale.py \
  --run outputs/manual-xpu-smoke --prompts backend/examples/synthid-prompts.jsonl

# Detection needs only the tokenizer and the identity key.
python -B -X utf8 scripts/gm_reproduce.py detect \
  --mechanism hybrid --input outputs/manual-xpu-smoke/<id>-watermarked.txt
```

For a full batch, use the Linux runner:

```bash
conda activate cryptotrio
PYTHON=python scripts/run-gm-batch.sh hybrid-compare
```

`run-gm-batch.sh` mirrors `run-gm-batch.ps1`: it freezes the prompt manifest,
never overwrites output directories, writes per-profile logs, and runs
`evaluate_gm_scale.py` after each profile.

## Local smoke results

The 9B checkpoint was validated, activated and exercised end to end on this
machine:

- Model load: 22–47 s, depending on page cache.
- 128 generated tokens: 34.5 s (about 0.27 s/token); a 50-token marked run: 13.7 s.
- Peak XPU memory: 7.44 GiB.
- One paired prompt: plain `mean_g` 0.497, hybrid-marked `mean_g` 0.573,
  wrong-key `mean_g` 0.491 on 43 effective tokens.
- SM2 signing and verification, modified-body detection, forged-metadata
  rejection, encrypted-prompt recovery and the audit chain all succeeded.

These are single-prompt integration numbers, not accuracy evidence.

A smaller Qwen3.5 checkpoint can be used to smoke-test the pipeline when the
model lock points at it. A 0.8B model generated 96 tokens in about 10 s with
plain `mean_g` 0.503 and hybrid-marked `mean_g` 0.541; this only validates the
pipeline and must not be cited as watermark evidence.

The loader does not force `llm_int8_skip_modules=[]`. That keeps tied-embedding
checkpoints valid (their `lm_head` shares the embedding and must not be
quantized independently). The untied 9B head stays `Linear4bit` on CUDA; on XPU
it is deliberately left unquantized and chunked instead.

## XPU-specific limits

- The integrated GPU shares system memory. `torch.xpu.mem_get_info()` is not
  implemented by this driver, so memory figures come from
  `torch.xpu.memory_allocated()` and `max_memory_allocated()`.
- Qwen3.5 is a hybrid linear/full-attention model. `causal_conv1d` and
  `flash-linear-attention` have no XPU kernels here, so Transformers falls back
  to reference PyTorch implementations. Generation is correct but slower than
  on a CUDA build with those kernels.
- The reference Gated Delta Net **decode cache** drifts after roughly 30–50
  tokens on this XPU build: the first sentences stay on topic, then the text
  stops following the prompt. The loader therefore disables the recurrent cache
  on XPU (`use_cache=False`). Output stays coherent, but generation is about
  2–3× slower: 48 tokens took 19 s with the cache and 48 s without it.
  Optimized CUDA kernels keep the cache enabled.
- Qwen checkpoints sometimes declare only `<|endoftext|>` in `config.json`
  while the chat template ends an assistant turn with `<|im_end|>`. The loader
  adds both tokens to the generation stop set, so decoding does not continue
  into a new turn.
- `bitsandbytes` XPU support is recent. If a future update breaks NF4 loading,
  pin `0.50.2`; the recorded evidence was produced with that version.
- Detection is CPU-only, tokenizer-based, and unaffected by the accelerator.
- This setup is a local reproducibility path, not a new accuracy result. The
  [140-output confirmation](confirmation-results-20261020.md) is complete in
  main; it is separate from this XPU smoke test and does not establish an XPU
  speedup or cross-device equivalence.
