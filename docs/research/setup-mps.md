# Apple Silicon MPS setup

This optional path keeps the existing PyTorch/Transformers watermark processors
and uses Apple's GPU through Metal Performance Shaders (MPS). It adds no runtime
dependency to the standard-library lexical watermarker. CUDA/XPU NF4 profiles
remain separate. This is not an MLX, GGUF, or MPS quantization implementation.

## Environment

Use a native arm64 Python environment on an M-series Mac. Verify the actual
PyTorch build and device before downloading weights:

```bash
python3 -m venv .venv-mps
source .venv-mps/bin/activate
python -m pip install -r requirements-mps.txt
python -m pip install --no-deps -e ./backend
export CRYPTOTRIO_OPENSSL=/opt/homebrew/bin/openssl
python -c "import platform, torch; print(platform.machine(), torch.__version__, torch.backends.mps.is_available())"
```

The last command must report `arm64` and `True` for MPS. The OpenSSL path is an
example for Homebrew on Apple Silicon; use an existing OpenSSL 3 installation
with SM2/SM3 support. The Python build must also expose `hashlib.new('sm3')`.
No model is downloaded by installing these dependencies. Do not install the
CUDA or XPU requirements into this environment.

PyTorch documents MPS availability and memory APIs in its
[MPS reference](https://docs.pytorch.org/docs/stable/mps.html).
If a model operation is unsupported, an optional CPU fallback can be enabled
**before launching Python**:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

This may slow inference and does not make every unsupported operation work.
Record this variable when reporting timing; CPU fallback is not pure GPU work.
See the [Transformers Apple Silicon guide](https://huggingface.co/docs/transformers/main/apple_silicon).

## Start with the existing small model

The pinned Qwen3-1.7B downloader already produces a lock usable by the shared
loader. On MPS, this ordinary non-quantized checkpoint now loads in FP16 directly
onto MPS, without importing bitsandbytes. Weight storage alone is approximately
3.4 GB; activations, caches, loading overhead, and macOS need additional memory.
Start with one prompt and short output. No memory or speed guarantee is made.

These commands explicitly download and run a model; they are not part of setup
or the no-model tests:

```bash
python scripts/download_qwen3_model.py
python scripts/gpu_witness.py --max-new-tokens 32 --output outputs/mac-witness-v1.json
python scripts/gm_reproduce.py generate \
  --mechanism hybrid --limit 1 --max-new-tokens 64 \
  --output outputs/mac-hybrid-v1
python scripts/fusion_demo.py \
  --max-new-tokens 64 --output outputs/mac-fusion-v1
```

The downloader refuses to overwrite a different active model lock. Preserve an
existing lock and experiment records when switching models. Each output path
must be new. The fusion demo uses its own domain-separated subkeys; standalone
generation outputs cannot be detected with those subkeys as if they came from
the fusion generator.

The fusion demo uses an experimental default generation threshold of `0.52`.
It is not calibrated for this smaller model or FP16 MPS. Use it only to inspect
the pipeline. For an uncalibrated evidence report on its output, omit
`--gm-threshold` when invoking the detector:

```bash
python -m app.services.fusion detect \
  --input outputs/mac-fusion-v1/dual.txt --format json
```

## Optional Qwen3.5-9B FP16 profile

The existing `bnb-nf4-double-bf16` profile remains CUDA/XPU-only in this project.
An MPS machine receives a clear error before weights are loaded. The loader
never silently expands that profile to a full-size FP16 or CPU model.

For a sufficiently large-memory Mac, explicitly prepare the separate profile:

```bash
python scripts/download_qwen35_model.py --loading mps-fp16
python scripts/check_qwen35_files.py
python scripts/validate_qwen35.py
python scripts/activate_qwen35.py
```

This downloads the same pinned official checkpoint, not quantized weights.
The download is approximately 19.3 GB. FP16 weights alone require roughly 18 GB,
before generation caches and macOS. A 16 GB machine cannot accommodate the
full FP16 weights in its physical unified memory. This path is intended for
larger-memory machines and still needs an actual inference check.

The candidate records `loading=mps-fp16` and `.venv-mps`. The validation accepts
an ordinary FP16 linear output head without bitsandbytes, checks three short
plain/tournament/league outputs, and keeps the existing explicit activation
gate. A different candidate or previous validation report is preserved rather
than overwritten. The loader rejects this profile when MPS is unavailable,
including an explicit CPU override.

## Reporting and validation

- Device selection is CUDA, then XPU, then MPS, then CPU. An explicit CPU
  override remains effective. MPS uses FP16; CUDA/XPU keep their BF16 behavior.
- Timing uses `torch.mps.synchronize()` around the measured region.
- Current tensor memory comes from `torch.mps.current_allocated_memory()`.
  Peak memory is `null`: the MPS API used here has no CUDA-style peak counter.
  The GPU witness accepts that missing measurement and labels it unsupported.
- Model ID/revision, loading profile, device and dtype are recorded by the
  fusion demo. Do not reuse CUDA/NF4 detection thresholds as MPS/FP16 results.
- Tests use mocked loaders to check profile isolation, dtype, placement, and
  preservation of CUDA/XPU behavior. Optional MPS tests compare all three GM
  processors with CPU and generate eight tokens with a tiny randomly initialized
  Qwen3. They do not download any pretrained weights.

From the repository root:

```bash
PYTHONPATH=backend python -m unittest discover -s backend/tests -p 'test_local_model_devices.py' -v
PYTHONPATH=backend python -m unittest discover -s backend/tests -p 'test_mps_watermark.py' -v
python scripts/check_research_evidence.py
```

Tests skipped because MPS or research dependencies are unavailable are not
hardware validation. Tiny-model success establishes only basic integration;
it does not establish that the full 1.7B/9B checkpoint fits or runs correctly,
a speedup, or any detection/robustness improvement. Existing historical research
evidence remains unchanged and requires its original model and precision profile.

## Recorded adaptation checks (2026-10-21)

The checks used native arm64 Python 3.13.10, macOS 26.5.2, PyTorch 2.10.0,
Transformers 5.20.1, and the dependencies in `requirements-mps.txt`, installed
into a temporary environment. `pip check` reported no broken requirements.

| Environment | Total tests | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: | ---: |
| Standard-library Python | 216 | 157 | 59 | 0 |
| Research dependencies, sandbox without GPU access | 216 | 213 | 3 | 0 |
| Research dependencies with Apple GPU access | 216 | 215 | 1 | 0 |

The remaining hardware skip is CUDA-specific. Outside the sandbox, both MPS
tests ran successfully: CPU/MPS distributions matched for tournament, league,
and hybrid processors; a tiny Qwen3 checkpoint and tokenizer were created from
random weights in a temporary directory, loaded through `load_local_model` in
FP16 on MPS, and used for eight-token hybrid-watermarked generation. Temporary
checkpoint files were removed by the test harness.

Python/TOML parsing, downloader CLI help, whitespace checks for the changes,
and the published research evidence recount also passed. No pretrained model
weights, real API requests, or production-key experiments were used.
