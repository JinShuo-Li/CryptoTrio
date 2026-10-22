# Setup and validation

The core lexical package remains standard-library based. Optional GM functions
need `cryptography` and OpenSSL 3 with SM2/SM3. Local Qwen inference additionally
needs PyTorch, Transformers, Accelerate and bitsandbytes. No model is loaded
when running the unit tests or recounting the committed evidence.

## CPU tests

Use a Python 3.12 environment with the optional dependencies available.
Set `CRYPTOTRIO_OPENSSL` if OpenSSL is not on PATH; the scripts do not load
`.env` automatically. From the repository root:

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
python -B -X utf8 -c "import sys; sys.path[:0]=['scripts','backend']; import research_runtime; import unittest; result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.discover('backend/tests')); sys.exit(not result.wasSuccessful())"
python -B scripts/check_research_evidence.py
```

The reviewed checkout ran 78 tests: 77 passed, one CUDA-specific test skipped
because these checks deliberately disable CUDA. No production identity or
model weights are needed by the tests. Temporary identities and synthetic
files are deleted by the test harness. Missing optional dependencies cause
research tests to skip, so inspect the skip count.

**Open a fresh PowerShell session before GPU experiments**, or remove the
process-level variable with `Remove-Item Env:CUDA_VISIBLE_DEVICES`; otherwise
the CPU-only test setting disables GPU discovery in that session.

## Pinned environments

`requirements-qwen35.txt` records the active 9B environment (PyTorch 2.10.0,
Transformers 5.20.1, bitsandbytes 0.50.2, Accelerate 1.15.0 and cryptography
46.0.7). `requirements-research.txt` is the older Transformers 4.57.1 environment
for historical baselines. Do not install both pins into the same environment.

The recorded machine uses a CUDA-capable PyTorch installation and a
`.venv-qwen35` environment. Teammates must install a PyTorch build compatible
with their GPU/driver before installing the remaining pinned requirements;
the package version alone does not identify its CUDA build. The 9B loader
requires a CUDA or Intel XPU device for NF4 and rejects a full-size CPU
fallback. Its explicit device map was validated on an 8 GB RTX 5060 Laptop GPU
with about 32 GB system RAM. It is a tested configuration, not a universal
hardware guarantee.

The CUDA NF4 loader explicitly includes the untied output head in quantization;
Transformers otherwise skips output embeddings by default. Intel XPU keeps its
separate unquantized, chunked output-head path.

### Intel XPU

`local_model.py` also accepts an Intel XPU (`torch.xpu`) and keeps NF4 double
quantization with BF16 compute. The decoder runs on `xpu:0`; the vocabulary
embedding and output head are split into bounded chunks because WSL rejects a
single allocation above roughly 1 GiB. See [setup-xpu.md](setup-xpu.md) for the
tested environment, the pinned `torch==2.14.0+xpu` wheel, model download,
validation gate and the Linux batch runner. The CUDA path is unchanged.

### Apple Silicon MPS

Apple M-series Macs can use the separate FP16 MPS path documented in
[setup-mps.md](setup-mps.md). Begin with the existing Qwen3-1.7B checkpoint;
Qwen3.5-9B requires an explicit `mps-fp16` candidate and substantially more
unified memory than the CUDA/XPU NF4 profile. `requirements-mps.txt` omits
bitsandbytes. MPS is selected before CPU, while an explicit CPU override remains
available for ordinary checkpoints. Do not reuse historical model/precision
thresholds or claim those CUDA results as MPS measurements.

A typical existing-CUDA-Python setup is:

```powershell
python -m venv --system-site-packages .venv-qwen35
.\.venv-qwen35\Scripts\python.exe -m pip install -r requirements-qwen35.txt
```

Use the intended CUDA Python as the `python` above; verify its runtime before
downloading model weights. `research_runtime.py` adds conda DLL paths on
Windows. Reference kernels may be slower when optional optimized kernels are
unavailable.

## Model bootstrap (manual)

The official Qwen3.5-9B revision is
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`. Its downloaded tensor payload is
approximately 19.3 GB; quantization at load time does not eliminate disk
storage. Weights and model-lock files are local and ignored by Git.

After dependencies and OpenSSL are available, in a GPU-enabled shell:

```powershell
.\.venv-qwen35\Scripts\python.exe -B scripts/download_qwen35_model.py
.\.venv-qwen35\Scripts\python.exe -B scripts/check_qwen35_files.py
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\deploy-qwen35.ps1
```

Download writes a candidate configuration. Deployment performs three short
loading checks and activates only after success. These commands **do invoke
the GPU and generate text** and are run by the human, not by CI or the agent.
A first installation creates a local identity and can activate without a
previous model lock. Do not copy another teammate's secret identity into Git.
The historical `-RemoveOldWeights` option only removes the old named model's
weight shards after successful activation; it is unnecessary on a new machine.

## Experiments

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-gm-confirmation.ps1 -DryRun
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-gm-confirmation.ps1
```

See [the confirmation protocol](../gm-confirmation.md). Other retained scripts
cover the historical 160-output tournament/league comparison and the 48-output
hybrid pilot. Do not re-run an old script while expecting a new protocol.

Run one model worker/batch at a time, keep AC power and prevent sleep. Generated
outputs, private keys and environments remain local. Download/setup helpers
and numerical evaluators are distinct from generation; always inspect the
command before scheduling a long run.
