# Local two-layer watermark UI

Start from the repository root on Windows:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/open-local-watermark.ps1
```

Alternatively double-click `启动双层水印.cmd`. Open http://127.0.0.1:7861.
The launcher uses this checkout's runtime by default. If it has no model lock,
it can reuse a prepared sibling `../CryptoTrio` runtime directory. Pass
`-DataRoot <path>` to use another prepared runtime. It reads that directory's
`models/model-lock.json`, local model files, `.venv-qwen35` (or `.venv`) and
`private/gm-identity.json`. No model downloads or key copies are performed.
The tokenizer loads on startup; model weights load on the first generation.
Use `-DetectorOnly` to prohibit model generation. Stop with the page's shutdown
button or Ctrl+C in the terminal.

## First use from the public repository

Clone the branch containing this UI (after merge, use the default branch):

```powershell
git clone --branch feat/local-dual-watermark-ui https://github.com/JinShuo-Li/CryptoTrio.git
cd CryptoTrio
```

Follow [setup and model bootstrap](research/setup.md) to prepare the pinned
environment, local Qwen weights, active model lock and your own local identity.
That guide includes hardware requirements, download and validation commands.
Then run the launcher above. Model weights, environments, secret identities and
local experiment outputs are not included in the public repository.

On Linux/macOS, use the corresponding [XPU](research/setup-xpu.md) or
[MPS](research/setup-mps.md) setup when appropriate, activate the prepared Python
environment, and start the same server directly:

```bash
python -B scripts/local_watermark.py --data-root . --open-browser
```

A new installation has a different key and no matching private calibration run.
Generation and lexical detection still work, but the generation detector reports
an uncalibrated score instead of a yes/no decision. The published CUDA threshold
is not silently reused for a new key, model or precision. The page is a local
application, not a hosted public inference service.

## Composition and detection

The first switch uses the existing fixed 80:20 HybridProcessor with the original
local generation key. The second applies IndependentFeatureWatermarker after
generation, with the existing fusion lexical HMAC-SM3 key domain. Each switch
is independent; disabling both produces ordinary model text. The UI preserves
the pre-substitution text for comparison and displays the actual edit count.
It does not claim embedding succeeded merely because a switch was enabled.

POST `/api/chat` accepts `messages`, boolean `watermark` and `lexical`, and
`max_new_tokens` (128, 512 or 768). POST `/api/detect` accepts `text` (1–20,000
characters). Both require the same-origin header and page session token.
The detection route scores the submitted text independently of generation
switches. Output is plain text; HTML in a response is never executed.

The generation detector is HybridDetector. The reference threshold is loaded
from the published 2026-10-20 confirmation only when the current model identity,
revision, precision, tokenizer hash and local experiment watermark key ID match.
If matching evidence is missing, the detector returns an uncalibrated result.
This historical threshold is an offline reference, not a new calibration for
arbitrary prompts, lengths or lexical edits. Generation uses the original key
so existing Hybrid outputs remain compatible; old tournament outputs require
their own detector and are not supported by this UI.

The lexical detector uses the current independent-feature prototype's default
0.8 hit-rate threshold and 20-evidence minimum. Its existing confidence level,
z-score and p-value are presented as uncalibrated statistical evidence strength,
never an AI-source probability. Evidence insufficiency is preserved separately
from a negative result. External lexical outputs require the same key and
algorithm/catalog version. This UI does not issue signed passports.

## Validation

```powershell
$env:PYTHONPATH = 'backend'
python -m unittest discover -s backend/tests -p 'test_local_watermark*.py' -v
```

The HTTP tests exercise all four switch combinations, invalid requests,
origin/session checks and concurrent-request rejection. The composition test
uses real watermark components and a deterministic model double to verify
post-generation lexical edits and final-text detection without a GPU run.
Existing lexical, confidence and Hybrid tests cover the underlying algorithms.
A real tokenizer plus both detectors were also exercised over the HTTP route.
No fresh Qwen generation batch is needed to validate the interface; full GPU
inference should be checked interactively using the prepared local runtime.
