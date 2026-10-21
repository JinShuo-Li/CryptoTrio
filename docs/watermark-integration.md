# Independent watermark interfaces after integration

The integration combines `origin/main` at `e3a7f68`,
`origin/feat/import-watermark-prototype` at `88480bf`, and
`origin/feat/dual-layer-fusion` at `8997bed`. The lexical implementation
is retained from the import-watermark branch; generation-time sampling, signed content records,
SM4 prompt storage, and published confirmation evidence are retained from main.
Fusion adds explicit dual-layer orchestration, signed evidence passports, Intel
XPU model loading, and a Linux batch runner. It does not change the standalone
watermark APIs or establish a measured speedup.

## Public entry points

| Capability | Python interface | CLI | Dependencies |
| --- | --- | --- | --- |
| Lexical embedding/detection | `app.services.watermark.Watermarker`, `FeatureWatermarker`, `IndependentFeatureWatermarker`; `.embed(text)` and `.detect(text)` | From `backend/`: `python3 -m app.services.watermark` | Standard library and OpenSSL-backed SM3 |
| Generation sampling | `GMProcessor`, `LeagueProcessor`, `HybridProcessor` under `app.services.synthid` | From root: `python3 scripts/gm_reproduce.py generate --help` | Optional research environment; actual generation needs local model weights |
| Generation detection | `GMDetector`, `LeagueDetector`, `HybridDetector`; `.score(token_ids, eos_token_ids)` | `python3 scripts/gm_reproduce.py detect --help` | Matching tokenizer/key/profile and optional research dependencies; no LLM weights for detection |
| Content proof/storage | `app.services.provenance.RecordStore`, `verify_proof` | `python3 scripts/gm_reproduce.py verify --help` and `records --help` | Existing optional `gm` dependency and OpenSSL with SM2/SM3 support |
| Lexical audit | `create_audit_record`, `sign_audit_record`, `verify_audit_record`, `verify_audit_signature` under `app.services.watermark` | `embed --audit-output`, `verify-audit` | Standard library and SM3 |
| Optional fusion | `app.services.fusion.FusionMarker`, `publish_passport`, `verify_passport` | From root: `PYTHONPATH=backend python3 -m app.services.fusion --help` | Optional `gm` dependencies; generation additionally needs the research environment |

The lexical CLI retains `init-key`, `init-sm2-key`, `embed`, `detect`, `demo`,
`feature-catalog`, `lexicon-catalog`, `analyze`, `coverage`, `generate-corpus`,
and `verify-audit`. Main's generation CLI retains `generate`, `detect`, `verify`,
and `records`, with explicit tournament/league/hybrid selection.

## Isolation and compatibility

- Importing or using the lexical package does not load PyTorch, Transformers,
  the generation-time package, or the optional content-proof implementation.
- Importing main's generation/provenance modules does not invoke the lexical
  embedder. Neither path silently applies the other watermark.
- The lexical algorithm remains the versioned local-context implementation
  with the contextual prose lexicon. Earlier full-sentence lexical watermarks
  require their matching old implementation for detection.
- Generation profile names, PRF domains, tokenizer requirements, thresholds,
  and published confirmation records remain unchanged by this merge.
- The optional `gm = ["cryptography==46.0.7"]` dependency remains in
  `backend/pyproject.toml`; it is not added to the lexical runtime dependencies.
- Lexical raw-coordinate SM2 audit keys/signatures and main's PEM/DER content
  proofs use different envelopes and SM2 IDs. They are not interchangeable.
- The two detectors report their own evidence and abstentions. Their scores,
  thresholds, and historical robustness percentages cannot be substituted for
  one another or averaged into a source probability.

## Minimal independent usage

From root, set `PYTHONPATH=backend` for application imports:

```python
from app.services.watermark import IndependentFeatureWatermarker

marker = IndependentFeatureWatermarker(lexical_key)  # 32 secret bytes
embedded = marker.embed(text)
lexical_evidence = marker.detect(embedded.text)
```

In a configured research environment, generation evidence remains separate:

```python
from app.services.synthid.hybrid import HybridDetector

ids = tokenizer.encode(text, add_special_tokens=False)
generation_evidence = HybridDetector(generation_key).score(
    ids, tokenizer.all_special_ids,
)
```

A signed content record can be created for either pipeline's final output
with `RecordStore.publish`. Its signature authenticates the exact final bytes;
it does not itself embed a text watermark. A standalone detector's
`uncalibrated` status is not a positive watermark verdict.

## Next comparison experiment

Use shared prompts and independent frozen thresholds to compare plain,
lexical-only, generation-only, and generation-then-lexical texts. Detect both
watermark types before and after lexical edits and under the same attacks.
Record per-layer evidence, detection/false-positive/abstention rates, actual
edit coverage, text quality, and timing. Preserve the generation-only text
before postprocessing; lexical edits can invalidate token-context evidence.
Sign each final published variant after all editing.

This merge establishes code compatibility and independent entry points.
It does not establish a robustness or detection improvement for combined use.
Historical output directories remain in their original worktree and are not
copied or regenerated by resolving these conflicts.

## Earlier lexical/generation merge validation

- Standard-library environment: 179 tests, 140 passed and 39 skipped because
  optional research/GM dependencies were absent.
- Temporary environment with the existing `cryptography==46.0.7` optional
  dependency and OpenSSL 3: 179 tests, 155 passed and 24 skipped. PyTorch and
  Transformers were not installed, so model-dependent tests remain unverified.
- The lexical import/roundtrip succeeds with generation and GM imports blocked.
- A main content proof authenticates lexical output; a later appended sentence
  changes signature integrity while the lexical detector remains callable.
- Published main research evidence recount succeeds, including the 140-output
  confirmation. This recount checks published numbers rather than rerunning
  model inference or reproducing secret-key detector scores.
- Main generation/provenance source files and the incoming lexical source
  files are byte-identical to their respective branch versions.

## Fusion integration validation

Fusion is opt-in. Its generation key and lexical key are derived with separate
HMAC-SM3 domains; existing standalone keys are not implicitly reused. See
[fusion](fusion.md) for the policy and [XPU setup](research/setup-xpu.md) for
hardware requirements. XPU chunking addresses large allocation limits and is
not a matched speed benchmark. Subsequent Apple Silicon support uses a separate
[MPS FP16 path](research/setup-mps.md), not the XPU chunking implementation.

The integration also checks that the displayed verdict, grade, and policy
match the signed evidence and the recomputed fusion result. Optional GM tests
skip cleanly in the dependency-free lexical environment.

Validated after fusion integration:

- Standard-library environment: 200 tests, 144 passed and 56 skipped.
- With the existing optional GM dependency: 200 tests, 171 passed and 29 skipped.
  PyTorch/Transformers model tests and numerical chunked-tensor tests were skipped.
- Four device-routing tests run with mocked backends, covering CUDA priority,
  XPU fallback, CPU compatibility, and synchronization/memory backend selection.
  These verify routing only, not accelerator performance.
- The no-model fusion demo successfully marked text, signed a passport, and
  verified both the text integrity and evidence digest with temporary keys.
- Published research evidence recount and Linux batch shell syntax checks passed.
- Standalone lexical, generation detector, and GM provenance implementation
  sources remain identical to their corresponding source branches.
- No model inference, hardware speed benchmark, or combined-watermark detection
  rate experiment was performed in this merge.
