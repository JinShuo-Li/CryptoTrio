# Dual-layer watermark fusion

Status: research integration. It does not establish a calibrated accuracy gain.

The repository contains two independent watermark routes:

- **Generation-time** (`app.services.synthid`): keyed HMAC-SM3 tournament, league
  and hybrid sampling during local model generation. Detection needs the
  tokenizer, the matching key and enough generated tokens.
- **Lexical/feature** (`app.services.watermark`): keyed expression and feature
  substitution after the text exists. Detection needs only the candidate text
  and the key, so it also covers imported text.

`app.services.fusion` combines them without collapsing their evidence into a
fake probability.

## Architecture

```text
prompt ──► Qwen + hybrid HMAC-SM3 sampler ──► generated text
                                                   │
                                                   ▼
                                     lexical feature marker (5 channels)
                                                   │
                                                   ▼
                                              dual-layer text
                                                   │
candidate text ──► generation detector ────────────┤
      │            (tokenizer + key)               │
      └──────────► lexical detector ───────────────┤
                   (text + key)                    ▼
                                          fixed fusion policy
                                                   │
                                                   ▼
                                      signed SM2/SM3 evidence passport
```

The two layers use independent subkeys derived from the identity's 32-byte
watermark master key:

```text
generation_key = HMAC-SM3(master, "CryptoTrio/fusion/generation/v1\0")
lexical_key    = HMAC-SM3(master, "CryptoTrio/fusion/lexical/v1\0")
```

This keeps the same identity file but prevents evidence from one layer from
being replayed as the other. Layer key IDs are published; the master key is not.

## Fusion policy

`dual-layer-evidence-v1` is intentionally a rule table, not a learned or
calibrated posterior:

| Generation | Lexical | Verdict | Grade |
| --- | --- | --- | --- |
| positive | positive | `dual_layer_confirmed` | A |
| positive | negative / insufficient | `generation_layer_confirmed` | B |
| negative / insufficient | positive | `lexical_layer_confirmed` | B |
| uncalibrated | not positive | `uncalibrated_generation_signal` | C |
| no positive / insufficient | no positive / insufficient | `no_evidence` or `partial_evidence` | D |

A generation score is only `positive` when the caller supplies a threshold that
matches the profile, key, tokenizer and length regime. Otherwise it remains
`uncalibrated` and cannot make a text grade B or A. The lexical layer keeps its
own threshold and minimum carrier count.

## Signed passport

`publish_passport` signs:

- the exact visible text (SM3 and SM2-with-SM3 through `RecordStore`);
- a digest of the full per-layer evidence;
- layer key IDs, policy version, verdict and grade.

`verify_passport` checks the signature, the trusted issuer, the body digest and
the evidence digest. Editing the displayed scores after signing changes the
digest and invalidates the passport even though the signature still verifies.
The signed envelope uses the existing `cryptotrio-proof-sm2-sm3-v1` schema and
`CryptoTrio-Research-v1` SM2 ID.

Passports are local evidence bundles, not a trusted timestamp or a public-key
infrastructure.

## CLI

From the repository root with `backend/` on `PYTHONPATH`:

```bash
# Imported text: lexical layer, signed passport.
python -m app.services.fusion mark \
  --input backend/examples/sample.txt \
  --output outputs/fusion-mark \
  --lex-min-evidence 10

# Detect both layers; omit --gm-threshold to keep the generation signal uncalibrated.
python -m app.services.fusion detect \
  --input outputs/fusion-mark/marked.txt \
  --model models/Qwen3.5-9B \
  --gm-threshold 0.52 \
  --format json

# Verify text + passport.
python -m app.services.fusion verify \
  --input outputs/fusion-mark/marked.txt \
  --passport outputs/fusion-mark/passport.json \
  --trusted-public-key outputs/fusion-mark/issuer-public.pem

# Render a saved passport.
python -m app.services.fusion render --passport outputs/fusion-mark/passport.json
```

`detect` loads no model for the lexical layer. When a tokenizer is available it
also scores the generation layer; the model weights are never needed for
detection.

## Demo

```bash
# CPU only, no checkpoint: lexical layer on an existing text.
python scripts/fusion_demo.py --no-model \
  --input backend/examples/sample.txt \
  --output outputs/fusion-demo-cpu --lex-min-evidence 10

# Full path: generate plain + hybrid-marked text, add the lexical layer,
# detect both, delete 10% of characters, and sign a passport.
python scripts/fusion_demo.py \
  --output outputs/fusion-demo \
  --gm-threshold 0.52 \
  --max-new-tokens 384
```

The full path loads the active checkpoint and requires enough device/system
memory. Apple Silicon uses a separate [MPS FP16 setup](research/setup-mps.md).
`--gm-threshold` is an experimental value, not
a calibration result for the new run.

## Would fusion improve results?

**Coverage and evidence strength: yes. Detection rate: not automatically.**

Expected gains:

1. **Imported text becomes verifiable.** The generation layer cannot mark text
   that was not sampled by the local model; the lexical layer can. This is the
   clearest product-level gain.
2. **A dual positive is stronger evidence.** Two independent keyed layers
   agreeing is more informative than either layer alone, and the passport makes
   that distinction explicit.
3. **Complementary failures.** The generation layer is strong on intact text but
   drops under edits; the lexical layer is invariant to tokenizer round-trips
   and can survive punctuation/whitespace changes. When one layer survives, the
   fused report can still return grade B.

Reasons not to promise a large accuracy increase:

- The lexical route abstained on 25 of 30 clean watermarked articles in
  `robustness-v1` because they had fewer than 20 independent carriers. Only 5/30
  were supported. A second layer that often abstains cannot lift detection much.
- The generation route detected 20/20 intact held-out samples but only 14/20
  after 10% character deletion in the recorded tournament run.
- An OR-style union can raise recall but also false positives. The policy
  therefore reports single-layer evidence as grade B instead of pretending both
  layers agreed.
- No dual-layer benchmark has been run. The current numbers come from separate
  experiments with different texts, keys, lengths and thresholds.

To measure it, run one controlled batch:

| Condition | Generation layer | Lexical layer | Purpose |
| --- | --- | --- | --- |
| plain | off | off | negative control |
| generation-only | on | off | existing baseline |
| lexical-only | off | on | imported-text route |
| dual | on | on | fusion effect |

Use identical prompts and seeds, disjoint calibration/evaluation prompts, then
apply the same deletion, carrier replacement, punctuation and truncation
attacks. Report per-layer status, fused verdict, abstention and Wilson intervals.
Until that exists, describe fusion as **coverage and evidence integration**, not
as a measured detection improvement.

## Limits

- Grades A–D are evidence labels, not probabilities of authorship.
- Generation thresholds are profile-, key-, tokenizer- and length-specific.
- Lexical evidence depends on carrier coverage; short texts abstain.
- SM2 proves possession of the issuer key and body integrity, not that the text
  is factually correct or human-authored.
