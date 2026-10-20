# Python and CLI interfaces

All paths below are relative to the repository. Add `backend/` to `PYTHONPATH`
or install the backend package. Processor imports require the research runtime;
provenance requires cryptography and an OpenSSL executable with SM2/SM3 support.
No HTTP endpoint is implemented here.

## Generation

```python
from app.services.synthid.hybrid import HybridProcessor
from transformers import LogitsProcessorList

processor = HybridProcessor(
    watermark_key, prompt_length=inputs.input_ids.shape[1],
    enabled=True, temperature=0.8, top_k=40, top_p=0.95,
)
output = model.generate(
    **inputs, do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
    repetition_penalty=1.0, max_new_tokens=512, use_cache=True,
    logits_processor=LogitsProcessorList([processor]),
)
```

`watermark_key` is exactly 32 secret bytes obtained from trusted local key
storage. Use a **fresh processor per generation**: it holds seen contexts and
counters. Batch size is one. Neutral Transformers sampling settings avoid
applying temperature/top-k/top-p twice. The shared loader returns
`(tokenizer, model, device)` from `scripts/local_model.py`; adapters must honor
its offload hooks rather than moving the entire quantized model with `.to()`.

| Mechanism | Processor / detector | Exact profile |
| --- | --- | --- |
| Tournament | `GMProcessor`, `GMDetector` in `synthid.gm` | `tournament-hmac-sm3-h4-m30-v1` |
| League | `LeagueProcessor`, `LeagueDetector` in `synthid.league` | `league-hmac-sm3-h4-r5-prototype` |
| Hybrid | `HybridProcessor`, `HybridDetector` in `synthid.hybrid` | `hybrid-hmac-sm3-h4-m30-r5-a80-v1` |

Hybrid computes `0.8*T(p) + 0.2*L(p)` from the same filtered probability `p`.
T has 30 sequential binary layers; L is a five-round majority comparison of
two draws. The first four response tokens and repeated contexts are skipped.
These are unequal compute/bit budgets. No claims about matching the original
paper's full implementation or about general algorithm superiority are made.

## Detection

```python
from app.services.synthid.hybrid import HybridDetector

ids = tokenizer.encode(candidate_text, add_special_tokens=False)
evidence = HybridDetector(watermark_key, min_tokens=32).score(
    ids, eos_token_ids=tokenizer.all_special_ids,
)
```

Only the tokenizer, candidate text, matching profile and watermark key are
needed; the LLM, original text, prompt and generation state are not required.

| Field | Meaning |
| --- | --- |
| `profile` | Exact scoring mechanism/version |
| `tokens`, `effective_tokens` | Token count and unique scored context positions |
| `mean_g` | Raw statistic; hybrid uses 0.8 mean tournament bits + 0.2 mean league bits |
| `layer_means` | Per-bit averages; hybrid's first 30 are tournament, final 5 league; unweighted average is not its final score |
| `component_mean_g`, `score_rule` | Hybrid evidence decomposition |
| `status` | `uncalibrated` means enough evidence to score; `insufficient_evidence` means abstain |
| `calibrated`, `source_probability` | Standalone values are `false`, `null` |

A detector's `uncalibrated` status is not a positive watermark decision. An
application decision needs a frozen threshold with matching tokenizer/profile,
key policy, length regime and calibration provenance. Threshold transfer
between these mechanisms or historical model versions is unsupported.
Keep exact visible-text bytes for signing: normalization or whitespace
changes after publication are changes to the signed body. Historical
raw-token/visible-text roundtrip differences are documented in the checkpoint.

## Publication, verification and retrieval

```python
from app.core.gm import load_identity
from app.services.provenance import RecordStore, verify_proof

identity = load_identity("private/gm-identity.json")  # local initialization/reuse
store = RecordStore("private/gm-records.sqlite3", identity)
proof = store.publish(text, prompt, watermark_metadata, "local_model_generated")
verification = verify_proof(text, proof, trusted_public_keys)
record = store.get(proof["payload"]["record_id"])
audit = store.audit_status()
```

`publish(text, prompt, watermark, origin)` accepts origin
`local_model_generated` or `user_imported`. Nonempty text and prompt are capped
at 200,000 Python characters. `watermark` allows top-level fields:
`profile`, `key_id`, `model_id`, `model_revision`, `tokenizer_sm3`, `sampling`.
Hybrid weights/rule are stored in `sampling.hybrid`. Use only public sampling
metadata: nested sampling dictionaries are caller-owned and are not a secret
redaction service.

Proof envelope: `payload`, `public_key_pem`, `signature_der_base64`.
Signed payload fields: `schema`, `record_id`, `created_utc`, `body_sm3`,
`issuer_id`, `signature_algorithm`, `sm2_id`, `private_metadata_sm3`, `origin`,
`watermark`. Schema is `cryptotrio-proof-sm2-sm3-v1`, signature algorithm is
`SM2-with-SM3`, and SM2 ID is `CryptoTrio-Research-v1`. Serialization uses
`app.core.gm.canonical`: sorted compact UTF-8 JSON with non-ASCII preserved.
The created time is a local declaration, not a trusted timestamp service.

`verify_proof(text, proof, trusted_public_keys)` takes a list of independently
trusted PEM strings. It returns `signature_valid`, `trusted_source`,
`body_matches_claim`, `integrity`, `record_id`, `error`.

- `authenticated_match`: valid signature, trusted issuer and matching body.
- `modified_since_signed`: valid trusted signature but body digest differs.
- `unverified`: malformed/invalid proof or untrusted issuer.

The public key embedded in a proof is never automatically trusted.
`RecordStore.verify` returns the same result and writes an audit event.
`get` returns `text`, `proof`, `encrypted_metadata` and audits the query;
an unknown ID raises `KeyError`.
`recover_prompt(record_id)` is a privileged local operation; do not expose it
as an unauthenticated API. The CLI exports public body/proof only.

SM4 protects stored prompts, not every text field: published text remains
plaintext. Encryption uses a fresh IV, SM4-CBC, PKCS#7 and HMAC-SM3
encrypt-then-MAC with record-bound associated data. Watermark, SM2, SM4 and MAC
keys are distinct. The audit HMAC chain detects internal modifications but
does not detect tail truncation without an external anchor. Key rotation,
access controls and multi-user issuer management are integration work.

## CLI

```text
gm_reproduce.py generate --mechanism hybrid --mode paired --prompts FILE --limit N --max-new-tokens 512 --seed INTEGER --output NEW_DIRECTORY
gm_reproduce.py detect --mechanism hybrid --input UTF8_FILE [--model TOKENIZER_DIRECTORY] [--identity LOCAL_IDENTITY]
gm_reproduce.py verify --input UTF8_FILE --proof PROOF_JSON --trusted-public-key TRUSTED_PEM
gm_reproduce.py records [--record-id UUID]
```

Generation modes: `paired` (default), `plain`, `watermarked`. Profiles:
`hybrid` (default), `tournament`, `league`. Generate accepts an explicit local
identity/database path; all generation is offline after model setup.
Generation returns nonzero on failed samples; successful samples are flushed
to JSONL. Verification returns 0 only for `authenticated_match`, otherwise 2.
Other malformed configuration/I/O errors propagate as nonzero exits.
Outputs must be fresh; partial generation is not automatically resumed.

For an API adapter, preserve separate `watermark_evidence`,
`integrity_verification`, `issuer_trust` and `record_id` fields. Do not collapse
raw scores into a made-up source-confidence percentage. The existing record
lookup requires an ID; arbitrary edited text does not automatically recover
the correct record or issuer.
