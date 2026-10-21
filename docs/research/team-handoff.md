# Local-model watermark technical handoff

This contribution owns **generation-time watermarking and its experiment /
cryptographic provenance implementation**. It does not deliver the team's
complete application. It is based on `origin/main` at
`ba052d816a1eede680289e548df8f26dd7f5508d`.

## Implemented scope

- Offline Qwen3.5-9B inference using a pinned official checkpoint, NF4 double
  quantization, BF16 compute, GPU decoder/head and CPU embedding offload.
- HMAC-SM3 keyed generation-time sampling: 30-layer tournament, one five-round
  two-draw league comparator, and their fixed 80:20 probability mixture.
- Independent tokenizer-based detection, context deduplication, short-input
  abstention, explicit uncalibrated evidence, separate empirical calibration.
- SM2-with-SM3 signed content records, SM3 body digests, SM4-CBC plus HMAC-SM3
  encrypted prompts, SQLite storage and a local authenticated audit chain.
- Reproducible Chinese prompts, paired experiments, deletion/prefix controls,
  recorded crypto checks, frozen calibration, machine-readable evidence.

The user selected hybrid as the research design. Direct `gm_reproduce.py`
generation and detection default to hybrid; always explicitly specify the
profile in integrations. Selection is not a claim of superior performance:
the six-prompt hybrid pilot had 4/6 plain false positives versus tournament's
2/6. Both detected 6/6 originals. The completed 140-output confirmation uses
60 calibration plain responses and 20 held-out prompts. Hybrid detected 20/20
originals with 0/20 plain false positives, versus tournament's 20/20 and 1/20;
deletion detection was 9/20 versus 10/20. These small differences do not
establish overall superiority. See [the confirmation report](confirmation-results-20261020.md).

No training/fine-tuning is performed. Novelty claims should describe the
implemented adaptation and empirical exploration, not an invention of the
original tournament method, HMAC, SM2, SM3 or SM4. Primary prior work:
[SynthID-Text paper](https://www.nature.com/articles/s41586-024-08025-4) and
[upstream SynthID Text implementation](https://github.com/google-deepmind/synthid-text).
This implementation differs in PRF, support filtering, repetition handling and
detector; it is not an unchanged reproduction.

## Team boundaries and integration

The `merge-test` integration now combines the main generation/provenance path
with the latest `feat/import-watermark-prototype`, including its natural-edit
robustness work. Both public interfaces are retained independently; this merge
does not activate a combined watermark or establish a combined detection gain.
See [integration boundaries](../watermark-integration.md).

| Team responsibility | This contribution provides | Next integration work |
| --- | --- | --- |
| Local generated text | Processor classes and offline model loader | Wrap one model worker; generate with selected profile and preserve exact response |
| Imported/existing text | `RecordStore.publish(..., origin="user_imported")` can sign it | Use teammate lexical/feature embedding if desired; do not claim generation-time watermark on an unchanged import |
| Candidate-text detection | Profile-specific detector without loading LLM | Load matching tokenizer/key; choose issuer/key and calibrated policy |
| Integrity/source evidence | `verify_proof` with independently trusted public keys | Register trusted issuers; keep signature validity distinct from watermark evidence |
| Edited-text evaluation | Raw samples and deterministic baseline deletion scores | Adapt teammate `scripts/attacks/*` to these texts; freeze attack seeds and recalibrate length regimes |
| API/UI and persistence | Python return dictionaries, public proof schema, SQLite primitive | Define API DTOs, permissions, worker serialization, record queries and audit presentation |
| Competition writing | Numeric evidence and honest limits | Cite counts/splits/model; collect blinded quality ratings; distinguish completed from pending work |

Keep the namespaces separate: this code uses `services.synthid`,
`services.provenance` and `core.gm`; teammate lexical/feature code uses
`services.watermark`. Both branches contain cryptographic capabilities, but
their encodings and policies are not interchangeable:

- This implementation uses OpenSSL PEM keys, DER signatures encoded as base64,
  and SM2 ID `CryptoTrio-Research-v1`.
- The inspected teammate `core.sm2` uses raw public-key coordinates, `(r,s)`
  signatures, and default SM2 ID `1234567812345678`.
- Agree on one envelope, ID, trusted-key registry and interoperability tests
  before converting keys/signatures or unifying audit records. Sharing the
  algorithm name alone does not make signatures interchangeable.

No general REST API is introduced by this PR. The API shapes in the interface
guide are integration guidance, not endpoints that already exist. The local
chat demonstration and frontend work remain outside this technical PR.

## Competition requirement mapping

| Requirement | Available evidence | Remaining technical work |
| --- | --- | --- |
| Detection by length/content | Original/prefix scoring and multiple Chinese topics | Length-specific thresholds, actual longer texts and larger held-out sets |
| False positives | Plain and single wrong-key probes, independent calibration splits | Human/other-model negatives, multiple keys/seeds; current small pilots do not substantiate 1% FPR |
| Human imperceptibility | Saved texts, blind-review export utility | Collect blinded judgments and semantic/naturalness ratings |
| Robustness | Seeded 10% character deletion and prefix evidence | Broader attacks, synonyms, rewriting and copy/paste; retain attack provenance |
| Source/integrity | Recorded original/modified/forged metadata/prompt recovery tests | Issuer lifecycle, revocation, multiple origins, independent verification |
| Processing performance | Generation/detection/publication timing | Matched length/hardware repetitions and end-to-end concurrent workload |

The immediate research priority is reliable calibration and error analysis.
The current GPU loader is tuned to the tested laptop, not a general memory
planner. Text quality and security certification are not established by the
included tests.

## Review and adoption

1. Review [interfaces](interfaces.md) and [data](data.md).
2. Run the CPU checks from [setup](setup.md); no model weights are needed.
3. Recount the committed results with `python scripts/check_research_evidence.py`.
4. Decide the shared provenance envelope and API adapter with the other branch.
5. Run model experiments manually only; preserve the completed confirmation
   and its frozen source files. Do not replace an active experiment checkout mid-run.

Setup helpers in this PR also support first installation without an existing
identity/model lock; this was tested with synthetic activation files. These
packaging fixes were made in an isolated checkout, not in the experiment checkout.
