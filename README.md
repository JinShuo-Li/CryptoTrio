# CryptoTrio

**A trusted-provenance system for AIGC text, built on Chinese commercial cryptography (SM2 / SM3 / SM4) and key-driven Chinese text watermarking.**

> 简体中文文档：[README.zh-CN.md](README.zh-CN.md)

## Local generation and detection UI

The [local two-layer UI](docs/local-watermark-ui.md) connects local Qwen to
independently switchable Hybrid generation watermarking and lexical substitution,
with separate detectors and evidence reporting. On Windows, run
`scripts/open-local-watermark.ps1` with a prepared local runtime directory.

## Generation-time watermark research handoff

The optional local-model contribution adds tournament, five-round league and
fixed 80:20 hybrid HMAC-SM3 watermarking, independent detectors, SM2/SM3 content
proofs and SM4-protected prompts. It complements the existing lexical/import
path. Start with [the team integration guide](docs/research/team-handoff.md),
[interfaces](docs/research/interfaces.md), [data and results](docs/research/data.md),
and [setup](docs/research/setup.md). Intel XPU hosts can use the
[XPU setup guide](docs/research/setup-xpu.md); Apple Silicon hosts can use the
[MPS setup guide](docs/research/setup-mps.md) with a separate FP16 environment.
The hybrid is the selected research design;
an accuracy advantage has not been established. The completed 140-output
[confirmation](docs/research/confirmation-results-20261020.md) observed hybrid
original detection of 20/20 and plain false positives of 0/20, with numerical
evidence and a model-free recount command.

The separately published [18-text B-group corpus](docs/research/four-group-b-20261021.md)
preserves generation-watermarked outputs for three study themes, their original
prompts and frozen code. It has no length-based selection or new detection results.

## Dual-layer fusion

`backend/app/services/fusion/` composes the two routes: hybrid generation-time
sampling plus the lexical feature channels, independent per-layer detection, a
fixed evidence policy, and a signed SM2/SM3 passport that covers both layers.
Imported text gets the lexical layer; locally generated text can carry both.
This is an integration and evidence-strength step, not a measured accuracy gain.
See [docs/fusion.md](docs/fusion.md) for the policy, CLI, demo and limits.

## TXT experiment runner

`experiments/watermark_txt_batch.py` reads a TXT folder, preserves imported articles,
embeds and detects lexical watermarks, runs the nine-condition robustness matrix,
and exports paired detection/quality/cost reports. Matching generation-watermarked
inputs support B/D alongside A/C, with optional generation detection and SM2/SM4
artifacts. Start with a no-API `plan`; see
[the batch experiment guide](docs/txt-watermark-experiments.md) for calibration,
the existing 36-article corpus, commands, metrics, and limitations.

---

## What is this?

CryptoTrio is a competition project for the **Cryptographic Application Technology** track. The goal is an end-to-end system that makes AI-generated Chinese text *trustworthy and traceable*:

- **Generate or import** text from a user prompt.
- **Watermark** it with a *key-driven* scheme that hides a detectable provenance signal while preserving semantics and readability.
- **Notarize** content with Chinese commercial cryptography — digests (SM3), signatures (SM2), and encryption (SM4).
- **Verify** on demand: output the watermark detection result, source trust level, integrity result, and traceability information.
- **Manage & audit**: a visual admin UI plus logs covering the full generate → mark → verify → query lifecycle.

## Original problem statement (summary)

> **Title:** Trusted-provenance system for AIGC content based on Chinese commercial cryptography signatures and key-driven Chinese text watermarking
> **Track:** Cryptographic Application Technology

The system integrates text generation, watermark processing, cryptographic notarization, source verification, tamper detection, and audit management. It supports prompt-driven generation or import of text, then applies a **key-driven Chinese text watermark** that keeps the text semantic and readable while carrying a detectable, implicit provenance feature. **Chinese commercial cryptographic algorithms** protect the content and related metadata through digests, signatures, and encryption, enabling source authentication, integrity verification, and sensitive-information protection. The system analyzes a text under inspection and reports the watermark detection result, source trust level, integrity result, and traceability information, together with a visual management UI and audit logs.

The original Chinese competition statement is preserved in [README.zh-CN.md](README.zh-CN.md). The [project proposal](docs/proposal.md) includes required knowledge, equipment, target metrics, and the implementation plan.

## Evaluation metrics

1. **Watermark detection rate** — share of watermarked texts correctly identified, tested across different text lengths and content conditions.
2. **False positive rate** — share of unwatermarked texts incorrectly flagged as watermarked.
3. **Human imperceptibility** — blind tests measuring whether humans can distinguish original from watermarked text (stealthiness / impact on naturalness).
4. **Watermark robustness** — change in detection performance under common edits such as deletion, synonym substitution, and local rewriting.
5. **Integrity & provenance accuracy** — correctness of integrity and source authentication for original, tampered, and differently-sourced texts.
6. **System performance** — processing time and runtime stability of watermark embedding, detection, crypto operations, and end-to-end verification.

## Suggested tech stack

> These are **suggestions, not a binding specification**. Adjust freely as the project evolves.

| Layer | Suggestion |
| --- | --- |
| Frontend | Vue 3 + Vite + Element Plus + ECharts |
| Backend | Python 3.10+ standard-library watermark prototype; FastAPI + Uvicorn + Pydantic planned for the web API |
| Database | SQLite (zero-config, single file) |
| Auth | JWT |
| Chinese commercial crypto | `gmssl` / `snowland-smx` (SM2 / SM3 / SM4) |
| Chinese text watermarking | `jieba` / `HanLP` + synonym lexicon + key-driven PRNG |
| Text generation | Remote large-model API |
| Error correction | `reedsolo` or a small custom repetition code |
| Deployment | Docker Compose (single machine) |

## Repository layout

```
CryptoTrio/
├── .env.example
├── AGENTS.md
├── README.md
├── README.zh-CN.md
├── backend/
│   ├── pyproject.toml
│   ├── app/
│   │   ├── core/crypto.py          # random keys and HMAC-SM3
│   │   └── services/watermark/    # embed, detect, lexicon, review, CLI
│   ├── tests/
│   └── examples/sample.txt
├── frontend/                     # reserved for the web UI
├── scripts/                      # reserved for project scripts
└── docs/
    ├── watermark.md
    ├── feature-watermark.md
    └── proposal.md
```

Future web scaffolding can add `backend/app/api/`, `models/`, `schemas/`, and `main.py`, plus frontend sources and Docker Compose deployment.

## Development notes

- **Watermarking (the core).** A workable direction is *key-driven synonym substitution*: derive a watermark bitstream from a key (e.g. via SM3 / HMAC), locate replaceable words using a Chinese segmenter and a synonym lexicon, and pick synonyms deterministically from the key. Add an error-correcting code and a synchronization scheme for robustness against edits, and decide detection with a statistical test (z-score / p-value). See [AGENTS.md](AGENTS.md) for more detail.
- **Cryptography.** Use the Chinese commercial algorithms (SM2 / SM3 / SM4) on the protected paths — not RSA / AES / SHA. Never commit real keys or secrets.
- **Evaluation.** Keep the detection-rate / false-positive / robustness experiments scriptable so results are reproducible for the final report. See [the robustness workflow](docs/watermark-robustness.md) for frozen baselines, independent attack scripts, and paired reports.

The [natural-edit evaluation](docs/natural-edit-evaluation.md) adds bounded
proofreading and local wording changes, with saved prompts, strict patch budgets,
paired original/watermarked controls, and offline detection reports.
Its first breadth × edit-intensity parameter pilot is driven by
`scripts/watermark_natural_grid.py` and reports edit coverage separately from
watermark survival.

The generation-time and lexical watermark interfaces remain independently callable.
See [the integration boundaries](docs/watermark-integration.md) for entry points,
dependency isolation, and the planned comparison conditions.

## Getting started

The migrated watermark prototype has no third-party runtime dependencies. Use Python 3.10+ linked to OpenSSL with SM3 support. From the repository root:

```bash
cd backend
python3 -m app.services.watermark demo
python3 -m unittest discover -s tests -v
```

To process the bundled sample, continue in `backend/`:

```bash
python3 -m app.services.watermark init-key
python3 -m app.services.watermark embed --input examples/sample.txt --output watermarked.txt
python3 -m app.services.watermark detect --input watermarked.txt
```

Keys and generated outputs are ignored by Git. Existing key and output files are never overwritten. To install in your own virtual environment, run `python3 -m pip install -e ./backend` from the repository root; the CLI is then available as `aigc-watermark`.

See the [watermark guide](docs/watermark.md) for optional model review, programmatic use, detection fields, and limitations. The [original proposal](docs/proposal.md) records future goals. Optional model authentication is documented in [`.env.example`](.env.example); export the variable before running the CLI, which does not automatically load `.env`.

For controlled carrier experiments, see [controlled corpus generation](docs/corpus-generation.md). The DeepSeek-backed generator requires `DEEPSEEK_API_KEY` and writes a JSONL corpus with a reproducibility manifest. The repository-level demo script can run generation, coverage, embedding, and detection in one command.

For vocabulary discovery from natural prose, see the [cryptography corpus pilot](docs/cryptography-corpus.md).
Run `python3 scripts/cryptography_corpus.py plan` to write its ten-topic catalog,
then `python3 scripts/cryptography_corpus.py generate` to request articles and
compute vocabulary and carrier coverage. This script accepts the API key from
the root `.env`; prompts have no watermark vocabulary or evidence quota.

For a local synonym-dictionary expansion workflow, see
[Cilin cleaning and contextual candidate discovery](docs/cilin-discovery.md).
It separates conflicting entries and proposes review-only phrase and function-expression
candidates without changing the runtime watermark lexicon.
The [experimental expansion](docs/cilin-expansion.md) adds an explicit
`--lexicon-file` option for audited phrase/construction trials while preserving
the default catalog.
The broad Cilin pilot also provides an 18,521-group experimental catalog,
searchable HTML/CSV/Markdown pair exports, and a resumable DeepSeek cross-domain
comparison. See the [broad dictionary workflow](docs/cilin-expansion.md#broad-dictionary-and-cross-domain-pilot).
Optional [per-position fluency review](docs/watermark.md#permissive-fluency-review)
accepts basically readable substitutions, with one candidate per request and
persistent judgment caching. The strict semantic-review mode remains available.

The `analyze` command exposes deterministic text statistics for calibration,
and `embed --audit-output [file]` writes an HMAC-SM3 integrity record with text
digests and model metadata. Passing `--audit-sm2-private-key` additionally
attaches a publicly verifiable SM2 signature. The audit record does not store
raw prompts.
Detection JSON includes an uncalibrated `confidence` object with evidence
strength, Z score and fair-bit null p-value. `detect --format text` prints a
readable summary; these scores are not source probabilities. See
[confidence and evidence strength](docs/watermark.md#confidence-and-evidence-strength).

For comparison against actual ordinary-text controls, use
[`detect --reference-file`](docs/watermark.md#reference-based-watermark-probability).
This mode replaces the fixed hit-rate cutoff with beta-binomial reference
odds and an explicit watermark prior. Its model-conditional probabilities
remain uncalibrated; paired article and domain holdouts are reproducible
without further API calls.

An experimental [fixed-key feature baseline](docs/feature-watermark.md) adds
pinyin, stroke, and radical feature channels. Use `demo --scheme features` from
`backend/`, or compare it with the lexical scheme using
`python3 -m app.services.watermark.evaluate --seed 42 --trials 4`. The built-in
evaluation is synthetic; it does not establish real-world detection rates.
The `feature-channels` scheme gives pinyin, stroke, radical, terminology, and lexical prose carriers
separate owner groups and reports per-channel detection scores; it is intended
for controlled channel experiments and still uses the fixed expression lexicon.
Use `python3 -m app.services.watermark coverage --input [corpus.jsonl]` to
measure carrier coverage, and add
`--include-independent` to the reproducible evaluator to include all five
independent channels.

The [domain terminology experiment](docs/domain-lexicon.md) adds 24 weighted
noun pairs in information security, software engineering, machine learning,
and cryptography.
Weights control carrier sampling rather than multiplying detection evidence.
The [contextual prose expansion](docs/prose-carriers.md) adds 18 conditional,
action, and participant pairs and enables all five previously unassigned
expression groups. Shared hardcoded guards protect technical compounds before
embedding and detection.
Inspect them with `lexicon-catalog --domain machine-learning` from `backend/`,
or run `python3 scripts/controlled_pipeline_demo.py --offline --domain machine-learning`
from the repository root.

## Status

Working Python watermark prototype migrated from AIGC: HMAC-SM3 expression selection, embedding, blind detection, optional model review, CLI, sample text, text statistics, audit records, SM2 audit signatures, and standard-library unit tests. A fixed-key feature baseline, independently controlled channels, ensemble channel, and reproducible paired evaluation are available; style/VAE key routing is not implemented. Detection thresholds remain uncalibrated; the feature baseline's analytical null p-value is not a source probability. The offline demo uses mechanical substitutions without semantic review. The optional generation-time research path also provides SM4-protected prompt storage and signed content records. Web APIs and error-correcting codes remain planned; each watermark profile requires its own calibration. See [AGENTS.md](AGENTS.md) for contributor and agent guidance.
