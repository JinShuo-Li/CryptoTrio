# CryptoTrio

**A trusted-provenance system for AIGC text, built on Chinese commercial cryptography (SM2 / SM3 / SM4) and key-driven Chinese text watermarking.**

> 简体中文文档：[README.zh-CN.md](README.zh-CN.md)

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

*The full original Chinese text — including required knowledge and equipment — is kept in [README.zh-CN.md](README.zh-CN.md).*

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
| Backend | Python + FastAPI + Uvicorn + Pydantic |
| Database | SQLite (zero-config, single file) |
| Auth | JWT |
| Chinese commercial crypto | `gmssl` / `snowland-smx` (SM2 / SM3 / SM4) |
| Chinese text watermarking | `jieba` / `HanLP` + synonym lexicon + key-driven PRNG |
| Text generation | Remote large-model API |
| Error correction | `reedsolo` or a small custom repetition code |
| Deployment | Docker Compose (single machine) |

## Suggested repository layout

> Also loosely constrained — feel free to reorganize.

```
CryptoTrio/
├── docker-compose.yml
├── .env.example
├── AGENTS.md
├── README.md
├── README.zh-CN.md
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── main.py
│       ├── core/          # config, JWT, GM crypto wrappers
│       ├── api/           # auth / generate / watermark / verify / audit
│       ├── models/        # database models
│       ├── schemas/       # request / response schemas
│       └── services/      # business logic (LLM, watermark, notarize)
├── frontend/
│   ├── Dockerfile
│   └── src/
└── docs/
```

## Development notes

- **Watermarking (the core).** A workable direction is *key-driven synonym substitution*: derive a watermark bitstream from a key (e.g. via SM3 / HMAC), locate replaceable words using a Chinese segmenter and a synonym lexicon, and pick synonyms deterministically from the key. Add an error-correcting code and a synchronization scheme for robustness against edits, and decide detection with a statistical test (z-score / p-value). See [AGENTS.md](AGENTS.md) for more detail.
- **Cryptography.** Use the Chinese commercial algorithms (SM2 / SM3 / SM4) on the protected paths — not RSA / AES / SHA. Never commit real keys or secrets.
- **Evaluation.** Keep the detection-rate / false-positive / robustness experiments scriptable so results are reproducible for the final report.

## Getting started

_TODO — scaffolding in progress._

## Status

Early scaffolding. See [AGENTS.md](AGENTS.md) for contributor and agent guidance.
