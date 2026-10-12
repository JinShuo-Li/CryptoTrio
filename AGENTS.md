# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## Project

CryptoTrio is a competition system for **trusted provenance of AIGC Chinese text**, built on three pillars:

- **Key-driven Chinese text watermarking** — the research core.
- **Chinese commercial cryptography (SM2 / SM3 / SM4)** — for notarization, integrity, and confidentiality.
- **A full-stack web app** — generation, watermarking, verification, and audit.

Read [README.md](README.md) first. The original problem statement (in Chinese) is in [README.zh-CN.md](README.zh-CN.md).

## Tech stack (current direction)

**The implementation language is intentionally not fixed yet.** When you pick one, **prefer Python or C++**:

- **Python** — strongest fit for NLP-heavy watermarking, the web backend, data handling, and evaluation scripts.
- **C++** — strongest fit for performance-critical paths (crypto primitives, tight loops) or when the team/deployment environment favors it.

Working assumptions:

- **Backend:** to be decided (a Python web framework and/or C++ services).
- **Frontend:** Vue 3 + Vite + Element Plus.
- **Crypto:** Chinese commercial algorithms — SM2 / SM3 / SM4 (library chosen per language).
- **Watermarking:** Chinese segmentation + synonym lexicon + key-driven PRNG.
- **Deployment:** Docker Compose (single machine).

This is a direction, not a frozen contract. Once the language is fixed, update this file and both READMEs.

## Conventions

- **Docs language:** main docs are in English; Chinese companions mirror them as `*.zh-CN.md`. Keep the pair in sync when changing user-facing docs.
- **Code:** English identifiers and comments.
- **Formatting / linting:** to be decided when the backend and frontend are scaffolded.

## Git workflow

- **Never commit directly to `main`.** Create a dedicated branch (e.g. `feat/...`, `fix/...`, `docs/...`), commit there, then open a pull request.
- **Small, atomic Conventional Commits grouped by concern** (`type: subject`, e.g. `docs: add project scaffolding docs`). One concern per commit and per pull request.
- **Stage only intended files.** Do not blanket-stage with `git add -A` / `git add .`.
- **Preserve unrelated and pre-existing changes.** Ground edits against the actual file content; never use destructive Git recovery (`checkout --`, `reset --hard`, `clean -f`) to undo.
- **Do not create Git tags or GitHub releases unless asked.**

## Domain rules (important)

- **Use Chinese commercial crypto (国密) on protected paths.** Do not substitute RSA / AES / SHA for SM2 / SM4 / SM3 in the notarization, signature, and integrity flows.
- **Never hard-code or commit secrets, keys, or tokens.** Use `.env` (git-ignored); document required variables in `.env.example`.
- **Watermarking must preserve semantics and readability.** Any embedding change should be evaluated against a human-imperceptibility / naturalness criterion.
- **Detection must report a confidence** and support the required metrics: detection rate, false-positive rate, and robustness under edits.
- **Reproducibility matters.** Evaluation scripts should be deterministic and documented.

## Repository layout

See the layout section in [README.md](README.md). Code lives under `backend/`, `frontend/`, and `docs/`.

## Where to put code

The paths below follow the suggested layout and assume a Python backend; adjust them if another language is chosen.

- GM crypto wrappers → `backend/app/core/`
- Watermark embed / detect → `backend/app/services/watermark/`
- API routes → `backend/app/api/`
- Business logic → `backend/app/services/`
- Tests → `backend/tests/`

## Watermarking notes

The working direction is **key-driven synonym substitution**:

1. Derive a watermark bitstream / PRNG stream from a key (e.g. SM3 / HMAC).
2. Segment the Chinese text and locate replaceable words via a synonym lexicon.
3. Choose synonyms deterministically from the key, keeping semantics unchanged.
4. Add an error-correcting code and a synchronization scheme for robustness.
5. Detect with a statistical test (z-score / p-value) and report a confidence.

Keep the embed and detect sides sharing one module for the key stream, candidate selection, and lexicon, so they cannot drift apart.

## Testing

- Keep tests close to the code (e.g. `backend/tests/`); use the runner idiomatic to the chosen language (e.g. `pytest` for Python).
- Keep a benchmark / evaluation script that reports the watermark metrics and is reproducible.

## Commands

_TODO — fill in as the project is scaffolded._

## Things to avoid

- Breaking the "English main docs + `*.zh-CN.md` mirror" convention.
- Introducing a hard dependency on a local GPU or a large local model without discussion — text generation is planned via a remote API.
- Committing generated artifacts, databases, or logs (see `.gitignore`).
