# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## Project

CryptoTrio is a competition system for **trusted provenance of AIGC Chinese text**, built on three pillars:

- **Key-driven Chinese text watermarking** — the research core.
- **Chinese commercial cryptography (SM2 / SM3 / SM4)** — for notarization, integrity, and confidentiality.
- **A full-stack web app** — generation, watermarking, verification, and audit.

Read [README.md](README.md) first. The original Chinese competition statement is preserved in [README.zh-CN.md](README.zh-CN.md). The original project proposal is available in English in [docs/proposal.md](docs/proposal.md).

## Tech stack (current direction)

**The current backend language is Python (3.10+).** The migrated watermark prototype uses the standard library and requires OpenSSL SM3 support. It has no third-party runtime dependencies. C++ remains an option for future performance-critical code.

Working assumptions:

- **Backend:** Python watermark service and CLI; the web framework is still to be implemented (FastAPI is suggested).
- **Local demo:** `scripts/local_watermark.py` serves `frontend/local-watermark/` on loopback, with independent Hybrid/lexical switches and detection. See `docs/local-watermark-ui.md`; model weights load only on first generation.
- **Frontend:** Vue 3 + Vite + Element Plus.
- **Crypto:** Chinese commercial algorithms — SM2 / SM3 / SM4 (library chosen per language).
- **Watermarking:** 24 original expression groups, 24 weighted domain noun groups (including six cryptography aliases), and 18 contextual prose groups + HMAC-SM3 + local context normalization; optional model review. Independent channels cover every registered group using pinyin, strokes, radicals, terminology, and lexical prose. Shared hardcoded guards protect technical compounds and limit contextual replacements. Weights control public carrier sampling, not evidence votes. See `docs/domain-lexicon.md` and `docs/prose-carriers.md`. Segmentation, learned style/key routing, error correction, and calibrated statistical detection are future work.
- **Generation-time research:** optional token sampling watermarks in `backend/app/services/synthid/`; SM2/SM3/SM4 provenance in `backend/app/core/gm.py` and `backend/app/services/provenance.py`. Keep these interfaces separate from the standard-library lexical watermarker. See `docs/watermark-integration.md`.
- **Optional fusion:** `app.services.fusion` explicitly composes both watermark routes and signs a layered passport; see `docs/fusion.md`. Standalone interfaces remain available.
- **Optional Apple Silicon inference:** the shared loader supports MPS with FP16. CUDA/XPU NF4 and explicit `mps-fp16` profiles stay separate; see `docs/research/setup-mps.md`. Hardware and model/precision changes require separate evaluation and calibration.
- **Optional Cilin lexicons:** standalone lexical and independent-channel markers accept instance-local experimental catalogs via `--lexicon-file`; the default 66 groups remain pinned. See `docs/cilin-expansion.md`. Preserve the distinction between automatic screening, agent review, and human validation.
- **Deployment:** Docker Compose (single machine).

The web stack remains a direction, not a frozen contract. Keep this file and README.md aligned with implementation changes.

## Conventions

- **Docs language:** new documentation is in English. Preserve the existing Chinese README and original competition statement; do not delete them as part of language cleanup.
- **Code:** English identifiers, comments, and docstrings. Chinese text is allowed as functional data in the watermark lexicon, model prompts, examples, and test fixtures.
- **Formatting / linting:** no configured formatter or linter yet; preserve the existing Python style. Tests use standard-library `unittest`.

## Git workflow

- **Never commit directly to `main`.** Create a dedicated branch (e.g. `feat/...`, `fix/...`, `docs/...`), commit there, then open a pull request.
- **Small, atomic Conventional Commits grouped by concern** (`type: subject`, e.g. `docs: add project scaffolding docs`). One concern per commit and per pull request.
- **Stage only intended files.** Do not blanket-stage with `git add -A` / `git add .`.
- **Preserve unrelated and pre-existing changes.** Ground edits against the actual file content; never use destructive Git recovery (`checkout --`, `reset --hard`, `clean -f`) to undo.
- **Do not create Git tags or GitHub releases unless asked.**

## Domain rules (important)

- **Use Chinese commercial crypto on protected paths.** Do not substitute RSA / AES / SHA for SM2 / SM4 / SM3 in the notarization, signature, and integrity flows.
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
- Generation-time watermark → `backend/app/services/synthid/`
- Dual-layer fusion and passports → `backend/app/services/fusion/`
- Tests → `backend/tests/`
- CLI → `backend/app/services/watermark/cli.py` (`python3 -m app.services.watermark`)
- Sample text → `backend/examples/`
- Usage and original proposal → `docs/` (English only)

## Watermarking notes

The working direction is **key-driven synonym substitution**:

1. Derive a watermark bitstream / PRNG stream from a key (e.g. SM3 / HMAC).
2. Segment the Chinese text and locate replaceable words via a synonym lexicon.
3. Choose synonyms deterministically from the key, keeping semantics unchanged.
4. Add an error-correcting code and a synchronization scheme for robustness.
5. Detect with a statistical test (z-score / p-value) and report a confidence.

Keep the embed and detect sides sharing one module for the key stream, candidate selection, and lexicon, so they cannot drift apart.

## Testing

- Keep tests close to the code (e.g. `backend/tests/`); use the existing standard-library `unittest` runner for the Python prototype.
- Keep a benchmark / evaluation script that reports the watermark metrics and is reproducible.

## Commands

From the repository root:

```bash
cd backend
python3 -m app.services.watermark demo
python3 -m unittest discover -s tests -v
python3 -m app.services.watermark demo --scheme features
python3 -m app.services.watermark.evaluate --seed 42 --trials 4
```

Optional fusion commands, from the repository root with GM dependencies installed:

```bash
PYTHONPATH=backend python3 -m app.services.fusion mark --input backend/examples/sample.txt --output outputs/fusion-mark
PYTHONPATH=backend python3 scripts/fusion_demo.py --no-model --input backend/examples/sample.txt --output outputs/fusion-demo
```

For an optional editable install, run `python3 -m pip install -e ./backend` from the root in your virtual environment; then use `aigc-watermark`. See [docs/watermark.md](docs/watermark.md) for embedding, detection, and model review. The CLI reads `WATERMARK_MODEL_API_KEY` from the process environment and does not load `.env` automatically.

See [docs/feature-watermark.md](docs/feature-watermark.md) for the fixed-key
experiment. Its built-in fixtures are synthetic, not a research benchmark;
experiment keys are public and must never be used for publication. Feature
data/code changes require a feature-version bump.

## Things to avoid

- Deleting the existing Chinese README during language cleanup or adding non-English code comments or docstrings.
- Introducing a hard dependency on a local GPU or a large local model without discussion — text generation is planned via a remote API.
- Committing generated artifacts, databases, or logs (see `.gitignore`).
