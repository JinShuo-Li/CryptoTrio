# Watermark experiments

Home for the folder-based Chinese-text watermark experiments. It bundles the
runner code, the frozen A/C corpus, and a configuration-driven matrix wrapper so
the robustness matrix is reproducible from one place.

Read [../docs/txt-watermark-experiments.md](../docs/txt-watermark-experiments.md)
for the full protocol, metrics, and limitations. This file only explains the
layout and how to drive the matrix.

## Layout

| Path | Contents |
| --- | --- |
| `watermark_txt_batch.py` | Batch runner: `plan` / `run` / `report` (moved from `scripts/`). |
| `experiment.py` | Deterministic editing and statistics shared by the runner. |
| `run_matrix.py` | Config-driven wrapper that expands `config/*.json` into runner arguments. |
| `config/matrix-a-c.json` | Frozen A/C matrix policy (corpus, assets, seeds, attacks, outputs). |
| `config/matrix-bd-first18.json`, `config/matrix-bd-other18.json` | B/D matrix policies; two generation keys, two runs. |
| `corpus/A/` | 36 plain (group A) articles, exact original bytes. |
| `corpus/C/` | 36 lexical-watermarked (group C) articles produced from A. |
| `corpus/B/first18/`, `corpus/B/other18/` | 36 Qwen generation-watermarked articles, split by generation key. |
| `corpus/index-a.csv` | A metadata (ids, themes, lengths, SM3 digests). |
| `corpus/index-c.csv` | C metadata with A/C detection evidence from the earlier run. |
| `corpus/index-b.csv` | B metadata (ids, themes, lengths, key group, SM3 digests). |
| `assets/` | Reference profile (committed) and the git-ignored broad lexicon; see [assets/README.md](assets/README.md). |
| `keys/` | All secret key material (git-ignored except its README); see [keys/README.md](keys/README.md). |
| `results/` | Curated per-run summaries (tracked) with report, metrics, and provenance. |
| `runs/` | Full matrix run output (git-ignored). |
| `reports/` | Merged report output (git-ignored). |

A/C uses a DeepSeek plain-text baseline, not a same-generator Qwen baseline: A is
"no watermark", C is "lexical watermark". B/D uses Qwen3.5-9B generation-time
watermarking: B is "generation watermark", D is B plus the lexical watermark. The
A/C corpus was run through the full nine-condition matrix; see the Results
section.

B/D was generated with **two** Hybrid keys, so the 36 articles cannot share one
generation key: `first18` (DL/ED/ST) uses the key in
`b-group-detector-key(1).json`, `other18` (TR/CT/EX) uses `gm-identity.json`'s
`watermark_key`. Both key files are git-ignored. Detect each group with its own
run; the runs cannot be merged (different generation-key tag).

## Groups

| Declaration | Imported group | Postprocessed group |
| --- | --- | --- |
| `--input-group plain` (default) | A: no watermark | C: lexical watermark |
| `--input-group generation` | B: generation watermark | D: generation + lexical |

`config/matrix-a-c.json` encodes the A/C (plain) matrix; the two `matrix-bd-*.json`
configs encode B/D (`--input-group generation`) with `calibration`, `detectors`
(`gm_model`, `gm_key_file`, `gm_profile`) and the same nine-condition attacks.

## Commands

Plan first (no API calls, verifies the 720-state / attack matrix):

```bash
python3 experiments/run_matrix.py plan
```

Inspect the resolved arguments without executing:

```bash
python3 experiments/run_matrix.py plan --print-arguments
```

Execute the full matrix (calls DeepSeek for wording attacks and fluency review):

```bash
python3 experiments/run_matrix.py run
```

Merge the run into a report:

```bash
python3 experiments/run_matrix.py report
```

`--output-dir` overrides the run directory (or the report directory for
`report`); `--runs a b` merges several run directories. For the raw runner
without the config wrapper, see the guide in `docs/`.

## Results

The consolidated report for all completed runs is
[`results/matrix-results-report.md`](results/matrix-results-report.md). It covers
the A/C lexical run and the two B/D generation+lexical runs, compares the
watermark methods, and states what the current calibration can and cannot
conclude.

Per-run machine-readable summaries and runner reports are under
`results/a-c-matrix-v1/`, `results/bd-first18-v1/`, and `results/bd-other18-v1/`;
the two shorter per-run write-ups are `results/a-c-matrix-v1/summary.md` and
`results/bd-matrix-summary.md`. Full raw runs are under `runs/` (git-ignored).

## Reproducibility notes

- The runner re-embeds C from A; it does not consume `corpus/C/` as input.
  Regenerating C with a fresh output directory repeats model-fluency review
  calls, so the regenerated C can differ in individual substitutions. Compare
  against `corpus/C/` to quantify drift.
- `run` needs `DEEPSEEK_API_KEY` in the environment or the repo `.env`.
  `plan` never calls the API and works without a key.
- The named public key and broad lexicon must match the reference profile;
  see `assets/README.md`. The key is an experiment key, not for production.
- B/D detection needs the Qwen3.5-9B **tokenizer** at `models/Qwen3.5-9B`
  (only the ~23 MB tokenizer, not the weights) and `torch`+`transformers`; use
  the `.venv-mps` environment (`requirements-mps.txt`). Detection runs on CPU;
  MPS is not required.
- B/D calibration reuses the DeepSeek A corpus, a different generator with the
  same 36 prompts (test families namespaced `QB-*` to pass the overlap guard).
  This is a documented deviation from the protocol, per experiment instruction.

## Tests

```bash
cd backend
python3 -m unittest discover -s tests -p test_txt_batch.py -v
```
