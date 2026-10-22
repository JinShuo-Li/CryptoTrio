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
| `corpus/A/` | 36 plain (group A) articles, exact original bytes. |
| `corpus/C/` | 36 lexical-watermarked (group C) articles produced from A. |
| `corpus/index-a.csv` | A metadata (ids, themes, lengths, SM3 digests). |
| `corpus/index-c.csv` | C metadata with A/C detection evidence from the earlier run. |
| `assets/` | Reference profile plus the git-ignored experiment key and lexicon; see [assets/README.md](assets/README.md). |
| `results/` | Curated per-run summaries (tracked) with report, metrics, and provenance. |
| `runs/` | Full matrix run output (git-ignored). |
| `reports/` | Merged report output (git-ignored). |

The corpus is a DeepSeek plain-text baseline, not a same-generator Qwen baseline.
A is "no watermark", C is "lexical watermark". The earlier A/C run only detected
the clean versions; the nine-condition robustness matrix was not executed. This
directory exists to run that matrix.

## Groups

| Declaration | Imported group | Postprocessed group |
| --- | --- | --- |
| `--input-group plain` (default) | A: no watermark | C: lexical watermark |
| `--input-group generation` | B: generation watermark | D: generation + lexical |

`run_matrix.py` currently encodes the A/C (plain) matrix. For B/D, clone the
config and point `corpus.input_dir` at generation-watermarked TXT.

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

The first full A/C matrix run is archived in
[`results/a-c-matrix-v1/`](results/a-c-matrix-v1/summary.md): 720/720 states
completed, group A false positives 0/36, group C detected 35–36/36 per attack
condition (only `excerpt-50` misses one). The full raw run, every API
request/response, and the per-state rows are under `runs/a-c-matrix-v1/`. See
`summary.md` for headline numbers, attack/embedding effectiveness, API usage,
and limitations.

## Reproducibility notes

- The runner re-embeds C from A; it does not consume `corpus/C/` as input.
  Regenerating C with a fresh output directory repeats model-fluency review
  calls, so the regenerated C can differ in individual substitutions. Compare
  against `corpus/C/` to quantify drift.
- `run` needs `DEEPSEEK_API_KEY` in the environment or the repo `.env`.
  `plan` never calls the API and works without a key.
- The named public key and broad lexicon must match the reference profile;
  see `assets/README.md`. The key is an experiment key, not for production.

## Tests

```bash
cd backend
python3 -m unittest discover -s tests -p test_txt_batch.py -v
```
