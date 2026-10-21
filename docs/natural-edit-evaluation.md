# Bounded natural local-edit evaluation

This experiment approximates human editing of a nearly finished Chinese
cryptography article. It starts with local edits, not full rewriting. It does
not change the watermark algorithm, threshold, or vocabulary.

For the first breadth × intensity parameter pilot, use
`scripts/watermark_natural_grid.py`. It fixes nested sentence sets in the plan,
then creates independent branches for breadth B0/B1/B2/B3/B4 (0%, 2%, 5%, 8%,
20% of eligible sentences) and intensity I1/I2/I3/I4 (1–2, 3–5, 6–10,
11–20 changed characters per edited sentence). Every API request still edits
one planned sentence once. B0 is an unedited control. The pilot report shows
both actual edit coverage and detection results restricted to pairs where both
sides really received edits; cells with insufficient coverage are `N/A`.

Run the pilot with one article from each source length profile:

```bash
python3 scripts/watermark_natural_grid.py plan \
  --baseline-dir outputs/robustness-prose-v1/baseline \
  --output-dir outputs/natural-edit-grid-pilot-v1 \
  --per-profile 1 --max-attempts 2
python3 scripts/watermark_natural_grid.py run \
  --output-dir outputs/natural-edit-grid-pilot-v1 --max-requests 608
python3 scripts/watermark_natural_grid.py report \
  --output-dir outputs/natural-edit-grid-pilot-v1 \
  --report-dir outputs/natural-edit-grid-pilot-v1/report-v1
```

The 3-article pilot plans 304 sentence requests and allows at most 608 API
attempts including retries. `cells.csv` records planned versus accepted edits,
failure counts, detection rate, conditional survival, and evidence retention.
Exact intensity bands are deliberately enforced; a model response below the
band is a failed task rather than evidence that the watermark survived that
intensity. Increase the article count only after the pilot shows adequate
coverage for the desired intensity levels.

The nested-prefix variant avoids asking one API response to make a large edit.
`scripts/watermark_natural_path.py` first builds up to four validated atomic
edits for each sentence in the B4 set. E0–E4 replay the corresponding path
prefix offline, while B0–B4 select nested sentence prefixes. This keeps every
API request sentence-scoped and makes lower-strength versions exact prefixes of
the validated maximum path:

```bash
python3 scripts/watermark_natural_path.py plan \
  --baseline-dir outputs/robustness-prose-v1/baseline \
  --output-dir outputs/natural-edit-path-pilot-v1 \
  --per-profile 1 --max-attempts 2
python3 scripts/watermark_natural_path.py run \
  --output-dir outputs/natural-edit-path-pilot-v1 --max-requests 336
python3 scripts/watermark_natural_path.py report \
  --output-dir outputs/natural-edit-path-pilot-v1 \
  --report-dir outputs/natural-edit-path-pilot-v1/report-v1
```

To run the same protocol across the complete frozen corpus (10 standard,
10 extended, and 10 long articles), use `--per-profile 10`:

```bash
python3 scripts/watermark_natural_path.py plan \
  --baseline-dir outputs/robustness-prose-v1/baseline \
  --output-dir outputs/natural-edit-path-full-v1 \
  --per-profile 10 --max-attempts 2
python3 scripts/watermark_natural_path.py run \
  --output-dir outputs/natural-edit-path-full-v1 --max-requests 300
python3 scripts/watermark_natural_path.py report \
  --output-dir outputs/natural-edit-path-full-v1 \
  --report-dir outputs/natural-edit-path-full-v1/report-v1
```

The full plan fixes 218 nested B4 sentence positions and 1,744 atomic path
jobs (up to 3,488 API attempts including retries). `run` may be repeated with
the same directory and request limit; completed steps and terminal failures
are reused, so batching does not duplicate completed work.

## Editing contract

| Profile | Maximum changed-character ratio | Maximum source/target span | Maximum patches |
| --- | ---: | ---: | ---: |
| `proofread` | 2% | 16 characters | 1 |
| `local-wording` | 5% | 24 characters | 1 |
| `local-polish` | 8% | 40 characters | 1 |

Each task selects exactly one sentence, identified by a deterministic
zero-based `sentence_index`, and allows at most one short replacement in that
sentence. Planning selects this index once from sentences long enough on both
the original and watermarked sides (falling back to all sentences if necessary).
The index stays fixed for both sides and every retry. These are upper bounds,
not target quotas; an explicit no-op remains
valid.
The Chinese system/user prompts explicitly forbid major rewriting, whole-sentence
or paragraph deletion, reordering, sentence splitting/merging, and changes to
facts, examples, technical terms, numbers, identifiers, negation, and conditions.
Unnecessary edits are discouraged; `edit: null` is valid and recorded.

The model receives only the planned target sentence, its immediate neighbors
as read-only context, and editing constraints, including the article length
and an explicit changed-character budget. It does not receive
watermark group IDs, candidate lists, key material, detector scores, or the
original/watermarked side label. Original and watermarked articles are edited
in separate requests using the same profile and seed. Their actual edits need
not match, so both are saved. Detection results never control retries.

The model must return only
`{"sentence_index":12,"edit":{"source":"...","target":"..."}}`,
or the same object with `edit: null`. The source only needs to be unique inside
the planned sentence; the same expression may occur in other sentences. If a
word repeats within the target sentence, include short unchanged context in
both `source` and `target` to disambiguate that occurrence. Overlapping matches
also count as repetitions. The
runner applies the patch to the unchanged source sentence, rejecting wrong
indices (including strings, floats, and booleans), oversized patches, boundary
changes, number/English-identifier token changes across the resulting sentence,
whole-sentence replacements, edit arrays, duplicate JSON fields, additional
fields, and excess character
budgets. Everything outside the patch remains byte-for-byte unchanged as UTF-8
text. Failed attempts and their reasons are saved; a retry starts from the same
source and sentence index and receives the constraint error. No full-article
uniqueness requirement or global search-and-replace is used.

Character change counts sum `max(deleted, inserted)` over non-equal
`difflib.SequenceMatcher(..., autojunk=False)` opcodes within each patch,
divided by source article length. This is a defined alignment score, not exact
Levenshtein distance. Structural validation does **not** prove semantic
equivalence: review `edits.csv` and complete before/after articles manually.

## Plan a small experiment without calling the API

From the repository root:

```bash
python3 scripts/watermark_natural_edit.py plan \
  --baseline-dir outputs/robustness-prose-v1/baseline \
  --output-dir outputs/natural-edit-v1
```

Defaults select one article per existing length profile, all three editing
profiles, one trial, and both original/watermarked sides. For the existing three
length profiles, this is 18 single-sentence jobs and at most 36 API requests
with two attempts per job. `--per-profile`, `--profiles`, `--trials`, and `--max-attempts` control
the size. The first articles in each profile are selected deterministically;
this is a pilot selection, not random sampling or held-out evaluation.

Planning validates the frozen baseline digest and every backend application
code digest. Added experiment scripts do not invalidate an otherwise unchanged
baseline detector. It saves selected source texts, clean detections, all exact
prompts, model settings, source baseline metadata, SM3 digests, and a code
snapshot. Inspect `prompts.md` for readable copies of every prompt. Existing
output directories are refused. Private-key baselines
require their original `--key-file` during running and reporting.

The protocol is `natural-local-edit-v2-single-sentence`. Existing plans using
an earlier protocol must be recreated in a fresh output directory to use this
runner; their saved snapshots remain available for replay. Regenerate plans
after script changes because the runner validates saved code digests.

## Run the saved plan

```bash
python3 scripts/watermark_natural_edit.py run \
  --output-dir outputs/natural-edit-v1 \
  --max-requests 6
```

This command **calls the paid API**. It uses `DEEPSEEK_API_KEY` from the process
environment or root `.env`, without saving the credential. The API endpoint and
model are fixed when planning with `--base-url` and `--model`, falling back to
`DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL` in the environment or `.env`, then the
existing generator defaults (`https://api.deepseek.com`, `deepseek-chat`). Saved
request files omit authorization headers. Each invocation can be bounded by
`--max-requests`; rerun to continue remaining jobs. Finished jobs and saved
responses are reused, with at most the planned number of completed attempts.
If interrupted after a request was sent but before its response was saved,
resuming can issue that request again. Failed jobs stay failed in that batch.
API regeneration is stochastic despite saved seeds.

## Offline detection and reporting

```bash
python3 scripts/watermark_natural_edit.py report \
  --output-dir outputs/natural-edit-v1 \
  --report-dir outputs/natural-edit-v1/report-v1
```

Reports validate and reapply saved responses, check their text digests, and
run blind detection without API requests. Each report needs a fresh directory.
After code changes, use the saved `code_snapshot/scripts/watermark_natural_edit.py`
to replay the same experiment. All outputs are ignored by Git.

- `jobs/`: exact requests, responses, failed validation records, before/after
  texts, unified diffs, accepted patches, and measured edit budgets.
- `summary.json`: accepted/no-op/failed/pending counts, planned/completed/effective
  pair counts, and detection metrics overall and by edit profile.
- `job_results.jsonl`: job status, actual edit metrics, full aggregate/channel
  detection results, hit rates, evidence counts, analytical p-values, and the
  planned sentence index even for no-op, failed, or pending jobs.
- `edits.csv`: individual changes for naturalness and meaning review.
- `report.md`: effective-edit paired results and experiment coverage.

The primary table includes pairs only when both sides have nonempty, valid
edits. Summaries also retain complete pairs including no-ops, and all job
statuses. Failed and pending jobs are not invented detection outcomes. Report
coverage alongside conditional metrics: removing difficult edits can bias the
accepted subset. Insufficient-evidence results remain in detection denominators.
Conditional survival uses only clean-supported counterparts. This is model
editing, not measured human behavior; no semantic-quality acceptance or calibrated
false-positive guarantee is claimed.
