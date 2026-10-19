# Natural cryptography corpus pilot

This pilot studies vocabulary in ten unmodified DeepSeek popular-science
articles. Its audience is a university freshman encountering cryptography in
ordinary online activities. It is a lexicon development corpus, not a held-out
benchmark or training set for an implemented learning model.

## Scope

The catalog covers browsing with HTTPS, private chat, establishing a secure
connection, checking downloads, signed software updates, password storage,
payment message authentication, encrypted cloud backups, lost-device recovery,
and the roles of SM2/SM3/SM4. Each prompt has a distinct scenario and explanatory
style and requests approximately 700-1,000 Chinese characters.

Prompt version `cryptography-popular-science-v3-concept-coverage` specifies the
audience, learning goals, narrative structure, examples, terminology usage,
soft concept coverage, and output format. Each topic has its own accuracy
checklist, including scope limitations and common misconceptions. Full
per-article prompts and concept assignments are stored in `plan.json`.

Generation does not receive the watermark lexicon, weights, phrase repetition
requirements, or a minimum evidence target. It receives a small, topic-specific
set of concepts and example terms so that relevant terminology appears during
explanation; this is a soft writing guide, not a carrier quota. The analysis
vocabulary is applied after generation. A length outlier is retained and
flagged instead of silently resampling it. Outputs require factual and
naturalness review.

## Commands

From the repository root, create the human-readable catalog and exact prompts
without calling an API:

```bash
python3 scripts/cryptography_corpus.py plan
```

The default output directory is `outputs/cryptography-pilot/`. Use a different
`--output-dir` for an independent batch; existing plans are not overwritten.
`--count` can reduce the initial plan to the first 1-10 topics.

Set `DEEPSEEK_API_KEY` in the environment or the root `.env` and run:

```bash
python3 scripts/cryptography_corpus.py generate
```

This script explicitly reads the root `.env` as literal values for the three
`DEEPSEEK_*` settings in `.env.example`. It does not execute shell syntax and
preserves non-empty exported values. Other project CLIs still do not load
`.env` automatically. A saved plan freezes its model, endpoint, temperature,
token limit, system prompt, and article prompts. The API key is never saved
in the plan or corpus.

The generator makes one request per unsaved article and saves each completion
before proceeding. It stops on API errors and resumes saved articles on the
next run. Failed requests may still consume provider credits. It does not
automatically retry paid requests. There is no synthetic fallback.

Run analysis again without network access:

```bash
python3 scripts/cryptography_corpus.py analyze
```

## Outputs and interpretation

- `catalog.md`, `prompts.md`, and `plan.json`: article catalog, full prompts, and settings.
- `articles/`: individual unmodified UTF-8 article bodies.
- `records/`: per-response source records, timestamps, SM3 digests, and quality flags.
- `corpus.jsonl`: shared `{id, text, ...}` format usable with existing coverage tools.
- `manifest.json`: completion status, source digests, concept assignments, and generation policy.
- `vocabulary.json` and `vocabulary.md`: terminology frequency, examples, discovered
  substrings, concept coverage, existing group counts, and per-document
  independent-channel coverage.
- `keywords.json` and `keywords.md`: observed keywords, replacement difficulty,
  candidate alternate forms, and constraints from the [keyword review policy](cryptography-keywords.md).

The descriptive reference vocabulary uses case-sensitive substring counts, so
nested terms overlap. The discovery heuristic counts 2-6 character Chinese
substrings occurring at least three times in at least two documents, filters
common edge characters, and suppresses fragments mostly explained by a longer
substring. These are candidate text spans, not a Chinese tokenizer, validated
technical terms, or automatically approved synonym groups. Inspect examples
before adding any candidate to the watermark lexicon or assigning weights.

Missing concepts are a generation-quality finding, not a reason to force
unrelated terms into an article. Report the share of assigned concepts covered,
then separately measure watermark embedding quality and detection. After
vocabulary development, generate an independent evaluation batch without
concept guidance. Keep every source article and its watermarked variants within
one split.
