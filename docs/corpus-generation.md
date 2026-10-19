# Controlled corpus generation

The prototype can generate experimental Chinese carrier text through the
DeepSeek chat completion API. This is a controlled data source for coverage,
naturalness, and feature-channel experiments. It does not replace the
Wikimedia corpus or other naturally occurring text used for external
validation.

## Configuration

The command reads the API key from `DEEPSEEK_API_KEY`. The optional variables
`DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL` configure the endpoint and model. The
default base URL is `https://api.deepseek.com`; an OpenAI-compatible proxy can
be used by passing `--base-url` explicitly.

Do not put the key in command arguments, prompts, generated files, or Git.

## Generate a corpus

From `backend/`, select one or more expression groups from the public feature
catalog and generate a JSONL corpus plus a manifest:

```bash
export DEEPSEEK_API_KEY='[your DeepSeek API key]'
python3 -m app.services.watermark generate-corpus \
  --topic '企业数据访问控制' \
  --group g01 --group g17 --group g22 \
  --count 4 \
  --min-chars 500 --max-chars 900 \
  --min-evidence 20 \
  --output ../outputs/controlled/access-control.jsonl
```

All requested groups must occur, and together they must provide at least the
configured `--min-evidence` distinct sentence contexts. The default is 20; with
three groups the prompt suggests about seven uses per group, while allowing a
small difference between groups. Repeating a group inside one sentence does
not add evidence because the detector deduplicates the same sentence/group
pair. The generator rejects empty, too-short, too-long, mostly non-Chinese, or
under-covered responses and retries validation failures up to
`--max-attempts` times. It writes no files until every requested sample passes
validation, and it refuses to overwrite existing output files.

The JSONL rows contain `id`, `text`, target groups, model name, generation
attempt count, and SHA-256 digests. The manifest records the lexicon version,
topic, group list, generation parameters, model endpoint, and per-sample
digests. The API key is never written to either file.

## Reproducibility and evaluation

The API is stochastic. `--seed` is sent when provided, but exact byte-level
reproduction is not guaranteed by a remote service. The manifest therefore
records the prompt and response digests rather than claiming deterministic
regeneration.

Measure carrier coverage before embedding:

```bash
python3 -m app.services.watermark coverage \
  --input ../outputs/controlled/access-control.jsonl
```

Then use the corpus with the paired evaluator. Keep API-generated samples as a
controlled calibration set and compare them with the bundled external corpus
before drawing conclusions about real-world detection rates.

The generator uses the same fixed expression lexicon as the watermark
implementation. When the lexicon version changes, regenerate the controlled
corpus and keep its manifest with the experiment results.

## Complete demonstration

The repository-level script
`scripts/controlled_pipeline_demo.py` runs the complete demonstration:

1. Generate controlled samples or use the offline fixture.
2. Measure pinyin, stroke, and radical carrier coverage.
3. Create a private watermark key.
4. Embed independent feature-channel watermarks.
5. Detect every watermarked sample and write a summary.

With a DeepSeek key, run it from the repository root:

```bash
export DEEPSEEK_API_KEY='[your DeepSeek API key]'
python3 scripts/controlled_pipeline_demo.py \
  --topic '企业数据访问控制' \
  --groups g01,g03,g04,g06,g22,g24 \
  --count 2 \
  --min-evidence 20 \
  --output-dir outputs/controlled-demo
```

For a no-network rehearsal, use the same pipeline with a deterministic local
fixture:

```bash
python3 scripts/controlled_pipeline_demo.py \
  --offline \
  --output-dir outputs/controlled-demo-offline
```

To include weighted nouns, add `--domain information-security`,
`--domain software-engineering`, or `--domain machine-learning`. This adds the
domain's six noun groups to the general defaults; explicit `--groups` overrides
the selection. The default pipeline maximum is 1,200 characters. Prompts include
domain cues and weights and request varied nearby contexts. Sampling and local
context deduplication are identical to the detector's rules. See
[domain terminology](domain-lexicon.md) for the vocabulary and caveats.

The script prints one line for each stage. Its output directory contains the
JSONL corpus, the corpus manifest, coverage statistics, the private key, source
and watermarked text for every sample, one detection report per sample, and
`pipeline-report.json`. The key is generated with restrictive file permissions
and is never printed. Existing output directories are rejected to avoid
accidentally replacing experiment artifacts.
