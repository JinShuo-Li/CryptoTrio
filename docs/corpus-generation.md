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
  --output ../outputs/controlled/access-control.jsonl
```

Each requested group must occur at least once in every accepted sample. The
generator rejects empty, too-short, too-long, or mostly non-Chinese responses
and retries validation failures up to `--max-attempts` times. It writes no
files until every requested sample passes validation, and it refuses to
overwrite existing output files.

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
