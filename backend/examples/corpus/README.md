# Chinese coverage corpus

`wikimedia-zh.jsonl` contains five Chinese Wikipedia extracts for measuring
candidate-expression coverage in the feature watermark prototype. Each line
has the evaluation format expected by
`python3 -m app.services.watermark.evaluate --input`:

```json
{"id":"machine-learning","text":"..."}
```

The corresponding `wikimedia-zh.manifest.json` records the page title, source
URL, page ID, character count, SHA-256 digest, API endpoint, and download
time. The extracts were downloaded through the Wikimedia MediaWiki API with
plain-text extraction enabled and normalized to NFKC text with repeated blank
lines collapsed. Extracts longer than 16,000 characters are clipped at a
sentence boundary; the manifest records both the source and stored lengths.
The clipping leaves room for the evaluator's context-edit attack under the
project's 20,000-character input limit.

Wikimedia text is published under CC BY-SA 4.0 (and compatible project terms).
Keep the source URLs and attribution when redistributing this corpus, and
follow the share-alike requirements for derived text collections. This corpus
is a small engineering fixture for coverage experiments, not a balanced
research benchmark or a license for arbitrary third-party text.

From `backend/`:

```bash
python3 -m app.services.watermark coverage \
  --input examples/corpus/wikimedia-zh.jsonl

python3 -m app.services.watermark.evaluate \
  --input examples/corpus/wikimedia-zh.jsonl \
  --seed 42 --trials 4 --include-independent
```
