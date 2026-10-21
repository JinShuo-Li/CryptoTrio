# Fixed-key Chinese phonetic and character-feature baseline

This experiment separates the watermark carrier from future style-conditioned
key routing. It uses one persistent 32-byte secret for embedding and blind
detection. There is no VAE, training, GPU dependency, or model download.

## Run with a persistent key

From the repository root:

```bash
cd backend
python3 -m app.services.watermark init-key --output .watermark-features.key
python3 -m app.services.watermark embed --scheme features --key-file .watermark-features.key --input examples/sample.txt --output watermarked-features.txt
python3 -m app.services.watermark detect --scheme features --key-file .watermark-features.key --input watermarked-features.txt
```

Initialize once, retain the key, and reuse it. Existing keys and output files
are never overwritten. No production key is embedded in code. A demo without
`--key-file` uses a temporary random key and makes no network requests:

```bash
python3 -m app.services.watermark demo --scheme features
python3 -m app.services.watermark demo --scheme features --key-file .watermark-features.key
```

The wrong-key probe in either demo uses a fresh random key. Use the same
`--feature-channel` for embedding and detection:

| Channel | Public signature | Usable expression groups out of 24 |
| --- | --- | --- |
| `joint` (default) | Pinyin, strokes, and radical indices | 9 |
| `pinyin` | Ordered word-level pinyin syllables with tones | 13 |
| `strokes` | Ordered character stroke counts | 9 |
| `radicals` | Ordered sets of dictionary radical indices | 13 |

For example, append `--feature-channel pinyin` to both commands. Inspect all
expression features, codes, and eligibility without a key:

```bash
python3 -m app.services.watermark feature-catalog --feature-channel joint
```

Programmatic use supports the same optional reviewer as the lexical prototype:

```python
from pathlib import Path
from app.services.watermark import FeatureWatermarker

key = Path(".watermark-features.key").read_bytes()
marker = FeatureWatermarker(key)
embedded = marker.embed(text)
detected = FeatureWatermarker(key).detect(embedded.text)
```

## Independent feature channels

The `feature-channels` scheme gives the three basic features, terminology, and lexical prose separate carrier
groups.  A group has one owner, so a pinyin edit cannot overwrite a stroke or
radical edit.  Each owner also receives a domain-separated HMAC-SM3 subkey.
The current fixed ownership map is exposed by `independent_feature_catalog()`:

```bash
python3 -m app.services.watermark embed \
  --scheme feature-channels \
  --key-file .watermark-features.key \
  --input examples/sample.txt \
  --output watermarked-independent.txt

python3 -m app.services.watermark detect \
  --scheme feature-channels \
  --key-file .watermark-features.key \
  --input watermarked-independent.txt
```

The detection result contains an aggregate score and a score for each of the
`pinyin`, `strokes`, `radicals`, `terminology`, and `lexical` channels. This mode is the first step
toward orthogonal feature experiments; it does not make one two-word synonym
pair carry multiple independent bits.  That requires larger, semantically
validated candidate pools.

The default mechanical reviewer accepts proposed replacements. It does not
establish semantic equivalence or naturalness; research experiments need human
review or a separately evaluated model reviewer.

Version 2 expands the fixed lexicon with technical-document pairs for increase,
containment, construction, analysis, storage, verification, application, and
selection. The public feature hash still produces collisions for some new pairs;
those pairs remain available to the lexical scheme but are excluded from the
corresponding feature channel. The independent mode assigns 19 eligible groups
to one owner channel each, with seven pinyin owners, seven stroke owners, and
five radical owners. Version 4 adds 24 weighted domain noun owners in the
`terminology` channel, for 43 independent carrier groups overall. Terminology
uses the lexical alternative index rather than fabricated character-feature
metadata. The original feature-code version stays pinned to preserve its
ownership map. See [domain terminology](domain-lexicon.md) for vocabulary,
sampling, and limitations.

Version 5 assigns the five previously unowned original pairs to a `lexical`
channel and adds 18 context-limited prose pairs to it. All 66 registered groups
now have exactly one owner. The lexical channel uses alternative indices,
preserving the original 48 expressions' pinned character metadata. Shared
compound and grammatical guards apply to both embedding and detection. See
[contextual prose carriers](prose-carriers.md). The changed lexicon and feature
versions require re-embedding from the original text; use frozen code snapshots
to detect an older experiment's watermarked text.

## Algorithm and limits

1. Recognize the original 24 expression pairs with pinned feature data. Arbitrary Chinese characters
   are not interchangeable carriers.
2. Obtain a public feature signature, serialize it with the feature version
   and channel, and take one bit of its SM3 digest.
3. Skip a group when its alternatives have the same bit. Such groups count as
   occurrences but cannot encode both possible targets and supply no evidence.
4. Derive the expected bit with HMAC-SM3 over the algorithm version, lexicon and
   feature versions, channel, group ID, and a canonicalized 16-character
   context window around the carrier.
5. Propose the expression with that public bit. Apply approved replacements
   only when they preserve the canonical sentence anchor.
6. Blind detection reconstructs the target with the text, key, and matching
   channel. Take the first selected occurrence per sentence/group, then
   deduplicate group/local-context pairs across the document.

The two schemes share review, edits, anchors, and deduplication. Neither
absolute character positions nor sentence numbers enter the keyed message:
removing complete sentences does not shift later evidence. Edits outside the
local context window preserve a carrier's target, while edits inside or near
the window can change it. Arbitrary rewriting, translation, and
simplified/traditional conversion are not solved here. Code-like, quoted, URL,
and identifier-adjacent occurrences are excluded by the shared carrier filter.

With two alternatives per group, the feature bit is a relabeling of lexical
choice on eligible pairs. Hashing also destroys feature distance. This is a
control baseline, not a distance-aware phonetic or visual watermark, and offers
no theoretical improvement over lexical substitution. Code collisions can
reduce coverage. Larger candidate sets, feature-distance scores, and learned
routing require separate experiments.

Results record algorithm, lexicon, feature, and channel versions. Change the
feature version when readings, data, or code rules change; old text requires
the original configuration.

## Data and provenance

The 48 word readings are curated Mandarin dictionary readings. They include
whole syllables and tones, with `5` for neutral tone and no tone sandhi.
Contextual readings such as `jiang4` in 降低 and `zhu4` in 显著 are fixed at
expression level. There is no general-purpose polyphonic disambiguator.

The 78 character records in `unihan_subset.py` come from the official
[Unihan 17.0.0 archive](https://www.unicode.org/Public/17.0.0/ucd/Unihan.zip):

- The first `kTotalStrokes` value supplies each character's stroke count.
- Radical indices preserve all `kRSUnicode` radical alternatives, including
  apostrophes for simplified radical forms. Residual strokes are omitted.
- The source Unicode license is included with the subset.

These are dictionary classifications, not complete semantic or phonetic
component decomposition. Regional glyphs can also differ in stroke count.
See [Unicode Standard Annex #38](https://www.unicode.org/reports/tr38/tr38-39.html).
Data are pinned to avoid online dictionary changes affecting experiments.

## Detection scores

Defaults remain `threshold=0.8` and `min_evidence=20`. Outputs include hit rate,
evidence count, and `calibrated=false`. Insufficient evidence is an abstention,
even when the few observed bits all match.

`null_model_p_value` is the upper tail of `Binomial(n, 0.5)` for the observed
hits. It is `null` with no evidence. Interpret it only under independent,
uniform PRF bits and a key independent of the unwatermarked text. It is not a
source probability, an empirical false-positive rate, or calibrated confidence.
Multiple searches require correction. Verdicts still use the configured
prototype thresholds, not this p-value.

## Reproducible comparison

From `backend/`:

```bash
python3 -m app.services.watermark.evaluate --seed 42 --trials 4 --include-independent
```

The `--include-independent` report adds the `feature-channels` method and
breaks its results down into pinyin, stroke, and radical subchannels. Before
choosing new carriers, inspect their public coverage in the same corpus:

```bash
python3 -m app.services.watermark coverage \
  --input examples/corpus/wikimedia-zh.jsonl
```

Coverage counts candidate occurrences and deduplicated evidence without a
secret key. `documents_meeting_min_evidence` shows how often a channel can
make a decision with the configured evidence floor; it does not measure
detection accuracy.

By default, this compares the lexical scheme and the four legacy feature
channels on 25 synthetic inputs with four key trials (100 document/key pairs
per method). Passing `--include-independent` adds the separately controlled
`feature-channels` method. Experiment keys are public, seed-derived values and
must never be used for publication. Outputs include a corpus SM3 digest and
versions.

Conditions include original unwatermarked text, clean watermarked text,
wrong-key detection, whole-sentence deletion (20%, rounded down), Han-character
deletion (10%, rounded down), independently flipping each matched synonym with
probability 20%, and appending a context suffix to 20% of sentences (rounded
down). The suffix edit changes anchors; it is not a model-based paraphrase.

Every input, including abstentions, enters the denominator. Each condition
reports detection or false-positive rate, abstention rate, and mean evidence.
The fixtures include short texts and one input with no carriers.

Rerun the evaluator after configuration changes; old smoke percentages do not
apply to the expanded lexicon and corrected local-context deduplication.
Synthetic results do not estimate real Chinese text performance or naturalness.

For research, provide independent unwatermarked UTF-8 JSONL documents:

```json
{"id":"human-001","text":"Original human-written document..."}
{"id":"model-001","text":"Original unwatermarked model document..."}
```

```bash
python3 -m app.services.watermark.evaluate --input [corpus.jsonl] --seed 42 --trials 4
```

IDs must be unique strings. Text must fit the 20,000-character limit and leave
room for context suffixes. Evaluate sources, topics, and lengths separately.
Reserve validation data for thresholds and test data for final reporting.
Human quality tests and real paraphrase attacks remain future work.

## Future style-conditioned routing

An encoder could map style to a stable **public routing label**. Retain a secret
master key and derive a subkey with `HMAC-SM3(master_key, framed_label)`.
A label inferred from public text alone is not a secret.

Nearby VAE latent vectors do not ensure identical quantized labels; nearby but
different cryptographic keys do not preserve HMAC outputs either. Measure exact
label agreement before and after embedding and attacks, and explicitly design
quantization or label recovery. Use deterministic encoder output at detection,
rather than sampling a fresh latent vector. Candidate-label searches also
increase false positives and must be included in calibration.

The [original VAE objective](https://arxiv.org/abs/1312.6114) optimizes variational
inference and reconstruction; it does not guarantee invariance to text edits.
Paired edits and an explicit consistency objective should be compared with
fixed-key and simple classifier baselines. Key routing and within-sentence
anchor synchronization are separate problems.
