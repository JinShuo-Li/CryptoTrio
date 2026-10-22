# Experiment keys (git-ignored)

All secret key material for the experiments lives here. Everything in this
directory except this README is git-ignored; never commit keys.

| File | Used by | Source |
| --- | --- | --- |
| `public-experiment.key` | lexical layer (A/C and D) | `outputs/cilin-reference-v1/public-experiment.key` |
| `b-first18.key` | B/D generation detector, first18 | raw 32 bytes of `generation_key_hex` in `b-group-detector-key.json` |
| `b-other18.key` | B/D generation detector, other18 | raw 32 bytes of `watermark_key` in `gm-identity.json` |
| `b-group-detector-key.json` | source for `b-first18.key` | supplied detector key (fusion id `945691b221050b01df152865`) |
| `gm-identity.json` | source for `b-other18.key` | local identity (`gm.watermark_key_id=663eb560e0da97751dd9c6f2`) |

`public-experiment.key` is a named **public experiment key**, not a production
key. The two B/generation keys are real secrets: treat them as private, never
publish, and never use them for protected content.

Restore the lexical experiment key and the broad lexicon locally:

```bash
cp outputs/cilin-reference-v1/public-experiment.key experiments/keys/public-experiment.key
cp outputs/cilin-broad-v1/broad.lexicon.json experiments/assets/broad.lexicon.json
```

Derive the raw generation key files from the JSON sources:

```bash
python3 - <<'PY'
import json
key = json.load(open("experiments/keys/b-group-detector-key.json"))["generation_key_hex"]
open("experiments/keys/b-first18.key", "wb").write(bytes.fromhex(key))
key = json.load(open("experiments/keys/gm-identity.json"))["watermark_key"]
open("experiments/keys/b-other18.key", "wb").write(bytes.fromhex(key))
PY
```

The lexical key, generation keys, lexicon, reference profile, reviewer policy,
and algorithm version must all match the run being reproduced. Changing any of
them invalidates the frozen reference or calibration and requires a new run
directory.
