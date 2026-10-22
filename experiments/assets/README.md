# Experiment assets

Shared inputs for the robustness matrix. The configuration
(`../config/matrix-a-c.json`) points here, but only the reference profile is
committed:

| File | Status | Source |
| --- | --- | --- |
| `reference-profile.json` | committed | `outputs/cilin-reference-v1/reference-profile.json` |
| `public-experiment.key` | **not committed** | `outputs/cilin-reference-v1/public-experiment.key` |
| `broad.lexicon.json` | **not committed** | `outputs/cilin-broad-v1/broad.lexicon.json` |

`public-experiment.key` is the named public experiment key. It is never a
production key and is git-ignored so raw key bytes do not enter history; supply
it locally (copy from the path above) before planning or running. The broad
lexicon is a ~4 MB generated artifact and is also left untracked.

To restore them in a fresh checkout:

```bash
cp outputs/cilin-reference-v1/public-experiment.key experiments/assets/
cp outputs/cilin-broad-v1/broad.lexicon.json experiments/assets/
```

The key, lexicon, reference profile, reviewer policy, and algorithm version must
all match for the reference-conditional decision to be valid. Changing any of
them invalidates the frozen reference and requires a new reference profile.
