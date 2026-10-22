# Experiment assets

Shared non-secret inputs for the robustness matrix. Secret key material lives in
[`../keys/`](../keys/README.md) instead.

| File | Status | Source |
| --- | --- | --- |
| `reference-profile.json` | committed | `outputs/cilin-reference-v1/reference-profile.json` |
| `broad.lexicon.json` | **not committed** | `outputs/cilin-broad-v1/broad.lexicon.json` |

The broad lexicon is a ~4 MB generated artifact and is left untracked. To restore
it in a fresh checkout:

```bash
cp outputs/cilin-broad-v1/broad.lexicon.json experiments/assets/broad.lexicon.json
```

The lexicon must match the reference profile's `lexicon_version`, or
reference-conditional detection is invalidated. The Qwen3.5-9B tokenizer used by the
B/D generation detector is at `../../models/Qwen3.5-9B` (23 MB, tokenizer only,
not model weights).
