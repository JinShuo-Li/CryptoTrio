# Contextual prose carrier expansion

The version-5 lexicon has 66 pairs. All have exactly one owner in the independent
scheme: seven pinyin, seven stroke, five radical, 24 terminology, and 23 lexical
groups. The lexical channel encodes the alternative index with a separated
HMAC-SM3 subkey; it does not invent pinyin or character-shape features.

The five original expression groups now owned by `lexical` are `g02`
(因此 / 所以), `g05` (然而 / 但是), `g20` (分析 / 解析), `g21`
(保存 / 存储), and `g23` (应用 / 运用). Public feature collisions no longer
exclude these groups from the independent scheme. Context guards can still
reject occurrences; registration does not authorize every substring match.

## New pairs

| Category | IDs | Pairs |
| --- | --- | --- |
| Conditions and discourse | p01-p06 | 如果 / 假如; 即使 / 即便; 无论 / 不论; 不一定 / 未必; 此时 / 这时; 随后 / 接着 |
| Actions | p07-p13 | 生成 / 产生; 确认 / 核实; 检查 / 核查; 核对 / 比对; 修改 / 更改; 获取 / 取得; 传输 / 传送 |
| Participants | p14-p16 | 发送者 / 发送方; 接收者 / 接收方; 攻击者 / 攻击方 |
| State and conclusion | p17-p18 | 保持 / 维持; 说明 / 表明 |

New prose groups use weight 1.0 after contextual filtering. They have no claimed
measured semantic-confidence weight. Server/machine/endpoint and arbitrary
content/data synonyms remain outside this expansion because their referents
can differ. Existing feature-channel experiments retain their feature-collision
rules; new prose carriers are used by the lexical and independent schemes.

## Deterministic safeguards

`backend/app/services/watermark/prose_terms.py` defines the pairs, protected
compound patterns, allowed verb-object prefixes, and discourse/role rules.
`is_safe_carrier` applies these shared rules before public selection in embedding,
detection, corpus generation evidence counting, and coverage analysis.

Rules operate on canonical group markers rather than a source spelling. For
example, both 生成 and 产生 become `<p07>`. The protector rejects the marker in
密钥<p07>算法, 随机数<p07>器, and <p07>式. Rewriting a neighboring carrier, such
as 哈希值 to 散列值, also preserves the guard's canonical input. The original
context window and sentence splitting remain in place.

| Example | Treatment |
| --- | --- |
| 系统生成一对密钥 | Allow p07: a recognized output object follows the verb |
| 网站生成一个独立随机值 | Allow p07: classifier/modifiers precede a recognized output |
| 密钥生成算法 / 随机数生成器 / 生成式模型 | Preserve the compound; reject both candidate spellings |
| 产生一个直觉 / 产生了一个疑问 | Reject p07: the object is not in the output whitelist |
| 用户核对哈希值 / 用户比对散列值 | Same contextual eligibility and canonical anchor |
| 协议返回确认消息 | Preserve the protocol term |
| 传输层 / 传输加密 / 存储空间 / 应用程序 / 语法分析器 | Preserve the technical compound |
| 这说明文件来源仍需核查 | Allow the evidential sense of 说明 / 表明 |
| 阅读说明文件 | Reject the documentation-noun occurrence |

Action pairs require restricted objects. Participant pairs require a security or
technical cue and reject repeated same-role occurrences and schema-field names.
Simple same-group comparisons such as 如果和假如 are preserved. Existing quote,
URL, identifier, noun-cue, weighting, and deduplication safeguards also apply.
Some original groups receive compound protection as well: storage devices and
capacity, application programs/layers, parsing machinery, and causal/concessive
constructions cannot be treated as unrestricted synonyms.

These rules solve known local ambiguity patterns without a model call. They are
not a complete Chinese parser or a proof of semantic equivalence. An allowed
span can still be awkward or wrong in an unseen sentence. Review complete edits
on independent articles before publication. Rejected spans stay unchanged;
there is no small-model fallback in this version. A later model review can
reject proposals at embedding time, but blind detection must retain deterministic
eligibility and cannot depend on an unavailable original or generation history.

## Versioning and evaluation

- Lexicon: `zh-expressions-v5-contextual-prose`.
- Feature configuration: `mandarin-unihan17-v5-contextual-prose`.
- Independent ownership: `independent-carriers-v5-contextual-prose`.
- Prose rules: `canonical-prose-guards-v1`.
- Public feature-code version stays pinned at `mandarin-unihan17-v2`.

Old watermarked texts must be detected with their old configuration. Re-embed
the saved originals for a new-version comparison. Use separate output directories
for new baselines and attacks, keeping key, thresholds, source articles, attack
seed, and trial count explicit. The formal defaults remain 0.8 hit rate and 20
independent evidence items. Scores and null-model p-values remain uncalibrated.

Tests cover both variants of every new pair, protected technical compounds,
abstract-object counterexamples, neighboring rewrites, blind detection,
idempotence, complete ownership, and agreement between coverage and detection.
See [watermark-robustness.md](watermark-robustness.md) for the experiment runner.
