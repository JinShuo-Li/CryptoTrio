# Weighted domain terminology experiment

The lexical scheme recognizes 66 pairs: the original 24 expression pairs,
24 experimental noun pairs in four domains, and 18 contextual prose pairs.
The `feature-channels` scheme
assigns the nouns to a fourth independent `terminology` channel. The legacy
`features` scheme still uses only expressions with pinned character metadata;
new nouns do not have invented pinyin, stroke, or radical feature codes.
The five previously unassigned original expression pairs and the new prose
pairs belong to a fifth `lexical` channel. See [prose-carriers.md](prose-carriers.md).

## Initial vocabulary

These pairs are curated candidates, not a validated synonym resource. Weights
are initial sampling rates chosen for this experiment, not measured semantic
confidence or detection accuracy.

| Domain | ID | Alternatives | Weight |
| --- | --- | --- | --- |
| Information security | sec01 | 身份认证 / 身份验证 | 0.90 |
| Information security | sec02 | 访问控制 / 存取控制 | 0.85 |
| Information security | sec03 | 访问权限 / 存取权限 | 0.85 |
| Information security | sec04 | 审计日志 / 审计记录 | 0.60 |
| Information security | sec05 | 恶意软件 / 恶意程序 | 0.80 |
| Information security | sec06 | 安全漏洞 / 安全缺陷 | 0.60 |
| Software engineering | sw01 | 软件缺陷 / 软件瑕疵 | 0.65 |
| Software engineering | sw02 | 接口文档 / 接口说明文档 | 0.85 |
| Software engineering | sw03 | 单元测试 / 单元级测试 | 0.90 |
| Software engineering | sw04 | 版本控制 / 版本管理 | 0.55 |
| Software engineering | sw05 | 调用栈 / 调用堆栈 | 0.90 |
| Software engineering | sw06 | 运行环境 / 执行环境 | 0.70 |
| Machine learning | ml01 | 训练数据集 / 训练集 | 0.90 |
| Machine learning | ml02 | 验证数据集 / 验证集 | 0.90 |
| Machine learning | ml03 | 测试数据集 / 测试集 | 0.90 |
| Machine learning | ml04 | 特征向量 / 特征矢量 | 0.90 |
| Machine learning | ml05 | 标注数据 / 已标注数据 | 0.70 |
| Machine learning | ml06 | 推理阶段 / 推断阶段 | 0.60 |
| Cryptography | cr01 | 哈希函数 / 散列函数 | 0.85 |
| Cryptography | cr02 | 哈希值 / 散列值 | 0.75 |
| Cryptography | cr03 | 哈希算法 / 散列算法 | 0.85 |
| Cryptography | cr04 | 消息认证码 / 消息鉴别码 | 0.65 |
| Cryptography | cr05 | 公钥密码 / 非对称密码 | 0.65 |
| Cryptography | cr06 | 登录口令 / 登录密码 | 0.80 |

Training, validation, and test sets are separate concepts and separate groups.
Do not merge related nouns such as encryption/signature into a synonym group.
Pairs with broader meaning differences receive lower initial sampling rates,
but reducing a rate does not establish semantic equivalence. For example,
version management can be broader than version control, and an audit record
does not necessarily mean a log entry. Review remains necessary.

## Selection and evidence

Each noun requires a domain cue elsewhere in its normalized sentence. Literal
quotes, URLs, ASCII identifiers, several compound suffixes, and noun groups
repeated within a sentence are excluded. The last rule also excludes explicit
comparisons and prevents embedding from changing eligibility by introducing a
second variant. Longest expressions match
first, including nested forms such as 标注数据 / 已标注数据.

After filtering, a public SM3 hash of the policy version, lexicon version,
group ID, and canonical local context determines selection. A weight of 0.90
admits approximately 90% of diverse contexts. This decision is independent of
the secret key and chosen alternative, so generation, coverage, embedding, and
blind detection agree. Each accepted evidence item still contributes one bit;
weights do not multiply votes.

Only the first selected occurrence of a group in each sentence can contribute
evidence. Identical group/local-context pairs are deduplicated across the
document, matching the HMAC input. Changing a distant sentence number cannot
manufacture independent evidence. Coverage reports include raw, safe, selected,
and deduplicated counts by domain.

## Run

Inspect the vocabulary and context cues from `backend/`:

```bash
python3 -m app.services.watermark lexicon-catalog --domain machine-learning
```

Definitions live in `backend/app/services/watermark/domain_terms.py`. New domains
need distinct pairs, context cues, initial weights, and a label in `DOMAINS`.
Test both alternatives for identical selection, normalization, and detection.
Weight or cue changes alter detection and require a lexicon-version bump.

From the repository root, run a synthetic smoke test without API calls:

```bash
python3 scripts/controlled_pipeline_demo.py --offline --domain machine-learning --topic '机器学习模型训练与评估'
```

For API-generated text, remove `--offline` after setting `DEEPSEEK_API_KEY`.
Other domain options are `information-security`, `software-engineering`, and
`cryptography`.
The selected domain adds its six nouns to the six general default groups;
explicit `--groups` overrides that list. Prompts include domain cues and weights
and request extra diverse contexts. The manifest records the target vocabulary
snapshot; the pipeline report records the full vocabulary. Existing output
directories are never overwritten.

The default reviewer mechanically accepts edits. Offline success verifies
engineering consistency, not readability, real-world detection rate, or false
positive calibration. Next evaluate independent domain documents and review
noun replacements before tuning weights. Sentence-level cues and small suffix
filters do not replace word segmentation or semantic analysis.

This configuration uses lexicon `zh-expressions-v5-contextual-prose`, selection
policy `context-weighted-sm3-v1`, and independent-channel version
`independent-carriers-v5-contextual-prose`. Old embedded text needs its original
configuration or regeneration.
