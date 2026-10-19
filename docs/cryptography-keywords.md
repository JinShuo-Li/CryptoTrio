# Cryptography keyword review policy

Observed domain terminology is registered as keywords for topic selection and
semantic review. `backend/app/services/corpus/keyword_policy.py` classifies each
recognized term; corpus analysis exposes counts, example contexts, and policy
metadata in `keywords.json` and `keywords.md`.

This catalogue recommends how to handle a keyword. It grants no additional
automatic replacement permissions and adds no watermark evidence. Existing
carrier groups continue to use their existing code and filters. This separates
the preliminary review from subsequent carrier design and evaluation.

## Policies

| Policy | Treatment | Examples |
| --- | --- | --- |
| `preserve_term` | Keep the technical name; inspect surrounding prose for independently replaceable expressions. | SM2/SM3/SM4, HTTPS/TLS, public/private keys, plaintext/ciphertext, digital signatures/certificates |
| `review_alias` | Review alternative names for the same concept, including their full compound and grammatical role. | 哈希函数 / 散列函数; 消息认证码 / 消息鉴别码 |
| `review_context` | First disambiguate the term's meaning, role, and scope, then review any candidate rewrite. | 密码, 口令, 摘要, MAC, 验签 |

All candidates remain hypotheses. Difficulty labels are qualitative judgments,
not measured probabilities or carrier weights. High frequency does not approve
a replacement. Preserve formal definitions, quoted terms, code identifiers,
explicit contrasts, and the meaning of complete technical compounds.

## Difficult cases

- Algorithm and protocol identifiers refer to distinct objects. Replacing
  SM2 with SM4 or HTTPS with TLS changes the referent. Optional full names or
  abbreviations also affect definitions and reading flow.
- A cryptographic key has an algorithm-specific role. Public keys, private keys,
  passwords, and the physical keys used in a metaphor require separate treatment.
- Plaintext and ciphertext describe different states of data. Paraphrases such
  as original content and encrypted content depend on context and grammatical role.
- Hashing, message authentication, signatures, certificates, and encryption
  have distinct purposes. An unkeyed digest is not a general substitute for a MAC.
- A bare 摘要 may mean a computed digest or a prose summary; its role also changes
  in compounds such as 摘要算法. A whole-word review must inspect the sentence.
- Hash functions are a broader category than cryptographic hash functions.
  Preserve explicit cryptographic qualifiers in alternate names.

For preserved names, a future implementation can select a separately validated
expression nearby, such as 采用这种算法 / 使用这种算法, while keeping the named
algorithm and its technical role intact. Using an unchanged term as an anchor
does not itself encode a watermark bit.

The first six cryptography carrier candidates are now registered as experimental
terminology groups: 哈希函数/散列函数, 哈希值/散列值, 哈希算法/散列算法,
消息认证码/消息鉴别码, 公钥密码/非对称密码, and 登录口令/登录密码. They
use the `cryptography` domain cue set and weighted public sampling. Registration
does not mean that every occurrence is safe: quotation, explicit comparison,
compound nesting, and grammatical role are still filtered or reviewed.

## Sources and limits

Terminology boundaries are informed by the [NIST cryptographic-key glossary](https://csrc.nist.gov/glossary/term/cryptographic_key),
[NIST MAC glossary](https://csrc.nist.gov/glossary/term/message_authentication_code),
and [HTTP Semantics, RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html#section-4.2.2).
The choice of Chinese alternate forms and their review policies is a local
design judgment; these references do not certify synonym equivalence or weights.

The current counts are raw case-sensitive substring counts with overlaps.
Examples may expose segmentation artifacts, such as 明文 inside 说明文件.
Before promoting a keyword to a carrier, validate complete spans, meaning and
grammar in both directions, stable normalization and selection, blind detection,
and readability on independent documents. Run corpus analysis without API calls:

```bash
python3 scripts/cryptography_corpus.py analyze
```
