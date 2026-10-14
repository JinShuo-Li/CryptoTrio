# Trusted provenance for AIGC text using Chinese commercial signatures and keyed Chinese text watermarking

This document preserves the original project proposal. All targets and schedules describe planned work, not completed implementation.

## 1. Project title

Trusted-provenance system for AIGC content based on Chinese commercial cryptography signatures and key-driven Chinese text watermarking.

## 2. Background

Large models and AI-generated content are used in news, study assistance, office documents, and publicity materials. Their distribution introduces difficulties in confirming origin, tracing responsibility, and detecting tampering.

Style-based AI detection is sensitive to rewriting, polishing, and model changes. A digital signature can establish whether an exact original has changed, but does not by itself support source inference after copying excerpts or editing. The proposed system combines keyed Chinese text watermarks with Chinese commercial cryptography for publication and provenance.

## 3. Proposed system

1. **Text generation:** generate text from prompts using a model API, or use predefined texts for demonstrations.
2. **Keyed Chinese watermarking:** use a secret key, context, and a pseudorandom function to choose synonymous Chinese expressions for ability, improvement, or importance, subject to preserving meaning. Detection recomputes expected choices and reports a watermark score from the match ratio.
3. **Digests and signed records:** use SM3 over content and metadata such as prompt digest, user ID, and timestamp, then SM2 signatures to establish system publication and original-content integrity.
4. **Encrypted sensitive information:** protect prompts, user identifiers, and generation records using SM4.
5. **Provenance inspection:** accept uploaded or pasted text and report suspected system origin, watermark score, SM2 verification, SM3 consistency, suspected tampering, and traceable original records.
6. **Management and audit:** show generation records, signed credentials, watermark scores, access records, and verification logs in a web interface.

## 4. Problems addressed

- **Uncertain origin:** keyed watermarks provide evidence that text may originate from the system.
- **Content tampering:** SM3 and SM2 establish whether the original signed content changed.
- **Unclear responsibility:** signed records and encrypted audit data associate publication with users, time, and content versions.
- **Limits of individual detectors:** combine probabilistic watermark evidence with cryptographic authentication and integrity verification.

## 5. Intended contributions

1. Combine watermark detection with SM2 signatures, SM3 digests, and SM4 encrypted storage.
2. Develop lightweight Chinese watermarking through synonyms, connecting expressions, and sentence variants without modifying the underlying model.
3. Deliver a complete software prototype spanning generation, publication, notarization, detection, and audit.
4. Make the system explainable and demonstrable through visible hit rates, signature checks, and tamper results.

## 6. Target metrics

### Functional targets

| Capability | Target |
| --- | --- |
| Prompt-driven text generation | Supported |
| Keyed Chinese watermark embedding | Supported |
| Watermark detection with a score | Supported |
| SM3 text digests | Supported |
| SM2 signing and verification | Supported |
| SM4 encryption of sensitive metadata | Supported |
| Original-content tamper detection | Supported |
| Generation, detection, and access audit logs | Supported |

### Accuracy targets

| Metric | Target |
| --- | --- |
| Original-text signature verification success | 100% |
| Original-text digest consistency | 100% |
| Tamper recognition under light edits | At least 90% |
| Detection of system-watermarked text | At least 85% |
| False positives on other text | At most 15% |

Watermarking is probabilistic and cannot guarantee perfect accuracy. SM2 and SM3 provide cryptographic checks of the exact original content. These targets require dataset evaluation; the current prototype's hit rate is not a calibrated source probability.

### Processing targets

| Operation | Target |
| --- | --- |
| Watermark embedding for a text of at most 1,000 characters | Under 1 second |
| Watermark detection for a text of at most 1,000 characters | Under 1 second |
| SM3 digest generation | Under 200 milliseconds |
| SM2 signing and verification | Under 1 second |
| Typical web page response | Under 2 seconds |
| Concurrent demonstration users | At least 5 |

### Security targets

| Area | Target |
| --- | --- |
| Keys | Do not display watermark keys, SM2 private keys, or SM4 keys in plaintext |
| Integrity | Detect anomalies after published content changes |
| Authentication | Verify system-issued content with the SM2 public key |
| Records | Encrypt prompts and generation records at rest |
| Audit | Log significant operations |

## 7. Required knowledge

- **Cryptography:** SM2 signing, SM3 hashing, SM4 encryption, key management, and integrity verification.
- **Text watermarking:** keyed pseudorandom selection, Chinese synonyms and sentence variants, scoring, robustness, and false positives.
- **Web development:** interfaces, backend APIs, databases, authentication, permissions, logging, and visualization.
- **AIGC:** model generation, prompts and outputs, provenance needs, and limitations of AI-text detection.
- **Evaluation:** construct text datasets, measure detection and false-positive rates, compare verification before and after edits, and record processing and cryptographic timings.

## 8. Equipment and software

| Hardware | Use |
| --- | --- |
| Three ordinary laptops | Development, tests, and presentation |
| One server or cloud host, optional | Web deployment |
| Projector or display, optional | Presentation |

No dedicated cryptographic chips or hardware acceleration are required for the proposed software system.

| Software/tool | Use |
| --- | --- |
| Python, Node.js, or Java | Backend implementation options in the original proposal |
| Vue, React, or HTML/CSS | Frontend options |
| SQLite, MySQL, or PostgreSQL | Users, content, signatures, and logs |
| GmSSL, Tongsuo, or openHiTLS | SM2/SM3/SM4 library access |
| Git | Version control |
| Postman or Apifox | API testing |
| Browser | Demonstration and verification |

Optional external services include a model API for text generation, a local small model for demonstrations without an external API, and a cloud server for deployment. Prepare predefined texts for an offline generation, notarization, detection, and verification demonstration if venue connectivity is unreliable.

## 9. Original three-week plan

| Time | Tasks |
| --- | --- |
| Week 1 | Learn SM2/SM3/SM4 library calls; implement digest, signing, verification, and encrypted-storage interfaces |
| Week 2 | Implement Chinese watermark embedding and detection; connect the basic web flow |
| Week 3 | Add audit logs, visualization, datasets, performance tests, project documentation, and presentation slides |

## 10. Expected deliverables

1. A runnable web system for trusted AIGC publication and provenance.
2. A keyed Chinese text watermark prototype.
3. SM2/SM3/SM4 signing, verification, digest, and encrypted-storage modules.
4. Examples for watermark detection, tamper detection, and provenance verification.
5. Project documentation, experimental results, and presentation materials.

## 11. Risks and responses

| Risk | Impact | Response |
| --- | --- | --- |
| Extensive rewriting removes watermark evidence | Reduced detection | Explain probabilistic limits and combine with signed-original verification |
| Model API instability | Demonstration failures | Prepare predefined texts and an offline mode |
| Unfamiliar cryptographic APIs | Slower development | Use established libraries and examples rather than writing primitives |
| Short three-week schedule | Incomplete system | Complete the core flow before visualization and performance work |

## 12. Proposal conclusion

The project applies keyed Chinese watermarking and Chinese commercial cryptography to AIGC provenance. Its emphasis is an application prototype and demonstrable workflow rather than designing new cryptographic primitives, with an original goal of completing a prototype and presentation within three weeks.
