# LLM text watermarking: research landscape, methods, and benchmarks

A map of the state of the art in text watermarking for large language models (LLMs), collected so that CryptoTrio can position itself, pick a credible baseline, and evaluate against the same yardsticks the field uses.

## 0. Scope and how to read this

- **Compiled:** October 2026, from primary sources (papers, project pages, official repository READMEs).
- **Links:** code links point to the official repository when one exists. A dash (`—`) means no official public repository was found at compilation time; the paper is still the reference.
- **Status:** this document is a survey only. It describes no CryptoTrio implementation. For what is actually implemented, see [watermark.md](watermark.md).
- **Reading order:** Section 2 (why this matters now) → Section 3 (method families) → Section 4 (benchmarks and toolkits) → Section 5 (measured findings) → Section 6 (metrics and protocol) → Section 7 (gaps).

---

## 1. Vocabulary

| Term | Meaning |
| --- | --- |
| **Logits** | The unnormalized score vector over the vocabulary that a language model produces before softmax. Generation-time schemes read and perturb it. |
| **Green list** | The subset of the vocabulary that a key-derived pseudorandom function marks as "preferred" at a given step. |
| **Distortion-free / unbiased** | The watermarked text distribution is (in expectation) identical to the unwatermarked distribution, so text quality is provably unaffected. |
| **Multi-bit** | The watermark carries a payload (user ID, model ID, timestamp), not just a single present/absent bit. |
| **TPR@FPR=1%** | True positive rate at a false positive rate fixed to 1%. The field's standard comparison point. |
| **Spoofing** | Forging text that the detector accepts as watermarked, without knowing the key. |
| **Scrubbing** | Removing the watermark while preserving text quality. |
| **Tournament sampling** | SynthID-Text's sampling algorithm: sample several candidate tokens, then let key-derived scoring functions run knockout matches. |
| **ECC** | Error-correcting code. Lets part of the watermark be lost while the payload still decodes. |

Two access levels matter throughout:

- **White-box / logits access** — you control generation, so you can perturb the next-token distribution.
- **Black-box / post-hoc** — you only have text (a remote API, or text written by someone else), so you edit after generation.

---

## 2. Why this matters now: regulation and industry

Rules arrived before the technology matured. That mismatch is the opportunity.

| Actor | Instrument | Key content | Link |
| --- | --- | --- | --- |
| China | 《人工智能生成合成内容标识办法》 + mandatory national standard **GB 45438—2025** | In force 2025-09-01. Requires **explicit** labels (human-perceptible, e.g. an "AI generated" notice) **and implicit** marking. Implicit marking for text is currently carried mainly in **file metadata**. | [办法](https://www.cac.gov.cn/2025-03/14/c_1743654684782215.htm) |
| China (standard) | GB 45438—2025 drafting context | Led by Zhejiang University's State Key Laboratory of Blockchain and Data Security (Ren Kui et al.); the lab also ships the **GCmark** labeling platform. Text watermarking is acknowledged as the hard modality. | [CCF summary](https://www.ccf.org.cn/Chapters/DC/sjzlfzwyh/wyhdt/2025-05-01/841927.shtml) |
| EU | **AI Act Article 50(2)** | Applies from 2026-08-02. Providers of generative systems must mark outputs in a **machine-readable** format and make them **detectable** as AI-generated, with solutions that are "effective, interoperable, robust and reliable". Penalties up to EUR 15M or 3% of worldwide turnover. | [Article 50](https://artificialintelligenceact.eu/article/50/) |
| EU | Digital Omnibus transition | Outputs of generative systems already on the market before 2026-08-02 had until **2026-12-02** to comply with Art. 50(2) marking. Watermark-detection **interoperability** is required by **2027-02-02**. | [CSA note](https://labs.cloudsecurityalliance.org/research/csa-research-note-eu-ai-act-article50-watermarking-deadline/) |
| EU | **Code of Practice on Transparency of AI-generated Content** | Explicitly states that **no single technique** currently meets the standard, so images/audio/video need **two layers** (digitally signed tamper-evident metadata **plus** an imperceptible watermark). **Free-form text is the exception: metadata cannot be attached, so only the watermark layer is required**, and watermarking is mandatory only above roughly **200 tokens (~150 words)**. Below that, text is exempt "at the current state of the art". Because reliability is low, detection access may be **restricted to verified expert users**. | [Code of Practice](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content) |
| Industry | **Google SynthID-Text** | Productionized in Gemini and Gemini Advanced; first large-scale deployed generative text watermark. Open-sourced. | [DeepMind](https://deepmind.google/technologies/synthid/) · [repo](https://github.com/google-deepmind/synthid-text) · [Nature](https://www.nature.com/articles/s41586-024-08025-4) |
| Industry | **Anthropic Claude** | 2026-08-11: announced that new Claude models weave an invisible watermark into generated text by default, explicitly tied to the EU AI Act; detectors to be opened to users and third parties. Technical details undisclosed. | [report](https://www.secrss.com/articles/93028) |
| Industry | Google, Meta, Microsoft, OpenAI | Signed the EU AI Act transparency code of practice; watermark rollouts were due by December 2026. | [report](https://www.secrss.com/articles/93028) |

**Takeaway.** The EU treats free-form text as a special case that cannot carry metadata and therefore depends entirely on watermarking, while acknowledging that the technique is not yet reliable. The Chinese standard likewise leaves text watermarking as the unsolved modality. Any scheme that makes *text* marking robust, interoperable, and auditable is answering a stated regulatory gap, not a hypothetical one.

---

## 3. Method families

### 3.1 Token / logits-level (green-list family)

Perturb the next-token distribution during generation; detect by counting key-preferred tokens.

| Method | Venue | Idea | Paper | Code |
| --- | --- | --- | --- | --- |
| **KGW** (A Watermark for Large Language Models) | ICML 2023 | Hash the previous k tokens into a green/red vocabulary split, add a bias to green logits, detect with a z-score over green-token counts. The reference design. | [2301.10226](https://arxiv.org/abs/2301.10226) | [jwkirchenbauer/lm-watermarking](https://github.com/jwkirchenbauer/lm-watermarking) |
| **KGW2 / SelfHash** | ICLR 2024 | Reliability study of green-list watermarking; introduces SelfHash variant. The scheme most often attacked. | [2306.04634](https://arxiv.org/abs/2306.04634) | — |
| **SynthID-Text** (Tournament sampling) | Nature 2024 | Sample several candidate tokens, then run key-derived scoring functions as knock-out rounds. Single-token non-distortionary in the two-competitor configuration. Deployed in Gemini. | [Nature](https://www.nature.com/articles/s41586-024-08025-4) | [google-deepmind/synthid-text](https://github.com/google-deepmind/synthid-text) |
| **Context-aware Watermark with Semantic Balanced Green-Red Lists** | EMNLP 2024 | Balance green/red lists semantically rather than uniformly. | [2024.emnlp-main.1260](https://aclanthology.org/2024.emnlp-main.1260) | — |
| **Adaptive Text Watermark** | ICML 2024 | Adapt bias strength per token entropy; leave low-entropy positions untouched. | [PMLR v235](https://proceedings.mlr.press/v235/liu24e.html) | — |
| **GumbelSoft** | 2024 | Diversified watermarking through the Gumbel-max trick. | [2402.12948](https://arxiv.org/abs/2402.12948) | — |
| **BiMarker** | 2025 | Bipolar (two-sided) watermark to sharpen detection. | [2501.12174](https://arxiv.org/abs/2501.12174) | — |
| **MorphMark** | 2025 | Flexible adaptive watermarking. | [2505.11541](https://arxiv.org/abs/2505.11541) | — |

### 3.2 Unbiased and distortion-free

Preserve the output distribution so quality cannot degrade, and rely on alignment at detection time.

| Method | Venue | Idea | Paper | Code |
| --- | --- | --- | --- | --- |
| **Unigram-Watermark** | ICLR 2024 | Fixed vocabulary partition independent of context; minimal-KL bias; provable detection correctness and robustness to edits/paraphrase. | [2306.17439](https://arxiv.org/abs/2306.17439) | [XuandongZhao/Unigram-Watermark](https://github.com/XuandongZhao/Unigram-Watermark) |
| **DiPmark** | ICML 2024 | Distribution-preserving reweighting; detectable without access to the model. Measured as the most robust scheme against lexical edits in WaterPark. | [2310.07710](https://arxiv.org/abs/2310.07710) | [yihwu/DiPmark](https://github.com/yihwu/DiPmark) |
| **RDF** (Robust Distortion-free Watermarks, "alignment") | TMLR 2024 | Map a key-derived random-number sequence to samples via inverse transform / exponential minimum sampling; detect by **aligning** the text to the RNG (edit-distance aware). Strongest under heavy rewrite in WaterPark. | [2307.15593](https://arxiv.org/abs/2307.15593) | [jthickstun/watermark](https://github.com/jthickstun/watermark) |
| **Unbiased Watermark** | 2023 | Gumbel-trick unbiased scheme; the "UPV" baseline in later robustness work. | [2310.10669](https://arxiv.org/abs/2310.10669) | — |
| **Undetectable Watermarks** | COLT 2024 | Cryptographic construction where the watermark is undetectable without the key. | [PMLR v247](https://proceedings.mlr.press/v247/christ24a) | — |
| **Key collisions break distortion-freeness** | 2024 | Shows distortion-free schemes are not truly distortion-free when watermark keys collide. Important caveat. | [2406.02603](https://arxiv.org/abs/2406.02603) | — |
| **HeavyWater / SimplexWater** | 2025 | Distortion-free watermarks targeted at **low-entropy** distributions. Directly relevant to Chinese high-frequency words. | — | — |
| **Permute-and-Flip** | NeurIPS workshop 2024 | Optimally stable, watermarkable decoder. | [2402.05864](https://arxiv.org/abs/2402.05864) | — |
| **MC²Mark** | 2025 | Distortion-free multi-bit watermarking for long messages. | — | — |
| **MirrorMark** | 2026 | Multi-bit **and** distortion-free by mirroring sampling randomness in a measure-preserving way. | [2601.22246](https://arxiv.org/abs/2601.22246) | — |

### 3.3 Semantic and sentence-level

Choose among **semantically equivalent** alternatives, keyed; robust to paraphrase.

| Method | Venue | Idea | Paper | Code |
| --- | --- | --- | --- | --- |
| **SIR / SWEET** (A Semantic Invariant Robust Watermark) | ICLR 2024 | Bias logits inside semantic-equivalence classes so the signal survives rewrite. | [2310.06356](https://arxiv.org/abs/2310.06356) | [THU-BPM/Robust_Watermark](https://github.com/THU-BPM/Robust_Watermark) |
| **SemStamp** | NAACL 2024 | Sentence-level: partition the sentence-embedding space with locality-sensitive hashing and accept sentences landing in the key's region. | [2310.03991](https://arxiv.org/abs/2310.03991) | — |
| **k-SemStamp** | ACL Findings 2024 | Clustering-based refinement of SemStamp. | [2402.11399](https://arxiv.org/abs/2402.11399) | — |
| **UPV** (semantics-based, anti-paraphrase) | NAACL Findings 2024 | Sentence-level semantic watermark with a model-based detector. | [2024.findings-naacl.40](https://aclanthology.org/2024.findings-naacl.40) | — |
| **WaterPool** | 2024 | Mitigates the imperceptibility / efficacy / robustness trilemma. | [2405.13517](https://arxiv.org/abs/2405.13517) | — |
| **PMark** | 2025 | Semantic-level watermarking with channel constraints; aims to be robust and distortion-free. | [2509.21057](https://arxiv.org/abs/2509.21057) | — |
| **WatME / X-Mark** | ACL 2024 | "Lossless" watermarking by exploiting **lexical redundancy** (multiple valid surface forms). The closest academic relative of synonym substitution. | [2024.acl-long.496](https://aclanthology.org/2024.acl-long.496/) | — |
| **Contextual Generation-States Aware watermarking** | 2025 | Adjust watermark strength per token using estimated capacity. | — | — |

### 3.4 Post-hoc and black-box

Embed by editing text **after** generation. This is the family the current CryptoTrio prototype belongs to.

| Method | Venue | Idea | Paper | Code |
| --- | --- | --- | --- | --- |
| **AWT** (Adversarial Watermarking Transformer) | IEEE S&P 2021 | Learned encoder/decoder rewrites text to carry a hidden message. Pre-LLM ancestor of paraphrasing watermarks. | [2009.03015](https://arxiv.org/abs/2009.03015) | [S-Abdelnabi/awt](https://github.com/S-Abdelnabi/awt) |
| **Paraphraser-based lexical substitution** | Artificial Intelligence 2023 | Keyed synonym substitution driven by a paraphraser; the direct academic ancestor of keyed expression substitution. | [S000437022300005X](https://linkinghub.elsevier.com/retrieve/pii/S000437022300005X) | — |
| **PostMark** | EMNLP 2024 | Black-box post-hoc watermark: re-rank / select from multiple generations with a keyed rule. | [2024.emnlp-main.506](https://aclanthology.org/2024.emnlp-main.506/) | — |
| **Waterfall** | EMNLP 2024 | Training-free framework for robust, scalable text watermarking across types (prose, code). | [2407.04411](https://arxiv.org/abs/2407.04411) | [aoi3142/Waterfall](https://github.com/aoi3142/Waterfall) |
| **Post-Hoc Watermarking for Robust Detection** | COLING 2025 | Post-hoc embedding tuned for detector robustness. | [2025.coling-main.364](https://aclanthology.org/2025.coling-main.364/) | — |
| **WaterSearch** | 2025-12 | Quality-aware **search-based** watermarking: jointly optimize distribution fidelity and signal strength. | [2512.00837](https://arxiv.org/abs/2512.00837) | — |

### 3.5 Multi-bit and error-correcting codes

Carry a payload instead of a single bit. The natural home of user/session attribution.

| Method | Venue | Idea | Paper | Code |
| --- | --- | --- | --- | --- |
| **Provably Robust Multi-bit via ECC** | USENIX Security 2025 | ECC-encode segments before embedding; proves tolerance of bounded edit distance per paragraph. | [2401.16820](https://arxiv.org/abs/2401.16820) | — |
| **Codable Watermarking** | ICLR 2024 | Inject multi-bit information with provable detectability. | [2307.15992](https://arxiv.org/abs/2307.15992) | [lancopku/codable-watermarking-for-llm](https://github.com/lancopku/codable-watermarking-for-llm) |
| **Advancing Beyond Identification** | NAACL 2024 | Multi-bit watermark for LLMs. | [2024.naacl-long.224](https://aclanthology.org/2024.naacl-long.224) | — |
| **Watermarking with Error Correcting Codes** | 2024 | ECC framing for watermark robustness. | [2406.10281](https://arxiv.org/abs/2406.10281) | — |
| **Multi-Bit Distortion-Free Watermarking** | 2024 | Combines multi-bit payload with distribution preservation. | [2402.16578](https://arxiv.org/abs/2402.16578) | — |
| **PersonaMark** | 2024 | Per-user watermarking for model protection and user attribution. | [2409.09739](https://arxiv.org/abs/2409.09739) | — |
| **CredID** | 2024 | Credible multi-bit watermark for model identification. | [2412.03107](https://arxiv.org/abs/2412.03107) | — |
| **DERMARK** | 2025 | Dynamic, efficient, robust multi-bit watermark. | [2502.05213](https://arxiv.org/abs/2502.05213) | — |
| **BiMark** | ICML 2025 | Unbiased **multilayer** watermarking. | — | — |
| **StealthInk** | ICML 2025 | Multi-bit, stealthy, distribution-preserving provenance payload. | [2506.05502](https://arxiv.org/abs/2506.05502) | — |
| **SAEMark** | 2025 | Multi-bit watermarking with inference-time scaling. | [2508.08211](https://arxiv.org/abs/2508.08211) | — |

### 3.6 Model-level and IP protection

Fingerprint the model itself rather than an output.

| Method | Venue | Idea | Paper |
| --- | --- | --- | --- |
| **GaussMark** | 2025 | Structural (weight-space) watermarking of language models. | [2501.13941](https://arxiv.org/abs/2501.13941) |
| **Weight Quantization watermark** | 2023 | Hides the watermark in quantization decisions for IP protection. | [2310.11237](https://arxiv.org/abs/2310.11237) |
| **Towards Watermarking of Open-Source LLMs** | 2025 | Open-weight (white-box) threat model. | [2502.10525](https://arxiv.org/abs/2502.10525) |
| **Provably Robust Watermarks for Open-Source LMs** | 2024 | Cryptographic guarantees in the open-weight setting. | [2410.18861](https://arxiv.org/abs/2410.18861) |
| **Learning to Watermark via RL** | 2024 | Train the model to embed its own watermark. | [2403.10553](https://arxiv.org/abs/2403.10553) |

### 3.7 Attacks

| Attack | Venue | Effect | Paper | Code |
| --- | --- | --- | --- | --- |
| **Watermark Stealing** | ICML 2024 | Reverse-engineer the watermark rules from black-box API queries for under USD 50, enabling **spoofing** (forged text accepted as watermarked) and **scrubbing** at over 80% success. | [2402.19361](https://arxiv.org/abs/2402.19361) | [eth-sri/watermark-stealing](https://github.com/eth-sri/watermark-stealing) |
| **Mixed-integer-programming stealing** | ACSAC 2024 | Automated stealing formulated as an optimization problem. | [2405.19677](https://arxiv.org/abs/2405.19677) | — |
| **SIRA** (self-information rewrite) | ICML 2025 | Targets high-self-information tokens; near 100% attack success across seven schemes at USD 0.88 per million tokens. | [2505.05190](https://arxiv.org/abs/2505.05190) | — |
| **Character-level perturbations** | NDSS 2026 | Typos, swaps, deletions, homoglyphs **break tokenization**, so one edit perturbs several tokens; a genetic-algorithm-guided variant adapts to defenses. | [2509.09112](https://arxiv.org/abs/2509.09112) | — |
| **B4 black-box scrubbing** | 2024 | Scrubbing attack without white-box access. | [2411.01222](https://arxiv.org/abs/2411.01222) | — |
| **De-mark** | 2024 | Watermark removal via n-gram manipulation. | [2410.13808](https://arxiv.org/abs/2410.13808) | — |
| **Watermark smoothing** | 2024 | Smoothing attack against language-model watermarks. | [2407.14206](https://arxiv.org/abs/2407.14206) | — |
| **Attacking by exploiting strengths** | 2024 | Uses the watermark's own structure against it. | [2402.16187](https://arxiv.org/abs/2402.16187) | — |
| **Optimizing adaptive attacks** | 2024 | Adaptive, detector-aware attack optimization. | [2410.02440](https://arxiv.org/abs/2410.02440) | — |
| **Color-aware substitutions** | ACL 2024 | Vocabulary substitutions chosen against the known green list. | [2024.acl-long.464](https://aclanthology.org/2024.acl-long.464) | — |
| **Translation attack / cross-lingual inconsistency** | ACL 2024 | Cycle the text through other languages; watermarks do not survive. | [2402.14007](https://arxiv.org/abs/2402.14007) | — |
| **Paraphrase → retrieval defense** | NeurIPS 2023 | Paraphrasing defeats detectors, but **retrieval against a stored corpus is an effective defense**. Central to a provenance design. | [2303.13408](https://arxiv.org/abs/2303.13408) | — |
| **Lost in Overlap / collision** | 2024 | Watermark collisions from overlapping context. | [2403.10020](https://arxiv.org/abs/2403.10020) | — |
| **RLCracker** | 2025 | Adaptive RL attack exposing watermark vulnerabilities. | [2509.20924](https://arxiv.org/abs/2509.20924) | — |
| **Crafted-prompt identification** | 2024 | Users can probe a watermarked LLM to identify it. | [2410.03168](https://arxiv.org/abs/2410.03168) | — |

### 3.8 Theory and guarantees

| Result | Venue | Claim |
| --- | --- | --- |
| **Watermarks in the Sand** ([2311.04378](https://arxiv.org/abs/2311.04378), [code](https://github.com/hlzhang109/impossibility-watermark)) | ICML 2024 | Under natural assumptions, **strong watermarking is impossible**: an attacker can always erase the mark without significant quality loss. |
| **Sandcastles in the Storm** ([2505.06827](https://arxiv.org/abs/2505.06827)) | ACL 2025 | Revisits the impossibility argument; the attacker trades final-text quality against removal probability. |
| **Two Halves Make a Whole** ([eprint 2024/2062](https://eprint.iacr.org/2024/2062)) | 2024 | Reconciles soundness and robustness; the two halves cannot both be maximized freely. |
| **Pseudorandom Error-Correcting Codes** ([2402.09370](https://arxiv.org/abs/2402.09370)) | CRYPTO 2024 | Cryptographic primitive underpinning robust, unforgeable watermark detection. |
| **Improved Pseudorandom Codes** ([2512.08918](https://arxiv.org/abs/2512.08918)) | 2025 | Better constructions from permuted puzzles. |
| **No Free Lunch in LLM Watermarking** ([OpenReview](https://openreview.net/forum?id=rIOl7KbSkv)) | NeurIPS 2024 | Design choices impose unavoidable trade-offs among quality, detectability, and robustness. |
| **Towards Optimal Statistical Watermarking** ([2312.07930](https://arxiv.org/abs/2312.07930)) | 2023 | Statistical limits of detection. |
| **Optimizing Watermarks** ([PMLR v235](https://proceedings.mlr.press/v235/wouters24a.html)) | ICML 2024 | Optimal detector design for a given watermark. |
| **Statistical understanding of watermarking** ([2403.13027](https://arxiv.org/abs/2403.13027)) | 2024 | Formal framework for detection power. |
| **Watermarking Makes LMs Radioactive** ([2402.14904](https://arxiv.org/abs/2402.14904)) | 2024 | Watermark residuals survive fine-tuning and reappear downstream. |
| **Publicly Detectable Watermarking** ([2310.18491](https://arxiv.org/abs/2310.18491)) | 2023 | Asymmetric scheme: detection needs no secret key. |
| **Unforgeable Publicly Verifiable Watermark** ([2307.16230](https://arxiv.org/abs/2307.16230)) | ICLR 2024 | Adds unforgeability to public verifiability. |
| **PVMark** ([2510.26274](https://arxiv.org/abs/2510.26274)) | 2025 | Enables public verifiability for existing watermarking schemes. |
| **Let Watermarks Speak** ([2412.19603](https://arxiv.org/abs/2412.19603)) | 2024 | Robust and unforgeable watermark. |
| **Multi-key watermarking against forgery** ([2507.07871](https://arxiv.org/abs/2507.07871)) | 2025 | Mitigates watermark forgery with multiple keys. |
| **Bileve** ([2406.01946](https://arxiv.org/abs/2406.01946)) | 2024 | Bi-level signature against spoofing. |

### 3.9 Detection-side research

Improving the detector rather than the generator is often the cheapest robustness gain.

| Method | Venue | Idea | Paper | Code |
| --- | --- | --- | --- | --- |
| **EWD** (Entropy-based Watermarking Detection) | ACL 2024 | Weight evidence by token entropy. In WaterPark, applying EWD to KGW more than doubled TPR under typo attacks. | [2024.acl-long.630](https://aclanthology.org/2024.acl-long.630.pdf) | — |
| **WaterSeeker** | NAACL 2025 Findings | Locate which **segments** of a long document are watermarked. Directly relevant to excerpt detection. | [2409.05112](https://arxiv.org/abs/2409.05112) | [THU-BPM/WaterSeeker](https://github.com/THU-BPM/WaterSeeker) |
| **Optimal detection with pseudorandom collision** | 2025 | Optimal detector under collision. | [2510.22007](https://arxiv.org/abs/2510.22007) | — |
| **Adaptive testing / segmentation** | 2025 | Statistically sound segmentation of watermarked regions. | [2511.06645](https://arxiv.org/abs/2511.06645) | — |
| **Goodness-of-fit tests in detection** | 2025 | Empirical power comparison of detection tests. | [2510.03944](https://arxiv.org/abs/2510.03944) | — |
| **Improving detection** | 2025 | Detector-side gains without changing generation. | [2508.13131](https://arxiv.org/abs/2508.13131) | — |
| **Black-box detection of watermarks** | 2024 | Detecting that a model is watermarked without the key. | [2405.20777](https://arxiv.org/abs/2405.20777) | — |

### 3.10 Emerging areas

| Area | Representative work | Paper |
| --- | --- | --- |
| **Low-entropy text** | HeavyWater and SimplexWater; Entropy-Guided Watermarking; Invisible Entropy; low-entropy unbiased generation | [2504.12108](https://arxiv.org/abs/2504.12108) · [2505.14112](https://arxiv.org/abs/2505.14112) |
| **Chain-of-thought / reasoning** | CoTSRF; CoTGuard | [2505.16785](https://arxiv.org/abs/2505.16785) · [2505.19405](https://arxiv.org/abs/2505.19405) |
| **Code** | Who Wrote this Code?; Practically Effective Code Watermarking; Disappearing Ink (obfuscation breaks n-gram code watermarks) | [2024.acl-long.268](https://aclanthology.org/2024.acl-long.268) |
| **Diffusion language models (dLLM)** | Watermarking Diffusion Language Models; DMark; A watermark for order-agnostic language models | [ICLR 2026](https://iclr.cc/) |
| **Agents** | AgentMark: utility-preserving behavioral watermarking for agents | [2601.03294](https://arxiv.org/abs/2601.03294) |
| **In-context watermarking** | In-Context Watermarks for LLMs | [2505.16934](https://arxiv.org/abs/2505.16934) |
| **Multilingual robustness** | STEAM: scaling robustness to 100+ languages via back-translation | [2510.18019](https://arxiv.org/abs/2510.18019) · [asimzz/steam](https://github.com/asimzz/steam) |
| **Multi-modal alignment** | VLA-Mark: cross-modal watermark for vision-language models | — |

---

## 4. Benchmarks and toolkits

| Resource | Venue | What it provides | Link |
| --- | --- | --- | --- |
| **WaterPark** | EMNLP 2025 Findings | The most comprehensive robustness testbed: 12 watermarkers x 12 removal attacks x 8 metrics, reporting TPR at FPR fixed to 1%, ROC/AUC, and fidelity metrics (MAUVE, P-SP, BERTScore). See Section 5. | [paper](https://arxiv.org/abs/2411.13425) · [repo](https://github.com/JACKPURCELL/sok-llm-watermark) |
| **MarkLLM** | EMNLP 2024 Demo | Open-source toolkit with a unified implementation framework, mechanism visualization, 12 evaluation tools, and 2 automated evaluation pipelines. Best starting point for implementation. | [paper](https://arxiv.org/abs/2405.10051) · [repo](https://github.com/THU-BPM/MarkLLM) |
| **WaterBench** | ACL 2024 | First comprehensive benchmark for LLM watermarks; evaluates generation and detection across tasks and domains. | [paper](https://arxiv.org/abs/2311.07138) · [repo](https://github.com/THU-KEG/WaterBench) |
| **MarkMyWords** | 2024/2025 | Benchmark across three axes: generation quality, detection efficiency (tokens needed), and robustness. | [paper](https://arxiv.org/abs/2312.00273) · [repo](https://github.com/wagner-group/MarkMyWords) |
| **LLM Watermark Hub** | ongoing | Capability and robustness leaderboard with per-scheme results. | [site](https://plll4zzx.github.io/llm-watermark-robustness.github.io/) |
| **MarkDiffusion** | 2025 | Companion toolkit for image/video watermarking from the same group as MarkLLM. | [repo](https://github.com/THU-BPM/MarkDiffusion) |
| **C2PA / Content Credentials** | standard | The metadata-side provenance standard referenced by regulators (signed, tamper-evident content credentials). | [c2pa.org](https://c2pa.org/) |

### Code and paper collections

| Collection | Link |
| --- | --- |
| Awesome-LLM-Watermark (categorized, up to date) | [plll4zzx/Awesome-LLM-Watermark](https://github.com/plll4zzx/Awesome-LLM-Watermark) |
| Awesome-LLM-Watermark (text + image) | [hzy312/Awesome-LLM-Watermark](https://github.com/hzy312/Awesome-LLM-Watermark) |
| Awesome-GenAI-Watermarking (with code column per paper) | [and-mill/Awesome-GenAI-Watermarking](https://github.com/and-mill/Awesome-GenAI-Watermarking) |
| LLM-Watermark-Papers | [Lilice-r/LLM-Watermark-Papers](https://github.com/Lilice-r/LLM-Watermark-Papers) |
| Code for the papers | [ziw42/LLM_WM_Code](https://github.com/ziw42/LLM_WM_Code) |
| Research materials and code | [cafferychen777/watermarking-in-llms](https://github.com/cafferychen777/watermarking-in-llms) |
| Survey of watermarking for LLMs | [meiling-fdu/LM-Watermark](https://github.com/meiling-fdu/LM-Watermark) |
| LLM copyright protection and fingerprinting | [Xuzhenhua55/awesome-llm-copyright-protection](https://github.com/Xuzhenhua55/awesome-llm-copyright-protection) |

### Surveys

| Survey | Venue | Link |
| --- | --- | --- |
| A Survey of Text Watermarking in the Era of Large Language Models | ACM Computing Surveys 2024 | [2312.07913](https://arxiv.org/abs/2312.07913) |
| SoK: On the Role and Future of AIGC Watermarking in the Era of Gen-AI | 2024 | [2411.11478](https://arxiv.org/abs/2411.11478) |
| SoK: Watermarking for AI-Generated Content | 2024 | [2411.18479](https://arxiv.org/abs/2411.18479) |

---

## 5. What the field actually measured

These numbers come from WaterPark's unified evaluation. They are the most useful single set of results for choosing a baseline, because all schemes are measured on the same models, data, and attacks, at a fixed 1% false positive rate.

### 5.1 Baseline effectiveness is nearly saturated

Measured TPR at FPR = 1% with **no attack**:

| Scheme | TGRL (KGW) | RDF | UB | UG (Unigram) | UPV | SIR | GO (Gumbel) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TPR @ FPR 1% | 0.985 | 0.981 | 0.989 | 0.999 | 0.997 | 0.996 | 0.970 |

All schemes are strong in the clean case. **The differences only appear under attack**, which is why reporting a clean-case detection rate alone is not evidence of a good scheme.

### 5.2 Robustness separates two groups

| Observation | Detail |
| --- | --- |
| **Robust but lower fidelity** | RDF and GO ("distribution-transform" strategy) survive heavy paraphrase, text mixing, and rearrangement, but show noticeably lower MAUVE and P-SP. Embedding a stronger per-token signal costs naturalness. |
| **High fidelity but fragile** | UPV and SIR preserve text quality well yet collapse under strong paraphrase and text mixing, with TPR approaching zero despite their papers claiming paraphrase robustness. |
| **Lexical edits** | KGW degrades sharply (swap 0.429, typo 0.222); **DiPmark keeps 0.889 / 0.920**. |
| **Copy-paste / mixing** | GO and RDF are strongest; UB and UPV fall near zero when only 10% of the watermarked text is retained. |
| **Combined attacks** | SIR drops below 0.3 under contraction + typing. Nearly everything breaks under typing + swapping. |
| **Context dependence is the root cause** | Schemes that key each token on previous tokens (KGW, SIR, GO) suffer generator/detector mismatch after any edit. Context-free (UG) and index-dependent with edit-distance detection (RDF) are markedly more stable. |

### 5.3 Detection-side improvements are cheap and large

| Change | Effect |
| --- | --- |
| Attach **EWD** (entropy-aware detection) to KGW | Typo attack TPR 0.222 → **0.472**; swap 0.429 → **0.650** |
| Use edit-distance-aware detection (RDF) | Best robustness against paraphrase and rearrangement, at the cost of fidelity |

**Implication.** Detector improvements require no change to generation, no logits access, and no retraining, yet recover a large fraction of lost detectability.

### 5.4 Other consistent effects

| Factor | Finding |
| --- | --- |
| Model capability | Watermarks are easier on weaker, higher-perplexity models (OPT, PPL ≈ 12.4) than on stronger, lower-perplexity ones (Llama3, PPL ≈ 6.2). |
| Task type | Question-answering style outputs are harder than open-ended continuation. |
| Text length | All schemes improve with length; RDF and GO have the strongest per-token signal. |
| Sampling temperature | Mostly a mild positive effect on TPR for most schemes. |
| Multi-bit | Generally **less robust** than one-bit schemes. |
| Specific vs generic detectors | Combining them is complementary: the chance that both miss is below 7%. |

### 5.5 Attacks that currently succeed broadly

- **Stealing-based spoofing and scrubbing** (ICML 2024): reverse-engineering the rules from API queries undermines both unforgeability and scrubbing resistance at once, showing these two properties are not independent.
- **SIRA** (ICML 2025): near-total removal across seven recent schemes for under USD 1 per million tokens.
- **Character-level perturbations** (NDSS 2026): exploiting tokenization to make each edit count for several tokens; adaptive variants defeat fixed defenses.
- **Theory** (ICML 2024, ACL 2025): strong watermarking is provably unattainable in the natural model.

---

## 6. Metrics and evaluation protocol

### 6.1 Recommended metrics

| Axis | Metric | Notes |
| --- | --- | --- |
| Detection | **TPR @ FPR = 1%** | Primary comparison point; report the ROC/AUC as well. |
| Detection | ROC / AUC | Shows the full trade-off rather than one threshold. |
| Robustness | TPR as a function of attack strength | Report curves, not single points. |
| Robustness | Excerpt / partial retention TPR | Retain 10%, 25%, 50% of the watermarked text. |
| Payload | Bit accuracy, and probability of correct full-payload decode | Only for multi-bit schemes. |
| Fidelity | Perplexity delta, MAUVE, P-SP, BERTScore, human naturalness rating | The standard set used by WaterPark. |
| Efficiency | Latency per 1,000 characters; tokens needed for detection | Must stay under the project's budget targets. |
| Capacity | Bits recoverable per 100 characters | Determines whether user attribution is feasible. |

### 6.2 Attack taxonomy to test against

| Category | Examples |
| --- | --- |
| Lexical edits | Synonym substitution, typos, token swaps, misspellings |
| Structural edits | Insertions, deletions, reordering, sentence splitting / merging, truncation |
| Rewrite | Sentence-level paraphrase, document-level paraphrase (e.g. Dipper-style), back-translation |
| Cross-lingual | Translation round-trips |
| Text mixing | Copy-paste of watermarked and unwatermarked spans; partial retention |
| Character-level | Homoglyphs, zero-width characters, full-width/half-width switching, whitespace normalization |
| Adversarial / adaptive | Detector-aware optimization, surrogate-model attacks, RL attacks, genetic-algorithm search |
| Stealing | Query-based reconstruction of the watermark rules, followed by spoofing or scrubbing |
| Non-adversarial | Human proofreading, format conversion, machine translation tools |

### 6.3 Reporting discipline

- Split **validation** and **test** sets; never tune the threshold on the test set.
- Report a **confidence / p-value**, not only a decision, and state the null hypothesis explicitly.
- Include **negative sample classes**: human text, **unwatermarked** output of the same model, and wrong-key detection. Reporting only the last one is not sufficient.
- Fix and document the false positive rate before quoting detection rates.
- Keep evaluation scripts deterministic and documented.

---

## 7. Gaps and positioning

Observations that follow from the survey above, stated as candidate opportunities rather than conclusions.

1. **Text is the acknowledged weak modality in both regulatory regimes.** The EU Code of Practice exempts free-form text from the two-layer requirement because metadata cannot be attached, and exempts text under ~200 tokens outright; the Chinese standard carries implicit marking for text mainly in file metadata. Robust text marking is therefore a stated, unresolved requirement.
2. **Chinese is largely unstudied.** The public evaluations above are on English corpora. Chinese offers a much denser space of semantically equivalent surface forms (idioms, four-character patterns, function words, connectives, sentence patterns) but has no systematic treatment in this literature.
3. **Chinese commercial cryptography is absent from the field.** No surveyed scheme uses SM2/SM3/SM4; the key derivation and public-verification layers are built on SHA-2/signature schemes. There is a clear opening for a scheme whose key stream is HMAC-SM3-derived and whose public verification is SM2-based, which also aligns with domestic compliance expectations.
4. **Fidelity and robustness are a hard trade-off** at generation time. A layered design that combines a robust existence signal with a separate payload channel is a live research direction (multi-layer / symbiotic schemes).
5. **Detection side is under-exploited.** Entropy-aware weighting and edit-distance alignment already recover large robustness gains without touching generation.
6. **Strong watermarking is provably impossible.** The honest deliverable is probabilistic evidence plus a confidence statement, combined with cryptographic binding and corpus retrieval (paraphrasing defeats detectors, but retrieval is an effective defense). Committing to "unremovable" watermarks is not defensible; committing to "auditable, layered, quantified provenance evidence" is.

---

## 8. Maintenance

- Update Section 3 and Section 4 as new work appears; the two Awesome lists in Section 4 are the fastest way to track additions.
- When a scheme is adopted or benchmarked in this repository, record the exact configuration (model, dataset, key length, threshold) in [watermark.md](watermark.md) so results stay reproducible.
