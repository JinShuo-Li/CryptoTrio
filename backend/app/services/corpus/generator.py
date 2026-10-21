"""Generate controlled Chinese carrier text through a DeepSeek-compatible API.

The generator deliberately stores request metadata beside the JSONL corpus. A
language model response is stochastic, so reproducibility here means keeping
the exact prompt, model, parameters, and response digests rather than claiming
that a future API call will produce byte-identical text.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from app.services.watermark.lexicon import (
    CARRIER_POLICY_VERSION,
    EXPRESSION_PATTERN,
    GROUPS,
    LEXICON_VERSION,
    SENTENCE_PATTERN,
    WORD_TO_GROUP,
    carrier_context,
    is_selected_carrier,
)


CORPUS_SCHEMA_VERSION = "controlled-corpus-v1"
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_GROUP_MAP = {group.group_id: group.alternatives for group in GROUPS}


class CorpusGenerationError(RuntimeError):
    """The API response or generated sample did not satisfy the contract."""


@dataclass(frozen=True)
class CorpusGenerationConfig:
    """Constraints included in every generation request."""

    topic: str
    group_ids: tuple[str, ...]
    count: int = 1
    min_chars: int = 300
    max_chars: int = 800
    style: str = "中文技术说明文"
    temperature: float = 0.7
    max_attempts: int = 3
    seed: int | None = None
    min_evidence: int = 20

    def __post_init__(self) -> None:
        if not self.topic.strip():
            raise ValueError("topic must not be empty")
        if not self.group_ids:
            raise ValueError("at least one target expression group is required")
        if len(set(self.group_ids)) != len(self.group_ids):
            raise ValueError("target expression groups must be unique")
        unknown = sorted(set(self.group_ids) - set(_GROUP_MAP))
        if unknown:
            raise ValueError(f"unknown expression group(s): {', '.join(unknown)}")
        if self.count <= 0:
            raise ValueError("count must be positive")
        if self.min_chars <= 0 or self.max_chars < self.min_chars:
            raise ValueError("character limits are invalid")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if type(self.min_evidence) is not int or self.min_evidence < 1:
            raise ValueError("min_evidence must be a positive integer")

    @property
    def suggested_group_evidence(self) -> int:
        """Suggested per-group target when distributing aggregate evidence."""
        return max(1, math.ceil(self.min_evidence / len(self.group_ids)))


@dataclass(frozen=True)
class GeneratedSample:
    """A validated generated text and the metadata needed to audit it."""

    sample_id: str
    text: str
    topic: str
    target_groups: tuple[str, ...]
    target_expressions: tuple[str, ...]
    model: str
    prompt_sha256: str
    response_sha256: str
    generated_at: str
    attempts: int

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["id"] = data.pop("sample_id")
        data["target_groups"] = list(self.target_groups)
        data["target_expressions"] = list(self.target_expressions)
        return data


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _group_expressions(group_ids: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        expression
        for group_id in group_ids
        for expression in _GROUP_MAP[group_id]
    )


def _group_evidence_counts(text: str) -> dict[str, int]:
    """Count unique detector evidence contexts for each expression group."""
    contexts: dict[str, set[str]] = defaultdict(set)
    for sentence_match in SENTENCE_PATTERN.finditer(text):
        sentence = sentence_match.group()
        sentence_groups: set[str] = set()
        for match in EXPRESSION_PATTERN.finditer(sentence):
            if not is_selected_carrier(sentence, match.start(), match.end()):
                continue
            group_id = WORD_TO_GROUP[match.group()].group_id
            if group_id in sentence_groups:
                continue
            sentence_groups.add(group_id)
            contexts[group_id].add(carrier_context(sentence, match.start(), match.end()))
    return {group_id: len(values) for group_id, values in contexts.items()}


def build_prompt(config: CorpusGenerationConfig, sample_number: int, retry_note: str = "") -> str:
    """Build a prompt that asks for natural use of every target group."""

    targets = "\n".join(
        f"- {group_id}: “{_GROUP_MAP[group_id][0]}”或“{_GROUP_MAP[group_id][1]}”"
        for group_id in config.group_ids
    )
    noun_notes = "\n".join(
        f"- {group.group_id}: 领域 {group.domain}；请在句子中明确体现"
        f"技术背景（如 {'、'.join(group.context_cues[:4])}）；采样权重 {group.weight}。"
        for group in GROUPS if group.group_id in config.group_ids and group.kind == "noun"
    )
    retry = f"\n上一版未满足要求，请修正：{retry_note}\n" if retry_note else ""
    return f"""请生成第 {sample_number} 篇中文实验语料。

主题：{config.topic}
文体：{config.style}
长度：正文约 {config.min_chars} 到 {config.max_chars} 个字符。

为了让后续检测获得足够证据，请让下面所有表达组在不同的完整句子中累计自然使用
至少 {config.min_evidence} 次。请尽量均匀分配（当前建议每组约
{config.suggested_group_evidence} 次），但允许不同表达组之间有少量差异。每个表达组
至少出现一次；同一个句子中重复表达不计入次数。不能把词语机械罗列，也不要解释本提示词、表达组或水印实验：
{targets}
{noun_notes}

相同局部上下文只计一次证据，请变换表达前后的具体内容；不要只修改远处的序号。
名词只用于相应技术领域，同一名词组在每个句子中只使用一次；不得将训练、验证、测试等不同概念互换，不要把两种备选词并列比较。
部分名词会经过采样筛选，请适当多提供候选句子，并优先使用高权重词组。

请只输出一段连贯的正文，不要标题、项目符号、JSON、Markdown 代码块或前后说明。
内容应事实通顺、语义自洽，避免重复句式。{retry}"""


class DeepSeekCorpusGenerator:
    """Call DeepSeek's OpenAI-compatible chat completion endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.query
            or parsed.fragment
            or parsed.username
        ):
            raise ValueError("base_url must be an HTTP(S) API base URL without credentials/query")
        if not api_key.strip():
            raise ValueError("api_key must not be empty")
        if not model.strip():
            raise ValueError("model must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.model = model
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.timeout = timeout

    def generate(self, config: CorpusGenerationConfig) -> list[GeneratedSample]:
        """Generate and validate all requested samples before writing anything."""

        samples: list[GeneratedSample] = []
        for index in range(1, config.count + 1):
            samples.append(self._generate_one(config, index))
        return samples

    def _generate_one(self, config: CorpusGenerationConfig, sample_number: int) -> GeneratedSample:
        retry_note = ""
        last_error = "未返回有效文本"
        for attempt in range(1, config.max_attempts + 1):
            prompt = build_prompt(config, sample_number, retry_note)
            text = self._request(prompt, config)
            try:
                self._validate_text(text, config)
            except CorpusGenerationError as exc:
                last_error = str(exc)
                retry_note = last_error
                continue
            timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
            return GeneratedSample(
                sample_id=f"deepseek-{sample_number:04d}",
                text=text,
                topic=config.topic,
                target_groups=config.group_ids,
                target_expressions=_group_expressions(config.group_ids),
                model=self.model,
                prompt_sha256=_sha256(prompt),
                response_sha256=_sha256(text),
                generated_at=timestamp,
                attempts=attempt,
            )
        raise CorpusGenerationError(
            f"sample {sample_number} failed after {config.max_attempts} attempts: {last_error}"
        )

    def _request(self, prompt: str, config: CorpusGenerationConfig) -> str:
        return self.request_text(
            prompt, max_chars=config.max_chars,
            temperature=config.temperature, seed=config.seed,
        )

    def request_text(
        self,
        prompt: str,
        *,
        max_chars: int,
        temperature: float = 0.7,
        seed: int | None = None,
        system_prompt: str = "你是中文技术文案生成器。严格遵守用户给出的输出格式。",
    ) -> str:
        """Request prose without imposing carrier or evidence requirements."""
        if not prompt.strip() or max_chars < 1 or not 0 <= temperature <= 2:
            raise ValueError("prompt, max_chars, or temperature is invalid")
        payload: dict[str, object] = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max(256, max_chars * 2),
        }
        if seed is not None:
            payload["seed"] = seed
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read(1_048_577)
            if len(body) > 1_048_576:
                raise CorpusGenerationError("model response exceeded 1 MiB")
            envelope = json.loads(body)
            content = envelope["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise CorpusGenerationError("model response content must be a string")
            return content.strip()
        except urllib.error.HTTPError as exc:
            raise CorpusGenerationError(f"DeepSeek API returned HTTP {exc.code}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise CorpusGenerationError("could not reach the DeepSeek API") from exc
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise CorpusGenerationError("DeepSeek response did not match chat completion schema") from exc

    @staticmethod
    def _validate_text(text: str, config: CorpusGenerationConfig) -> None:
        if not text:
            raise CorpusGenerationError("model returned empty text")
        length = len(text)
        if length < config.min_chars or length > config.max_chars:
            raise CorpusGenerationError(
                f"text length {length} is outside [{config.min_chars}, {config.max_chars}]"
            )
        if len(_CJK_RE.findall(text)) < max(20, config.min_chars // 4):
            raise CorpusGenerationError("text contains too little Chinese content")
        evidence_counts = _group_evidence_counts(text)
        missing = [
            group_id for group_id in config.group_ids
            if evidence_counts.get(group_id, 0) < 1
        ]
        total_evidence = sum(evidence_counts.get(group_id, 0) for group_id in config.group_ids)
        if missing or total_evidence < config.min_evidence:
            details = []
            if missing:
                details.append("missing groups: " + ", ".join(missing))
            if total_evidence < config.min_evidence:
                details.append(f"total={total_evidence}/{config.min_evidence}")
            raise CorpusGenerationError("insufficient target evidence: " + "; ".join(details))


def write_corpus(
    samples: list[GeneratedSample],
    output_path: str | Path,
    manifest_path: str | Path,
    config: CorpusGenerationConfig,
    base_url: str,
    generator_name: str = "deepseek-chat-completions",
) -> None:
    """Write JSONL samples and a metadata manifest without exposing the API key."""

    output = Path(output_path)
    manifest = Path(manifest_path)
    if output.exists() or manifest.exists():
        raise FileExistsError("corpus or manifest output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.dumps(sample.as_dict(), ensure_ascii=False) for sample in samples]
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    manifest_data = {
        "schema_version": CORPUS_SCHEMA_VERSION,
        "lexicon_version": LEXICON_VERSION,
        "carrier_policy_version": CARRIER_POLICY_VERSION,
        "target_lexicon": [asdict(group) for group in GROUPS if group.group_id in config.group_ids],
        "generator": generator_name,
        "model": samples[0].model if samples else None,
        "base_url": base_url.rstrip("/"),
        "request": asdict(config),
        "samples": [
            {
                "id": sample.sample_id,
                "prompt_sha256": sample.prompt_sha256,
                "sha256": sample.response_sha256,
                "characters": len(sample.text),
                "attempts": sample.attempts,
            }
            for sample in samples
        ],
    }
    manifest.write_text(
        json.dumps(manifest_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
