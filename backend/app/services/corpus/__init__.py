"""Controlled corpus generation for watermark experiments."""

from .generator import (
    CorpusGenerationConfig,
    CorpusGenerationError,
    DeepSeekCorpusGenerator,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    GeneratedSample,
    build_prompt,
    write_corpus,
)

__all__ = [
    "CorpusGenerationConfig",
    "CorpusGenerationError",
    "DeepSeekCorpusGenerator",
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "GeneratedSample",
    "build_prompt",
    "write_corpus",
]
