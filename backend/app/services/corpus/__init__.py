"""Controlled corpus generation for watermark experiments."""

from .generator import (
    CorpusGenerationConfig,
    CorpusGenerationError,
    DeepSeekCorpusGenerator,
    GeneratedSample,
    build_prompt,
    write_corpus,
)

__all__ = [
    "CorpusGenerationConfig",
    "CorpusGenerationError",
    "DeepSeekCorpusGenerator",
    "GeneratedSample",
    "build_prompt",
    "write_corpus",
]
