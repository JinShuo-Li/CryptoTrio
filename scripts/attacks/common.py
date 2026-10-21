"""Shared data structures and CLI helpers for deterministic text attacks."""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable


@dataclass(frozen=True)
class AttackVariant:
    attack_id: str
    family: str
    severity: str
    seed: int
    text: str
    operations: dict[str, object]


def sentence_chunks(text: str) -> list[str]:
    """Split text while retaining punctuation and line breaks in each chunk."""
    return re.findall(r"[^。！？!?；;\r\n]*[。！？!?；;\r\n]+|[^。！？!?；;\r\n]+$", text)


def paragraph_chunks(text: str) -> list[str]:
    return re.split(r"(\n[ \t]*\n)", text)


def choose_indices(length: int, fraction: float, rng: random.Random) -> list[int]:
    if length == 0 or fraction <= 0:
        return []
    count = max(1, min(length, round(length * fraction)))
    return sorted(rng.sample(range(length), count))


def write_variants(
    variants: Iterable[AttackVariant], output: Path, source: str, source_path: Path
) -> None:
    variants = list(variants)
    output.mkdir(parents=True, exist_ok=False)
    (output / "source.txt").write_text(source, encoding="utf-8")
    with (output / "variants.jsonl").open("w", encoding="utf-8") as handle:
        for variant in variants:
            row = asdict(variant)
            row["source_chars"] = len(source)
            row["variant_chars"] = len(variant.text)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            (output / f"{variant.attack_id}.txt").write_text(
                variant.text, encoding="utf-8"
            )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "watermark-attack-v1",
                "source": str(source_path),
                "family": variants[0].family if variants else None,
                "variant_count": len(variants),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_single_attack_cli(
    parser: argparse.ArgumentParser,
    generate: Callable[[str, int], list[AttackVariant]],
    argv: list[str] | None = None,
) -> int:
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 source text")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    source = args.input.read_text(encoding="utf-8")
    variants = generate(source, args.seed)
    write_variants(variants, args.output_dir, source, args.input)
    print(f"已生成 {len(variants)} 个变体：{args.output_dir}")
    return 0
