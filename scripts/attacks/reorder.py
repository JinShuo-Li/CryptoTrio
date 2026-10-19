"""Reorder sentences inside paragraphs while preserving sentence text."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attacks.common import AttackVariant, paragraph_chunks, run_single_attack_cli, sentence_chunks


def _reorder(text: str, fraction: float, seed: int) -> tuple[str, int]:
    rng = random.Random(seed)
    paragraphs = paragraph_chunks(text)
    changed = 0
    output: list[str] = []
    for part in paragraphs:
        if part.startswith("\n") or len(sentence_chunks(part)) < 3:
            output.append(part)
            continue
        chunks = sentence_chunks(part)
        count = max(2, round(len(chunks) * fraction))
        count = min(len(chunks), count)
        selected = sorted(rng.sample(range(len(chunks)), count))
        shuffled = selected[:]
        rng.shuffle(shuffled)
        if shuffled == selected:
            shuffled = shuffled[1:] + shuffled[:1]
        if shuffled != selected:
            changed += 1
        mapping = {old: chunks[new] for old, new in zip(selected, shuffled)}
        output.append("".join(mapping.get(index, chunk) for index, chunk in enumerate(chunks)))
    return "".join(output), changed


def generate_variants(text: str, seed: int = 42) -> list[AttackVariant]:
    variants = []
    for offset, (severity, fraction) in enumerate((("light", 0.35), ("medium", 0.60), ("heavy", 1.0))):
        attacked, paragraphs = _reorder(text, fraction, seed + offset)
        variants.append(
            AttackVariant(
                f"reorder-{severity}", "sentence_reorder", severity, seed + offset,
                attacked, {"fraction": fraction, "reordered_paragraphs": paragraphs},
            )
        )
    return variants


if __name__ == "__main__":
    raise SystemExit(
        run_single_attack_cli(argparse.ArgumentParser(description=__doc__), generate_variants)
    )
