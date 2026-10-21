"""Delete a deterministic fraction of sentences from a text."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attacks.common import AttackVariant, choose_indices, run_single_attack_cli, sentence_chunks


_FRACTIONS = (("light", 0.10), ("medium", 0.20), ("heavy", 0.35))


def _delete(text: str, fraction: float, rng: random.Random) -> tuple[str, int]:
    chunks = sentence_chunks(text)
    eligible = [index for index, chunk in enumerate(chunks) if chunk.strip("。！？!?；;\r\n \t")]
    if len(eligible) <= 1:
        return text, 0
    count = min(len(eligible) - 1, max(1, round(len(eligible) * fraction)))
    selected = set(rng.sample(eligible, count))
    return "".join(chunk for index, chunk in enumerate(chunks) if index not in selected), len(selected)


def generate_variants(text: str, seed: int = 42) -> list[AttackVariant]:
    variants = []
    for offset, (severity, fraction) in enumerate(_FRACTIONS):
        rng = random.Random(seed + offset)
        attacked, deleted = _delete(text, fraction, rng)
        variants.append(
            AttackVariant(
                attack_id=f"delete-sentences-{severity}",
                family="sentence_deletion",
                severity=severity,
                seed=seed + offset,
                text=attacked,
                operations={"fraction": fraction, "deleted_sentences": deleted},
            )
        )
    return variants


if __name__ == "__main__":
    raise SystemExit(
        run_single_attack_cli(
            argparse.ArgumentParser(description=__doc__), generate_variants
        )
    )
