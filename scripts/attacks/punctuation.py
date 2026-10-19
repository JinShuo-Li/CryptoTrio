"""Change punctuation independently of whitespace or lexical substitutions."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attacks.common import AttackVariant, choose_indices, run_single_attack_cli  # noqa: E402


def generate_variants(text: str, seed: int = 42) -> list[AttackVariant]:
    ascii_map = str.maketrans({"，": ",", "：": ":", "；": ";", "！": "!", "？": "?",
                               "（": "(", "）": ")"})
    variants = [AttackVariant(
        "punctuation-ascii", "punctuation", "light", 0, text.translate(ascii_map),
        {"operation": "chinese_to_ascii_punctuation"},
    )]
    positions = [index for index, char in enumerate(text) if char in "，、：,:"]
    for offset, (severity, fraction) in enumerate((("medium", 0.30), ("heavy", 0.60))):
        selected = {positions[index] for index in choose_indices(
            len(positions), fraction, random.Random(seed + offset)
        )}
        attacked = "".join(char for index, char in enumerate(text) if index not in selected)
        variants.append(AttackVariant(
            f"punctuation-delete-{severity}", "punctuation", severity, seed + offset,
            attacked, {"fraction": fraction, "removed_punctuation": len(selected)},
        ))
    return variants


if __name__ == "__main__":
    raise SystemExit(run_single_attack_cli(
        argparse.ArgumentParser(description=__doc__), generate_variants
    ))
