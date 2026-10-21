"""Change whitespace, line breaks, and punctuation presentation."""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attacks.common import AttackVariant, run_single_attack_cli, sentence_chunks


def generate_variants(text: str, seed: int = 42) -> list[AttackVariant]:
    del seed  # Layout attacks are deterministic by design.
    collapsed = re.sub(r"\s+", " ", text).strip()
    each_line = "\n".join(chunk.strip() for chunk in sentence_chunks(text) if chunk.strip())
    noisy_spaces = re.sub(r"([，。！？；：、])", r" \1 ", text)
    noisy_spaces = re.sub(r"[ \t]+", " ", noisy_spaces)
    return [
        AttackVariant(
            "layout-collapse", "layout", "light", 0, collapsed,
            {"operation": "collapse_whitespace"},
        ),
        AttackVariant(
            "layout-each-sentence-line", "layout", "medium", 0, each_line,
            {"operation": "one_sentence_per_line"},
        ),
        AttackVariant(
            "layout-punctuation-spaces", "layout", "heavy", 0, noisy_spaces,
            {"operation": "add_spaces_around_punctuation"},
        ),
        AttackVariant(
            "layout-hard-wrap", "layout", "heavy", 0,
            "\n".join(textwrap.wrap(collapsed, width=40, replace_whitespace=False,
                                   drop_whitespace=False)),
            {"operation": "hard_wrap_inside_sentences", "width": 40},
        ),
    ]


if __name__ == "__main__":
    raise SystemExit(
        run_single_attack_cli(argparse.ArgumentParser(description=__doc__), generate_variants)
    )
