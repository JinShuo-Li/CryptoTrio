"""Insert neutral sentences to test additions and context shifts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attacks.common import AttackVariant, run_single_attack_cli, sentence_chunks


_SENTENCES = (
    "读者还需要结合具体场景理解这一步。",
    "实际系统会根据风险和成本决定具体方案。",
    "这个例子只用于说明基本思路，不能代替完整的安全评估。",
)


def generate_variants(text: str, seed: int = 42) -> list[AttackVariant]:
    del seed
    chunks = sentence_chunks(text)
    variants = []
    for severity, step in (("light", 4), ("medium", 2), ("heavy", 1)):
        output: list[str] = []
        inserted = 0
        for index, chunk in enumerate(chunks):
            output.append(chunk)
            if (index + 1) % step == 0:
                output.append(_SENTENCES[inserted % len(_SENTENCES)])
                inserted += 1
        variants.append(
            AttackVariant(
                f"insert-neutral-{severity}", "sentence_insertion", severity, 0,
                "".join(output), {"inserted_sentences": inserted},
            )
        )
    return variants


if __name__ == "__main__":
    raise SystemExit(
        run_single_attack_cli(argparse.ArgumentParser(description=__doc__), generate_variants)
    )
