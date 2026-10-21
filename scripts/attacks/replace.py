"""Replace a controlled fraction of known interchangeable expressions."""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))
from app.services.watermark.lexicon import WORD_TO_GROUP  # noqa: E402

from attacks.common import AttackVariant, choose_indices, run_single_attack_cli  # noqa: E402


_PATTERN = re.compile("|".join(re.escape(word) for word in sorted(WORD_TO_GROUP, key=len, reverse=True)))
_FRACTIONS = (("light", 0.10), ("medium", 0.30), ("heavy", 0.60))
_GENERAL_PAIRS = {
    "文件": "文档", "接收者": "接收方", "发送者": "发送方", "攻击者": "攻击方",
    "服务器": "服务端", "能够": "可以", "过程": "流程", "检查": "核查",
    "重要": "关键", "首先": "先", "最终": "最后", "如果": "假如",
}
_GENERAL_PATTERN = re.compile("|".join(sorted(_GENERAL_PAIRS, key=len, reverse=True)))


def _replace(text: str, fraction: float, rng: random.Random) -> tuple[str, int]:
    matches = list(_PATTERN.finditer(text))
    selected = set(choose_indices(len(matches), fraction, rng))
    pieces: list[str] = []
    cursor = 0
    changed = 0
    for index, match in enumerate(matches):
        pieces.append(text[cursor:match.start()])
        source = match.group()
        if index in selected:
            target = WORD_TO_GROUP[source].alternatives[1]
            if source == target:
                target = WORD_TO_GROUP[source].alternatives[0]
            pieces.append(target)
            changed += int(target != source)
        else:
            pieces.append(source)
        cursor = match.end()
    pieces.append(text[cursor:])
    return "".join(pieces), changed


def generate_variants(text: str, seed: int = 42) -> list[AttackVariant]:
    variants = []
    for offset, (severity, fraction) in enumerate(_FRACTIONS):
        rng = random.Random(seed + offset)
        attacked, changed = _replace(text, fraction, rng)
        variants.append(
            AttackVariant(
                attack_id=f"replace-{severity}",
                family="replacement",
                severity=severity,
                seed=seed + offset,
                text=attacked,
                operations={"fraction": fraction, "replaced_occurrences": changed,
                            "eligible_occurrences": len(list(_PATTERN.finditer(text))),
                            "dictionary": "public watermark alternatives; no key or targets used"},
            )
        )
        matches = list(_GENERAL_PATTERN.finditer(text))
        selected = set(choose_indices(len(matches), fraction, random.Random(seed + offset)))
        index = -1

        def substitute(match: re.Match) -> str:
            nonlocal index
            index += 1
            return _GENERAL_PAIRS[match.group()] if index in selected else match.group()

        general = _GENERAL_PATTERN.sub(substitute, text)
        variants.append(AttackVariant(
            f"replace-general-{severity}", "replacement", severity, seed + offset, general,
            {"fraction": fraction, "replaced_occurrences": len(selected),
             "eligible_occurrences": len(matches), "dictionary": "general-context-substitutions-v1"},
        ))
    return variants


if __name__ == "__main__":
    raise SystemExit(
        run_single_attack_cli(
            argparse.ArgumentParser(description=__doc__), generate_variants
        )
    )
