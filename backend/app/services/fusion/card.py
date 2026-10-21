"""Dependency-free passport card renderer with optional ANSI colour."""

import os
import re
import sys
import unicodedata

ANSI = re.compile(r"\x1b\[[0-9;]*m")
WIDTH = 64

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
RED = "\x1b[31m"
CYAN = "\x1b[36m"
GREY = "\x1b[90m"

STATUS = {
    "positive": ("[+]", "positive", GREEN),
    "negative": ("[x]", "negative", RED),
    "uncalibrated": ("[?]", "uncalibrated signal", YELLOW),
    "insufficient": ("[-]", "insufficient evidence", GREY),
    "not_evaluated": ("[ ]", "not evaluated", GREY),
}

GRADE_COLOR = {"A": GREEN, "B": CYAN, "C": YELLOW, "D": RED}


def display_width(value: str) -> int:
    value = ANSI.sub("", value)
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in value)


def _clip(value: str, width: int) -> str:
    if display_width(value) <= width:
        return value
    result, used = [], 0
    for char in value:
        step = 2 if unicodedata.east_asian_width(char) in "WF" else 1
        if used + step > width - 1:
            break
        result.append(char)
        used += step
    return "".join(result) + "…"


def _color(value: str, code: str, enabled: bool) -> str:
    return f"{code}{value}{RESET}" if enabled else value


def _row(label: str, value: str, enabled: bool, code: str | None = None) -> str:
    content = f"{label:<10} {value}" if label else value
    content = _clip(content, WIDTH)
    if code is not None:
        content = _color(content, code, enabled)
    padding = " " * max(0, WIDTH - display_width(content))
    return f"│ {content}{padding} │"


def _rule(left: str = "├", right: str = "┤") -> str:
    return left + "─" * (WIDTH + 2) + right


def _layer_rows(layer: dict | None, title: str, enabled: bool) -> list[str]:
    if layer is None:
        return [_row(title, "not evaluated", enabled, GREY)]
    marker, label, color = STATUS.get(layer.get("status"), ("[?]", "unknown", YELLOW))
    rows = [_row(title, f"{marker} {label}", enabled, color)]
    rows.append(_row("  profile", layer.get("profile") or "-", enabled))
    if layer.get("score") is not None:
        if layer.get("threshold") is not None:
            value = f"{layer['score']:.4f} > {layer['threshold']:.4f}"
        else:
            value = f"{layer['score']:.4f} (no threshold)"
        rows.append(_row("  score", value, enabled))
    rows.append(_row("  evidence", f"{layer.get('evidence', 0)} effective carriers", enabled))
    detail = layer.get("detail") or {}
    if detail.get("p_value") is not None:
        rows.append(_row("  p-value", f"{detail['p_value']:.3g} (analytical)", enabled))
    if detail.get("channels"):
        supported = sum(1 for item in detail["channels"].values()
                        if item.get("verdict") == "watermark_supported")
        rows.append(_row("  channels", f"{supported}/{len(detail['channels'])} supported", enabled))
    return rows


def render_card(passport: dict, verification: dict | None = None,
                use_color: bool | None = None) -> str:
    """Render a report or passport as a terminal card."""
    if use_color is None:
        use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    report = passport.get("report") or passport
    fusion = report.get("fusion") or {}
    verdict = fusion.get("verdict", passport.get("verdict", "unknown"))
    grade = fusion.get("grade", passport.get("grade", "?"))
    verdict_label = verdict.replace("_", " ").upper()
    grade_code = GRADE_COLOR.get(grade, YELLOW)
    rows = [
        "╭" + "─" * (WIDTH + 2) + "╮",
        _row("", _color("CryptoTrio · Dual-Layer Watermark Passport", BOLD, use_color), use_color),
        _rule(),
        _row("Verdict", verdict_label, use_color, grade_code),
        _row("Grade", f"{grade} · {fusion.get('grade_meaning', 'evidence label')}", use_color, grade_code),
        _row("Policy", fusion.get("policy", "-"), use_color),
        _row("Body", f"SM3 {str(report.get('text_sm3', '-'))[:16]}… · {report.get('characters', 0)} chars", use_color),
        _rule(),
        *_layer_rows(report.get("generation"), "Generation", use_color),
        _rule(),
        *_layer_rows(report.get("lexical"), "Lexical", use_color),
        _rule(),
    ]
    proof = passport.get("proof")
    if proof is not None:
        rows.append(_row("Signature", "SM2-with-SM3 signed proof", use_color, CYAN))
        if verification is not None:
            ok = verification.get("passport_valid")
            rows.append(_row("Integrity", verification.get("integrity", "unverified"),
                             use_color, GREEN if ok else RED))
            rows.append(_row("Evidence", "digest matches" if verification.get("evidence_matches")
                             else "digest mismatch", use_color,
                             GREEN if verification.get("evidence_matches") else RED))
            rows.append(_row("Record", str(verification.get("record_id") or "-"), use_color))
    else:
        rows.append(_row("Signature", "unsigned evidence report", use_color, GREY))
    rows.append("╰" + "─" * (WIDTH + 2) + "╯")
    rows.append(_color("  Grades are evidence labels, not calibrated probabilities.", DIM, use_color))
    return "\n".join(rows)
