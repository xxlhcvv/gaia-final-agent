"""Normalise a raw agent answer into the exact string the GAIA scorer expects."""

from __future__ import annotations

import re

_PREFIXES = (
    "final answer:",
    "final answer is",
    "the final answer is",
    "the answer is",
    "answer:",
    "answer is",
)

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_PURE_NUMBER = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_NUMBER_WITH_UNIT = re.compile(r"^(-?\d[\d,]*\.?\d*)\s*([A-Za-z°%µ/²³]+\.?)$")
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")
_MARKERS = ("final answer:", "final answer is", "the answer is")


def _strip_prefix(text: str) -> str:
    lowered = text.lower()
    for prefix in _PREFIXES:
        if lowered.startswith(prefix):
            return text[len(prefix):].lstrip(" :-")
    return text


def _keep_after_marker(text: str) -> tuple[str, bool]:
    """When the model rambles and never calls final_answer, keep only the part after its marker."""
    lowered = text.lower()
    best = -1
    marker_len = 0
    for marker in _MARKERS:
        pos = lowered.rfind(marker)
        if pos > best:
            best, marker_len = pos, len(marker)
    if best == -1:
        return text, False
    return text[best + marker_len:].lstrip(" :-*"), True


def _to_single_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) <= 1:
        return lines[0] if lines else ""
    return ", ".join(_BULLET.sub("", line) for line in lines)


def sanitize_answer(raw: object) -> str:
    if raw is None:
        return ""
    if isinstance(raw, (int, float)):
        return str(raw)
    text = str(raw).strip()
    text = _FENCE.sub("", text).strip()
    text = text.replace("**", "").strip()
    text = _strip_prefix(text)
    text, had_marker = _keep_after_marker(text)
    if had_marker:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = lines[0] if lines else ""
    else:
        text = _to_single_line(text)
    text = text.strip().strip("\"'`“”‘’").strip()
    text = re.sub(r"\s+", " ", text)

    if _PURE_NUMBER.match(text):
        return text.replace(",", "")

    match = _NUMBER_WITH_UNIT.match(text)
    if match:
        return match.group(1).replace(',', '').rstrip('.')

    if ' ' not in text and text.endswith('.'):
        text = text.rstrip('.')
    return text
