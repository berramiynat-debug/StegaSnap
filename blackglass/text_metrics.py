"""Shared text normalisation and character error rate (owner: Çağlar; used by E2 and E3).

Normalisation policy (proposed at G0, Çağlar A3 / Berra E3): Unicode NFC, case-sensitive,
whitespace runs collapsed to one space and trimmed, punctuation kept.

CER = (substitutions + deletions + insertions) / number of reference characters, after
normalisation. It can exceed 1. An empty (normalised) reference is invalid and raises
``ValueError``; callers exclude such lines with a reason. A successful but empty OCR output gives
CER 1.0 for any non-empty reference. An OCR *failure* has no CER (callers report it as unavailable).
"""

from __future__ import annotations

import unicodedata

NORMALIZATION_POLICY = "NFC; case-sensitive; whitespace collapsed and trimmed; punctuation kept"


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance with unit costs (substitution, deletion, insertion)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def cer(reference: str, hypothesis: str) -> tuple[float, int, int]:
    """Return ``(cer, edits, reference_chars)`` on normalised text."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        raise ValueError("CER is undefined for an empty reference")
    edits = edit_distance(ref, hyp)
    return edits / len(ref), edits, len(ref)


def tokens(text: str) -> list[str]:
    """Whitespace-delimited tokens of the normalised text (for E3's token-match rule)."""
    return normalize_text(text).split(" ") if normalize_text(text) else []
