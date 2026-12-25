"""Deterministic tokenizer for natural language, technical terms, acronyms, and financial text."""

from __future__ import annotations

import re
import unicodedata

# Matches compound identifiers (e.g. GPT-3, NFHS-5, SEC_10Q, 2024-25, $1.5M, 12.5%) and words.
_COMPOUND_RE = re.compile(r"[^\W_]+(?:[-_./][^\W_]+)*%?")
_ALNUM_PART_RE = re.compile(r"[^\W_]+")


def _stem(word: str) -> str:
    """Lightweight deterministic English stemmer preserving short tokens and acronyms."""
    if len(word) <= 3 or word.isdigit():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4 and word[-3] in "sxyzc":
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]
    return word


def tokenize_lexical(text: str) -> list[str]:
    """Deterministically tokenize text for BM25 while preserving identifiers, acronyms, and stems."""
    if not text or not text.strip():
        return []
    normalized = unicodedata.normalize("NFKC", text).lower()
    # Rejoin the printed hyphen when a line wraps; canonical citations retain
    # the source whitespace and original offsets.
    normalized = re.sub(r"(?<=[a-z0-9]-)\n(?=[a-z0-9])", "", normalized)
    tokens: list[str] = []
    for match in _COMPOUND_RE.findall(normalized):
        if not match:
            continue
        tokens.append(match)
        stripped = match.rstrip("%")
        if stripped and stripped != match:
            tokens.append(stripped)
        if any(sep in stripped for sep in ("-", "_", ".", "/")):
            joined = re.sub(r"[-_./]+", "", stripped)
            if joined and joined != match:
                tokens.append(joined)
            for part in _ALNUM_PART_RE.findall(stripped):
                if part and part != match:
                    tokens.append(part)
                    stem = _stem(part)
                    if stem != part:
                        tokens.append(stem)
        else:
            stem = _stem(stripped)
            if stem != stripped:
                tokens.append(stem)
    return tokens
