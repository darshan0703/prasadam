"""Shared stateless text and Kannada-script helpers for conversation and speech modules."""

import re
from typing import List, Optional

_KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\n+")


def has_kannada_script(text: Optional[str]) -> bool:
    """Returns True when text contains native Kannada Unicode characters (\\u0C80-\\u0CFF)."""
    return bool(_KANNADA_RE.search(text or ""))


def clean_text_for_kannada(text: str) -> str:
    """Normalizes INR currency markers and strips markdown formatting for Kannada speech synthesis."""
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"₹\s*(\d+(?:\.\d+)?)", r"\1 ರೂಪಾಯಿ", cleaned)
    cleaned = re.sub(r"(?:Rs\.?|INR)\s*(\d+(?:\.\d+)?)", r"\1 ರೂಪಾಯಿ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"₹", " ರೂಪಾಯಿ", cleaned)
    cleaned = re.sub(r"[*_~`#\[\](){}\"\<\>]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_speech_clauses(
    text: str,
    *,
    min_clause_chars: int = 12,
    tail_merge_chars: int = 12,
) -> List[str]:
    """Splits multi-sentence replies into ordered natural spoken clauses for chunked TTS."""
    raw = (text or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(raw) if p and p.strip()]
    if len(parts) <= 1:
        return [raw]
    merged: List[str] = []
    buf = ""
    for part in parts:
        if not buf:
            buf = part
        elif len(buf) < min_clause_chars:
            buf = f"{buf} {part}"
        else:
            merged.append(buf)
            buf = part
    if buf:
        if merged and len(buf) < tail_merge_chars:
            merged[-1] = f"{merged[-1]} {buf}"
        else:
            merged.append(buf)
    return merged or [raw]
