"""
TheAtom Prasadam — Unicode Script Detection Utility (TTS / Script Hygiene Only).

Legacy phrase, colloquial lexicon, and phonetic normalization tables have been retired.
Natural language understanding across English, Kannada, Kanglish, and mixed speech
is handled natively by the unified LLM tool-calling cashier engine.
"""

import re
from typing import Optional


def has_kannada_script(text: Optional[str]) -> bool:
    """Returns True strictly when text contains native Kannada Unicode characters (\\u0C80-\\u0CFF)."""
    return bool(re.search(r"[\u0C80-\u0CFF]", text or ""))


def is_kannada_input(text: Optional[str]) -> bool:
    """Backward-compatible Unicode script predicate (phrase/phonetic NLU rules retired)."""
    return has_kannada_script(text)
