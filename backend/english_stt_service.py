"""Backward-compatible wrapper preserving EnglishSTTService imports for tests."""

from multilingual_stt_service import (
    MultilingualSTTService as EnglishSTTService,
    multilingual_stt_service as english_stt_service,
    PRASADAM_ENGLISH_ACOUSTIC_PROMPT,
)

__all__ = [
    "EnglishSTTService",
    "english_stt_service",
    "PRASADAM_ENGLISH_ACOUSTIC_PROMPT",
]
