"""
Privacy, Consent, Secret-Stripping, and PII Redaction Boundary for PRASADAM Interaction Archive.

Design principles:
- Never collect or export customer names, phone numbers, emails, payment card details,
  passwords, API keys, database URLs, access tokens, or hidden chain-of-thought.
- Operational POS processing continues uninterrupted even when recording/consent is disabled.
- Export-time PII redaction runs on customer utterances and payloads before any dataset
  example is eligible for SFT/eval/preference export.
- Retention is configurable; final legal retention/notice policy requires review against
  applicable Indian law (e.g., DPDP Act, 2023) and commencement dates.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

_SECRET_KEYS = frozenset({
    "api_key",
    "apikey",
    "authorization",
    "auth_token",
    "access_token",
    "refresh_token",
    "password",
    "secret",
    "database_url",
    "dsn",
    "pgpassword",
    "private_key",
    "bearer",
    "picovoiceaccesskey",
    "accesskey",
    "audiobuffer",
    "audio_bytes",
})

_COT_KEYS = frozenset({
    "reasoning",
    "reasoning_content",
    "thinking",
    "thought",
    "internal_reasoning",
})

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,}|gsk_[A-Za-z0-9]{16,})\b")
_DB_URL_RE = re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^\s'\"<>]+")

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_UPI_RE = re.compile(r"\b[A-Za-z0-9._\-]{2,}@(?:okaxis|okhdfcbank|okicici|oksbi|ybl|ibl|axl|paytm|upi|apl)\b", re.IGNORECASE)
_CARD_RE = re.compile(r"\b(?:\d[ \-]?){13,19}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\-\s]?|0)?[6-9]\d{9}(?!\d)")


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_interaction_recording_enabled() -> bool:
    """Returns whether canonical interaction archive recording is enabled."""
    return _parse_bool_env("PRASADAM_INTERACTION_RECORDING_ENABLED", True)


def is_recording_consent_required() -> bool:
    """Returns whether explicit consent is required before recording customer text."""
    return _parse_bool_env("PRASADAM_RECORDING_CONSENT_REQUIRED", False)


def resolve_consent_status(
    *,
    explicit_consent: Optional[bool] = None,
    header_value: Optional[str] = None,
    is_test_mode: bool = False,
) -> Tuple[bool, str]:
    """
    Determines `(recording_eligible, consent_status)` without blocking POS operations.
    Never claims legal compliance; simply enforces configured technical gating.
    """
    if not is_interaction_recording_enabled():
        return False, "disabled"

    if header_value is not None and header_value.strip():
        hv = header_value.strip().lower()
        if hv in {"0", "false", "no", "off", "opted_out", "deny", "denied"}:
            return False, "opted_out"
        if hv in {"1", "true", "yes", "on", "granted", "eligible"}:
            return (True, "test_mode" if is_test_mode else "eligible")

    if explicit_consent is False:
        return False, "opted_out"
    if explicit_consent is True:
        return (True, "test_mode" if is_test_mode else "eligible")

    if is_recording_consent_required():
        return False, "opted_out"

    return (True, "test_mode" if is_test_mode else "eligible")


def get_archive_retention_days() -> Optional[int]:
    """Returns configured retention days if set, else None (unconfigured)."""
    raw = (os.getenv("PRASADAM_ARCHIVE_RETENTION_DAYS") or "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def strip_hidden_cot(text: Optional[str]) -> str:
    """Removes <think>...</think> blocks so hidden chain-of-thought is never persisted."""
    if not text:
        return ""
    return _THINK_TAG_RE.sub("", text).strip()


def sanitize_secrets_text(text: Optional[str]) -> str:
    """Strips API keys, Bearer tokens, DB URLs, and hidden CoT from text."""
    if not text:
        return ""
    cleaned = strip_hidden_cot(str(text))
    cleaned = _BEARER_RE.sub("Bearer [REDACTED_TOKEN]", cleaned)
    cleaned = _API_KEY_RE.sub("[REDACTED_KEY]", cleaned)
    cleaned = _DB_URL_RE.sub("[REDACTED_DB_URL]", cleaned)
    return cleaned


def redact_pii_text(text: Optional[str]) -> Tuple[str, List[str]]:
    """
    Redacts personal/payment identifiers from customer text before export.
    Returns `(redacted_text, list_of_redaction_categories)`.
    """
    if not text:
        return "", []
    out = sanitize_secrets_text(text)
    cats: List[str] = []

    if _EMAIL_RE.search(out):
        out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
        cats.append("email")
    if _UPI_RE.search(out):
        out = _UPI_RE.sub("[REDACTED_UPI]", out)
        cats.append("upi")
    if _CARD_RE.search(out):
        out = _CARD_RE.sub("[REDACTED_CARD]", out)
        cats.append("card")
    if _PHONE_RE.search(out):
        out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
        cats.append("phone")

    return out, cats


def sanitize_for_storage(obj: Any, *, redact_pii: bool = False) -> Any:
    """
    Recursively sanitizes dicts/lists/strings for archive storage:
    - Drops hidden chain-of-thought keys (`reasoning_content`, `reasoning`, `thinking`, `thought`)
    - Redacts secret keys (`api_key`, `token`, `password`, `dsn`, etc.)
    - Strips `<think>` blocks, Bearer tokens, API keys, DB URLs
    - Optionally redacts PII (`redact_pii=True` at export boundary)
    """
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        if redact_pii:
            txt, _ = redact_pii_text(obj)
            return txt
        return sanitize_secrets_text(obj)
    if isinstance(obj, list):
        return [sanitize_for_storage(v, redact_pii=redact_pii) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_for_storage(v, redact_pii=redact_pii) for v in obj]
    if isinstance(obj, dict):
        clean: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in _COT_KEYS:
                continue
            if kl in _SECRET_KEYS:
                clean[str(k)] = "[REDACTED]"
                continue
            clean[str(k)] = sanitize_for_storage(v, redact_pii=redact_pii)
        return clean
    return sanitize_secrets_text(str(obj))
