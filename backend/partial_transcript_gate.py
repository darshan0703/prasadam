"""
Lightweight PartialTranscriptGate for Incremental Qwen Prefill.

Responsibilities:
- Tracks partial transcript versions per (session_id, utterance_id).
- Identifies stable token prefixes using LocalAgreement-2 (consecutive word-prefix match),
  supporting English, Kannada (Unicode \\u0C80-\\u0CFF), and mixed speech without
  English-only stopword lists or hardcoded intent rules.
- Detects transcript revisions/corrections so stale prefills are superseded.
- Decides WHEN to trigger a read-only LLM prefill without ever interpreting
  customer intent or mutating POS state.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

_WORD_RE = re.compile(r"\S+")
_KANNADA_CHAR_RE = re.compile(r"[\u0c80-\u0cff]")


def _split_tokens(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").strip())


def _longest_common_prefix_tokens(a: List[str], b: List[str]) -> List[str]:
    limit = min(len(a), len(b))
    out: List[str] = []
    for i in range(limit):
        if a[i] == b[i]:
            out.append(a[i])
        else:
            break
    return out


def _has_meaningful_content(tokens: List[str], raw_text: str) -> bool:
    if not tokens:
        return False
    # Kannada words are agglutinative; 2+ tokens or >= 10 Kannada chars is meaningful
    if _KANNADA_CHAR_RE.search(raw_text):
        kn_chars = len(_KANNADA_CHAR_RE.findall(raw_text))
        return len(tokens) >= 2 or kn_chars >= 10
    # English / Latin: require at least 3 tokens or 12+ non-space chars to avoid "I" / "I want"
    non_space_chars = sum(len(t) for t in tokens)
    return len(tokens) >= 3 or (len(tokens) >= 2 and non_space_chars >= 10)


@dataclass
class UtteranceGateState:
    session_id: str
    utterance_id: str
    latest_version: int = 0
    last_tokens: List[str] = field(default_factory=list)
    stable_tokens: List[str] = field(default_factory=list)
    last_prefilled_tokens: List[str] = field(default_factory=list)
    last_prefilled_version: int = 0
    last_prefilled_user_content: Optional[str] = None
    finalized: bool = False
    updated_at: float = field(default_factory=time.time)


@dataclass
class GateDecision:
    should_prefill: bool
    reason: str
    transcript_version: int
    stable_prefix: str
    revision_detected: bool = False


class PartialTranscriptGate:
    """Thread-safe, bounded gate deciding when to run read-only LLM prefill."""

    def __init__(self, max_utterances: int = 256) -> None:
        self._lock = threading.Lock()
        self._states: OrderedDict[Tuple[str, str], UtteranceGateState] = OrderedDict()
        self._max_utterances = max_utterances

    def _get_or_create(self, session_id: str, utterance_id: str) -> UtteranceGateState:
        key = (session_id, utterance_id)
        st = self._states.get(key)
        if st is None:
            st = UtteranceGateState(session_id=session_id, utterance_id=utterance_id)
            self._states[key] = st
            while len(self._states) > self._max_utterances:
                self._states.popitem(last=False)
        else:
            self._states.move_to_end(key)
        return st

    def evaluate(
        self,
        *,
        session_id: str,
        utterance_id: str,
        transcript: str,
        transcript_version: Optional[int] = None,
        avg_logprob: Optional[float] = None,
        no_speech_prob: Optional[float] = None,
    ) -> GateDecision:
        text = (transcript or "").strip()
        tokens = _split_tokens(text)

        with self._lock:
            st = self._get_or_create(session_id, utterance_id)
            if st.finalized:
                return GateDecision(
                    should_prefill=False,
                    reason="utterance_already_finalized",
                    transcript_version=st.latest_version,
                    stable_prefix=" ".join(st.stable_tokens),
                )

            ver = int(transcript_version) if transcript_version is not None else (st.latest_version + 1)
            if ver < st.latest_version:
                return GateDecision(
                    should_prefill=False,
                    reason="stale_version",
                    transcript_version=ver,
                    stable_prefix=" ".join(st.stable_tokens),
                )
            st.latest_version = ver
            st.updated_at = time.time()

            if no_speech_prob is not None and no_speech_prob >= 0.78:
                st.last_tokens = tokens
                return GateDecision(
                    should_prefill=False,
                    reason="high_no_speech_prob",
                    transcript_version=ver,
                    stable_prefix=" ".join(st.stable_tokens),
                )
            if avg_logprob is not None and avg_logprob < -1.25:
                st.last_tokens = tokens
                return GateDecision(
                    should_prefill=False,
                    reason="low_transcript_confidence",
                    transcript_version=ver,
                    stable_prefix=" ".join(st.stable_tokens),
                )

            if not _has_meaningful_content(tokens, text):
                st.last_tokens = tokens
                return GateDecision(
                    should_prefill=False,
                    reason="insufficient_content",
                    transcript_version=ver,
                    stable_prefix=" ".join(st.stable_tokens),
                )

            # LocalAgreement-2: stable prefix = longest common token prefix between consecutive updates
            if st.last_tokens:
                agreed = _longest_common_prefix_tokens(st.last_tokens, tokens)
            else:
                # First meaningful partial: hold back the final token as potentially unstable
                agreed = tokens[:-1] if len(tokens) >= 4 else []

            st.last_tokens = tokens
            revision_detected = bool(
                st.last_prefilled_tokens
                and (
                    len(agreed) < len(st.last_prefilled_tokens)
                    or agreed != st.last_prefilled_tokens[: len(agreed)]
                )
            )

            if not agreed or not _has_meaningful_content(agreed, " ".join(agreed)):
                return GateDecision(
                    should_prefill=False,
                    reason="awaiting_stable_prefix",
                    transcript_version=ver,
                    stable_prefix="",
                    revision_detected=revision_detected,
                )

            st.stable_tokens = agreed
            stable_str = " ".join(agreed)

            # Avoid re-sending identical or tiny +1-token updates unless a revision occurred
            if agreed == st.last_prefilled_tokens:
                return GateDecision(
                    should_prefill=False,
                    reason="prefix_unchanged",
                    transcript_version=ver,
                    stable_prefix=stable_str,
                )

            growth = len(agreed) - len(st.last_prefilled_tokens)
            if not revision_detected and st.last_prefilled_tokens and growth < 2:
                return GateDecision(
                    should_prefill=False,
                    reason="insufficient_prefix_growth",
                    transcript_version=ver,
                    stable_prefix=stable_str,
                )

            st.last_prefilled_tokens = list(agreed)
            st.last_prefilled_version = ver
            return GateDecision(
                should_prefill=True,
                reason="stable_prefix_ready" if not revision_detected else "revised_prefix_ready",
                transcript_version=ver,
                stable_prefix=stable_str,
                revision_detected=revision_detected,
            )

    def record_prefilled_prompt(self, session_id: str, utterance_id: str, user_content: str) -> None:
        with self._lock:
            st = self._states.get((session_id, utterance_id))
            if st is not None:
                st.last_prefilled_user_content = user_content

    def compute_prompt_parity(
        self,
        session_id: str,
        final_user_content: str,
        utterance_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Compares the last prefilled user prompt against the final user prompt for exact divergence."""
        with self._lock:
            st: Optional[UtteranceGateState] = None
            if utterance_id:
                st = self._states.get((session_id, utterance_id))
            else:
                for (sid, _), cand in reversed(list(self._states.items())):
                    if sid == session_id and cand.last_prefilled_user_content is not None:
                        st = cand
                        break
            if st is None or st.last_prefilled_user_content is None:
                return None
            pre = st.last_prefilled_user_content
            st.last_prefilled_user_content = None

        limit = min(len(pre), len(final_user_content))
        div_idx = limit
        for i in range(limit):
            if pre[i] != final_user_content[i]:
                div_idx = i
                break
        if div_idx == len(pre) == len(final_user_content):
            kind = "exact_match"
        elif div_idx == len(pre):
            kind = "transcript_extended"
        else:
            pre_ctx = pre[max(0, div_idx - 40):div_idx + 40]
            fin_ctx = final_user_content[max(0, div_idx - 40):div_idx + 40]
            kind = f"diverged_at_char_{div_idx}"
            return {
                "kind": kind,
                "shared_chars": div_idx,
                "prefill_chars": len(pre),
                "final_chars": len(final_user_content),
                "prefill_snippet": pre_ctx,
                "final_snippet": fin_ctx,
            }
        return {
            "kind": kind,
            "shared_chars": div_idx,
            "prefill_chars": len(pre),
            "final_chars": len(final_user_content),
        }

    def mark_final(self, session_id: str, utterance_id: Optional[str]) -> Optional[UtteranceGateState]:
        if not utterance_id:
            return None
        with self._lock:
            st = self._states.get((session_id, utterance_id))
            if st is not None:
                st.finalized = True
                st.updated_at = time.time()
            return st

    def is_superseded(self, session_id: str, utterance_id: Optional[str], version: int) -> bool:
        if not utterance_id:
            return False
        with self._lock:
            st = self._states.get((session_id, utterance_id))
            if st is None:
                return False
            return st.finalized or version < st.latest_version

    def clear(self, session_id: str, utterance_id: Optional[str] = None) -> None:
        with self._lock:
            if utterance_id is not None:
                self._states.pop((session_id, utterance_id), None)
            else:
                for k in [k for k in self._states if k[0] == session_id]:
                    self._states.pop(k, None)


partial_transcript_gate = PartialTranscriptGate()
