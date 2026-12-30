"""
Targeted tests for Phase 1 Incremental Qwen Prefill:
  - PartialTranscriptGate (English, Kannada, revisions, negations, confidence, staleness)
  - ModelAdapter.prefill_with_tools (max_tokens=0, cache_prompt=True, zero tool execution)
  - PrasadamConversationEngine.prefill_partial_turn (POS/cart/memory isolation)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent))

import api as api_module  # noqa: E402
from partial_transcript_gate import PartialTranscriptGate  # noqa: E402


def test_gate_english_fragments_stability_and_negation():
    gate = PartialTranscriptGate()
    d1 = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I", transcript_version=1)
    assert not d1.should_prefill and d1.reason == "insufficient_content"

    d2 = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want", transcript_version=2)
    assert not d2.should_prefill and d2.reason == "insufficient_content"

    d3 = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want a masala", transcript_version=3)
    assert not d3.should_prefill  # First 4-token partial only has 3 stable tokens if held back, or awaits agreement

    d4 = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want a masala dosa", transcript_version=4)
    assert d4.should_prefill is True
    assert d4.stable_prefix == "I want a masala"

    # Negation preserved verbatim
    gate2 = PartialTranscriptGate()
    gate2.evaluate(session_id="s1", utterance_id="u2", transcript="I don't want", transcript_version=1)
    dn = gate2.evaluate(session_id="s1", utterance_id="u2", transcript="I don't want sugar", transcript_version=2)
    assert dn.should_prefill is True
    assert "don't want" in dn.stable_prefix


def test_gate_revision_and_staleness():
    gate = PartialTranscriptGate()
    gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want two", transcript_version=1)
    d2 = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want two coffees", transcript_version=2)
    assert d2.should_prefill is True
    assert d2.stable_prefix == "I want two"

    # Revision: "two" -> "three" (shrinks agreed prefix to "I want", which awaits new stable content)
    d3 = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want three coffees", transcript_version=3)
    assert d3.revision_detected is True
    assert d3.should_prefill is False
    d4 = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want three coffees.", transcript_version=4)
    assert d4.should_prefill is True
    assert d4.revision_detected is True
    assert d4.stable_prefix == "I want three"

    # Stale version rejected
    d_stale = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want two coffees", transcript_version=1)
    assert not d_stale.should_prefill and d_stale.reason == "stale_version"

    gate.mark_final("s1", "u1")
    d_after = gate.evaluate(session_id="s1", utterance_id="u1", transcript="I want three coffees", transcript_version=4)
    assert not d_after.should_prefill and d_after.reason == "utterance_already_finalized"


def test_gate_kannada_unicode_support():
    gate = PartialTranscriptGate()
    k1 = gate.evaluate(session_id="s1", utterance_id="uk1", transcript="ನನಗೆ ಎರಡು ಕಾಫಿ", transcript_version=1)
    # 3 Kannada tokens, first update -> awaits agreement
    assert not k1.should_prefill
    k2 = gate.evaluate(session_id="s1", utterance_id="uk1", transcript="ನನಗೆ ಎರಡು ಕಾಫಿ ಬೇಕು", transcript_version=2)
    assert k2.should_prefill is True
    assert k2.stable_prefix == "ನನಗೆ ಎರಡು ಕಾಫಿ"


def test_prefill_with_tools_never_executes_tools_or_mutates_pos():
    adapter = api_module.conversation_engine.model_adapter
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.content = json.dumps({
        "model": "qwen3.5-4b",
        "timings": {"cache_n": 4908, "prompt_n": 12, "prompt_ms": 180.5},
        "usage": {"prompt_tokens": 4920, "prompt_tokens_details": {"cached_tokens": 4908}},
        "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "<tool_call>"}}],
    }).encode("utf-8")

    with patch.object(adapter, "_get_primary_provider", return_value="llama_server"), \
         patch.object(adapter._get_http_session(), "post", return_value=fake_resp) as mock_post:
        res = adapter.prefill_with_tools(
            system_prompt="SYS",
            messages=[{"role": "user", "content": "I want two coffees"}],
            tools=[],
        )
        assert res["ok"] is True
        assert res["prefill_only"] is True
        assert "tool_calls" not in res
        sent_payload = json.loads(mock_post.call_args.kwargs["data"].decode("utf-8"))
        assert sent_payload["max_tokens"] == 0
        assert sent_payload["cache_prompt"] is True
        assert sent_payload["stream"] is False
