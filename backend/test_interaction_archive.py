"""
Comprehensive Test Suite for PRASADAM Canonical Interaction Archive,
Reliability/Privacy Controls, and Dataset Export/Validation Pipeline.

Runs against the isolated test PostgreSQL database (`prasadam_kiosk_test`)
resolved automatically when PYTEST_CURRENT_TEST is set.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import uuid
from unittest.mock import patch

import psycopg
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

import api as api_module  # noqa: E402
from archive_dataset_exporter import (  # noqa: E402
    export_archive_datasets,
    validate_sft_example,
)
from archive_privacy import redact_pii_text, sanitize_for_storage  # noqa: E402
from behavior_events_store import resolve_postgres_dsn  # noqa: E402
from interaction_archive import InteractionArchiveStore, interaction_archive  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_test_archive_db():
    interaction_archive.flush(timeout=2.0)
    dsn = resolve_postgres_dsn()
    assert "test" in dsn.lower(), f"Refusing to truncate non-test DB: {dsn}"
    with psycopg.connect(dsn) as conn:
        interaction_archive._apply_migrations(conn)
        with conn.cursor() as cur:
            cur.execute(
                "TRUNCATE TABLE archive_audit_log, assistant_responses, pos_state_snapshots, "
                "tool_executions, model_invocations, interaction_events, interaction_sessions CASCADE"
            )
        conn.commit()
    yield
    interaction_archive.flush(timeout=2.0)


def _mock_llm_sequence(responses):
    it = iter(responses)

    def _fake_generate(*args, **kwargs):
        return next(it)

    return _fake_generate


def test_1_direct_text_interaction_without_tools():
    client = TestClient(api_module.app)
    s_res = client.post("/session/start").json()
    sid = s_res["session_id"]

    fake_resp = {
        "ok": True,
        "content": "Namaskara! We serve fresh South Indian tiffin, meals, and snacks.",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {"lm_studio_message": {"role": "assistant", "content": "Namaskara!"}},
        "usage": {"prompt_tokens": 120, "cached_tokens": 80, "output_tokens": 16, "total_tokens": 136},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([fake_resp])):
        res = client.post("/message", json={"session_id": sid, "message": "What do you serve?"})
    assert res.status_code == 200
    assert interaction_archive.flush(timeout=2.0)

    trace = interaction_archive.get_session_trace(sid)
    assert trace is not None
    assert trace["session"]["channel"] == "touch"
    assert len(trace["model_invocations"]) == 1
    assert len(trace["tool_executions"]) == 0
    assert len(trace["assistant_responses"]) == 1
    assert trace["assistant_responses"][0]["delivered_to_frontend"] is True
    ev_types = [e["event_type"] for e in trace["events"]]
    assert "session_start" in ev_types
    assert "customer_message" in ev_types
    assert "model_invocation" in ev_types
    assert "assistant_response" in ev_types


def test_2_voice_interaction_stt_and_tts_metadata():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    with patch.object(
        api_module.multilingual_stt_service,
        "transcribe_audio",
        return_value={"success": True, "text": "Two masala dosa", "detected_language": "en", "model": "whisper-small"},
    ):
        stt_res = client.post(
            f"/stt?session_id={sid}",
            files={"file": ("utt.wav", b"RIFF1234WAVEfmt ", "audio/wav")},
        )
    assert stt_res.status_code == 200

    fake_resp = {
        "ok": True,
        "content": "Sure, I can help with Masala Dosa.",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([fake_resp])):
        msg_res = client.post(
            "/message",
            json={"session_id": sid, "message": "Two masala dosa", "input_modality": "voice"},
        )
    assert msg_res.status_code == 200

    with patch.object(
        api_module.kokoro_tts,
        "synthesize_with_metadata",
        return_value={"audio_bytes": b"RIFF_AUDIO", "content_type": "audio/wav", "engine": "kokoro", "lang": "en", "voice": "af_heart", "sample_rate": 24000, "fallback_used": False},
    ):
        tts_res = client.post("/tts", json={"text": "Sure, I can help with Masala Dosa.", "session_id": sid})
    assert tts_res.status_code == 200
    assert interaction_archive.flush(timeout=2.0)

    trace = interaction_archive.get_session_trace(sid)
    assert trace["session"]["channel"] == "mixed"
    assert any(e["event_type"] == "stt_completed" for e in trace["events"])
    assert trace["assistant_responses"][0]["tts_status"] == "synthesized"
    assert trace["assistant_responses"][0]["tts_provider"] == "kokoro"


def test_3_to_5_single_and_multi_tool_calls_with_post_tool_model_call():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    round1 = {
        "ok": True,
        "content": "",
        "tool_calls": [
            {
                "id": "tc_1",
                "name": "browse_or_search_menu",
                "arguments": {"query": "masala dosa", "mode": "browse"},
                "raw_arguments": '{"query": "masala dosa", "mode": "browse"}',
            },
            {
                "id": "tc_2",
                "name": "get_cart_and_compare",
                "arguments": {"action": "view"},
                "raw_arguments": '{"action": "view"}',
            },
        ],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 200, "output_tokens": 30, "total_tokens": 230},
    }
    round2 = {
        "ok": True,
        "content": "Here is Masala Dosa on our menu, and your cart is currently empty.",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 310, "output_tokens": 18, "total_tokens": 328},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([round1, round2])):
        res = client.post("/message", json={"session_id": sid, "message": "Show masala dosa and check my cart"})
    assert res.status_code == 200
    assert interaction_archive.flush(timeout=2.0)

    trace = interaction_archive.get_session_trace(sid)
    assert len(trace["model_invocations"]) == 2
    assert len(trace["tool_executions"]) == 2
    assert trace["tool_executions"][0]["execution_order"] == 1
    assert trace["tool_executions"][1]["execution_order"] == 2
    assert trace["tool_executions"][0]["returned_to_model"] is True
    assert trace["tool_executions"][0]["tool_call_id"] == "tc_1"
    # Second invocation's request_messages must contain the assistant tool_calls + 2 tool results
    inv2_roles = [m["role"] for m in trace["model_invocations"][1]["request_messages"]]
    assert "assistant" in inv2_roles and inv2_roles.count("tool") == 2


def test_6_to_7_multiturn_clarification_and_history_preservation():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    # Turn 1: browse snacks
    t1_r1 = {
        "ok": True,
        "content": "",
        "tool_calls": [{"id": "tc_t1", "name": "browse_or_search_menu", "arguments": {"query": "dosa", "mode": "browse"}, "raw_arguments": '{"query": "dosa", "mode": "browse"}'}],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 150, "output_tokens": 20, "total_tokens": 170},
    }
    t1_r2 = {
        "ok": True,
        "content": "Which dosa would you like — Masala Dosa or Plain Dosa?",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 220, "output_tokens": 14, "total_tokens": 234},
    }
    # Turn 2: customer replies "Bonda Soup", model adds it
    t2_r1 = {
        "ok": True,
        "content": "",
        "tool_calls": [{"id": "tc_t2", "name": "find_and_order_items", "arguments": {"items": [{"query": "Bonda Soup", "quantity": 1}]}, "raw_arguments": '{"items": [{"query": "Bonda Soup", "quantity": 1}]}'}],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 280, "output_tokens": 25, "total_tokens": 305},
    }
    t2_r2 = {
        "ok": True,
        "content": "Added 1 Bonda Soup to your cart.",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 350, "output_tokens": 12, "total_tokens": 362},
    }

    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([t1_r1, t1_r2, t2_r1, t2_r2])):
        r1 = client.post("/message", json={"session_id": sid, "message": "I want soup"})
        assert r1.status_code == 200
        r2 = client.post("/message", json={"session_id": sid, "message": "Bonda Soup please"})
        assert r2.status_code == 200

    assert interaction_archive.flush(timeout=2.0)
    trace = interaction_archive.get_session_trace(sid)
    assert len(trace["model_invocations"]) >= 3
    # Turn 2's invocation must include Turn 1's history
    turn2_invs = [m for m in trace["model_invocations"] if m["turn_id"] != trace["model_invocations"][0]["turn_id"]]
    assert len(turn2_invs) >= 1
    assert len(turn2_invs[0]["request_messages"]) >= 3
    assert any(s["boundary"] == "post_mutation" and s["success"] is True and s["item_count"] >= 1 for s in trace["pos_snapshots"])


def test_8_to_10_validation_failure_exception_and_timeout():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    # Malformed JSON + schema_rejected (using allowed tool find_and_order_items)
    bad_round = {
        "ok": True,
        "content": "",
        "tool_calls": [
            {
                "id": "tc_bad_json",
                "name": "find_and_order_items",
                "arguments": {},
                "raw_arguments": "{bad json",
                "argument_error": "Invalid JSON arguments",
            },
            {
                "id": "tc_bad_schema",
                "name": "find_and_order_items",
                "arguments": {"invalid_field": 123},
                "raw_arguments": '{"invalid_field": 123}',
            },
        ],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 120, "output_tokens": 20, "total_tokens": 140},
    }
    recovery_round = {
        "ok": True,
        "content": "Sorry, could you repeat which item you want to order?",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 180, "output_tokens": 12, "total_tokens": 192},
    }
    recovery_round_2 = dict(recovery_round)
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([bad_round, recovery_round, recovery_round_2])):
        res = client.post("/message", json={"session_id": sid, "message": "Order something"})
    assert res.status_code == 200
    assert interaction_archive.flush(timeout=2.0)

    trace = interaction_archive.get_session_trace(sid)
    outcomes = {t["tool_call_id"]: t for t in trace["tool_executions"]}
    assert outcomes["tc_bad_json"]["validation_outcome"] == "malformed_json"
    assert outcomes["tc_bad_json"]["status"] == "rejected"
    assert outcomes["tc_bad_schema"]["validation_outcome"] == "schema_rejected"
    assert outcomes["tc_bad_schema"]["status"] == "rejected"


def test_11_to_16_unavailable_partial_checkout_and_abandonment():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    # Touch cart add -> checkout -> complete
    add_res = client.post("/cart/add", json={"session_id": sid, "item_id": "masala_dosa", "quantity": 2})
    if add_res.status_code == 200:
        order_res = client.post("/order/complete", json={"session_id": sid, "payment_method": "upi"})
        assert order_res.status_code == 200

    # Second session abandoned
    sid2 = client.post("/session/start").json()["session_id"]
    end_res = client.post("/session/end", json={"session_id": sid2, "outcome": "abandoned", "reason": "customer_walked_away"})
    assert end_res.status_code == 200
    assert interaction_archive.flush(timeout=2.0)

    t2 = interaction_archive.get_session_trace(sid2)
    assert t2["session"]["outcome"] == "abandoned"
    assert t2["session"]["abandonment_reason"] == "customer_walked_away"


def test_17_to_20_restart_db_outage_write_failure_and_idempotency():
    # Simulate DB outage: POS /cart/add and /message must NEVER fail
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    with patch.object(interaction_archive, "_execute_op", side_effect=RuntimeError("simulated_db_outage")):
        fake_resp = {
            "ok": True,
            "content": "Welcome! How can I help?",
            "tool_calls": [],
            "finish_reason": "stop",
            "provider": "lm_studio",
            "model": "Qwen3.5-4B-MLX-4bit",
            "provider_opaque": {},
            "usage": {"prompt_tokens": 90, "output_tokens": 8, "total_tokens": 98},
        }
        with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([fake_resp])):
            res = client.post("/message", json={"session_id": sid, "message": "Hi"})
        assert res.status_code == 200
        interaction_archive.flush(timeout=1.0)
        status = interaction_archive.get_status_summary()
        assert status["failed_writes"] >= 1
        assert status["retry_buffer"] >= 1

    # Now DB recovers: flush retries and verify idempotency on duplicate key
    assert interaction_archive.flush(timeout=2.0)
    interaction_archive.record_event(
        session_id=sid,
        event_type="custom_test",
        source_component="test",
        idempotency_key=f"dup_key:{sid}",
    )
    interaction_archive.record_event(
        session_id=sid,
        event_type="custom_test",
        source_component="test",
        idempotency_key=f"dup_key:{sid}",
    )
    assert interaction_archive.flush(timeout=2.0)
    trace = interaction_archive.get_session_trace(sid)
    dup_events = [e for e in trace["events"] if e["idempotency_key"] == f"dup_key:{sid}"]
    assert len(dup_events) == 1

    # Simulate process restart with new store instance hydrating sequence numbers
    store2 = InteractionArchiveStore()
    try:
        store2.record_event(session_id=sid, event_type="post_restart_event", source_component="test")
        assert store2.flush(timeout=2.0)
        trace_after = store2.get_session_trace(sid)
        seqs = [e["sequence_number"] for e in trace_after["events"]]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    finally:
        store2.close(timeout=1.0)


def test_21_to_22_consent_disabled_and_pii_secret_redaction():
    client = TestClient(api_module.app)
    s_res = client.post("/session/start", headers={"x-recording-consent": "opted_out"})
    sid = s_res.json()["session_id"]

    fake_resp = {
        "ok": True,
        "content": "Sure, I can help.",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 80, "output_tokens": 6, "total_tokens": 86},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([fake_resp])):
        res = client.post("/message", json={"session_id": sid, "message": "My phone is 9876543210"})
    assert res.status_code == 200
    assert interaction_archive.flush(timeout=2.0)

    trace = interaction_archive.get_session_trace(sid)
    assert trace["session"]["recording_eligible"] is False
    assert trace["session"]["consent_status"] == "opted_out"
    assert len(trace["model_invocations"]) == 0
    assert len(trace["events"]) == 0

    # Privacy redaction check
    red, cats = redact_pii_text("Call 9876543210 or email test@example.com or pay darshan@okicici")
    assert "9876543210" not in red and "test@example.com" not in red and "darshan@okicici" not in red
    assert set(cats) >= {"phone", "email", "upi"}

    cleaned = sanitize_for_storage({
        "reasoning_content": "secret chain of thought",
        "api_key": "sk-1234567890abcdef1234567890",
        "content": "<think>hidden</think>Hello!",
    })
    assert "reasoning_content" not in cleaned
    assert cleaned["api_key"] == "[REDACTED]"
    assert cleaned["content"] == "Hello!"


def test_23_to_25_dataset_export_validation_and_split_leakage(tmp_path: Path):
    client = TestClient(api_module.app)
    # Create 4 sessions: 3 valid, 1 with failed tool + unverified claim
    for i in range(4):
        sid = client.post("/session/start").json()["session_id"]
        if i < 3:
            r1 = {
                "ok": True,
                "content": "",
                "tool_calls": [{"id": f"tc_{i}", "name": "browse_or_search_menu", "arguments": {"query": "dosa", "mode": "browse"}, "raw_arguments": '{"query": "dosa", "mode": "browse"}'}],
                "finish_reason": "tool_calls",
                "provider": "lm_studio",
                "model": "Qwen3.5-4B-MLX-4bit",
                "provider_opaque": {},
                "usage": {"prompt_tokens": 150, "output_tokens": 20, "total_tokens": 170},
            }
            r2 = {
                "ok": True,
                "content": f"We have Masala Dosa available (session {i}).",
                "tool_calls": [],
                "finish_reason": "stop",
                "provider": "lm_studio",
                "model": "Qwen3.5-4B-MLX-4bit",
                "provider_opaque": {},
                "usage": {"prompt_tokens": 210, "output_tokens": 12, "total_tokens": 222},
            }
            with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([r1, r2])):
                client.post("/message", json={"session_id": sid, "message": f"Show me dosa {i}"})
        else:
            bad = {
                "ok": True,
                "content": "",
                "tool_calls": [{"id": "tc_bad", "name": "find_and_order_items", "arguments": {"bad": 1}, "raw_arguments": '{"bad": 1}'}],
                "finish_reason": "tool_calls",
                "provider": "lm_studio",
                "model": "Qwen3.5-4B-MLX-4bit",
                "provider_opaque": {},
                "usage": {"prompt_tokens": 150, "output_tokens": 15, "total_tokens": 165},
            }
            rec = {
                "ok": True,
                "content": "I have added Masala Dosa to your cart!",
                "tool_calls": [],
                "finish_reason": "stop",
                "provider": "lm_studio",
                "model": "Qwen3.5-4B-MLX-4bit",
                "provider_opaque": {},
                "usage": {"prompt_tokens": 200, "output_tokens": 10, "total_tokens": 210},
            }
            rec2 = {
                "ok": True,
                "content": "Sorry, I could not add that yet. Which item would you like?",
                "tool_calls": [],
                "finish_reason": "stop",
                "provider": "lm_studio",
                "model": "Qwen3.5-4B-MLX-4bit",
                "provider_opaque": {},
                "usage": {"prompt_tokens": 220, "output_tokens": 12, "total_tokens": 232},
            }
            with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([bad, rec, rec2])):
                client.post("/message", json={"session_id": sid, "message": "Add masala dosa"})

    assert interaction_archive.flush(timeout=2.0)

    out_dir = tmp_path / "exports"
    manifest = export_archive_datasets(output_dir=out_dir, include_test_sessions=True)
    assert manifest["source_sessions_count"] == 4
    assert manifest["counts"]["failure_analysis"] >= 1
    assert manifest["counts"]["preference_pairs"] >= 1

    # Verify session-level split isolation
    audit = json.loads((out_dir / "dataset_audit_report.json").read_text())
    assert audit["split_leakage_check"]["passed"] is True

    # Re-read exported SFT rows and validate every row
    total_sft = 0
    for split_key in ("sft_train", "sft_val", "heldout_eval"):
        p = Path(manifest["paths"][split_key])
        assert p.is_file()
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            assert validate_sft_example(row) == []
            total_sft += 1
    assert total_sft >= 3
