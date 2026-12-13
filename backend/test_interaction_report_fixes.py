"""
Focused Regression Tests for PRASADAM Interaction Report Fixes (Turn 1-8).

Covers:
  - Scenario A: Concise tea clarification wording from catalogue options
  - Scenario B: Stale clarification blocked when unrelated new product is ordered
  - Scenario C: Order completion ("That's it") enters checkout without adding items
  - Scenario D: Voice-driven checkout review (count, total, confirm, no "tap payment")
  - Scenario E: Payment method selection (Cash, Card, UPI, unsupported rejection)
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent))

import api as api_module  # noqa: E402


def _mock_llm_sequence(responses):
    it = iter(responses)

    def _fake_generate(*args, **kwargs):
        return next(it)

    return _fake_generate


def test_scenario_a_concise_tea_clarification():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    round1 = {
        "ok": True,
        "content": "",
        "tool_calls": [{
            "id": "tc_tea",
            "name": "find_and_order_items",
            "arguments": {"items": [{"query": "Tea", "quantity": 1}]},
            "raw_arguments": '{"items": [{"query": "Tea", "quantity": 1}]}',
        }],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 120, "output_tokens": 20, "total_tokens": 140},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([round1])):
        res = client.post("/message", json={"session_id": sid, "message": "I want one tea."})

    assert res.status_code == 200
    body = res.json()
    msg = body["message"]
    assert "Sugarless Tea" in msg
    assert "Lemon Tea" in msg
    assert "Black Tea" in msg
    assert "Which would you like?" in msg
    assert "which one should I add" not in msg.lower()
    assert len(msg) < 90


def test_scenario_b_stale_clarification_blocked_on_unrelated_new_product():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    # Seed cart with 1 Sugarless Tea
    add_res = client.post("/cart/add", json={"session_id": sid, "item_id": "sugarless_tea", "quantity": 1})
    assert add_res.status_code == 200

    # Turn creating pending tea clarification
    t_clar = {
        "ok": True,
        "content": "",
        "tool_calls": [{
            "id": "tc_clar",
            "name": "find_and_order_items",
            "arguments": {"items": [{"query": "Tea", "quantity": 3}]},
            "raw_arguments": '{"items": [{"query": "Tea", "quantity": 3}]}',
        }],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 120, "output_tokens": 20, "total_tokens": 140},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([t_clar])):
        r1 = client.post("/message", json={"session_id": sid, "message": "Three teas"})
    assert r1.status_code == 200
    assert r1.json()["screen"] == "clarification"

    # Now customer asks for "Three Idlis"; even if LLM emits both stale resolve_clarification(select) + find_and_order_items(Idly),
    # backend MUST block the stale resolve_clarification and keep Sugarless Tea at qty 1.
    t_idli = {
        "ok": True,
        "content": "",
        "tool_calls": [
            {
                "id": "tc_stale",
                "name": "resolve_clarification",
                "arguments": {"action": "select", "item_id": "sugarless_tea"},
                "raw_arguments": '{"action": "select", "item_id": "sugarless_tea"}',
            },
            {
                "id": "tc_idli",
                "name": "find_and_order_items",
                "arguments": {"items": [{"query": "Idly (1)", "quantity": 3}]},
                "raw_arguments": '{"items": [{"query": "Idly (1)", "quantity": 3}]}',
            },
        ],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 200, "output_tokens": 35, "total_tokens": 235},
    }
    t_idli_reply = {
        "ok": True,
        "content": "Added 3 Idly (1) to your cart.",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 230, "output_tokens": 12, "total_tokens": 242},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([t_idli, t_idli_reply])):
        r2 = client.post("/message", json={"session_id": sid, "message": "Three Idlis"})
    assert r2.status_code == 200
    cart = r2.json()["data"]["cart"]
    qty_by_id = {c["id"]: c["quantity"] for c in cart}
    assert qty_by_id.get("sugarless_tea") == 1
    assert qty_by_id.get("idly_1") == 3
    assert r2.json()["screen"] != "clarification"


def test_scenario_c_and_d_order_completion_and_voice_checkout_review():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]

    client.post("/cart/add", json={"session_id": sid, "item_id": "sugarless_tea", "quantity": 1})
    client.post("/cart/add", json={"session_id": sid, "item_id": "idly_1", "quantity": 3})

    t_done = {
        "ok": True,
        "content": "",
        "tool_calls": [{
            "id": "tc_done",
            "name": "checkout_control",
            "arguments": {"action": "initiate_checkout"},
            "raw_arguments": '{"action": "initiate_checkout"}',
        }],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 180, "output_tokens": 18, "total_tokens": 198},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([t_done])):
        res = client.post("/message", json={"session_id": sid, "message": "That's it."})

    assert res.status_code == 200
    body = res.json()
    assert body["screen"] == "cart"
    assert body["data"]["cart_count"] == 4
    assert body["data"]["cart_total"] == 85.0
    assert "4 item(s)" in body["message"]
    assert "₹85" in body["message"]
    assert "tap payment" not in body["message"].lower()


@pytest.mark.parametrize("spoken_method,expected_canonical,expected_label", [
    ("cash", "demo_cash", "Cash"),
    ("card", "demo_card", "Card"),
    ("upi", "demo_upi", "UPI"),
])
def test_scenario_e_payment_selection_methods(spoken_method: str, expected_canonical: str, expected_label: str):
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]
    client.post("/cart/add", json={"session_id": sid, "item_id": "sugarless_tea", "quantity": 1})

    t_confirm = {
        "ok": True,
        "content": "",
        "tool_calls": [{"id": "tc_c", "name": "checkout_control", "arguments": {"action": "confirm_checkout"}, "raw_arguments": '{"action": "confirm_checkout"}'}],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 150, "output_tokens": 15, "total_tokens": 165},
    }
    t_pay = {
        "ok": True,
        "content": "",
        "tool_calls": [{"id": "tc_p", "name": "checkout_control", "arguments": {"action": "select_payment_method", "payment_method": spoken_method}, "raw_arguments": f'{{"action": "select_payment_method", "payment_method": "{spoken_method}"}}'}],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 170, "output_tokens": 20, "total_tokens": 190},
    }

    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([t_confirm, t_pay])):
        r_conf = client.post("/message", json={"session_id": sid, "message": "Yes, looks good"})
        assert r_conf.status_code == 200
        assert "Cash, Card, or UPI" in r_conf.json()["message"]

        r_pay = client.post("/message", json={"session_id": sid, "message": f"I will pay by {spoken_method}"})
        assert r_pay.status_code == 200
        pay_body = r_pay.json()
        assert expected_label in pay_body["message"]
        assert "payment successful" not in pay_body["message"].lower()
        assert pay_body["data"]["selected_payment_method"] == expected_canonical
        assert any(a.get("type") == "select_payment" and a.get("payload") == expected_canonical for a in pay_body["actions"])
        assert pay_body["conversation_state"]["selected_payment_method"] == expected_canonical


def test_scenario_e_unsupported_payment_method_rejected():
    client = TestClient(api_module.app)
    sid = client.post("/session/start").json()["session_id"]
    client.post("/cart/add", json={"session_id": sid, "item_id": "sugarless_tea", "quantity": 1})

    t_bad_pay = {
        "ok": True,
        "content": "",
        "tool_calls": [{"id": "tc_bad_p", "name": "checkout_control", "arguments": {"action": "select_payment_method", "payment_method": "crypto"}, "raw_arguments": '{"action": "select_payment_method", "payment_method": "crypto"}'}],
        "finish_reason": "tool_calls",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 150, "output_tokens": 18, "total_tokens": 168},
    }
    t_reply = {
        "ok": True,
        "content": "We only accept Cash, Card, or UPI. Which one would you prefer?",
        "tool_calls": [],
        "finish_reason": "stop",
        "provider": "lm_studio",
        "model": "Qwen3.5-4B-MLX-4bit",
        "provider_opaque": {},
        "usage": {"prompt_tokens": 190, "output_tokens": 15, "total_tokens": 205},
    }
    with patch.object(api_module.conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_llm_sequence([t_bad_pay, t_reply])):
        res = client.post("/message", json={"session_id": sid, "message": "I will pay with crypto"})
    assert res.status_code == 200
    assert res.json()["conversation_state"]["selected_payment_method"] is None
