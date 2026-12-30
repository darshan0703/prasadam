"""
Comprehensive Validation Suite for Prasadam Unified LLM Tool-Calling Cashier
Covers Stages 1-9:
- Stage 1: ModelAdapter native tool calling, opaque state, failover, and backoff
- Stage 2: Touch/voice/session sync, 7-part context separation, modality & screen retention
- Stage 3 & 5: POS tool contracts, partial success, atomic replace, absent-item guards, confirmation gates
- Stage 8: Safe provider outage behavior (cart preserved, zero mutation replay, EN/KN touch guidance)
- Stage 9: Controlled live end-to-end provider scenarios (Gemini + Groq fallback)
"""

import io
import json
import os
import time
import urllib.error
import uuid
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api import (
    app,
    ALL_ITEMS_BY_ID,
    MENU_STRUCTURE,
    conversation_engine,
    session_carts,
    session_screens,
    order_records,
)
from cashier_tools import (
    TOOL_DECLARATIONS,
    TurnExecutionContext,
    apply_cart_actions,
    calculate_cart_totals,
)
from conversation_service import PrasadamConversationEngine
from model_adapter import ModelAdapter

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_fast_reply_env(monkeypatch):
    """Keep legacy multi-round scripted tests independent of local .env PRASADAM_FAST_POST_TOOL_REPLY."""
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "false")


# ==============================================================================
# Stage 1 & Stage 8 Unit Tests: ModelAdapter Tool Calling, Failover & Outages
# ==============================================================================

def _fake_http_response(body_dict):
    raw = json.dumps(body_dict).encode("utf-8")

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return raw

    return _Resp()


def test_model_adapter_gemini_opaque_signature_and_cross_provider_failover(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "true")
    adapter = ModelAdapter()
    adapter.gemini_key = "fake_gem_key"
    adapter.groq_key = "fake_groq_key"
    adapter._gemini_rate_limited_until = 0.0
    adapter._groq_failed_until = 0.0

    seen_payloads = []

    def fake_urlopen(req, timeout=5.0):
        url = req.full_url
        body = json.loads(req.data.decode("utf-8"))
        seen_payloads.append((url, body))

        if "generativelanguage.googleapis.com" in url:
            if len(seen_payloads) == 1:
                return _fake_http_response({
                    "candidates": [{
                        "finishReason": "STOP",
                        "content": {
                            "parts": [{
                                "functionCall": {"name": "get_cart_and_compare", "args": {}, "id": "gem_c1"},
                                "thoughtSignature": "sig_opaque_xyz",
                            }]
                        },
                    }]
                })
            # Round 2 fails transiently on Gemini (503 x2) -> must failover cleanly to Groq
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {}, io.BytesIO(b""))

        if "api.groq.com" in url:
            return _fake_http_response({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {"content": "Your cart is currently empty (₹0)."},
                }]
            })
        raise AssertionError(f"Unexpected URL: {url}")

    with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep"):
        r1 = adapter.generate_with_tools("sys", [{"role": "user", "content": "What is in my cart?"}], TOOL_DECLARATIONS)
        assert r1["ok"] is True
        assert r1["provider"] == "gemini"
        assert r1["tool_calls"][0]["name"] == "get_cart_and_compare"
        assert r1["provider_opaque"]["gemini_parts"][0]["thoughtSignature"] == "sig_opaque_xyz"

        # Simulate Round 2 failing over to Groq mid-turn
        messages = [
            {"role": "user", "content": "What is in my cart?"},
            {"role": "assistant", "content": "", "tool_calls": r1["tool_calls"], "provider_opaque": r1["provider_opaque"]},
            {"role": "tool", "tool_call_id": "gem_c1", "name": "get_cart_and_compare", "content": json.dumps({"cart_count": 0, "cart_total": 0})},
        ]
        r2 = adapter.generate_with_tools("sys", messages, TOOL_DECLARATIONS)
        assert r2["ok"] is True
        assert r2["provider"] == "groq"
        assert "empty" in r2["content"].lower()
        # Verify Gemini schema stripping removed additionalProperties on Round 1 payload
        gem_decl = seen_payloads[0][1]["tools"][0]["functionDeclarations"][0]["parameters"]
        assert "additionalProperties" not in gem_decl
        # Verify Groq message builder reconstructed clean assistant tool_calls + tool response
        groq_msgs = seen_payloads[-1][1]["messages"]
        assert groq_msgs[2]["role"] == "assistant" and groq_msgs[2]["tool_calls"][0]["id"] == "gem_c1"
        assert groq_msgs[3]["role"] == "tool" and groq_msgs[3]["tool_call_id"] == "gem_c1"


def test_provider_outage_preserves_cart_and_never_uses_phrase_fallback():
    sid = f"outage-r1-{uuid.uuid4()}"
    client.post("/session/start")
    r_add = client.post("/cart/add", json={"item_id": "ghee_roast_masala_dosa", "quantity": 2, "session_id": sid})
    assert r_add.status_code == 200
    client.post("/screen", json={"screen": "menu_items", "section_id": "dose_special", "session_id": sid})

    with patch.object(
        conversation_engine.model_adapter,
        "generate_with_tools",
        return_value={"ok": False, "provider": None, "error": "Simulated outage", "provider_errors": {"gemini": "503", "groq": "timeout"}},
    ):
        resp_en = client.post("/message", json={"message": "Add one idly", "session_id": sid}).json()
        assert resp_en["intent"] == "provider_unavailable"
        assert resp_en["data"]["provider_outage"] is True
        # Authoritative cart completely preserved
        assert resp_en["data"]["cart_count"] == 2
        assert resp_en["data"]["cart_total"] == 190.0
        assert resp_en["screen"] == "menu_items"
        assert resp_en["data"]["section_id"] == "dose_special"
        assert "touch screen" in resp_en["message"].lower()
        assert resp_en["actions"] == []

        resp_kn = client.post("/message", json={"message": "ಒಂದು ಇಡ್ಲಿ ಕೊಡಿ", "session_id": sid}).json()
        assert resp_kn["language"] == "kn"
        assert resp_kn["data"]["provider_outage"] is True
        assert resp_kn["data"]["cart_count"] == 2
        assert "ಟಚ್ ಸ್ಕ್ರೀನ್" in resp_kn["message"]


def test_mid_turn_outage_after_tool_mutation_never_repeats_mutation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"outage-mid-{uuid.uuid4()}"

    call_count = 0

    def fake_gen(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return {
                "ok": True,
                "provider": "gemini",
                "model": "mock",
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "name": "modify_cart",
                    "arguments": {"operations": [{"op": "add", "item_id": "ghee_roast_masala_dosa", "quantity": 1}]},
                }],
                "provider_opaque": {},
                "finish_reason": "STOP",
                "error": None,
            }
        return {"ok": False, "provider": None, "error": "Simulated mid-turn outage", "provider_errors": {"gemini": "503", "groq": "503"}}

    with patch.object(engine.model_adapter, "generate_with_tools", side_effect=fake_gen):
        res = engine.process_message("Add one masala dosa", sid)

    assert res.data["provider_outage"] is True
    # Applied ONCE and preserved, never re-applied or rolled back
    assert res.data["cart_count"] == 1
    assert res.data["cart_total"] == 95.0
    assert len(res.actions) == 1
    assert res.actions[0]["type"] == "add_to_cart"


# ==============================================================================
# Stage 2, 3 & 5 Tests: Context Sync, Partial Success, Atomic Replace & Guards
# ==============================================================================

def test_touch_screen_and_cart_sync_and_omit_screen_preservation():
    start = client.post("/session/start").json()
    sid = start["session_id"]

    # Customer taps Dose Special on touch screen
    client.post("/screen", json={"screen": "menu_items", "section_id": "dose_special", "session_id": sid})
    state = conversation_engine.get_session_state(sid)
    assert state["active_screen"] == "menu_items"
    assert state["active_section"] == "dose_special"
    assert len(state["last_options_shown"]) >= 10
    assert state["last_options_shown"][1]["id"]  # index 2 exists

    # Touch adds item to cart
    client.post("/cart/add", json={"item_id": "jamoon_1", "quantity": 1, "session_id": sid})
    state = conversation_engine.get_session_state(sid)
    assert state["last_added_item_id"] == "jamoon_1"

    # Voice request omitting 'screen' MUST NOT overwrite tracked screen with 'home'
    with patch.object(
        conversation_engine.model_adapter,
        "generate_with_tools",
        return_value={"ok": True, "provider": "mock", "model": "m", "content": "Your cart has 1 Jamoon (1) for ₹20.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
    ) as mock_llm:
        resp = client.post("/message", json={"message": "What is my total?", "session_id": sid, "input_modality": "voice"}).json()
        assert resp["screen"] == "menu_items"
        assert resp["data"]["section_id"] == "dose_special"
        sys_prompt = mock_llm.call_args.kwargs["system_prompt"]
        user_msg = mock_llm.call_args.kwargs["messages"][-1]["content"]
        assert "LIVE AUTHORITATIVE CART:{" not in sys_prompt
        assert '"jamoon_1"' not in sys_prompt
        assert "CURRENTLY DISPLAYED OPTIONS" in user_msg
        assert '"section_id":"dose_special"' in user_msg
        assert '"input_modality":"voice"' in user_msg


def test_pos_partial_success_atomic_replace_and_safety_invariants():
    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"pos-safety-{uuid.uuid4()}"
    mem = engine.memory_manager.get_memory(sid)
    state = engine.get_session_state(sid)

    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=mem,
        state=state,
    )

    # 1. Partial success: valid ghee_roast_masala_dosa + unavailable idly_1_vada
    res_partial = ctx.execute_tool("modify_cart", {
        "operations": [
            {"op": "add", "item_id": "ghee_roast_masala_dosa", "quantity": 2},
            {"op": "add", "item_id": "idly_1_vada", "quantity": 1},
        ]
    })
    assert res_partial["partial_success"] is True
    assert len(res_partial["applied"]) == 1 and res_partial["applied"][0]["id"] == "ghee_roast_masala_dosa"
    assert len(res_partial["rejected"]) == 1 and res_partial["rejected"][0]["id"] == "idly_1_vada"
    assert res_partial["cart_count"] == 2
    assert res_partial["cart_total"] == 190.0

    # 2. Removing / setting quantity on non-existent item fails explicitly
    res_absent = ctx.execute_tool("modify_cart", {
        "operations": [
            {"op": "remove", "item_id": "ghee_set_dosa"},
            {"op": "set_quantity", "item_id": "jamoon_1", "quantity": 3},
        ]
    })
    assert res_absent["success"] is False
    assert len(res_absent["rejected"]) == 2
    assert res_absent["cart_count"] == 2  # untouched!

    # 3. Atomic replace: replacing valid ghee_roast_masala_dosa with unavailable idly_1_vada leaves it untouched!
    res_bad_swap = ctx.execute_tool("modify_cart", {
        "operations": [{"op": "replace", "remove_item_id": "ghee_roast_masala_dosa", "add_item_id": "idly_1_vada", "add_quantity": 1}]
    })
    assert res_bad_swap["success"] is False
    assert len(res_bad_swap["applied"]) == 0
    assert res_bad_swap["cart_count"] == 2 and res_bad_swap["cart"][0]["id"] == "ghee_roast_masala_dosa"

    # 4. Valid atomic replace succeeds
    res_good_swap = ctx.execute_tool("modify_cart", {
        "operations": [{"op": "replace", "remove_item_id": "ghee_roast_masala_dosa", "add_item_id": "ghee_set_dosa", "add_quantity": 1}]
    })
    assert res_good_swap["success"] is True
    assert res_good_swap["cart_count"] == 1 and res_good_swap["cart"][0]["id"] == "ghee_set_dosa"
    assert res_good_swap["cart_total"] == 80.0

    # 5. Duplicate exact call inside same turn prevented cleanly
    res_dup = ctx.execute_tool("modify_cart", {
        "operations": [{"op": "replace", "remove_item_id": "ghee_roast_masala_dosa", "add_item_id": "ghee_set_dosa", "add_quantity": 1}]
    })
    assert res_dup.get("duplicate_prevented") is True
    assert res_dup["cart_count"] == 1

    # 6. Clear cart confirmation gate blocks unconfirmed confirm_clear_cart
    blocked_clear = ctx.execute_tool("checkout_control", {"action": "confirm_clear_cart"})
    assert blocked_clear["success"] is False
    assert blocked_clear["requires_confirmation"] is True
    req_clear = ctx.execute_tool("checkout_control", {"action": "request_clear_cart"})
    assert req_clear["success"] is True and req_clear["requires_confirmation"] is True
    ok_clear = ctx.execute_tool("checkout_control", {"action": "confirm_clear_cart"})
    assert ok_clear["success"] is True and ok_clear["cart_count"] == 0

    # 7. Checkout on empty cart fails cleanly
    empty_checkout = ctx.execute_tool("checkout_control", {"action": "initiate_checkout"})
    assert empty_checkout["success"] is False

    # 8. Comparison + budget check + order lookup + item details description flag
    comp = ctx.execute_tool("get_cart_and_compare", {"compare_item_ids": ["ghee_plain_dosa", "ghee_set_dosa"], "budget": 100.0})
    assert comp["success"] is True
    assert comp["comparison"]["cheapest_id"] == "ghee_plain_dosa"
    assert comp["comparison"]["price_difference"] == 10.0
    assert comp["budget_check"]["within_budget"] is True

    det = ctx.execute_tool("get_item_details", {"item_id": "carrot_halwa"})
    assert det["success"] is True
    assert det["item"]["price"] == 50.0
    assert det["item"]["description_available"] is True
    assert det["item"]["knowledge_basis"] == "public_culinary_reference"
    assert det["item"]["product_knowledge"]["serving_temperature"] == "warm"
    assert det["item"]["product_knowledge"]["sweetness_level"] == "sweet"
    assert "confirm" in det["item"]["product_knowledge"]["allergen_and_dietary_note"].lower()

    # Culinary browse/search, attribute filtering, comparison, and quarantined-item knowledge access
    crispy = ctx.execute_tool("browse_or_search_menu", {"query": "crispy", "spice_level": "mild", "limit": 10})
    assert crispy["success"] is True and len(crispy["items"]) >= 3
    assert all((it.get("culinary_summary") or {}).get("spice_level") == "mild" for it in crispy["items"])

    chilled = ctx.execute_tool("browse_or_search_menu", {"serving_temperature": "chilled", "limit": 10})
    assert chilled["success"] is True and any(it["id"] == "curd_rice" for it in chilled["items"])

    comp_diff = ctx.execute_tool("get_cart_and_compare", {"compare_item_ids": ["kesari_bath", "kaara_bath"]})
    assert comp_diff["success"] is True
    assert all("product_knowledge" in it for it in comp_diff["comparison"]["items"])

    blocked_det = ctx.execute_tool("get_item_details", {"item_id": "paneer_gucchi"})
    assert blocked_det["success"] is True
    assert blocked_det["item"]["available"] is False
    assert blocked_det["item"]["requires_review"] is True
    assert blocked_det["item"]["product_knowledge"].get("ambiguity_or_review_note")

    pol = ctx.execute_tool("get_restaurant_policy_or_order", {"topic": "dietary_and_jain"})
    assert pol["success"] is True and pol["pure_veg"] is True
    assert len(pol["jain_available_items"]) >= 1


# ==============================================================================
# Deterministic Unified Loop, Memory, Fact Guard & Checkout Boundary Tests
# ==============================================================================

def test_unified_loop_multi_round_tool_calls_memory_and_fact_guard():
    """Verifies multi-round tool execution, DialogueTurn tool trace persistence, and grounded fact validation."""
    from cashier_response_generator import CashierResponseGenerator

    sid = f"multi-round-{uuid.uuid4()}"
    client.post("/session/start")

    rounds = [
        {
            "ok": True,
            "provider": "gemini",
            "model": "mock",
            "content": "",
            "tool_calls": [{"id": "tc1", "name": "browse_or_search_menu", "arguments": {"query": "masala dosa"}}],
            "provider_opaque": {"gemini_parts": [{"functionCall": {"name": "browse_or_search_menu", "args": {"query": "masala dosa"}, "id": "tc1"}}]},
            "finish_reason": "STOP",
            "error": None,
        },
        {
            "ok": True,
            "provider": "gemini",
            "model": "mock",
            "content": "",
            "tool_calls": [{"id": "tc2", "name": "modify_cart", "arguments": {"operations": [{"op": "add", "item_id": "ghee_roast_masala_dosa", "quantity": 2}]}}],
            "provider_opaque": {"gemini_parts": [{"functionCall": {"name": "modify_cart", "args": {"operations": [{"op": "add", "item_id": "ghee_roast_masala_dosa", "quantity": 2}]}, "id": "tc2"}}]},
            "finish_reason": "STOP",
            "error": None,
        },
        {
            "ok": True,
            "provider": "gemini",
            "model": "mock",
            "content": "Added 2 Ghee Roast Masala Dosa (₹95 each). Your cart total is ₹190.",
            "tool_calls": [],
            "provider_opaque": {},
            "finish_reason": "STOP",
            "error": None,
        },
    ]

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=rounds):
        resp = client.post("/message", json={"message": "Add two masala dosas", "session_id": sid, "input_modality": "voice"}).json()

    assert resp["intent"] == "add_to_cart"
    assert resp["data"]["cart_count"] == 2
    assert resp["data"]["cart_total"] == 190.0
    assert len(resp["data"]["tool_trace"]) == 2

    mem = conversation_engine.memory_manager.get_memory(sid)
    assert len(mem.dialogue_turns) == 1
    assert len(mem.dialogue_turns[0].tool_calls) == 2
    assert "browse_or_search_menu" in (mem.dialogue_turns[0].tool_results_summary or "")
    assert "modify_cart" in mem.format_history_for_prompt()

    # Factual validator rejects bad prices, truncated dosa names, non-menu & unavailable offers
    assert CashierResponseGenerator._validate_spoken_menu_facts("We have Ghee Plain Dosa (₹75).") is False
    assert CashierResponseGenerator._validate_spoken_menu_facts("We have Plain Dosa (₹70).") is False
    assert CashierResponseGenerator._validate_spoken_menu_facts("Try our Special Mysore Pak (₹65).") is False
    assert CashierResponseGenerator._validate_spoken_menu_facts("Try our Filter Coffee (₹25).") is False
    assert CashierResponseGenerator._validate_spoken_menu_facts(
        "Added 2 Ghee Roast Masala Dosa, total ₹190.",
        action_result={"action": "add_to_cart"},
        cart_snapshot={"cart_total": 190.0},
    ) is True


def test_unified_loop_checkout_boundary_order_lookup_and_arg_validation():
    """Verifies argument error recovery, checkout payment boundary enforcement, navigation validation, and order lookup."""
    sid = f"chk-boundary-{uuid.uuid4()}"
    client.post("/cart/add", json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": sid})

    rounds = [
        # Round 1: Malformed extra arg -> schema error returned cleanly to model for recovery
        {
            "ok": True,
            "provider": "groq",
            "model": "mock",
            "content": "",
            "tool_calls": [{"id": "c1", "name": "checkout_control", "arguments": {"action": "initiate_checkout", "unexpected": 1}}],
            "provider_opaque": {},
            "finish_reason": "tool_calls",
            "error": None,
        },
        # Round 2: Model recovers with valid schema
        {
            "ok": True,
            "provider": "groq",
            "model": "mock",
            "content": "",
            "tool_calls": [{"id": "c2", "name": "checkout_control", "arguments": {"action": "initiate_checkout"}}],
            "provider_opaque": {},
            "finish_reason": "tool_calls",
            "error": None,
        },
        # Round 3: False claim of finalized payment -> fact check rejects and forces correction
        {
            "ok": True,
            "provider": "groq",
            "model": "mock",
            "content": "Payment successful! Order has been placed successfully.",
            "tool_calls": [],
            "provider_opaque": {},
            "finish_reason": "stop",
            "error": None,
        },
        # Round 4: Corrected checkout guidance
        {
            "ok": True,
            "provider": "groq",
            "model": "mock",
            "content": "Ready for checkout (₹70). Please confirm and tap UPI, Card, or Cash on the cart screen.",
            "tool_calls": [],
            "provider_opaque": {},
            "finish_reason": "stop",
            "error": None,
        },
    ]

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=rounds):
        resp = client.post("/message", json={"message": "Checkout now", "session_id": sid}).json()

    assert resp["intent"] == "checkout"
    assert resp["screen"] == "cart"
    assert resp["requires_confirmation"] is True
    assert "tap upi" in resp["message"].lower()
    # Cart must still remain intact (order NOT finalized until /order/complete UI call)
    assert client.get(f"/cart?session_id={sid}").json()["itemCount"] == 1

    # Complete real order via REST and verify order lookup tool + navigation tool validation
    ord_res = client.post("/order/complete", json={"session_id": sid, "payment_method": "demo_upi"}).json()
    ord_num = ord_res["order"]["order_number"]

    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=conversation_engine.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store=order_records,
        memory=conversation_engine.memory_manager.get_memory(sid),
        state=conversation_engine.get_session_state(sid),
    )
    found_ord = ctx.execute_tool("get_restaurant_policy_or_order", {"topic": "order_status", "order_id": ord_num})
    assert found_ord["success"] is True and found_ord["order"]["total"] == 70.0
    missing_ord = ctx.execute_tool("get_restaurant_policy_or_order", {"topic": "order_status", "order_id": "P-0000"})
    assert missing_ord["success"] is False

    bad_nav = ctx.execute_tool("navigate_kiosk", {"target_screen": "menu_items", "section_id": "nonexistent"})
    assert bad_nav["success"] is False
    ok_prod = ctx.execute_tool("navigate_kiosk", {"target_screen": "product", "item_id": "ghee_plain_dosa"})
    assert ok_prod["success"] is True and ok_prod["screen"] == "product"
    assert ctx.ui_actions[-1]["type"] == "open_product"


def test_modify_cart_unified_schema_normalization_and_validation():
    """Verifies modify_cart exposes one clean contract without duplicate fields and normalizes legacy aliases."""
    mod_decl = next(t for t in TOOL_DECLARATIONS if t["name"] == "modify_cart")
    op_props = mod_decl["parameters"]["properties"]["operations"]["items"]["properties"]
    assert set(op_props.keys()) == {"op", "item_id", "quantity", "remove_item_id"}
    assert "add_item_id" not in op_props
    assert "add_quantity" not in op_props

    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"schema-norm-{uuid.uuid4()}"
    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=engine.memory_manager.get_memory(sid),
        state=engine.get_session_state(sid),
    )

    # 1. Backward-compatible normalization when add_item_id is passed for op='add'
    r_add_alias = ctx.execute_tool("modify_cart", {
        "operations": [{"op": "add", "add_item_id": "black_coffee", "add_quantity": 2}]
    })
    assert r_add_alias["success"] is True
    assert r_add_alias["cart_count"] == 2
    assert r_add_alias["cart"][0]["id"] == "black_coffee"

    # 2. Canonical op='replace' using item_id + quantity + remove_item_id
    r_rep_canon = ctx.execute_tool("modify_cart", {
        "operations": [{"op": "replace", "remove_item_id": "black_coffee", "item_id": "ghee_plain_dosa", "quantity": 1}]
    })
    assert r_rep_canon["success"] is True
    assert r_rep_canon["cart_count"] == 1
    assert r_rep_canon["cart"][0]["id"] == "ghee_plain_dosa"

    # 3. Validation rejects quantity=0 on add/replace and missing item_id on add/remove
    r_bad_qty = ctx.execute_tool("modify_cart", {
        "operations": [{"op": "add", "item_id": "black_coffee", "quantity": 0}]
    })
    assert r_bad_qty["success"] is False
    r_missing_id = ctx.execute_tool("modify_cart", {
        "operations": [{"op": "add"}]
    })
    assert r_missing_id["success"] is False
    r_bad_replace = ctx.execute_tool("modify_cart", {
        "operations": [{"op": "replace", "item_id": "black_coffee"}]
    })
    assert r_bad_replace["success"] is False


def test_tool_payload_reduction_preserves_frontend_and_item_details():
    """Verifies browse & clarification LLM payloads drop verbose culinary prose while preserving frontend & item-details data."""
    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"payload-slim-{uuid.uuid4()}"
    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=engine.memory_manager.get_memory(sid),
        state=engine.get_session_state(sid),
    )

    browse_res = ctx.execute_tool("browse_or_search_menu", {"query": "dosa", "mode": "order", "intended_quantity": 2})
    assert browse_res["success"] is True
    assert len(browse_res["items"]) >= 15
    assert all("culinary_summary" not in it and "description" not in it for it in browse_res["items"])
    assert all({"id", "name", "price", "available", "section_id"}.issubset(it.keys()) for it in browse_res["items"])

    clar_res = ctx.execute_tool("navigate_kiosk", {
        "target_screen": "clarification",
        "clarification_query": "dosa",
        "intended_quantity": 2,
        "pending_requests": [{"query": "coffee", "quantity": 1}],
    })
    assert clar_res["success"] is True
    llm_clar = clar_res["clarification"]
    fe_clar = ctx.response_data_extras["clarification"]
    assert len(llm_clar["options"]) == len(fe_clar["options"]) >= 15
    assert llm_clar["pending_requests"] == [{"query": "coffee", "quantity": 1}]
    assert all(
        "culinary_summary" not in o and "description" not in o and "image" not in o and "section_name" not in o
        for o in llm_clar["options"]
    )
    assert all({"id", "name", "price", "available"}.issubset(o.keys()) for o in llm_clar["options"])
    assert any("description" in o and "section_name" in o and "image" in o for o in fe_clar["options"])

    det_res = ctx.execute_tool("get_item_details", {"item_id": "ghee_plain_dosa"})
    assert det_res["success"] is True
    assert "product_knowledge" in det_res["item"] and "description" in det_res["item"]


def test_phase2_clarification_llm_projection_vs_full_ui_preservation():
    """Verifies Phase 2 separation: LLM 7-part context receives slim clarification while /clarification/current keeps full UI payload."""
    from conversation_memory import project_clarification_for_llm

    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"p2-clar-{uuid.uuid4()}"
    mem = engine.memory_manager.get_memory(sid)
    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=mem,
        state=engine.get_session_state(sid),
    )

    # 1. Ambiguous Masala Dosa + queued Maddur Vada (qty=2 for pack distinction)
    nav_res = ctx.execute_tool("navigate_kiosk", {
        "target_screen": "clarification",
        "clarification_query": "Masala Dosa",
        "intended_quantity": 1,
        "pending_requests": [{"query": "Maddur Vada", "quantity": 2}],
    })
    assert nav_res["success"] is True

    # Full UI clarification remains untouched in memory & /clarification/current
    full_clar = mem.get_clarification_state()
    assert full_clar is not None and len(full_clar["options"]) >= 6
    assert all("image" in o and "description" in o and "section_name" in o for o in full_clar["options"])

    # Layer C live context uses slim projection (significantly smaller, zero UI prose/images) while Layer A stays static
    sys_prompt = engine._build_system_prompt()
    assert "INTERACTION STATE:{" not in sys_prompt
    assert "CONVERSATION HISTORY" not in sys_prompt
    layer_c = engine._build_layer_c_live_context(
        memory=mem,
        effective_cart=[],
        merged_ui={},
        language_preference="AUTO",
    )
    llm_clar = layer_c["INTERACTION STATE"]["pending_clarification"]
    assert len(llm_clar["options"]) == len(full_clar["options"])
    assert all("image" not in o and "description" not in o and "section_name" not in o for o in llm_clar["options"])
    assert "candidates" not in llm_clar and "timestamp" not in llm_clar
    full_bytes = len(json.dumps(full_clar, ensure_ascii=False, separators=(",", ":")).encode())
    slim_bytes = len(json.dumps(llm_clar, ensure_ascii=False, separators=(",", ":")).encode())
    assert slim_bytes < full_bytes * 0.45

    # Resolve Masala Dosa -> advances queued Maddur Vada with pack semantics intact
    res_masala = ctx.execute_tool("resolve_clarification", {"action": "select", "item_id": "ghee_roast_masala_dosa"})
    assert res_masala["success"] is True
    assert res_masala["clarification"]["query"] == "Maddur Vada"
    vada_opts = {o["id"]: o for o in res_masala["clarification"]["options"]}
    assert vada_opts["maddur_vada_2"]["pack_size"] == 2
    assert vada_opts["maddur_vada_2"]["default_order_quantity"] == 1
    assert any(qo["order_quantity"] == 1 for qo in vada_opts["maddur_vada_2"]["quantity_options"])
    # Authoritative UI state in memory still has full pack_note, images, descriptions
    full_vada_clar = mem.get_clarification_state()
    assert any("pack_note" in o and "image" in o for o in full_vada_clar["options"])
    assert project_clarification_for_llm(full_vada_clar) == res_masala["clarification"]

    # Cart mutation while clarification active preserves full UI state, then cancellation restores cleanly
    res_coffee = ctx.execute_tool("modify_cart", {"operations": [{"op": "add", "item_id": "black_coffee", "quantity": 1}]})
    assert res_coffee["success"] is True
    assert len(ctx.cart) == 2

    # REST /clarification/current works end-to-end
    sid2 = client.post("/session/start").json()["session_id"]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=[
        {"ok": True, "provider": "gemini", "model": "m", "content": "", "tool_calls": [{"id": "c1", "name": "navigate_kiosk", "arguments": {"target_screen": "clarification", "clarification_query": "Set Dosa", "intended_quantity": 1}}], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "m", "content": "We have Ghee Set Dosa (₹80) and Ghee Pudi Set Dosa (₹90). Which one would you like?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
    ]):
        client.post("/message", json={"message": "One Set Dosa", "session_id": sid2})
    cur = client.get(f"/clarification/current?session_id={sid2}").json()["clarification"]
    assert cur["active"] is True and len(cur["options"]) == 2
    assert all("image" in o and "description" in o and "section_name" in o for o in cur["options"])
    cancel_r = client.post("/clarification/cancel", json={"session_id": sid2}).json()
    assert cancel_r["clarification"] is None


def test_phase1_state_aware_tool_capability_registry_and_final_round_zero_tools():
    """Verifies state-aware tool filtering across Round 1 states, Round 2 follow-ups, and 0-tool final pass."""
    from cashier_tools import ToolCapabilityRegistry

    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"p1-reg-{uuid.uuid4()}"
    mem = engine.memory_manager.get_memory(sid)

    def _new_ctx(cart_items=None):
        return TurnExecutionContext(
            session_id=sid,
            all_items=ALL_ITEMS_BY_ID,
            menu_structure=MENU_STRUCTURE,
            section_items_db=engine.section_items_db,
            initial_cart=cart_items or [],
            cart_mutator=None,
            orders_store={},
            memory=mem,
            state=engine.get_session_state(sid),
        )

    # Cold home, empty cart -> no checkout_control, no resolve_clarification, no modify_cart
    ctx0 = _new_ctx([])
    r1_tools, r1_choice = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=0, current_screen="home", memory=mem, cart_count=0, exec_ctx=ctx0
    )
    r1_names = {t["name"] for t in r1_tools}
    assert r1_choice == "auto"
    assert "browse_or_search_menu" in r1_names and "navigate_kiosk" in r1_names
    assert "resolve_clarification" not in r1_names
    assert "checkout_control" not in r1_names
    assert "modify_cart" not in r1_names

    # After unambiguous browse(order) in R1 -> R2 exposes modify_cart + navigate_kiosk (omits browse/policy/clarification)
    ctx0.begin_round()
    ctx0.execute_tool("browse_or_search_menu", {"query": "Black Coffee", "mode": "order", "intended_quantity": 1})
    r2_tools, r2_choice = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=1, current_screen="home", memory=mem, cart_count=0, exec_ctx=ctx0
    )
    r2_names = {t["name"] for t in r2_tools}
    assert r2_choice == "auto"
    assert "modify_cart" in r2_names
    assert "browse_or_search_menu" not in r2_names
    assert "get_restaurant_policy_or_order" not in r2_names
    assert "resolve_clarification" not in r2_names

    # After terminal modify_cart in R2 -> R3 exposes NO tools (0 bytes) for natural verbalization
    ctx0.begin_round()
    ctx0.execute_tool("modify_cart", {"operations": [{"op": "add", "item_id": "black_coffee", "quantity": 1}]})
    r3_tools, r3_choice = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=2, current_screen="home", memory=mem, cart_count=1, exec_ctx=ctx0
    )
    assert r3_tools == [] and r3_choice == "none"

    # Active clarification -> resolve_clarification IS exposed
    ctx_clar = _new_ctx(ctx0.cart)
    ctx_clar.execute_tool("navigate_kiosk", {"target_screen": "clarification", "clarification_query": "Set Dosa"})
    clar_tools, _ = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=0, current_screen="clarification", memory=mem, cart_count=1, exec_ctx=ctx_clar
    )
    clar_names = {t["name"] for t in clar_tools}
    assert "resolve_clarification" in clar_names
    assert "get_restaurant_policy_or_order" not in clar_names

    # Argument failure triggers recovery set instead of stripping tools
    ctx_err = _new_ctx(ctx0.cart)
    ctx_err.begin_round()
    ctx_err.record_external_tool_outcome("get_item_details", {"item_id": "bad"}, {"success": False, "error": "not found"})
    rec_tools, rec_choice = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=1, current_screen="menu_items", memory=mem, cart_count=1, exec_ctx=ctx_err
    )
    assert rec_choice == "auto"
    assert any(t["name"] == "browse_or_search_menu" for t in rec_tools)


def test_phase1_loop_passes_filtered_tools_and_omits_on_final_round(monkeypatch):
    """Verifies _process_message_inner forwards state-filtered tools on R1/R2 and [] on final verbalization round."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    sid = f"p1-loop-{uuid.uuid4()}"
    observed_calls = []

    def fake_gen(*args, **kwargs):
        observed_calls.append({
            "tools": [t["name"] for t in (kwargs.get("tools") or [])],
            "tool_choice": kwargs.get("tool_choice"),
        })
        if len(observed_calls) == 1:
            return {
                "ok": True, "provider": "gemini", "model": "mock", "content": "",
                "tool_calls": [{"id": "c1", "name": "browse_or_search_menu", "arguments": {"query": "Black Coffee", "mode": "order"}}],
                "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            }
        if len(observed_calls) == 2:
            return {
                "ok": True, "provider": "gemini", "model": "mock", "content": "",
                "tool_calls": [{"id": "c2", "name": "modify_cart", "arguments": {"operations": [{"op": "add", "item_id": "black_coffee", "quantity": 1}]}}],
                "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            }
        return {
            "ok": True, "provider": "gemini", "model": "mock",
            "content": "I have added one Black Coffee to your cart for ₹25.",
            "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None,
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_gen):
        res = client.post("/message", json={"message": "One Black Coffee", "session_id": sid}).json()

    assert res["intent"] == "add_to_cart"
    assert len(observed_calls) == 3
    assert "checkout_control" not in observed_calls[0]["tools"]
    assert "resolve_clarification" not in observed_calls[0]["tools"]
    assert "modify_cart" in observed_calls[1]["tools"]
    assert observed_calls[2]["tools"] == []
    assert observed_calls[2]["tool_choice"] == "none"


def test_phase3_deduplicate_browse_navigation_and_structured_display_context():
    """Verifies Phase 3: no duplicate displayed_items echo after browse, structured display IDs (no pipes), and screen-relevant gating."""
    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"p3-dedup-{uuid.uuid4()}"
    mem = engine.memory_manager.get_memory(sid)
    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=mem,
        state=engine.get_session_state(sid),
    )

    # 1. Browse masala dosas -> returns only named Masala Dosa variants (preserves all genuine variants, avoids unrelated attrition dumps)
    br = ctx.execute_tool("browse_or_search_menu", {"query": "masala dosa", "mode": "browse"})
    assert br["success"] is True
    assert 5 <= len(br["items"]) <= 10
    assert all("masala" in it["name"].lower() for it in br["items"])

    # 2. navigate_kiosk in same turn omits redundant displayed_items while keeping frontend state/options intact
    nav = ctx.execute_tool("navigate_kiosk", {"target_screen": "menu_items", "section_id": "dose_special"})
    assert nav["success"] is True
    assert "displayed_items" not in nav
    assert nav["item_count"] >= 20
    assert len(mem.last_options_shown) >= 20
    assert len(ctx.response_data_extras["options"]) == 8

    # 3. Structured CURRENTLY DISPLAYED OPTIONS in Layer C on menu_items uses explicit 'id' (zero pipe strings); Layer A stays static
    lc_menu = engine._build_layer_c_live_context(memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO")
    p2_obj = lc_menu["CURRENTLY DISPLAYED OPTIONS"]
    assert p2_obj["screen"] == "menu_items" and len(p2_obj["items"]) >= 20
    assert all("|" not in it["id"] and it["id"] in ALL_ITEMS_BY_ID for it in p2_obj["items"])

    # 4. When on cart or home or clarification, irrelevant menu items list is omitted from Layer C displayed options
    mem.update_screen_context(screen="cart")
    lc_cart = engine._build_layer_c_live_context(memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO")
    p2_cart = lc_cart["CURRENTLY DISPLAYED OPTIONS"]
    assert p2_cart.get("screen") == "cart"
    assert "items" not in p2_cart
    assert len(json.dumps(p2_cart)) < 100

    # 5. Standalone navigate_kiosk (without prior browse in turn) retains displayed_items
    ctx2 = TurnExecutionContext(
        session_id=f"p3-standalone-{uuid.uuid4()}",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=engine.memory_manager.get_memory(f"p3-standalone-{uuid.uuid4()}"),
        state={},
    )
    nav_alone = ctx2.execute_tool("navigate_kiosk", {"target_screen": "menu_items", "section_id": "hot_beverages"})
    assert nav_alone["success"] is True
    assert "displayed_items" in nav_alone and len(nav_alone["displayed_items"]) >= 5


def test_phase4_composite_find_and_order_partial_ambiguity_and_idempotency():
    """
    Verifies Phase 4 find_and_order_items:
    - Multi-item direct unambiguous order executes in 1 tool call (no browse->modify_cart hops)
    - Partial ambiguity ('One Masala Dosa and two Black Coffees') adds coffees ONCE and opens clarification for dosa
    - Resolving dosa clarification never duplicates already-added coffees
    - Identical in-turn retry does not double-add items
    """
    from cashier_tools import ToolCapabilityRegistry

    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"p4-comp-{uuid.uuid4()}"
    mem = engine.memory_manager.get_memory(sid)
    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=mem,
        state=engine.get_session_state(sid),
    )

    # 1. Partial ambiguity: 1 Masala Dosa (ambiguous) + 2 Black Coffees (unambiguous)
    ctx.begin_round()
    res = ctx.execute_tool("find_and_order_items", {
        "items": [
            {"query": "Masala Dosa", "quantity": 1},
            {"query": "Black Coffee", "quantity": 2},
        ]
    })
    assert res["success"] is True
    assert len(res["added"]) == 1 and res["added"][0]["id"] == "black_coffee" and res["added"][0]["quantity"] == 2
    assert res["cart_count"] == 2 and res["cart_total"] == 50.0
    assert res["clarification"]["active"] is True
    assert res["clarification"]["query"] == "Masala Dosa"
    assert res["clarification"].get("pending_requests", []) == []
    assert [r["id"] for r in res["clarification"]["resolved_selections"]] == ["black_coffee"]
    # Next round after find_and_order_items has 0 tools for natural verbalization
    r2_tools, r2_choice = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=1, current_screen=mem.active_screen, memory=mem, cart_count=2, exec_ctx=ctx
    )
    assert r2_tools == [] and r2_choice == "none"

    # Retry identical composite call inside same turn -> prevented cleanly without doubling cart
    retry_res = ctx.execute_tool("find_and_order_items", {
        "items": [
            {"query": "Masala Dosa", "quantity": 1},
            {"query": "Black Coffee", "quantity": 2},
        ]
    })
    assert retry_res["duplicate_prevented"] is True
    assert calculate_cart_totals(ctx.cart) == (2, 50.0)

    # Resolving Masala Dosa must add Ghee Roast Masala Dosa ONCE and NEVER duplicate Black Coffee
    ctx2 = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=ctx.cart,
        cart_mutator=None,
        orders_store={},
        memory=mem,
        state=engine.get_session_state(sid),
    )
    ctx2.begin_round()
    res_clar = ctx2.execute_tool("resolve_clarification", {"action": "select", "item_id": "ghee_roast_masala_dosa"})
    assert res_clar["success"] is True
    assert res_clar["cart_count"] == 3 and res_clar["cart_total"] == 145.0
    coffee_line = next(i for i in ctx2.cart if i["id"] == "black_coffee")
    assert coffee_line["quantity"] == 2

    # Multi-item unambiguous order executes directly in 1 call (2 rounds total with final LLM reply)
    res_multi = ctx2.execute_tool("find_and_order_items", {
        "items": [
            {"query": "Ghee Plain Dosa", "quantity": 2},
            {"query": "Badam Milk", "quantity": 1},
        ]
    })
    assert res_multi["success"] is True and len(res_multi["added"]) == 2
    assert res_multi["cart_count"] == 6 and res_multi["cart_total"] == 310.0

    # Unavailable and non-menu items stay strictly rejected (zero blind add)
    res_unavail = ctx2.execute_tool("find_and_order_items", {"items": [{"query": "Coffee / Tea", "quantity": 1}, {"query": "Burger", "quantity": 1}]})
    assert res_unavail["cart_count"] == 6
    assert len(res_unavail.get("unavailable") or []) == 1
    assert res_unavail.get("not_found") == ["Burger"]


def test_phase5_prompt_variant_retention_and_structural_comparison():
    """Verifies Variant A remains production default while Variants A/B/C emit static Layer A and Layer C stays separate."""
    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"p5-var-{uuid.uuid4()}"
    mem = engine.memory_manager.get_memory(sid)

    p_a = engine._build_system_prompt(memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO", variant="A")
    p_b = engine._build_system_prompt(memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO", variant="B")
    p_c = engine._build_system_prompt(memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO", variant="C")
    p_default = engine._build_system_prompt(memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO")

    assert p_default == p_a
    assert len(p_b) < len(p_a) and len(p_c) < len(p_b)
    for txt in (p_a, p_b, p_c):
        assert "CATALOGUE DIRECTORY" in txt
        assert "find_and_order_items" in txt
        assert "CONVERSATION HISTORY" not in txt
        assert "LIVE AUTHORITATIVE CART" not in txt

    user_turn = engine._format_user_turn_with_layer_c(
        raw_msg="What dosas do you have?",
        layer_c=engine._build_layer_c_live_context(
            memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO"
        ),
        language_preference="AUTO",
    )
    assert "CURRENTLY DISPLAYED OPTIONS" in user_turn
    assert "INTERACTION STATE" in user_turn
    assert "LANGUAGE PREFERENCE: AUTO" in user_turn


def test_system_prompt_active_category_preference_and_override_guidance(monkeypatch):
    """Verifies Layer A encodes active-category rules and Layer C injects live category/section into user context."""
    monkeypatch.setenv("PRASADAM_PROMPT_VARIANT", "A")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"ctx-prompt-{uuid.uuid4()}"
    engine.sync_ui_screen(sid, "menu_items", {"section_id": "north_indian_rice_items", "category_id": "meals_and_rice"})
    mem = engine.memory_manager.get_memory(sid)
    prompt = engine._build_system_prompt(variant="A")
    layer_c_str = engine._format_user_turn_with_layer_c(
        raw_msg="What Chinese items do you have?",
        layer_c=engine._build_layer_c_live_context(
            memory=mem,
            effective_cart=[],
            merged_ui={"category_id": "meals_and_rice", "section_id": "north_indian_rice_items"},
            language_preference="AUTO",
        ),
        language_preference="AUTO",
    )

    assert '"category_id":"meals_and_rice"' in layer_c_str
    assert '"section_id":"north_indian_rice_items"' in layer_c_str
    assert "CURRENTLY DISPLAYED OPTIONS:{" not in prompt
    assert "chinese_rice_items" in prompt
    assert "prefer a matching section within that currently active category if one exists" in prompt
    assert "must override the active category preference" in prompt

    # Deterministic end-to-end checks for the 4 context scenarios (broad Rice -> chinese_rice_items,
    # explicit starters override -> chinese_starters, negative rice override -> chinese_starters,
    # and tea follow-up -> sugarless_tea retaining hot_beverages).
    def _run_mocked_turn(session_id, utterance, screen, ui_ctx, script):
        idx = 0
        captured = []

        def fake_gen(*args, **kwargs):
            nonlocal idx
            captured.append({
                "system_prompt": kwargs.get("system_prompt", ""),
                "messages": list(kwargs.get("messages") or []),
            })
            out = script[idx]
            idx += 1
            return out

        with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_gen):
            res = client.post(
                "/message",
                json={
                    "message": utterance,
                    "session_id": session_id,
                    "screen": screen,
                    "ui_context": ui_ctx,
                },
            ).json()
        return res, captured

    # 1. Broad request while browsing North Indian Rice -> chinese_rice_items
    s1 = f"ctx-s1-{uuid.uuid4()}"
    client.post("/screen", json={"screen": "menu_items", "section_id": "north_indian_rice_items", "category_id": "meals_and_rice", "session_id": s1})
    r1, p1 = _run_mocked_turn(
        s1,
        "What Chinese items do you have?",
        "menu_items",
        {"category_id": "meals_and_rice", "section_id": "north_indian_rice_items"},
        [
            {"ok": True, "provider": "gemini", "model": "mock", "content": "", "tool_calls": [{"id": "t1", "name": "browse_or_search_menu", "arguments": {"category_id": "meals_and_rice", "section_id": "chinese_rice_items", "mode": "browse"}}], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
            {"ok": True, "provider": "gemini", "model": "mock", "content": "", "tool_calls": [{"id": "t2", "name": "navigate_kiosk", "arguments": {"target_screen": "menu_items", "section_id": "chinese_rice_items"}}], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
            {"ok": True, "provider": "gemini", "model": "mock", "content": "We have Veg Fried Rice (₹115) and Hakka Noodles (₹160) in Chinese Rice Items.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        ],
    )
    assert '"category_id":"meals_and_rice"' in p1[0]["messages"][-1]["content"]
    assert p1[0]["system_prompt"] == p1[1]["system_prompt"] == p1[2]["system_prompt"]
    assert r1["data"]["section_id"] == "chinese_rice_items"
    assert r1["data"]["category_id"] == "meals_and_rice"
    assert r1["actions"][0]["payload"]["section_id"] == "chinese_rice_items"

    # 2 & 3. Explicit Chinese starters & "I don't want rice..." override -> chinese_starters
    for utt in ("What Chinese starters do you have?", "I don't want rice. What Chinese snacks do you have?"):
        sb = f"ctx-sb-{uuid.uuid4()}"
        client.post("/screen", json={"screen": "menu_items", "section_id": "north_indian_rice_items", "category_id": "meals_and_rice", "session_id": sb})
        rb, pb = _run_mocked_turn(
            sb,
            utt,
            "menu_items",
            {"category_id": "meals_and_rice", "section_id": "north_indian_rice_items"},
            [
                {"ok": True, "provider": "gemini", "model": "mock", "content": "", "tool_calls": [{"id": "t1", "name": "browse_or_search_menu", "arguments": {"section_id": "chinese_starters", "category_id": "starters_and_sides", "mode": "browse"}}], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
                {"ok": True, "provider": "gemini", "model": "mock", "content": "", "tool_calls": [{"id": "t2", "name": "navigate_kiosk", "arguments": {"target_screen": "menu_items", "section_id": "chinese_starters"}}], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
                {"ok": True, "provider": "gemini", "model": "mock", "content": "We have Gobi Manchurian (₹100) and Gobi Chilly (₹150) in Chinese Starters.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
            ],
        )
        assert "must override the active category preference" in pb[0]["system_prompt"]
        assert rb["data"]["section_id"] == "chinese_starters"
        assert rb["data"]["category_id"] == "starters_and_sides"

    # 4. Follow-up "Can I get sugar-free?" while browsing tea -> sugarless_tea, stays on hot_beverages
    sc = f"ctx-sc-{uuid.uuid4()}"
    client.post("/screen", json={"screen": "menu_items", "section_id": "hot_beverages", "category_id": "beverages_and_sweets", "session_id": sc})
    rc, pc = _run_mocked_turn(
        sc,
        "Can I get sugar-free?",
        "menu_items",
        {"category_id": "beverages_and_sweets", "section_id": "hot_beverages"},
        [
            {"ok": True, "provider": "gemini", "model": "mock", "content": "", "tool_calls": [{"id": "t1", "name": "browse_or_search_menu", "arguments": {"query": "sugar-free", "section_id": "hot_beverages", "mode": "browse"}}], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
            {"ok": True, "provider": "gemini", "model": "mock", "content": "", "tool_calls": [{"id": "t2", "name": "get_item_details", "arguments": {"item_id": "sugarless_tea"}}], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
            {"ok": True, "provider": "gemini", "model": "mock", "content": "We have Sugarless Tea (₹25) prepared without added sugar.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        ],
    )
    assert '"section_id":"hot_beverages"' in pc[0]["messages"][-1]["content"]
    assert rc["screen"] == "menu_items"
    assert rc["actions"] == []
    assert rc["data"]["section_id"] == "hot_beverages"
    assert "sugarless_tea" in conversation_engine.memory_manager.get_memory(sc).recently_discussed_items


def test_browse_discovery_navigates_from_categories_even_without_explicit_navigate_kiosk():
    """Reproduces /Categories + 'ಸ್ನ್ಯಾಕ್ಸ್ ಎಲ್ಲಿದೆ' navigation failure and verifies non-nav guards."""
    from cashier_tools import ToolCapabilityRegistry

    def _run_turn(session_id, utterance, screen, ui_ctx, script):
        idx = 0
        observed = []

        def fake_gen(*args, **kwargs):
            nonlocal idx
            observed.append({
                "tools": [t["name"] for t in (kwargs.get("tools") or [])],
                "tool_choice": kwargs.get("tool_choice"),
            })
            out = script[idx]
            idx += 1
            return out

        with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_gen):
            res = client.post(
                "/message",
                json={
                    "message": utterance,
                    "session_id": session_id,
                    "screen": screen,
                    "language_preference": "AUTO",
                    "input_modality": "voice",
                    "ui_context": ui_ctx,
                },
            ).json()
        return res, observed

    kn_snacks_msg = "ಸ್ನ್ಯಾಕ್ಸ್ ವಿಭಾಗದಲ್ಲಿ ಮದ್ದೂರ್ ವಡೆ (₹35), ಗೋಳಿ ಬಜ್ಜಿ (₹65) ಮತ್ತು ಬಾಳೆಕಾಯಿ ಬಜ್ಜಿ (₹45) ಲಭ್ಯವಿದೆ."

    # 1. Exact browser failure mode: browse_or_search_menu(query='snacks', mode='browse') without Round-2 navigate_kiosk
    s1 = f"nav-snacks-1-{uuid.uuid4()}"
    client.post("/screen", json={"screen": "categories", "session_id": s1})
    r1, obs1 = _run_turn(
        s1,
        "ಸ್ನ್ಯಾಕ್ಸ್ ಎಲ್ಲಿದೆ",
        "categories",
        {"route": "/Categories"},
        [
            {
                "ok": True, "provider": "gemini", "model": "mock", "content": "",
                "tool_calls": [{"id": "t1", "name": "browse_or_search_menu", "arguments": {"query": "snacks", "mode": "browse"}}],
                "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
            {
                "ok": True, "provider": "gemini", "model": "mock",
                "content": kn_snacks_msg,
                "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
        ],
    )
    assert "navigate_kiosk" in obs1[1]["tools"]
    assert r1["screen"] == "menu_items"
    assert r1["intent"] == "show_section"
    assert r1["language"] == "kn"
    assert r1["message"] == kn_snacks_msg
    assert r1["data"]["section_id"] == "bajji_pakoda_snacks"
    assert r1["data"]["category_id"] == "south_indian_favourites"
    assert r1["actions"] == [
        {
            "type": "navigate",
            "payload": {
                "screen": "menu_items",
                "section_id": "bajji_pakoda_snacks",
                "category_id": "south_indian_favourites",
            },
        }
    ]

    # 2. section_id passed with omitted mode (defaults to 'order'): R2 STILL exposes navigate_kiosk & fallback navigates
    s2 = f"nav-snacks-2-{uuid.uuid4()}"
    client.post("/screen", json={"screen": "categories", "session_id": s2})
    r2, obs2 = _run_turn(
        s2,
        "ಸ್ನ್ಯಾಕ್ಸ್ ಎಲ್ಲಿದೆ",
        "categories",
        {"route": "/Categories"},
        [
            {
                "ok": True, "provider": "gemini", "model": "mock", "content": "",
                "tool_calls": [{"id": "t1", "name": "browse_or_search_menu", "arguments": {"section_id": "bajji_pakoda_snacks"}}],
                "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
            {
                "ok": True, "provider": "gemini", "model": "mock",
                "content": kn_snacks_msg,
                "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
        ],
    )
    assert "navigate_kiosk" in obs2[1]["tools"]
    assert r2["screen"] == "menu_items"
    assert r2["data"]["section_id"] == "bajji_pakoda_snacks"
    assert len(r2["actions"]) == 1 and r2["actions"][0]["payload"]["section_id"] == "bajji_pakoda_snacks"

    # 3. Direct unit check on ToolCapabilityRegistry for section/category browse without mode='browse'
    eng = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid_reg = f"reg-sec-{uuid.uuid4()}"
    mem_reg = eng.memory_manager.get_memory(sid_reg)
    ctx_reg = TurnExecutionContext(
        session_id=sid_reg,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=eng.section_items_db,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=mem_reg,
        state=eng.get_session_state(sid_reg),
    )
    ctx_reg.begin_round()
    ctx_reg.execute_tool("browse_or_search_menu", {"section_id": "bajji_pakoda_snacks"})
    sec_r2_tools, _ = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=1, current_screen="categories", memory=mem_reg, cart_count=0, exec_ctx=ctx_reg
    )
    assert "navigate_kiosk" in {t["name"] for t in sec_r2_tools}

    # 4. Subset attribute filter displays ONLY matching items in browse_selection;
    # browsing a category/section from /cart navigates there, while non-menu queries stay on /cart.
    s_attr = f"nav-attr-{uuid.uuid4()}"
    client.post("/screen", json={"screen": "categories", "session_id": s_attr})
    r_attr, _ = _run_turn(
        s_attr,
        "What mild crispy dishes do you have?",
        "categories",
        {"route": "/Categories"},
        [
            {
                "ok": True, "provider": "gemini", "model": "mock", "content": "",
                "tool_calls": [{"id": "t1", "name": "browse_or_search_menu", "arguments": {"query": "crispy", "spice_level": "mild", "mode": "browse"}}],
                "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
            {
                "ok": True, "provider": "gemini", "model": "mock",
                "content": "We have Goli Bajje (₹65) and Ghee Roast Masala Dosa (₹95).",
                "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
        ],
    )
    assert r_attr["screen"] == "clarification"
    assert r_attr["data"]["clarification"]["display_mode"] == "browse_selection"
    assert len(r_attr["data"]["clarification"]["options"]) >= 1

    s_cart_scr = f"nav-cart-{uuid.uuid4()}"
    client.post("/screen", json={"screen": "cart", "session_id": s_cart_scr})
    r_cart_non_menu, _ = _run_turn(
        s_cart_scr,
        "Are you pure veg?",
        "cart",
        {"route": "/cart"},
        [
            {
                "ok": True, "provider": "gemini", "model": "mock", "content": "",
                "tool_calls": [{"id": "t_pol", "name": "get_restaurant_policy_or_order", "arguments": {"topic": "vegetarian"}}],
                "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
            {
                "ok": True, "provider": "gemini", "model": "mock",
                "content": "Yes, we are a 100% pure vegetarian restaurant.",
                "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
        ],
    )
    assert r_cart_non_menu["screen"] == "cart"
    assert r_cart_non_menu["actions"] == []

    r_cart_scr, _ = _run_turn(
        s_cart_scr,
        "Do you have snacks?",
        "cart",
        {"route": "/cart"},
        [
            {
                "ok": True, "provider": "gemini", "model": "mock", "content": "",
                "tool_calls": [{"id": "t1", "name": "browse_or_search_menu", "arguments": {"query": "snacks", "mode": "browse"}}],
                "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
            {
                "ok": True, "provider": "gemini", "model": "mock",
                "content": "Yes, we have Goli Bajje (₹65) and Maddur Vada (₹35).",
                "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
        ],
    )
    assert r_cart_scr["screen"] == "menu_items"
    assert r_cart_scr["data"]["section_id"] == "bajji_pakoda_snacks"
    assert r_cart_scr["actions"] == [
        {
            "type": "navigate",
            "payload": {
                "screen": "menu_items",
                "section_id": "bajji_pakoda_snacks",
                "category_id": "south_indian_favourites",
            },
        }
    ]

    s_order = f"nav-ord-{uuid.uuid4()}"
    client.post("/screen", json={"screen": "categories", "session_id": s_order})
    r_order, _ = _run_turn(
        s_order,
        "Add one black coffee",
        "categories",
        {"route": "/Categories"},
        [
            {
                "ok": True, "provider": "gemini", "model": "mock", "content": "",
                "tool_calls": [{"id": "t1", "name": "find_and_order_items", "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]}}],
                "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
            {
                "ok": True, "provider": "gemini", "model": "mock",
                "content": "Added 1 Black Coffee (₹25) to your cart.",
                "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None,
            },
        ],
    )
    assert r_order["intent"] == "add_to_cart"
    assert r_order["screen"] == "categories"
    assert [a["type"] for a in r_order["actions"]] == ["add_to_cart"]


def test_phase_a_three_layer_continuity_role_sequencing_and_session_isolation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    """
    Phase A Three-Layer Verification:
    - Layer A (`systemInstruction`) is byte-for-byte identical across turns, screens, carts, and rounds.
    - Layer B (`contents[]` history) grows chronologically without duplicating current user utterance or leaking stale carts into tools.
    - Layer C (`LIVE KIOSK CONTEXT`) updates screen, references, preferences, cart, and pending clarification per turn.
    - Role sequencing preserves alternating user/model turns, opaque `thoughtSignature`, and valid `functionResponse` parts.
    - Sessions stay strictly isolated (zero leakage across sessions).
    - Pref instrumentation records `system_instruction_bytes`, `tool_schema_bytes`, `contents_bytes`, `layer_a_hash`, and `cached_tokens`.
    """
    from perf_instrumentation import perf_store

    sid_a = f"pA-iso-a-{uuid.uuid4()}"
    sid_b = f"pA-iso-b-{uuid.uuid4()}"
    client.post("/session/start")

    seen_http_payloads = []
    scripted_http = [
        # Turn 1 (browse dosas): R1 tool call (with thoughtSignature) -> R2 spoken
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"name": "browse_or_search_menu", "args": {"section_id": "dose_special", "mode": "browse"}, "id": "tc_1a"}, "thoughtSignature": "sig_r1_dosa"},
            {"functionCall": {"name": "navigate_kiosk", "args": {"target_screen": "menu_items", "section_id": "dose_special"}, "id": "tc_1b"}},
        ]}}], "usageMetadata": {"promptTokenCount": 2800, "cachedContentTokenCount": 0, "candidatesTokenCount": 60, "totalTokenCount": 2860}},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "We have Ghee Plain Dosa (₹70), Ghee Roast Masala Dosa (₹95), and more in Dose Special."}
        ]}}], "usageMetadata": {"promptTokenCount": 3200, "cachedContentTokenCount": 1400, "candidatesTokenCount": 30, "totalTokenCount": 3230}},
        # Turn 2 (add 1 Ghee Plain Dosa): R1 tool call -> R2 spoken
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"name": "find_and_order_items", "args": {"items": [{"query": "Ghee Plain Dosa", "quantity": 1}]}, "id": "tc_2"}}
        ]}}], "usageMetadata": {"promptTokenCount": 3400, "cachedContentTokenCount": 1400, "candidatesTokenCount": 25, "totalTokenCount": 3425}},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "I have added 1 Ghee Plain Dosa (₹70) to your cart."}
        ]}}], "usageMetadata": {"promptTokenCount": 2600, "cachedContentTokenCount": 0, "candidatesTokenCount": 22, "totalTokenCount": 2622}},
        # Turn 3 ("Make it two." -> resolve reference via Layer B/C -> modify_cart): R1 tool call -> R2 spoken
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"name": "modify_cart", "args": {"operations": [{"op": "set_quantity", "item_id": "ghee_plain_dosa", "quantity": 2}]}, "id": "tc_3"}}
        ]}}], "usageMetadata": {"promptTokenCount": 3600, "cachedContentTokenCount": 1400, "candidatesTokenCount": 24, "totalTokenCount": 3624}},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "Updated Ghee Plain Dosa quantity to 2; your cart total is ₹140."}
        ]}}], "usageMetadata": {"promptTokenCount": 2700, "cachedContentTokenCount": 0, "candidatesTokenCount": 20, "totalTokenCount": 2720}},
        # Turn 4 (Kannada+English mix: "Also ಒಂದು Black Coffee ಕೊಡಿ"): R1 tool call -> R2 spoken
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"name": "find_and_order_items", "args": {"items": [{"query": "Black Coffee", "quantity": 1}]}, "id": "tc_4"}}
        ]}}], "usageMetadata": {"promptTokenCount": 3700, "cachedContentTokenCount": 1400, "candidatesTokenCount": 24, "totalTokenCount": 3724}},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "ನಿಮ್ಮ ಕಾರ್ಟ್‌ಗೆ ಒಂದು Black Coffee ಸೇರಿಸಲಾಗಿದೆ. ಒಟ್ಟು ಮೊತ್ತ ₹165."}
        ]}}], "usageMetadata": {"promptTokenCount": 2800, "cachedContentTokenCount": 0, "candidatesTokenCount": 25, "totalTokenCount": 2825}},
        # Session B Turn 1 (completely isolated session): R1 tool call -> R2 spoken
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"functionCall": {"name": "browse_or_search_menu", "args": {"section_id": "hot_beverages", "mode": "browse"}, "id": "tc_b1"}},
        ]}}], "usageMetadata": {"promptTokenCount": 2700, "cachedContentTokenCount": 0, "candidatesTokenCount": 20, "totalTokenCount": 2720}},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [
            {"text": "We have Black Coffee (₹25) and Jaggery Coffee (₹25) in Hot Beverages."}
        ]}}], "usageMetadata": {"promptTokenCount": 2500, "cachedContentTokenCount": 0, "candidatesTokenCount": 22, "totalTokenCount": 2522}},
    ]

    old_gem = conversation_engine.model_adapter.gemini_key
    old_groq = conversation_engine.model_adapter.groq_key
    old_rl = conversation_engine.model_adapter._gemini_rate_limited_until
    conversation_engine.model_adapter.gemini_key = "fake_gem_key_phase_a"
    conversation_engine.model_adapter.groq_key = ""
    conversation_engine.model_adapter._gemini_rate_limited_until = 0.0

    def fake_urlopen(req, timeout=10.0):
        body = json.loads(req.data.decode("utf-8"))
        seen_http_payloads.append(body)
        idx = len(seen_http_payloads) - 1
        return _fake_http_response(scripted_http[idx])

    try:
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            r1 = client.post("/message", json={"message": "Show me dosas.", "session_id": sid_a, "interaction_id": "pa-t1"}).json()
            r2 = client.post("/message", json={"message": "Give me one Ghee Plain Dosa.", "session_id": sid_a, "interaction_id": "pa-t2"}).json()
            r3 = client.post("/message", json={"message": "Make it two.", "session_id": sid_a, "interaction_id": "pa-t3"}).json()
            r4 = client.post("/message", json={"message": "Also ಒಂದು Black Coffee ಕೊಡಿ", "session_id": sid_a, "interaction_id": "pa-t4"}).json()
            rb = client.post("/message", json={"message": "What coffee do you have?", "session_id": sid_b, "interaction_id": "pa-b1"}).json()
    finally:
        conversation_engine.model_adapter.gemini_key = old_gem
        conversation_engine.model_adapter.groq_key = old_groq
        conversation_engine.model_adapter._gemini_rate_limited_until = old_rl

    assert r1["screen"] == "menu_items" and r1["data"]["section_id"] == "dose_special"
    assert r2["data"]["cart_count"] == 1 and r2["data"]["cart_total"] == 70.0
    assert r3["data"]["cart_count"] == 2 and r3["data"]["cart_total"] == 140.0
    assert r4["data"]["cart_count"] == 3 and r4["data"]["cart_total"] == 165.0
    assert r4["language"] == "kn"
    assert rb["data"]["cart_count"] == 0 and rb["data"]["cart_total"] == 0.0

    # 1. Layer A identical byte-for-byte across ALL 10 HTTP calls (4 turns R1+R2 + Session B)
    sys_texts = [p["systemInstruction"]["parts"][0]["text"] for p in seen_http_payloads]
    assert len(set(sys_texts)) == 1
    assert "CONVERSATION HISTORY" not in sys_texts[0]
    assert "LIVE AUTHORITATIVE CART" not in sys_texts[0]

    # 2. Check dynamic tool registry remains active (R1 tools != R2 stripped 0-tool verbalization)
    assert "tools" in seen_http_payloads[0] and len(seen_http_payloads[0]["tools"][0]["functionDeclarations"]) >= 5
    assert "tools" not in seen_http_payloads[1]
    assert "tools" in seen_http_payloads[4]
    assert "tools" not in seen_http_payloads[5]

    # 3. Verify Turn 1 Round 2 preserves thoughtSignature + alternating user/model/user roles
    t1_r2_contents = seen_http_payloads[1]["contents"]
    assert [c["role"] for c in t1_r2_contents] == ["user", "model", "user"]
    assert t1_r2_contents[1]["parts"][0]["thoughtSignature"] == "sig_r1_dosa"
    fn_resps = [pt for pt in t1_r2_contents[2]["parts"] if "functionResponse" in pt]
    assert len(fn_resps) == 2 and any("text" in pt for pt in t1_r2_contents[2]["parts"])

    # 4. Verify Turn 3 Round 1 has chronological Layer B turns + NO duplicate current user utterance + live Layer C
    t3_r1_contents = seen_http_payloads[4]["contents"]
    assert [c["role"] for c in t3_r1_contents] == ["user", "model", "user", "model", "user"]
    assert t3_r1_contents[0]["parts"][0]["text"] == "Show me dosas."
    assert t3_r1_contents[2]["parts"][0]["text"] == "Give me one Ghee Plain Dosa."
    assert '"last_added_item_id":"ghee_plain_dosa"' in t3_r1_contents[4]["parts"][0]["text"]
    assert "Make it two." in t3_r1_contents[4]["parts"][0]["text"]
    assert sum(1 for c in t3_r1_contents if "Make it two." in json.dumps(c)) == 1

    # 5. Verify Session B has zero leakage of Session A's dialogue, references, or cart
    sb_contents_txt = json.dumps(seen_http_payloads[8]["contents"], ensure_ascii=False)
    assert "Show me dosas." not in sb_contents_txt
    assert "ghee_plain_dosa" not in sb_contents_txt
    assert "LIVE AUTHORITATIVE CART:empty" in sb_contents_txt

    # 6. Verify perf_instrumentation captured Layer A hash, breakdown bytes & cached_tokens
    tr = perf_store.get("pa-t3").summarize()
    assert tr["token_usage"]["cached_tokens"] == 1400
    assert len(tr["llm_calls"]) == 2
    assert tr["llm_calls"][0]["layer_a_hash"] == tr["llm_calls"][1]["layer_a_hash"]
    assert tr["llm_calls"][0]["system_instruction_bytes"] == tr["llm_calls"][1]["system_instruction_bytes"]
    assert tr["llm_calls"][0]["tool_schema_bytes"] > 0 and tr["llm_calls"][1]["tool_schema_bytes"] == 0
    assert tr["llm_calls"][1]["contents_bytes"] > tr["llm_calls"][0]["contents_bytes"]


# ==============================================================================
# Experimental Gemini Interactions API Tests (A–F)
# ==============================================================================

def _fake_http_error(code: int, payload: dict, url: str = "https://generativelanguage.googleapis.com/v1beta/interactions"):
    body = json.dumps(payload).encode("utf-8")
    return urllib.error.HTTPError(
        url=url,
        code=code,
        msg=f"HTTP {code}",
        hdrs={},
        fp=io.BytesIO(body),
    )


def test_gemini_adapter_selection_and_missing_adapter_safety(monkeypatch):
    """Default GEMINI_ADAPTER remains generate_content; 'interactions' is strictly opt-in and never silently falls back."""
    monkeypatch.delenv("GEMINI_ADAPTER", raising=False)
    assert conversation_engine._resolve_gemini_adapter() == "generate_content"
    monkeypatch.setenv("GEMINI_ADAPTER", "interactions")
    assert conversation_engine._resolve_gemini_adapter() == "interactions"
    assert conversation_engine._resolve_gemini_adapter("generate_content") == "generate_content"

    # If interactions adapter is unavailable when explicitly requested, fail safely (no silent generate_content fallback)
    sid = f"test-int-missing-{uuid.uuid4().hex[:8]}"
    old_adapter = conversation_engine.interactions_adapter
    conversation_engine.interactions_adapter = None
    try:
        with patch.object(conversation_engine.model_adapter, "generate_with_tools") as mock_gc:
            res = conversation_engine.process_message(
                message="Hello, what dosas do you have?",
                session_id=sid,
                gemini_adapter="interactions",
                interaction_id="int-missing-1",
            )
        mock_gc.assert_not_called()
        assert res.data.get("provider_outage") is True
    finally:
        conversation_engine.interactions_adapter = old_adapter
        conversation_engine.memory_manager.reset_session(sid)


def test_interactions_tests_a_to_e_continuity_clarification_multilingual_isolation(monkeypatch):
    """
    Covers Tests A-E for experimental GEMINI_ADAPTER=interactions:
    - A: previous_interaction_id chaining with zero Layer B re-transmission on Turn 2+
    - B: Direct ordering + cart query with deterministic totals
    - C: Clarification trigger & follow-up option resolution
    - D: Kannada Unicode + Romanized Kannada code-switching
    - E: Session isolation across order completion & /session/start reset
    """
    from perf_instrumentation import perf_store

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake_interactions_key_a_to_e")
    monkeypatch.setenv("GEMINI_ADAPTER", "interactions")
    if conversation_engine.interactions_adapter is not None:
        conversation_engine.interactions_adapter._rate_limited_until = 0.0

    sid_a = f"test-int-a-{uuid.uuid4().hex[:8]}"
    sid_b = f"test-int-b-{uuid.uuid4().hex[:8]}"
    seen_payloads = []

    scripted = [
        # --- Session A Turn 1: "What dosas do you have?" (R1 tool call -> R2 text) ---
        {
            "id": "int_a1_r1",
            "status": "requires_action",
            "steps": [
                {"type": "thought", "signature": "th_a1"},
                {"id": "call_a1", "type": "function_call", "name": "browse_or_search_menu", "arguments": {"section_id": "dose_special", "mode": "browse"}},
            ],
            "usage": {"total_input_tokens": 3100, "total_output_tokens": 18, "total_tokens": 3118},
        },
        {
            "id": "int_a1_r2",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "We have Ghee Plain Dosa (₹70) and Ghee Set Dosa in Dose Special."}]}],
            "usage": {"total_input_tokens": 3400, "total_cached_tokens": 1200, "total_output_tokens": 20, "total_tokens": 3420},
        },
        # --- Session A Turn 2: "Which one is popular?" (single turn, no tools) ---
        {
            "id": "int_a2_r1",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Ghee Plain Dosa (₹70) is very popular."}]}],
            "usage": {"total_input_tokens": 1400, "total_cached_tokens": 800, "total_output_tokens": 15, "total_tokens": 1415},
        },
        # --- Session A Turn 3: "Give me one." -> adds Ghee Plain Dosa (R1 tool -> R2 text) ---
        {
            "id": "int_a3_r1",
            "status": "requires_action",
            "steps": [
                {"id": "call_a3", "type": "function_call", "name": "find_and_order_items", "arguments": {"items": [{"query": "Ghee Plain Dosa", "quantity": 1}]}},
            ],
            "usage": {"total_input_tokens": 1900, "total_output_tokens": 22, "total_tokens": 1922},
        },
        {
            "id": "int_a3_r2",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Added 1 Ghee Plain Dosa (₹70) to your cart."}]}],
            "usage": {"total_input_tokens": 2050, "total_cached_tokens": 900, "total_output_tokens": 16, "total_tokens": 2066},
        },
        # --- Session A Turn 4: "Make it two." -> modify_cart set_quantity=2 ---
        {
            "id": "int_a4_r1",
            "status": "requires_action",
            "steps": [
                {"id": "call_a4", "type": "function_call", "name": "modify_cart", "arguments": {"operations": [{"op": "set_quantity", "item_id": "ghee_plain_dosa", "quantity": 2}]}},
            ],
            "usage": {"total_input_tokens": 1950, "total_output_tokens": 24, "total_tokens": 1974},
        },
        {
            "id": "int_a4_r2",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Updated to 2 Ghee Plain Dosa. Cart total is ₹140."}]}],
            "usage": {"total_input_tokens": 2100, "total_output_tokens": 18, "total_tokens": 2118},
        },
        # --- Session A Turn 5 (Test C Clarification): "Give me one Set Dosa." ---
        {
            "id": "int_a5_r1",
            "status": "requires_action",
            "steps": [
                {"id": "call_a5", "type": "function_call", "name": "find_and_order_items", "arguments": {"items": [{"query": "Set Dosa", "quantity": 1}]}},
            ],
            "usage": {"total_input_tokens": 2000, "total_output_tokens": 20, "total_tokens": 2020},
        },
        {
            "id": "int_a5_r2",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Would you like Ghee Set Dosa or Ghee Pudi Set Dosa?"}]}],
            "usage": {"total_input_tokens": 2200, "total_output_tokens": 16, "total_tokens": 2216},
        },
        # --- Session A Turn 6 (Test D Kannada + Romanized Kannada): "ಒಂದು Black Coffee ಕೊಡಿ" ---
        {
            "id": "int_a6_r1",
            "status": "requires_action",
            "steps": [
                {"id": "call_a6", "type": "function_call", "name": "find_and_order_items", "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]}},
            ],
            "usage": {"total_input_tokens": 2050, "total_output_tokens": 22, "total_tokens": 2072},
        },
        {
            "id": "int_a6_r2",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "ಒಂದು Black Coffee ಸೇರಿಸಲಾಗಿದೆ. ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ 3 ಐಟಂಗಳು, ಒಟ್ಟು ₹165."}]}],
            "usage": {"total_input_tokens": 2150, "total_output_tokens": 24, "total_tokens": 2174},
        },
        # --- Session B Turn 1 (Test E Isolation after reset/new customer): "What coffee do you have?" ---
        {
            "id": "int_b1_r1",
            "status": "requires_action",
            "steps": [
                {"id": "call_b1", "type": "function_call", "name": "browse_or_search_menu", "arguments": {"section_id": "hot_beverages", "mode": "browse"}},
            ],
            "usage": {"total_input_tokens": 3050, "total_output_tokens": 18, "total_tokens": 3068},
        },
        {
            "id": "int_b1_r2",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "We have Black Coffee (₹25) and Jaggery Coffee (₹25)."}]}],
            "usage": {"total_input_tokens": 3250, "total_output_tokens": 18, "total_tokens": 3268},
        },
    ]

    def fake_urlopen(req, timeout=10.0):
        body = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(body)
        return _fake_http_response(scripted[len(seen_payloads) - 1])

    try:
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            t1 = client.post("/message", json={"message": "What dosas do you have?", "session_id": sid_a, "interaction_id": "ix-t1"}).json()
            t2 = client.post("/message", json={"message": "Which one is popular?", "session_id": sid_a, "interaction_id": "ix-t2"}).json()
            t3 = client.post("/message", json={"message": "Give me one.", "session_id": sid_a, "interaction_id": "ix-t3"}).json()
            t4 = client.post("/message", json={"message": "Make it two.", "session_id": sid_a, "interaction_id": "ix-t4"}).json()
            t5 = client.post("/message", json={"message": "Give me one Set Dosa.", "session_id": sid_a, "interaction_id": "ix-t5"}).json()
            t6 = client.post("/message", json={"message": "ಒಂದು Black Coffee ಕೊಡಿ", "session_id": sid_a, "interaction_id": "ix-t6"}).json()

            # Complete order for Session A -> interaction ID must clear cleanly
            conversation_engine.sync_touch_cart(sid_a, [], action="order_complete", order_number="ORD-901")
            assert conversation_engine.memory_manager.get_memory(sid_a).gemini_interaction_id is None

            # Fresh customer Session B
            tb = client.post("/message", json={"message": "What coffee do you have?", "session_id": sid_b, "interaction_id": "ix-b1"}).json()
            assert conversation_engine.memory_manager.get_memory(sid_b).gemini_interaction_id == "int_b1_r2"
            assert conversation_engine.cleanup_session_interaction(sid_b, delete_remote=False) is True
            assert conversation_engine.memory_manager.get_memory(sid_b).gemini_interaction_id is None
    finally:
        conversation_engine.memory_manager.reset_session(sid_a)
        conversation_engine.memory_manager.reset_session(sid_b)

    assert len(seen_payloads) == len(scripted)
    assert t1["screen"] == "menu_items" and t1["data"]["section_id"] == "dose_special"
    assert t3["data"]["cart_count"] == 1 and t3["data"]["cart_total"] == 70.0
    assert t4["data"]["cart_count"] == 2 and t4["data"]["cart_total"] == 140.0
    assert t5["screen"] in {"clarification", "menu_items"}
    assert t6["data"]["cart_count"] == 3 and t6["data"]["cart_total"] == 165.0
    assert t6["language"] == "kn"
    assert tb["data"]["cart_count"] == 0 and tb["data"]["cart_total"] == 0.0

    # 1. Verify previous_interaction_id chaining & zero Layer B history re-transmission on Turn 2+
    assert "previous_interaction_id" not in seen_payloads[0]  # Turn 1 R1
    assert seen_payloads[1]["previous_interaction_id"] == "int_a1_r1"  # Turn 1 R2 (function_result)
    assert seen_payloads[1]["input"][0]["type"] == "function_result"
    assert seen_payloads[1]["input"][0]["call_id"] == "call_a1"

    assert seen_payloads[2]["previous_interaction_id"] == "int_a1_r2"  # Turn 2 R1 chained onto Turn 1 completed ID
    assert isinstance(seen_payloads[2]["input"], str)
    assert "Which one is popular?" in seen_payloads[2]["input"]
    assert "What dosas do you have?" not in seen_payloads[2]["input"]  # Layer B history NOT resent!

    assert seen_payloads[3]["previous_interaction_id"] == "int_a2_r1"  # Turn 3 R1
    assert seen_payloads[4]["previous_interaction_id"] == "int_a3_r1"  # Turn 3 R2 function_result
    assert seen_payloads[5]["previous_interaction_id"] == "int_a3_r2"  # Turn 4 R1

    # 2. Verify Session B is completely isolated (no previous_interaction_id from Session A)
    assert "previous_interaction_id" not in seen_payloads[11]
    assert "ghee_plain_dosa" not in json.dumps(seen_payloads[11])

    # 3. Verify perf instrumentation records adapter + interaction IDs + cached_tokens
    tr = perf_store.get("ix-t1").summarize()
    assert tr["token_usage"]["cached_tokens"] == 1200
    assert tr["llm_calls"][0]["adapter"] == "interactions"
    assert tr["llm_calls"][0]["interaction_api_id"] == "int_a1_r1"
    assert tr["llm_calls"][1]["previous_interaction_id"] == "int_a1_r1"
    assert tr["llm_calls"][1]["interaction_api_id"] == "int_a1_r2"


def test_interactions_test_f_expired_404_midturn_400_outage_and_arg_error(monkeypatch):
    """
    Covers Test F error & resilience scenarios:
    1. Expired 404 previous_interaction_id on Round 1 -> rebuilds full Layer B+C locally and succeeds.
    2. Invalid 400 previous_interaction_id mid-turn on Round 2 AFTER tool mutation -> synthesizes cleanly
       without duplicating Round 1's cart addition.
    3. Mid-turn network timeout on Round 2 -> preserves cart, clears incomplete interaction ID, safe outage reply.
    4. Malformed tool arguments -> captured cleanly as function_result error without crashing.
    """
    from perf_instrumentation import perf_store

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "fake_interactions_key_test_f")
    monkeypatch.setenv("GEMINI_ADAPTER", "interactions")
    if conversation_engine.interactions_adapter is not None:
        conversation_engine.interactions_adapter._rate_limited_until = 0.0

    sid = f"test-int-f-{uuid.uuid4().hex[:8]}"
    seen_calls = []

    # Scenario 1: Turn 1 succeeds (`int_seed`), then Turn 2 Round 1 hits 404 expired, recovers with full Layer B+C!
    def seq_fn(call_idx, body):
        if call_idx == 0:  # Turn 1 R1 (text only)
            return _fake_http_response({
                "id": "int_seed",
                "status": "completed",
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Hello! What would you like today?"}]}],
                "usage": {"total_input_tokens": 1200, "total_output_tokens": 12},
            })
        if call_idx == 1:  # Turn 2 R1 with previous_interaction_id='int_seed' -> 404 expired!
            raise _fake_http_error(404, {"error": {"code": "not_found", "message": "Requested entity was not found."}})
        if call_idx == 2:  # Turn 2 R1 replay with previous_interaction_id=None and full history -> malformed arg call
            return _fake_http_response({
                "id": "int_rec_r1",
                "status": "requires_action",
                "steps": [
                    {"id": "call_bad", "type": "function_call", "name": "find_and_order_items", "arguments": "{bad_json"},
                ],
                "usage": {"total_input_tokens": 2200, "total_output_tokens": 15},
            })
        if call_idx == 3:  # Turn 2 R2 receives function_result with argument_error -> triggers 400 mid-turn recovery!
            raise _fake_http_error(400, {"error": {"code": "invalid_request", "message": "previous_interaction_id invalid"}})
        if call_idx == 4:  # Turn 2 R2 mid-turn no-tool synthesis recovery (must NOT re-run tool!)
            return _fake_http_response({
                "id": "int_rec_r2",
                "status": "completed",
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Sorry, could you clarify which item you would like?"}]}],
                "usage": {"total_input_tokens": 1900, "total_output_tokens": 14},
            })
        if call_idx == 5:  # Turn 3 R1 adds 1 Black Coffee cleanly
            return _fake_http_response({
                "id": "int_t3_r1",
                "status": "requires_action",
                "steps": [
                    {"id": "call_coffee", "type": "function_call", "name": "find_and_order_items", "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]}},
                ],
                "usage": {"total_input_tokens": 2400, "total_output_tokens": 20},
            })
        if call_idx == 6:  # Turn 3 R2 receives function_result -> hits 400 mid-turn invalid_request! Must NOT double-add!
            raise _fake_http_error(400, {"error": {"code": "invalid_request", "message": "Request contains an invalid argument."}})
        if call_idx == 7:  # Turn 3 R2 mid-turn recovery synthesis -> cart MUST remain 1 Black Coffee (₹25)!
            return _fake_http_response({
                "id": "int_t3_recovered",
                "status": "completed",
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Added 1 Black Coffee (₹25) to your cart."}]}],
                "usage": {"total_input_tokens": 2100, "total_output_tokens": 16},
            })
        if call_idx == 8:  # Turn 4 R1 adds Ghee Plain Dosa
            return _fake_http_response({
                "id": "int_t4_r1_incomplete",
                "status": "requires_action",
                "steps": [
                    {"id": "call_dosa", "type": "function_call", "name": "find_and_order_items", "arguments": {"items": [{"query": "Ghee Plain Dosa", "quantity": 1}]}},
                ],
                "usage": {"total_input_tokens": 2200, "total_output_tokens": 20},
            })
        # Turn 4 R2 network timeout (non-expired outage) -> safe outage preserves both items & clears interaction ID!
        raise urllib.error.URLError("timed out waiting for interactions backend")

    def fake_urlopen(req, timeout=10.0):
        body = json.loads(req.data.decode("utf-8"))
        idx = len(seen_calls)
        seen_calls.append(body)
        return seq_fn(idx, body)

    try:
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            r1 = client.post("/message", json={"message": "Hi there", "session_id": sid, "interaction_id": "ix-f1"}).json()
            r2 = client.post("/message", json={"message": "Give me something", "session_id": sid, "interaction_id": "ix-f2"}).json()
            r3 = client.post("/message", json={"message": "Give me one Black Coffee", "session_id": sid, "interaction_id": "ix-f3"}).json()
            r4 = client.post("/message", json={"message": "Add one Ghee Plain Dosa", "session_id": sid, "interaction_id": "ix-f4"}).json()
            mem_after_outage = conversation_engine.memory_manager.get_memory(sid)
            after_iid = mem_after_outage.gemini_interaction_id
    finally:
        conversation_engine.memory_manager.reset_session(sid)

    assert r1["message"]
    # Turn 2 recovered from 404 Round 1 by sending full history ('Hi there') in valid steps-based step_list format
    assert "previous_interaction_id" not in seen_calls[2]
    assert isinstance(seen_calls[2]["input"], list)
    assert all(isinstance(st, dict) and st.get("type") in {"user_input", "model_output"} and "role" not in st for st in seen_calls[2]["input"])
    assert "Hi there" in json.dumps(seen_calls[2]["input"])
    assert "recovered_expired_interaction" in perf_store.get("ix-f2").notes
    assert "tools" not in seen_calls[4]  # Mid-turn recovery stripped tools!
    assert isinstance(seen_calls[4]["input"], list)
    assert all(st.get("type") in {"user_input", "model_output"} for st in seen_calls[4]["input"])

    # Turn 3 recovered mid-turn AFTER add_to_cart without duplicating the item!
    assert r3["data"]["cart_count"] == 1 and r3["data"]["cart_total"] == 25.0
    assert "tools" not in seen_calls[7]
    assert "Black Coffee" in json.dumps(seen_calls[7]["input"])

    # Turn 4 Round 2 network outage preserved both cart items AND cleared half-finished interaction ID
    assert r4["data"]["provider_outage"] is True
    assert r4["data"]["cart_count"] == 2 and r4["data"]["cart_total"] == 95.0
    assert after_iid is None


# ==============================================================================
# Clarification Context & Product Discovery Regression Suite
# ==============================================================================

def test_clarification_product_discovery_preserves_pending_order_and_stays_on_clarification():
    """
    Reproduces and verifies the exact clarification + product discovery scenarios (A-G):
    1. 'ಒಂದ್ ಮಸಾಲ್ ದೋಸೆ ಕೊಡಿ' opens clarification with Masala Dosa (qty preserved).
    2. 'ಪನ್ನಿರಲಿ ಯಾವ ದೋಸೆ ಇದೆ' (and English / Romanized / mixed equivalents) discovers Paneer Dosas,
       refreshes clarification candidates in place, keeps screen=='clarification' (even if model
       attempts menu_items navigation), preserves original pending item & qty, and leaves cart empty.
    3. 'What other Masala Dosas do you have?' refreshes Masala Dosa candidates and stays on clarification.
    4. 'I want Paneer Masala Dosa' resolves deterministically with preserved quantity and authoritative price.
    5. Cross-category exploration ('What drinks do you have?') + /screen UI sync preserves pending clarification,
       and navigate_kiosk(target_screen='clarification') restores it cleanly.
    6. Explicit cancellation & replacement clear cleanly; ordinary browsing without clarification still navigates to menu_items.
    """
    from conversation_memory import project_clarification_for_llm

    sid = client.post("/session/start").json()["session_id"]

    # --- Reproduces exact Kannada Unicode sequence from browser logs + alternative discovery + selection ---
    # Also deliberately tests parallel/misguided navigate_kiosk(menu_items) right after discovery
    scripted = [
        # Turn 1: "ಒಂದ್ ಮಸಾಲ್ ದೋಸೆ ಕೊಡಿ" -> R1 find_and_order_items -> R2 text
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "k1", "name": "find_and_order_items", "arguments": {"items": [{"query": "Masala Dosa", "quantity": 2}]}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "ನಮ್ಮಲ್ಲಿ ಹಲವು ಮಸಾಲ ದೋಸೆಗಳಿವೆ. ನಿಮಗೆ ಯಾವುದು ಬೇಕು?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # Turn 2: "ಪನ್ನಿರಲಿ ಯಾವ ದೋಸೆ ಇದೆ" -> LLM emits browse_or_search_menu + misguided navigate_kiosk(menu_items) -> backend MUST stay on clarification!
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "k2a", "name": "browse_or_search_menu", "arguments": {"query": "Paneer Dosa", "section_id": "dose_special", "mode": "browse"}},
            {"id": "k2b", "name": "navigate_kiosk", "arguments": {"target_screen": "menu_items", "section_id": "dose_special"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "ಪನ್ನೀರ್‌ನಲ್ಲಿ Paneer Plain Dosa (₹115) ಮತ್ತು Paneer Masala Dosa (₹130) ಲಭ್ಯವಿದೆ. ಯಾವುದು ಬೇಕು?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # Turn 3: Scenario C "What other Masala Dosas do you have?" -> refreshes Masala Dosa candidates, stays on clarification
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "k3", "name": "browse_or_search_menu", "arguments": {"query": "Masala Dosa", "section_id": "dose_special", "mode": "browse"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "We have Ghee Roast Masala Dosa (₹95), Ghee Pudi Masala Dosa (₹105), and Paneer Masala Dosa (₹130). Which one would you like?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # Turn 4: Romanized Kannada Paneer discovery "Paneer alli yava dosa options ide?"
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "k4", "name": "browse_or_search_menu", "arguments": {"query": "Paneer Dosa", "mode": "browse"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "ಪನ್ನೀರ್‌ನಲ್ಲಿ Paneer Plain Dosa (₹115) ಮತ್ತು Paneer Masala Dosa (₹130) ಇದೆ. ಯಾವುದು ಸೇರಿಸಲಿ?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # Turn 5: Scenario D "I want Paneer Masala Dosa" -> resolves clarification using preserved qty=2!
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "k5", "name": "resolve_clarification", "arguments": {"action": "select", "item_id": "paneer_masala_dosa"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "Added 2 Paneer Masala Dosa to your cart for ₹260.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
    ]

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=scripted):
        r1 = client.post("/message", json={"message": "ಒಂದ್ ಮಸಾಲ್ ದೋಸೆ ಕೊಡಿ", "session_id": sid}).json()
        assert r1["screen"] == "clarification"
        assert r1["intent"] == "clarify_item"
        assert r1["data"]["cart_count"] == 0
        clar1 = r1["data"]["clarification"]
        assert clar1["active"] is True
        assert clar1["original_query"] == "Masala Dosa"
        assert clar1["original_requested_quantity"] == 2
        assert len(clar1["options"]) >= 6

        # Browser ClarificationPage mounts and calls POST /screen -> must preserve state
        client.post("/screen", json={"screen": "clarification", "session_id": sid})

        # Turn 2: Kannada Paneer discovery MUST stay on clarification and update candidates
        r2 = client.post("/message", json={"message": "ಪನ್ನಿರಲಿ ಯಾವ ದೋಸೆ ಇದೆ", "session_id": sid, "screen": "clarification"}).json()
        assert r2["screen"] == "clarification"
        assert r2["intent"] == "clarify_item"
        assert r2["data"]["cart_count"] == 0  # Discovery never mutates cart!
        assert not any(a.get("type") == "navigate" and (a.get("payload") or {}).get("screen") == "menu_items" for a in r2["actions"])
        assert any(a.get("type") == "navigate" and (a.get("payload") or {}).get("screen") == "clarification" for a in r2["actions"])
        clar2 = r2["data"]["clarification"]
        opt_map2 = {o["id"]: o for o in clar2["options"]}
        assert "paneer_plain_dosa" in opt_map2 and opt_map2["paneer_plain_dosa"]["price"] == 115.0
        assert "paneer_masala_dosa" in opt_map2 and opt_map2["paneer_masala_dosa"]["price"] == 130.0
        assert all(o.get("image") and o.get("name") and o.get("id") for o in clar2["options"])
        # Original pending order & quantity MUST survive alternative discovery
        assert clar2["original_query"] == "Masala Dosa"
        assert clar2["original_requested_quantity"] == 2
        assert clar2["requested_quantity"] == 2
        assert clar2["discovery_query"] == "Paneer Dosa"
        assert clar2["mode"] == "exploring"

        # Layer C LLM projection exposes separated exploration fields compactly
        mem = conversation_engine.memory_manager.get_memory(sid)
        proj = project_clarification_for_llm(mem.get_clarification_state(), active_screen=mem.active_screen)
        assert proj["clarification_active"] is True
        assert proj["pending_item"] == "Masala Dosa"
        assert proj["pending_quantity"] == 2
        assert proj["purpose"] == "exploring_alternatives"
        assert proj["clarification_screen"] == "clarification"
        assert proj["interaction_mode"] == "exploring"
        assert proj["latest_discovery_query"] == "Paneer Dosa"

        # Turn 3: English alternative Masala Dosa discovery stays on clarification
        r3 = client.post("/message", json={"message": "What other Masala Dosas do you have?", "session_id": sid, "screen": "clarification"}).json()
        assert r3["screen"] == "clarification"
        assert r3["data"]["cart_count"] == 0
        clar3 = r3["data"]["clarification"]
        assert "ghee_roast_masala_dosa" in {o["id"] for o in clar3["options"]}
        assert clar3["original_query"] == "Masala Dosa"
        assert clar3["original_requested_quantity"] == 2

        # Turn 4: Romanized Kannada / mixed Paneer Dosa discovery refreshes candidates & stays on clarification
        r4 = client.post("/message", json={"message": "Paneer alli yava dosa options ide?", "session_id": sid, "screen": "clarification"}).json()
        assert r4["screen"] == "clarification"
        assert r4["data"]["cart_count"] == 0
        assert {"paneer_plain_dosa", "paneer_masala_dosa"}.issubset({o["id"] for o in r4["data"]["clarification"]["options"]})

        # Turn 5: Explicit selection resolves with preserved quantity=2 and authoritative price ₹130 -> ₹260
        r5 = client.post("/message", json={"message": "I want Paneer Masala Dosa", "session_id": sid, "screen": "clarification"}).json()
        assert r5["intent"] == "add_to_cart"
        assert r5["data"]["cart_count"] == 2
        assert r5["data"]["cart_total"] == 260.0
        assert r5["data"]["clarification"] is None
        assert conversation_engine.memory_manager.get_memory(sid).get_clarification_state() is None


def test_clarification_cross_category_navigation_preservation_cancellation_and_normal_browse():
    """
    Verifies Scenarios E, F, G and normal no-clarification browsing:
    - Cross-category exploration ('What drinks do you have?') & explicit navigation ('Go back to the dosa menu')
      navigate cleanly while preserving pending clarification across UI /screen sync.
    - Returning to clarification restores original pending item, qty, and options intact.
    - Explicit cancellation clears pending clarification cleanly; explicit replacement swaps pending item.
    - Normal browsing without active clarification still navigates to menu_items as before.
    """
    sid = client.post("/session/start").json()["session_id"]
    scripted = [
        # 1. Ambiguous Set Dosa (qty=3) -> opens clarification
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "e1", "name": "find_and_order_items", "arguments": {"items": [{"query": "Set Dosa", "quantity": 3}]}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "We have Ghee Set Dosa (₹80) and Ghee Pudi Set Dosa (₹90). Which one would you like?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # 2. Scenario E: "What drinks do you have?" -> browse hot_beverages + navigate_kiosk(menu_items, hot_beverages)
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "e2a", "name": "browse_or_search_menu", "arguments": {"section_id": "hot_beverages", "mode": "browse"}},
            {"id": "e2b", "name": "navigate_kiosk", "arguments": {"target_screen": "menu_items", "section_id": "hot_beverages"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "We have Black Coffee (₹25), Jaggery Coffee (₹25), and Lemon Tea (₹25).", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # 3. Scenario F: "Go back to the dosa menu" -> explicit full section nav, preserves pending clarification
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "e3", "name": "navigate_kiosk", "arguments": {"target_screen": "menu_items", "section_id": "dose_special"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "Here is the full Dose Special menu.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # 4. Return to pending clarification -> restores Set Dosa (qty=3) untouched!
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "e4", "name": "navigate_kiosk", "arguments": {"target_screen": "clarification"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "Returning to your pending dosa selection (qty 3). Would you like Ghee Set Dosa (₹80) or Ghee Pudi Set Dosa (₹90)?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # 5. Scenario G (Explicit replacement): cancel Set Dosa & order 1 Black Coffee
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "e5a", "name": "resolve_clarification", "arguments": {"action": "cancel"}},
            {"id": "e5b", "name": "find_and_order_items", "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "Cancelled the previous item and added 1 Black Coffee (₹25) to your cart.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # 6. Normal browsing with NO active clarification -> navigates to menu_items as before
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "e6", "name": "browse_or_search_menu", "arguments": {"query": "Paneer Dosa", "section_id": "dose_special", "mode": "browse"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "We have Paneer Plain Dosa (₹115) and Paneer Masala Dosa (₹130) in Dose Special.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
    ]

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=scripted):
        t1 = client.post("/message", json={"message": "Three Set Dosas", "session_id": sid}).json()
        assert t1["screen"] == "clarification"

        # Scenario E: "What drinks do you have?" navigates to hot_beverages AND preserves Set Dosa clarification!
        t2 = client.post("/message", json={"message": "What drinks do you have?", "session_id": sid, "screen": "clarification"}).json()
        assert t2["screen"] == "menu_items" and t2["data"]["section_id"] == "hot_beverages"
        assert t2["conversation_state"]["clarification"]["active"] is True
        assert t2["conversation_state"]["clarification"]["original_query"] == "Set Dosa"
        assert t2["conversation_state"]["clarification"]["original_requested_quantity"] == 3

        # Frontend /screen sync when MenuItemsPage mounts MUST NOT wipe pending clarification
        sync_res = client.post("/screen", json={"screen": "menu_items", "section": "hot_beverages", "session_id": sid})
        assert sync_res.status_code == 200
        assert client.get(f"/clarification/current?session_id={sid}").json()["clarification"]["active"] is True

        # Scenario F: Explicit menu navigation preserves pending clarification
        t3 = client.post("/message", json={"message": "Go back to the dosa menu", "session_id": sid, "screen": "menu_items"}).json()
        assert t3["screen"] == "menu_items" and t3["data"]["section_id"] == "dose_special"
        assert client.get(f"/clarification/current?session_id={sid}").json()["clarification"]["active"] is True

        # Return to clarification restores exact original options & qty=3
        t4 = client.post("/message", json={"message": "Back to my Set Dosa selection", "session_id": sid, "screen": "menu_items"}).json()
        assert t4["screen"] == "clarification"
        assert t4["data"]["clarification"]["original_query"] == "Set Dosa"
        assert t4["data"]["clarification"]["original_requested_quantity"] == 3
        assert {o["id"] for o in t4["data"]["clarification"]["options"]} == {"ghee_set_dosa", "ghee_pudi_set_dosa"}

        # Scenario G: Explicit replacement clears clarification and adds Black Coffee
        t5 = client.post("/message", json={"message": "Cancel Set Dosa and give me one Black Coffee", "session_id": sid, "screen": "clarification"}).json()
        assert t5["data"]["cart_count"] == 1 and t5["data"]["cart_total"] == 25.0
        assert client.get(f"/clarification/current?session_id={sid}").json()["clarification"] is None

        # Without active clarification, subset Paneer Dosa discovery opens filtered browse_selection without mutating cart!
        t6 = client.post("/message", json={"message": "What Paneer Dosas do you have?", "session_id": sid, "screen": "categories"}).json()
        assert t6["screen"] == "clarification"
        assert t6["data"]["clarification"]["display_mode"] == "browse_selection"
        assert {o["id"] for o in t6["data"]["clarification"]["options"]} == {"paneer_plain_dosa", "paneer_masala_dosa"}
        assert t6["data"]["cart_count"] == 1
        assert client.get(f"/clarification/current?session_id={sid}").json()["clarification"]["display_mode"] == "browse_selection"


def test_explicit_clarification_cancel_clears_state_without_cart_mutation():
    """Verifies standalone resolve_clarification(action='cancel') discards pending item without mutating cart."""
    sid = client.post("/session/start").json()["session_id"]
    scripted = [
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "c1", "name": "find_and_order_items", "arguments": {"items": [{"query": "Masala Dosa", "quantity": 1}]}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "Which Masala Dosa would you like?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "c2", "name": "resolve_clarification", "arguments": {"action": "cancel"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "Cancelled your Masala Dosa selection.", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=scripted):
        r1 = client.post("/message", json={"message": "One Masala Dosa", "session_id": sid}).json()
        assert r1["screen"] == "clarification"
        r2 = client.post("/message", json={"message": "Cancel that", "session_id": sid, "screen": "clarification"}).json()
        assert r2["intent"] == "cancel_clarification"
        assert r2["screen"] != "clarification"
        assert r2["data"]["cart_count"] == 0
        assert client.get(f"/clarification/current?session_id={sid}").json()["clarification"] is None


def test_universal_subset_discovery_all_categories_and_isolation():
    """
    Universal matrix test across Curries, Dosas, Hot Beverages (Coffee & Tea), Meals (Rice),
    Desserts (Chocolate -> 0 matches), Spicy attribute filter, Broad browse vs Subset filter,
    and active pending_clarification + cart isolation across REST & /message.
    """
    from cashier_tools import TurnExecutionContext, ToolCapabilityRegistry

    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)

    def _new_ctx(screen="categories", section=None, category=None, cart=None):
        sid = f"univ-{uuid.uuid4()}"
        mem = engine.memory_manager.get_memory(sid)
        mem.update_screen_context(screen=screen, category=category, section=section)
        ctx = TurnExecutionContext(
            session_id=sid,
            all_items=ALL_ITEMS_BY_ID,
            menu_structure=MENU_STRUCTURE,
            section_items_db=engine.section_items_db,
            initial_cart=cart or [],
            cart_mutator=None,
            orders_store={},
            memory=mem,
            state=engine.get_session_state(sid),
        )
        return sid, mem, ctx

    # 1. On Curries: "Show me only Paneer Curries" -> genuine Paneer Curries (name + core-ingredient paneer curries)
    from ingredient_knowledge import evaluate_item_ingredient_match

    _, m_cur, ctx_cur = _new_ctx(screen="menu_items", section="indian_curries", category="curries_and_main_course")
    ctx_cur.begin_round()
    res_cur = ctx_cur.execute_tool("browse_or_search_menu", {"query": "Paneer Curries", "section_id": "indian_curries", "mode": "browse"})
    assert res_cur["resolution_status"] == "browse_selection"
    assert res_cur["screen"] == "clarification"
    assert ctx_cur.target_screen == "clarification"
    assert len(res_cur["items"]) == 13
    assert all(
        it["section_id"] == "indian_curries"
        and evaluate_item_ingredient_match(ALL_ITEMS_BY_ID[it["id"]], ["paneer"]) is not None
        for it in res_cur["items"]
    )
    assert {"veg_jaipuri", "navarathna_kurma", "prasadam_special_curry"}.issubset(
        {it["id"] for it in res_cur["items"]}
    )
    assert m_cur.get_clarification_state() is None
    assert m_cur.get_browse_selection()["display_mode"] == "browse_selection"
    r2_tools, _ = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=1, current_screen="menu_items", memory=m_cur, cart_count=0, exec_ctx=ctx_cur
    )
    assert "navigate_kiosk" not in {t["name"] for t in r2_tools}

    # 2. On Dosas: "What Paneer Dosas do you have?" -> ONLY 2 Paneer Dosas, NEVER Neer Dosa
    _, _, ctx_dosa = _new_ctx(screen="menu_items", section="dose_special", category="south_indian_favourites")
    res_dosa = ctx_dosa.execute_tool("browse_or_search_menu", {"query": "Paneer Dosa", "section_id": "dose_special", "mode": "browse"})
    assert res_dosa["resolution_status"] == "browse_selection"
    assert {it["id"] for it in res_dosa["items"]} == {"paneer_plain_dosa", "paneer_masala_dosa"}
    assert all(it["id"] != "neer_dosa_evening_after_4_pm" for it in res_dosa["items"])

    # 3. On Drinks / Hot Beverages: "I want only coffees" -> ONLY available Coffees
    _, _, ctx_cof = _new_ctx(screen="menu_items", section="hot_beverages", category="beverages_and_sweets")
    res_cof = ctx_cof.execute_tool("browse_or_search_menu", {"query": "only coffees", "section_id": "hot_beverages", "mode": "browse"})
    assert res_cof["resolution_status"] == "browse_selection"
    assert {it["id"] for it in res_cof["items"]} == {"jaggery_coffee", "black_coffee"}

    # 4. On Hot Beverages: "Show me only tea" -> ONLY available Teas (zero Jaggery Coffee / Bournvita)
    _, _, ctx_tea = _new_ctx(screen="menu_items", section="hot_beverages", category="beverages_and_sweets")
    res_tea = ctx_tea.execute_tool("browse_or_search_menu", {"query": "only tea", "section_id": "hot_beverages", "mode": "browse"})
    assert res_tea["resolution_status"] == "browse_selection"
    assert {it["id"] for it in res_tea["items"]} == {"sugarless_tea", "lemon_tea", "black_tea"}

    # 5. On Meals: "What rice meals do you have?" (both with section_id='meals' and category_id='meals_and_rice') -> ONLY Rice Meals
    for rice_args in (
        {"query": "rice meals", "section_id": "meals", "mode": "browse"},
        {"query": "rice meals", "category_id": "meals_and_rice", "mode": "browse"},
    ):
        _, _, ctx_rice = _new_ctx(screen="menu_items", section="meals", category="meals_and_rice")
        res_rice = ctx_rice.execute_tool("browse_or_search_menu", rice_args)
        assert res_rice["resolution_status"] == "browse_selection"
        assert {it["id"] for it in res_rice["items"]} == {"curd_rice", "south_meals", "south_exclusive_meals", "north_meals_limited"}

    # 6. On Desserts: "Show me chocolate-based desserts" -> 0 matches, preserves original screen!
    _, m_des, ctx_des = _new_ctx(screen="menu_items", section="sweet_items", category="beverages_and_sweets")
    res_des = ctx_des.execute_tool("browse_or_search_menu", {"query": "chocolate-based desserts", "section_id": "sweet_items", "mode": "browse"})
    assert res_des["resolution_status"] == "not_found"
    assert res_des["items"] == []
    assert ctx_des.target_screen is None
    assert m_des.active_screen == "menu_items" and m_des.active_section == "sweet_items"
    assert m_des.get_browse_selection() is None
    # Also ensure cross-menu chocolate desserts does not falsely leak hot beverages (Bournvita)
    _, _, ctx_des_global = _new_ctx(screen="categories")
    res_des_g = ctx_des_global.execute_tool("browse_or_search_menu", {"query": "chocolate desserts", "mode": "browse"})
    assert res_des_g["resolution_status"] == "not_found" and res_des_g["items"] == []

    # 7. Attribute filter: "Show me only spicy items" -> ONLY spice_level='spicy'
    _, _, ctx_sp = _new_ctx(screen="menu_items", section="indian_curries", category="curries_and_main_course")
    res_sp = ctx_sp.execute_tool("browse_or_search_menu", {"section_id": "indian_curries", "spice_level": "spicy", "mode": "browse"})
    assert res_sp["resolution_status"] == "browse_selection"
    assert len(res_sp["items"]) >= 3
    assert all((ALL_ITEMS_BY_ID[it["id"]].get("product_knowledge") or {}).get("spice_level") == "spicy" for it in res_sp["items"])

    # 8. Broad section query still returns full category_browse (NOT browse_selection)
    _, _, ctx_broad = _new_ctx(screen="categories")
    res_broad = ctx_broad.execute_tool("browse_or_search_menu", {"query": "dosas", "section_id": "dose_special", "mode": "browse"})
    assert res_broad["resolution_status"] == "category_browse"
    assert len(res_broad["items"]) >= 20

    # 8b. Redundant broad-category term ('drinks') with resolved category/section returns full category_browse,
    #     while item-specific queries ('coffee') still filter cleanly.
    _, _, ctx_drinks_cat = _new_ctx(screen="categories")
    res_drinks_cat = ctx_drinks_cat.execute_tool(
        "browse_or_search_menu",
        {"category_id": "beverages_and_sweets", "mode": "browse", "query": "drinks"},
    )
    assert res_drinks_cat["resolution_status"] == "category_browse"
    assert len(res_drinks_cat["items"]) >= 10
    assert {"jaggery_coffee", "black_coffee", "black_tea", "badam_milk"}.issubset(
        {it["id"] for it in res_drinks_cat["items"]}
    )

    _, _, ctx_drinks_sec = _new_ctx(screen="categories")
    res_drinks_sec = ctx_drinks_sec.execute_tool(
        "browse_or_search_menu",
        {"section_id": "hot_beverages", "mode": "browse", "query": "drinks"},
    )
    assert res_drinks_sec["resolution_status"] == "category_browse"
    assert {"jaggery_coffee", "black_coffee", "black_tea", "badam_milk", "bournvita", "boost_horlicks"}.issubset(
        {it["id"] for it in res_drinks_sec["items"]}
    )

    _, _, ctx_cof_cat = _new_ctx(screen="categories")
    res_cof_cat = ctx_cof_cat.execute_tool(
        "browse_or_search_menu",
        {"category_id": "beverages_and_sweets", "mode": "browse", "query": "coffee"},
    )
    assert res_cof_cat["resolution_status"] == "browse_selection"
    assert {it["id"] for it in res_cof_cat["items"]} == {"jaggery_coffee", "black_coffee"}

    _, _, ctx_cof_misplaced = _new_ctx(screen="categories")
    res_cof_misplaced = ctx_cof_misplaced.execute_tool(
        "browse_or_search_menu",
        {"category_id": "hot_beverages", "mode": "browse", "query": "coffee"},
    )
    assert res_cof_misplaced["resolution_status"] == "browse_selection"
    assert res_cof_misplaced["section_id"] == "hot_beverages"
    assert res_cof_misplaced["category_id"] == "beverages_and_sweets"
    assert {it["id"] for it in res_cof_misplaced["items"]} == {"jaggery_coffee", "black_coffee"}

    # 9. Active pending_clarification + Cart isolation across /message & /clarification/* endpoints
    sid = client.post("/session/start").json()["session_id"]
    scripted = [
        # Cart already has 1x Black Coffee; customer asks for "Three Masala Dosas" -> opens order_clarification (qty=3)
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "u1", "name": "find_and_order_items", "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}, {"query": "Masala Dosa", "quantity": 3}]}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "Added Black Coffee. Which Masala Dosa would you like for your 3 dosas?", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},

        # Navigate away to Curries (preserving Masala Dosa x3 in background) & filter Paneer Curries -> browse_selection
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "", "tool_calls": [
            {"id": "u2", "name": "browse_or_search_menu", "arguments": {"query": "Paneer Curries", "section_id": "indian_curries", "mode": "browse"}},
        ], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
        {"ok": True, "provider": "gemini", "model": "gemini-flash-lite-latest", "content": "Here are our Paneer Curries like Paneer Butter Masala (₹250) and Shahi Paneer (₹280).", "tool_calls": [], "provider_opaque": {}, "finish_reason": "STOP", "error": None},
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=scripted):
        m1 = client.post("/message", json={"message": "One Black Coffee and Three Masala Dosas", "session_id": sid}).json()
        assert m1["screen"] == "clarification" and m1["data"]["cart_count"] == 1
        assert m1["data"]["clarification"]["original_requested_quantity"] == 3

        client.post("/screen", json={"screen": "menu_items", "section_id": "indian_curries", "category_id": "curries_and_main_course", "session_id": sid})
        m2 = client.post("/message", json={"message": "Show me only Paneer Curries", "session_id": sid, "screen": "menu_items"}).json()
        assert m2["screen"] == "clarification"
        assert m2["data"]["clarification"]["display_mode"] == "browse_selection"
        assert m2["data"]["clarification"]["has_pending_order"] is True
        assert m2["data"]["clarification"]["pending_order_summary"]["quantity"] == 3
        assert m2["data"]["cart_count"] == 1  # Cart preserved untouched!

        # GET /clarification/current serves browse_selection while pending_clarification stays intact in memory
        cur = client.get(f"/clarification/current?session_id={sid}").json()["clarification"]
        assert cur["display_mode"] == "browse_selection"
        mem_live = conversation_engine.memory_manager.get_memory(sid)
        assert mem_live.get_clarification_state()["original_requested_quantity"] == 3
        assert mem_live.get_clarification_state()["original_query"] == "Masala Dosa"

        # Cancelling browse_selection returns to indian_curries WITHOUT losing Masala Dosa x3 pending order!
        cancelled = client.post(f"/clarification/cancel?session_id={sid}").json()
        assert cancelled["screen"] == "menu_items" and cancelled["section_id"] == "indian_curries"
        assert mem_live.get_browse_selection() is None
        assert mem_live.get_clarification_state()["original_requested_quantity"] == 3
        assert client.get(f"/clarification/current?session_id={sid}").json()["clarification"]["original_query"] == "Masala Dosa"


def test_lm_studio_adapter_transport_reasoning_isolation_and_fallback_controls(monkeypatch):
    """Verifies LM Studio primary transport, optional auth, reasoning isolation, and fallback gating."""
    from perf_instrumentation import start_perf_context, end_perf_context

    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1/")
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b")
    monkeypatch.setenv("LM_STUDIO_TIMEOUT", "30.0")
    monkeypatch.delenv("LM_STUDIO_API_KEY", raising=False)

    adapter = ModelAdapter()
    assert adapter._get_primary_provider() == "lm_studio"
    assert adapter._is_fallback_enabled() is False
    assert adapter.is_available is True

    captured_reqs = []

    def fake_urlopen_ok(req, timeout=30.0):
        headers = {k.lower(): v for k, v in req.header_items()}
        body = json.loads(req.data.decode("utf-8"))
        captured_reqs.append((req.full_url, timeout, headers, body))
        idx = len(captured_reqs)
        if idx == 1:
            return _fake_http_response({
                "model": "qwen3.5-4b",
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "PRIVATE_CHAIN_OF_THOUGHT_DO_NOT_LEAK",
                        "tool_calls": [{
                            "id": "lm_call_1",
                            "type": "function",
                            "function": {
                                "name": "browse_or_search_menu",
                                "arguments": json.dumps({"query": "Paneer Dosa", "mode": "browse"}),
                            },
                        }],
                    },
                }],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 35,
                    "total_tokens": 1235,
                    "completion_tokens_details": {"reasoning_tokens": 18},
                },
            })
        return _fake_http_response({
            "model": "qwen3.5-4b",
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "We have Paneer Plain Dosa (₹115) and Paneer Masala Dosa (₹130).",
                    "reasoning_content": "INTERNAL_THOUGHT_MUST_NOT_APPEAR",
                },
            }],
            "usage": {
                "prompt_tokens": 1350,
                "completion_tokens": 28,
                "total_tokens": 1378,
                "completion_tokens_details": {"reasoning_tokens": 10},
            },
        })

    started = start_perf_context(interaction_id="ix-lms-unit-1", session_id="s-lms-unit")
    rec, tok = started
    try:
        with patch("urllib.request.urlopen", side_effect=fake_urlopen_ok):
            r1 = adapter.generate_with_tools("sys", [{"role": "user", "content": "Paneer dosas?"}], TOOL_DECLARATIONS)
            assert r1["ok"] is True
            assert r1["provider"] == "lm_studio"
            assert r1["model"] == "qwen3.5-4b"
            assert r1["primary_provider"] == "lm_studio"
            assert r1["fallback_enabled"] is False
            assert r1["fallback_attempted"] is False
            assert r1["fallback_provider"] is None
            assert "PRIVATE_CHAIN_OF_THOUGHT" not in json.dumps(r1)
            assert r1["usage"]["reasoning_tokens"] == 18
            assert r1["tool_calls"][0]["id"] == "lm_call_1"

            r2 = adapter.generate_with_tools(
                "sys",
                [
                    {"role": "user", "content": "Paneer dosas?"},
                    {"role": "assistant", "content": "", "tool_calls": r1["tool_calls"]},
                    {"role": "tool", "tool_call_id": "lm_call_1", "name": "browse_or_search_menu", "content": "{}"},
                ],
                tools=[],
                tool_choice="none",
            )
            assert r2["ok"] is True
            assert "INTERNAL_THOUGHT" not in r2["content"]
            assert "tools" not in captured_reqs[1][3]
            assert "tool_choice" not in captured_reqs[1][3]
    finally:
        end_perf_context(tok)

    assert captured_reqs[0][0] == "http://127.0.0.1:1234/v1/chat/completions"
    assert captured_reqs[0][1] == 30.0
    assert "authorization" not in captured_reqs[0][2]
    perf_summary = rec.summarize()
    assert perf_summary["token_usage"]["reasoning_tokens"] == 28

    # Reasoning-only empty content must fail cleanly (never pass thinking or empty string)
    with patch("urllib.request.urlopen", return_value=_fake_http_response({
        "model": "qwen3.5-4b",
        "choices": [{
            "finish_reason": "length",
            "message": {"role": "assistant", "content": "", "reasoning_content": "Only thinking tokens used."},
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 512, "completion_tokens_details": {"reasoning_tokens": 512}},
    })):
        r_reason = adapter.generate_with_tools("sys", [{"role": "user", "content": "Hi"}], [])
        assert r_reason["ok"] is False
        assert r_reason["content"] == ""
        assert r_reason["provider"] is None
        assert "REASONING_ONLY" in (r_reason.get("primary_error") or "") or "reasoning" in (r_reason.get("error") or "").lower()

    # Fallback disabled: LM Studio connection error must NEVER touch Gemini or Groq
    adapter._lm_studio_failed_until = 0.0
    adapter.gemini_key = "fake_gem_key"
    adapter.groq_key = "fake_groq_key"
    seen_urls = []

    def fail_lms_only(req, timeout=30.0):
        seen_urls.append(req.full_url)
        if "127.0.0.1:1234" in req.full_url:
            raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
        return _fake_http_response({
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Gemini reply"}]}}]
        })

    with patch("urllib.request.urlopen", side_effect=fail_lms_only):
        r_nofb = adapter.generate_with_tools("sys", [{"role": "user", "content": "Hi"}], [])
        assert r_nofb["ok"] is False
        assert r_nofb["provider"] is None
        assert r_nofb["fallback_enabled"] is False
        assert r_nofb["fallback_attempted"] is False
        assert all("127.0.0.1:1234" in u for u in seen_urls)

    # Fallback explicitly enabled -> Gemini answers and provenance is honest (never labeled lm_studio)
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "true")
    adapter._lm_studio_failed_until = 0.0
    seen_urls.clear()
    with patch("urllib.request.urlopen", side_effect=fail_lms_only):
        r_fb = adapter.generate_with_tools("sys", [{"role": "user", "content": "Hi"}], [])
        assert r_fb["ok"] is True
        assert r_fb["provider"] == "gemini"
        assert r_fb["primary_provider"] == "lm_studio"
        assert r_fb["fallback_enabled"] is True
        assert r_fb["fallback_attempted"] is True
        assert r_fb["fallback_provider"] == "gemini"
        assert "connection refused" in (r_fb.get("primary_error") or "").lower()


def test_lm_studio_all_nine_pos_tools_through_message_and_interactions_guard(monkeypatch):
    """Exercises all 9 POS tools via /message -> LM Studio /chat/completions + GEMINI_ADAPTER=interactions isolation."""
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("GEMINI_ADAPTER", "interactions")  # Must NOT hijack lm_studio turns!
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b")
    conversation_engine.model_adapter._lm_studio_failed_until = 0.0

    sid = client.post("/session/start").json()["session_id"]

    def _lms_resp(content="", tool_calls=None, reasoning="hidden"):
        msg = {"role": "assistant", "content": content, "reasoning_content": reasoning}
        if tool_calls:
            msg["tool_calls"] = [
                {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])}}
                for tc in tool_calls
            ]
        return _fake_http_response({
            "model": "qwen3.5-4b",
            "choices": [{"finish_reason": "tool_calls" if tool_calls else "stop", "message": msg}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 25, "total_tokens": 925, "completion_tokens_details": {"reasoning_tokens": 5}},
        })

    # Script covering all 9 tools across realistic turns, including an unexpected tool call in 0-tool R2
    scripted_http = [
        # 1. browse_or_search_menu + get_item_details + get_restaurant_policy_or_order
        _lms_resp("", [
            {"id": "q1", "name": "browse_or_search_menu", "args": {"section_id": "hot_beverages", "mode": "browse"}},
            {"id": "q2", "name": "get_item_details", "args": {"item_id": "jaggery_coffee"}},
            {"id": "q3", "name": "get_restaurant_policy_or_order", "args": {"topic": "hours_and_service"}},
        ]),
        _lms_resp("We're open 6:30 AM to 10:30 PM, and Jaggery Coffee is ₹25 in Hot Beverages."),
        # 2. find_and_order_items (ambiguous Masala Dosa qty=2 -> opens clarification)
        _lms_resp("", [{"id": "q4", "name": "find_and_order_items", "args": {"items": [{"query": "Masala Dosa", "quantity": 2}]}}]),
        _lms_resp("Which Masala Dosa would you like for your 2 dosas?"),
        # 3. resolve_clarification (select ghee_roast_masala_dosa)
        _lms_resp("", [{"id": "q5", "name": "resolve_clarification", "args": {"action": "select", "item_id": "ghee_roast_masala_dosa"}}]),
        _lms_resp("Added 2 Ghee Roast Masala Dosa to your cart, total ₹190."),
        # 4. get_cart_and_compare + modify_cart
        _lms_resp("", [
            {"id": "q6", "name": "get_cart_and_compare", "args": {"budget": 250}},
            {"id": "q7", "name": "modify_cart", "args": {"operations": [{"op": "add", "item_id": "jaggery_coffee", "quantity": 1}]}},
        ]),
        _lms_resp("Added 1 Jaggery Coffee (₹25), cart total ₹215."),
        # 5. navigate_kiosk + checkout_control (initiate_checkout)
        _lms_resp("", [
            {"id": "q8", "name": "navigate_kiosk", "args": {"target_screen": "cart"}},
            {"id": "q9", "name": "checkout_control", "args": {"action": "initiate_checkout"}},
        ]),
        # Even if Qwen emits a spurious tool call in verbalization round, backend blocks it safely
        _lms_resp("Please tap UPI, Card, or Pay at Counter on screen to finish your ₹215 order."),
    ]
    seen_urls = []

    def fake_urlopen(req, timeout=30.0):
        seen_urls.append(req.full_url)
        return scripted_http[len(seen_urls) - 1]

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        r1 = client.post("/message", json={"message": "Show hot beverages and hours", "session_id": sid}).json()
        r2 = client.post("/message", json={"message": "Give me 2 Masala Dosas", "session_id": sid}).json()
        r3 = client.post("/message", json={"message": "Ghee Roast Masala Dosa", "session_id": sid}).json()
        r4 = client.post("/message", json={"message": "Check cart under 250 and add Jaggery Coffee", "session_id": sid}).json()
        r5 = client.post("/message", json={"message": "Take me to checkout", "session_id": sid}).json()

    assert all("127.0.0.1:1234/v1/chat/completions" in u for u in seen_urls)
    for resp in (r1, r2, r3, r4, r5):
        assert resp["data"]["provider"] == "lm_studio"
        assert resp["data"]["model"] == "qwen3.5-4b"
        assert resp["data"]["fallback_attempted"] is False
        assert "hidden" not in resp["message"]
    assert r2["screen"] == "clarification"
    assert r3["data"]["cart_count"] == 2 and r3["data"]["cart_total"] == 190.0
    assert r4["data"]["cart_count"] == 3 and r4["data"]["cart_total"] == 215.0
    assert r5["intent"] == "checkout" and r5["requires_confirmation"] is True


def test_clarification_safety_blocks_single_unambiguous_and_browse_promotion():
    """
    Deterministic safeguard against the unintended-ordering failure:
    1. Single unambiguous match ('Paneer Masala Dosa') cannot open order clarification via navigate_kiosk.
    2. Browse-only filtered selection cannot be promoted into pending_clarification or added via resolve_clarification.
    3. Multi-item ambiguous ('Masala Dosa') and pack-ambiguous ('Rava Vada') still open & resolve cleanly.
    """
    from cashier_tools import TurnExecutionContext

    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    sid = f"safety-{uuid.uuid4().hex[:8]}"
    mem = engine.memory_manager.get_memory(sid)
    cart_store = [{"id": "paneer_masala_dosa", "item_id": "paneer_masala_dosa", "name": "Paneer Masala Dosa", "price": 130.0, "quantity": 1, "subtotal": 130.0}]

    def _mut(actions):
        snap = apply_cart_actions(cart_store, actions, ALL_ITEMS_BY_ID)
        cart_store[:] = snap["cart"]
        return snap

    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=engine.section_items_db,
        initial_cart=cart_store,
        cart_mutator=_mut,
        orders_store={},
        memory=mem,
        state=engine.get_session_state(sid),
    )

    # 1. Browse chilled -> browse_selection (cart remains 1 item ₹130)
    b1 = ctx.execute_tool("browse_or_search_menu", {"mode": "browse", "serving_temperature": "chilled"})
    assert b1["success"] is True and b1["resolution_status"] == "browse_selection"
    assert mem.get_clarification_state() is None

    # 2. Attempt browse promotion via navigate_kiosk(clarification) with empty query -> blocked
    n_promo = ctx.execute_tool("navigate_kiosk", {"target_screen": "clarification"})
    assert n_promo["success"] is False
    assert mem.get_clarification_state() is None

    # 3. Secondary browse for unambiguous Paneer Masala Dosa + navigate_kiosk(clarification) -> blocked
    b2 = ctx.execute_tool("browse_or_search_menu", {"mode": "browse", "query": "Paneer Masala Dosa"})
    assert b2["total_matches"] == 1
    n_single_q = ctx.execute_tool("navigate_kiosk", {
        "target_screen": "clarification",
        "clarification_query": "Paneer Masala Dosa",
        "intended_quantity": 1,
        "candidate_item_ids": ["paneer_masala_dosa"],
    })
    assert n_single_q["success"] is False
    assert n_single_q.get("exact_item_id") == "paneer_masala_dosa"
    assert mem.get_clarification_state() is None

    n_single_id = ctx.execute_tool("navigate_kiosk", {
        "target_screen": "clarification",
        "candidate_item_ids": ["paneer_masala_dosa"],
    })
    assert n_single_id["success"] is False

    # 4. Subsequent resolve_clarification fails safely and leaves cart unchanged (qty=1, ₹130)
    r_bad = ctx.execute_tool("resolve_clarification", {"action": "select", "item_id": "paneer_masala_dosa"})
    assert r_bad["success"] is False
    assert calculate_cart_totals(cart_store) == (1, 130.0)

    # 5. Genuine ambiguous request ('Set Dosa' -> 2 options) still opens clarification and resolves cleanly
    n_ambig = ctx.execute_tool("navigate_kiosk", {"target_screen": "clarification", "clarification_query": "Set Dosa", "intended_quantity": 2})
    assert n_ambig["success"] is True and len(n_ambig["clarification"]["options"]) >= 2
    r_good = ctx.execute_tool("resolve_clarification", {"action": "select", "item_id": "ghee_set_dosa"})
    assert r_good["success"] is True
    assert calculate_cart_totals(cart_store) == (3, 290.0)

    # 6. Duplicate same-turn resolve_clarification prevented without double-adding
    r_dup = ctx.execute_tool("resolve_clarification", {"action": "select", "item_id": "ghee_set_dosa"})
    assert r_dup["duplicate_prevented"] is True
    assert calculate_cart_totals(cart_store) == (3, 290.0)


def test_prompt_variant_d_compact_layer_c_and_lm_studio_reasoning_effort(monkeypatch):
    """Verifies Variant D compact prompt, Layer C pruning, and LM_STUDIO_REASONING_EFFORT forwarding."""
    from model_adapter import ModelAdapter

    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    mem = engine.memory_manager.get_memory("test_var_d")
    p_a = engine._build_system_prompt(memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO", variant="A")
    p_d = engine._build_system_prompt(memory=mem, effective_cart=[], merged_ui={}, language_preference="AUTO", variant="D")

    assert len(p_d) < len(p_a) - 1000
    assert "CATALOGUE DIRECTORY:" in p_d
    assert "Prasadam" in p_d
    assert "find_and_order_items" in p_d

    layer_c = engine._build_layer_c_live_context(
        memory=mem,
        effective_cart=[],
        merged_ui={"screen": "home"},
        language_preference="AUTO",
    )
    assert "conversational_phase" not in layer_c["INTERACTION STATE"]

    captured_payloads = []

    class _MockUrlResp:
        def __init__(self, body_bytes):
            self._body = body_bytes

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def _fake_urlopen(req, timeout=None):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _MockUrlResp(
            json.dumps({
                "model": "qwen3.5-4b",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Vanakkam!"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            }).encode("utf-8")
        )

    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("LM_STUDIO_REASONING_EFFORT", "none")

    adapter = ModelAdapter()
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        r1 = adapter.generate_with_tools("sys", [{"role": "user", "content": "Hi"}], TOOL_DECLARATIONS)
        assert r1["ok"] is True and r1["error"] is None
        assert captured_payloads[-1].get("reasoning_effort") == "none"

        monkeypatch.setenv("LM_STUDIO_REASONING_EFFORT", "unset")
        r2 = adapter.generate_with_tools("sys", [{"role": "user", "content": "Hi"}], TOOL_DECLARATIONS)
        assert r2["ok"] is True and r2["error"] is None
        assert "reasoning_effort" not in captured_payloads[-1]


def test_spoken_fact_validator_longest_match_overlap():
    """
    Longer item names (e.g. 'Schezwan Paneer Fried Rice') must not be falsely
    rejected by shorter substring items ('Paneer Fried Rice') during price checks.
    """
    from cashier_response_generator import CashierResponseGenerator

    catalog = [
        {"id": "paneer_fried_rice", "name": "Paneer Fried Rice", "price": 185},
        {"id": "schezwan_paneer_fried_rice", "name": "Schezwan Paneer Fried Rice", "price": 195},
    ]
    res_ok = CashierResponseGenerator._validate_spoken_menu_facts_impl(
        spoken="We have Schezwan Paneer Fried Rice (₹195) available.",
        expected_items=catalog,
    )
    assert res_ok is True

    res_bad = CashierResponseGenerator._validate_spoken_menu_facts_impl(
        spoken="We have Schezwan Paneer Fried Rice (₹99) available.",
        expected_items=catalog,
    )
    assert res_bad is False


def test_stable_tool_schema_cache_enforces_capability_gate(monkeypatch, caplog):
    """
    When PRASADAM_STABLE_TOOL_SCHEMA_CACHE=true keeps all 9 TOOL_DECLARATIONS
    constant for LM Studio / llama-server KV cache reuse, the backend still blocks
    any tool call not permitted by the current screen's ToolCapabilityRegistry.
    """
    sid = f"test_cap_gate_{uuid.uuid4().hex[:8]}"
    session_carts[sid] = []
    client.post("/screen", json={"screen": "home", "session_id": sid})

    monkeypatch.setenv("LLM_PROVIDER", "llama_server")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("PRASADAM_STABLE_TOOL_SCHEMA_CACHE", "true")
    monkeypatch.setattr(conversation_engine.model_adapter, "primary_provider", "llama_server", raising=False)

    executed = []

    def _fake_generate(**kwargs):
        # Request must receive full stable 9 tools for prefix caching
        assert len(kwargs.get("tools") or []) == len(TOOL_DECLARATIONS)
        if len(executed) == 0:
            executed.append("round1")
            return {
                "ok": True,
                "error": None,
                "provider": "llama_server",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_bad",
                        "name": "checkout_control",
                        "arguments": {"action": "proceed_to_checkout"},
                    }
                ],
                "assistant_message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_bad",
                            "type": "function",
                            "function": {"name": "checkout_control", "arguments": '{"action":"proceed_to_checkout"}'},
                        }
                    ],
                },
                "metrics": {},
            }
        return {
            "ok": True,
            "error": None,
            "provider": "llama_server",
            "model": "qwen3.5-4b",
            "content": "Your cart is currently empty — please pick an item first!",
            "tool_calls": [],
            "assistant_message": {"role": "assistant", "content": "Your cart is currently empty — please pick an item first!"},
            "metrics": {},
        }

    with caplog.at_level("WARNING"), patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_fake_generate):
        resp = client.post("/message", json={"message": "Checkout now", "session_id": sid}).json()

    assert session_carts[sid] == []
    assert "Blocked disallowed tool call 'checkout_control'" in caplog.text
    assert resp.get("action") != "proceed_to_checkout"


def test_fast_post_tool_reply_smoke(monkeypatch):
    """
    PRASADAM_FAST_POST_TOOL_REPLY=true produces verified concise EN/KN replies
    for unambiguous orders & clarifications and refuses to bypass Round 2 on partial failures.
    """
    from conversation_memory import SessionConversationMemory

    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")
    mem = SessionConversationMemory(session_id="fast_reply_smoke")

    cart_items = [
        {"id": "black_coffee", "name": "Black Coffee", "price": 25.0, "quantity": 1, "selected_customizations": {}}
    ]
    # 1. Kannada unambiguous cart mutation
    ctx_kn = TurnExecutionContext(
        session_id="fast_reply_smoke",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db={},
        initial_cart=list(cart_items),
        cart_mutator=None,
        orders_store=order_records,
        memory=mem,
        state={"screen": "menu", "cart": list(cart_items)},
    )
    ctx_kn.cart_mutated_in_turn = True
    ctx_kn.ui_actions.append(
        {"type": "add_to_cart", "payload": {"id": "black_coffee", "name": "Black Coffee", "price": 25.0, "quantity": 1}}
    )
    ctx_kn.round_tool_outcomes.append([{"name": "find_and_order_items", "ok": True, "summary": "order added=1 ambig=0 unavail=0 not_found=0 total=25"}])
    reply_kn = conversation_engine._try_build_fast_post_tool_reply(
        exec_ctx=ctx_kn,
        memory=mem,
        raw_msg="ಒಂದು Black Coffee ಕೊಡಿ",
        language_preference="kn",
        starting_screen="menu",
        starting_category=None,
        starting_section=None,
    )
    assert reply_kn is not None and "Black Coffee" in reply_kn and "₹25" in reply_kn

    # 2. Partial failure (not_found=1) must return None so Round 2 handles explanation
    ctx_partial = TurnExecutionContext(
        session_id="fast_reply_smoke",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db={},
        initial_cart=list(cart_items),
        cart_mutator=None,
        orders_store=order_records,
        memory=mem,
        state={"screen": "menu", "cart": list(cart_items)},
    )
    ctx_partial.cart_mutated_in_turn = True
    ctx_partial.round_tool_outcomes.append([{"name": "find_and_order_items", "ok": True, "summary": "order added=1 ambig=0 unavail=0 not_found=1 total=25"}])
    assert (
        conversation_engine._try_build_fast_post_tool_reply(
            exec_ctx=ctx_partial,
            memory=mem,
            raw_msg="One black coffee and one pizza",
            language_preference="en",
            starting_screen="menu",
            starting_category=None,
            starting_section=None,
        )
        is None
    )

    # 3. browse_or_search_menu(mode='order') resolving unambiguous must return None so Round 2 completes modify_cart
    ctx_browse_ord = TurnExecutionContext(
        session_id="fast_reply_smoke",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db={},
        initial_cart=[],
        cart_mutator=None,
        orders_store=order_records,
        memory=mem,
        state={"screen": "home", "cart": []},
    )
    ctx_browse_ord.last_intent = "menu_query"
    ctx_browse_ord.round_tool_outcomes.append([
        {
            "name": "browse_or_search_menu",
            "args": {"query": "Black Coffee", "mode": "order", "intended_quantity": 2},
            "ok": True,
            "summary": "q=Black Coffee -> 1 items (unambiguous)",
            "result": {"success": True, "resolution_status": "unambiguous", "exact_item_id": "black_coffee"},
        }
    ])
    assert (
        conversation_engine._try_build_fast_post_tool_reply(
            exec_ctx=ctx_browse_ord,
            memory=mem,
            raw_msg="Two Black Coffee",
            language_preference="en",
            starting_screen="home",
            starting_category=None,
            starting_section=None,
        )
        is None
    )


def _seed_four_item_cart(sid: str):
    """Seeds cart with 2x Ghee Roast Masala Dosa (190), 1x Black Coffee (25), 1x Badam Milk (25) = 240."""
    from cashier_tools import _make_cart_line

    session_carts[sid] = [
        _make_cart_line(ALL_ITEMS_BY_ID["ghee_roast_masala_dosa"], 2),
        _make_cart_line(ALL_ITEMS_BY_ID["black_coffee"], 1),
        _make_cart_line(ALL_ITEMS_BY_ID["badam_milk"], 1),
    ]
    return session_carts[sid]


def test_modify_cart_remove_single_unit_from_four_item_cart():
    """Tests A & B: Removing Black Coffee from 4-item cart (₹240) leaves 3 items (₹215) preserving dosas and Badam Milk."""
    from conversation_memory import SessionConversationMemory

    sid = f"rem_single_{uuid.uuid4().hex[:8]}"
    initial = _seed_four_item_cart(sid)
    cnt0, tot0 = calculate_cart_totals(initial)
    assert cnt0 == 4 and tot0 == 240.0

    mem = SessionConversationMemory(session_id=sid)
    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db={},
        initial_cart=initial,
        cart_mutator=None,
        orders_store=order_records,
        memory=mem,
        state={"screen": "menu_items", "cart": list(initial)},
    )
    res = ctx.execute_tool("modify_cart", {"operations": [{"op": "remove", "item_id": "black_coffee"}]})
    assert res["success"] is True
    assert res["cart_count"] == 3
    assert res["cart_total"] == 215.0
    remaining = {it["id"]: it["quantity"] for it in res["cart"]}
    assert remaining == {"ghee_roast_masala_dosa": 2, "badam_milk": 1}


def test_modify_cart_reduce_multi_unit_item_preserves_remaining():
    """Test C: Reducing 2x Black Coffee via set_quantity=1 removes only one unit and keeps 1 remaining."""
    from cashier_tools import _make_cart_line
    from conversation_memory import SessionConversationMemory

    sid = f"dec_qty_{uuid.uuid4().hex[:8]}"
    initial = [_make_cart_line(ALL_ITEMS_BY_ID["black_coffee"], 2)]
    mem = SessionConversationMemory(session_id=sid)
    ctx = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db={},
        initial_cart=initial,
        cart_mutator=None,
        orders_store=order_records,
        memory=mem,
        state={"screen": "cart", "cart": list(initial)},
    )
    res = ctx.execute_tool("modify_cart", {"operations": [{"op": "set_quantity", "item_id": "black_coffee", "quantity": 1}]})
    assert res["success"] is True
    assert res["cart_count"] == 1
    assert res["cart_total"] == 25.0
    assert res["cart"][0]["id"] == "black_coffee"
    assert res["cart"][0]["quantity"] == 1


def test_fast_post_tool_reply_removal_and_quantity_reduction_accuracy(monkeypatch):
    """
    Test D: Fast post-tool reply accurately confirms Kannada/EN removals and quantity reductions
    and NEVER emits addition wording ('Added' / 'ಸೇರಿಸಲಾಗಿದೆ') for removals or reductions.
    """
    from cashier_tools import _make_cart_line
    from conversation_memory import SessionConversationMemory

    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")
    mem = SessionConversationMemory(session_id="fast_rem_test")

    # 1. Kannada full removal via modify_cart(op='remove') -> must say ತೆಗೆದುಹಾಕಲಾಗಿದೆ, never ಸೇರಿಸಲಾಗಿದೆ
    remaining_3 = [
        _make_cart_line(ALL_ITEMS_BY_ID["ghee_roast_masala_dosa"], 2),
        _make_cart_line(ALL_ITEMS_BY_ID["badam_milk"], 1),
    ]
    ctx_rem_kn = TurnExecutionContext(
        session_id="fast_rem_test",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db={},
        initial_cart=remaining_3,
        cart_mutator=None,
        orders_store=order_records,
        memory=mem,
        state={"screen": "menu_items", "cart": list(remaining_3)},
    )
    ctx_rem_kn.cart_mutated_in_turn = True
    ctx_rem_kn.last_intent = "remove_from_cart"
    ctx_rem_kn.ui_actions.append({"type": "remove_from_cart", "payload": {"id": "black_coffee"}})
    ctx_rem_kn.round_tool_outcomes.append([{"name": "modify_cart", "ok": True, "summary": "cart_ops=1 total=215"}])
    reply_kn = conversation_engine._try_build_fast_post_tool_reply(
        exec_ctx=ctx_rem_kn,
        memory=mem,
        raw_msg="ರಿಮೂವ್ ಒಂದ್ ಬ್ಲಾಕ್ ಕಾಫಿ",
        language_preference="AUTO",
        starting_screen="menu_items",
        starting_category=None,
        starting_section=None,
    )
    assert reply_kn is not None
    assert "Black Coffee" in reply_kn and "ತೆಗೆದುಹಾಕಲಾಗಿದೆ" in reply_kn
    assert "₹215" in reply_kn and "3" in reply_kn
    assert "ಸೇರಿಸಲಾಗಿದೆ" not in reply_kn and "Added" not in reply_kn

    # 2. Quantity reduction (2 -> 1) via set_quantity -> reports 1 remaining, never addition
    remaining_1 = [_make_cart_line(ALL_ITEMS_BY_ID["black_coffee"], 1)]
    for lang_pref, msg_txt, forbid in (
        ("en", "Remove one Black Coffee", ("Added", "ಸೇರಿಸಲಾಗಿದೆ")),
        ("kn", "ಒಂದು Black Coffee ಕಡಿಮೆ ಮಾಡಿ", ("Added", "ಸೇರಿಸಲಾಗಿದೆ")),
    ):
        ctx_red = TurnExecutionContext(
            session_id="fast_rem_test",
            all_items=ALL_ITEMS_BY_ID,
            menu_structure=MENU_STRUCTURE,
            section_items_db={},
            initial_cart=remaining_1,
            cart_mutator=None,
            orders_store=order_records,
            memory=mem,
            state={"screen": "cart", "cart": list(remaining_1)},
        )
        ctx_red.cart_mutated_in_turn = True
        ctx_red.last_intent = "set_quantity"
        ctx_red.ui_actions.append({"type": "set_quantity", "payload": {"id": "black_coffee", "quantity": 1}})
        ctx_red.round_tool_outcomes.append([{"name": "modify_cart", "ok": True, "summary": "cart_ops=1 total=25"}])
        r = conversation_engine._try_build_fast_post_tool_reply(
            exec_ctx=ctx_red,
            memory=mem,
            raw_msg=msg_txt,
            language_preference=lang_pref,
            starting_screen="cart",
            starting_category=None,
            starting_section=None,
        )
        assert r is not None
        assert "Black Coffee x1" in r
        for bad in forbid:
            assert bad not in r

    # 3. set_quantity=0 behaves as removal, never addition
    ctx_zero = TurnExecutionContext(
        session_id="fast_rem_test",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db={},
        initial_cart=[],
        cart_mutator=None,
        orders_store=order_records,
        memory=mem,
        state={"screen": "cart", "cart": []},
    )
    ctx_zero.cart_mutated_in_turn = True
    ctx_zero.ui_actions.append({"type": "set_quantity", "payload": {"id": "black_coffee", "quantity": 0}})
    ctx_zero.round_tool_outcomes.append([{"name": "modify_cart", "ok": True, "summary": "cart_ops=1 total=0"}])
    r_zero = conversation_engine._try_build_fast_post_tool_reply(
        exec_ctx=ctx_zero,
        memory=mem,
        raw_msg="Remove Black Coffee",
        language_preference="en",
        starting_screen="cart",
        starting_category=None,
        starting_section=None,
    )
    assert r_zero is not None and "Removed Black Coffee" in r_zero and "Added" not in r_zero


@pytest.mark.parametrize(
    "utterance,expect_kn",
    [
        ("ರಿಮೂವ್ ಒಂದ್ ಬ್ಲಾಕ್ ಕಾಫಿ", True),
        ("ಬ್ಲಾಕ್ ಕಾಫಿ ಬೇಡ", True),
        ("Remove one Black Coffee", False),
    ],
)
def test_removal_tool_selection_contract_multilingual(monkeypatch, utterance, expect_kn):
    """
    Test E: Deterministic mocked model contract test verifying prompt Variant D & tool schemas
    carry explicit ADD-ONLY vs modify_cart removal boundaries, capability registry exposes modify_cart,
    and fast post-tool reply produces non-addition removal confirmations reducing 4 items (₹240) -> 3 (₹215).
    """
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("PRASADAM_PROMPT_VARIANT", "D")
    monkeypatch.setenv("PRASADAM_STABLE_TOOL_SCHEMA_CACHE", "true")
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setattr(conversation_engine.model_adapter, "llm_provider", "lm_studio", raising=False)
    monkeypatch.setattr(conversation_engine.model_adapter, "provider", "lm_studio", raising=False)

    sid = f"rem_contract_{uuid.uuid4().hex[:8]}"
    _seed_four_item_cart(sid)
    client.post("/screen", json={"screen": "menu_items", "section_id": "hot_beverages", "session_id": sid})

    def _mock_model_modify_cart(**kwargs):
        sys_prompt = kwargs.get("system_prompt") or ""
        assert "EXCLUDING remove, cancel, delete" in sys_prompt
        assert "NEVER `find_and_order_items`" in sys_prompt
        assert "LIVE KIOSK CONTEXT" in sys_prompt
        tools = kwargs.get("tools") or []
        by_name = {t["name"]: t for t in tools}
        assert "ADD-ONLY" in by_name["find_and_order_items"]["description"]
        assert "NEVER use it to remove, cancel, delete or reduce quantities" in by_name["find_and_order_items"]["description"]
        assert "op='remove'" in by_name["modify_cart"]["description"] and "op='set_quantity'" in by_name["modify_cart"]["description"]

        args = {"operations": [{"op": "remove", "item_id": "black_coffee"}]}
        return {
            "ok": True,
            "error": None,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "",
            "tool_calls": [{"id": "call_rem_1", "name": "modify_cart", "arguments": args}],
            "assistant_message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_rem_1", "type": "function", "function": {"name": "modify_cart", "arguments": json.dumps(args)}}
                ],
            },
            "metrics": {},
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_mock_model_modify_cart):
        resp = client.post("/message", json={"message": utterance, "session_id": sid}).json()

    assert resp["intent"] == "remove_from_cart"
    assert resp["data"]["cart_count"] == 3
    assert resp["data"]["cart_total"] == 215.0
    remaining = {it["id"]: it["quantity"] for it in resp["data"]["cart"]}
    assert remaining == {"ghee_roast_masala_dosa": 2, "badam_milk": 1}
    if expect_kn:
        assert "ತೆಗೆದುಹಾಕಲಾಗಿದೆ" in resp["message"]
        assert "ಸೇರಿಸಲಾಗಿದೆ" not in resp["message"]
    else:
        assert "Removed Black Coffee" in resp["message"]
        assert "Added" not in resp["message"]


def test_stable_tool_cache_closes_tools_on_verbalization_and_fact_correction_rounds(monkeypatch, caplog):
    """
    When PRASADAM_STABLE_TOOL_SCHEMA_CACHE=true, all 9 tool declarations and tool_choice='auto'
    remain preserved across verbalization-only and fact-correction rounds so LM Studio keeps the
    prompt-prefix KV cache intact while backend capability gating blocks all unexposed tools.
    """
    sid = f"test_cap_close_{uuid.uuid4().hex[:8]}"
    session_carts[sid] = []
    client.post("/screen", json={"screen": "categories", "session_id": sid})

    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("PRASADAM_STABLE_TOOL_SCHEMA_CACHE", "true")
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "false")
    monkeypatch.setattr(conversation_engine.model_adapter, "primary_provider", "lm_studio", raising=False)
    monkeypatch.setattr(conversation_engine.model_adapter, "llm_provider", "lm_studio", raising=False)

    observed_rounds = []

    def _fake_generate(**kwargs):
        observed_rounds.append({
            "tools_count": len(kwargs.get("tools") or []),
            "tool_choice": kwargs.get("tool_choice"),
            "last_msg": (kwargs.get("messages") or [])[-1].get("content", ""),
        })
        idx = len(observed_rounds)
        if idx == 1:
            # Round 1: normal open round calls terminal detail lookup
            assert kwargs.get("tool_choice") == "auto"
            assert len(kwargs.get("tools") or []) == len(TOOL_DECLARATIONS)
            args = {"item_id": "black_coffee"}
            return {
                "ok": True,
                "error": None,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [{"id": "c_det_1", "name": "get_item_details", "arguments": args}],
                "finish_reason": "tool_calls",
            }
        if idx == 2:
            # Round 2: verbalization-only keeps tools + tool_choice='auto' for LM Studio KV prefix reuse
            assert kwargs.get("tool_choice") == "auto"
            assert len(kwargs.get("tools") or []) == len(TOOL_DECLARATIONS)
            # Trigger fact check failure on purpose (non-menu item) to exercise Round 3 fact-correction closure
            return {
                "ok": True,
                "error": None,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "We also have Filter Coffee along with Black Coffee.",
                "tool_calls": [],
                "finish_reason": "stop",
            }
        # Round 3: fact-correction round also preserves tools + tool_choice='auto' while instructing no tool calls
        assert kwargs.get("tool_choice") == "auto"
        assert len(kwargs.get("tools") or []) == len(TOOL_DECLARATIONS)
        assert "without calling any tools" in ((kwargs.get("messages") or [])[-1].get("content") or "")
        return {
            "ok": True,
            "error": None,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "Black Coffee is brewed black without milk and costs ₹25.",
            "tool_calls": [],
            "finish_reason": "stop",
        }

    with caplog.at_level("WARNING"), patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_fake_generate):
        resp = client.post("/message", json={"message": "Tell me about Black Coffee", "session_id": sid}).json()

    assert len(observed_rounds) == 3
    assert [r["tool_choice"] for r in observed_rounds] == ["auto", "auto", "auto"]
    assert all(r["tools_count"] == len(TOOL_DECLARATIONS) for r in observed_rounds)
    assert "Blocked" not in caplog.text
    assert resp["message"] == "Black Coffee is brewed black without milk and costs ₹25."


def test_stable_tool_cache_keeps_auto_for_open_round_and_none_for_direct_verbalization(monkeypatch):
    """
    Verifies both open follow-up rounds and terminal post-tool verbalization keep
    full TOOL_DECLARATIONS + tool_choice='auto' when PRASADAM_STABLE_TOOL_SCHEMA_CACHE=true.
    """
    sid = f"test_cap_mixed_{uuid.uuid4().hex[:8]}"
    session_carts[sid] = []
    client.post("/screen", json={"screen": "categories", "session_id": sid})

    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("PRASADAM_STABLE_TOOL_SCHEMA_CACHE", "true")
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "false")
    monkeypatch.setattr(conversation_engine.model_adapter, "primary_provider", "lm_studio", raising=False)
    monkeypatch.setattr(conversation_engine.model_adapter, "llm_provider", "lm_studio", raising=False)

    observed_choices = []

    def _fake_generate(**kwargs):
        observed_choices.append((len(kwargs.get("tools") or []), kwargs.get("tool_choice")))
        idx = len(observed_choices)
        if idx == 1:
            return {
                "ok": True,
                "error": None,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": "b1",
                        "name": "browse_or_search_menu",
                        "arguments": {"mode": "browse", "section_id": "hot_beverages", "query": ""},
                    }
                ],
                "finish_reason": "tool_calls",
            }
        if idx == 2:
            # browse_discovery_needs_nav keeps navigate_kiosk open -> still 'auto'
            return {
                "ok": True,
                "error": None,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": "n1",
                        "name": "navigate_kiosk",
                        "arguments": {"target_screen": "menu_items", "section_id": "hot_beverages"},
                    }
                ],
                "finish_reason": "tool_calls",
            }
        return {
            "ok": True,
            "error": None,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "Here are our Hot Beverages, including Jaggery Coffee and Black Coffee.",
            "tool_calls": [],
            "finish_reason": "stop",
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_fake_generate):
        resp = client.post("/message", json={"message": "Show hot beverages", "session_id": sid}).json()

    assert observed_choices == [
        (len(TOOL_DECLARATIONS), "auto"),
        (len(TOOL_DECLARATIONS), "auto"),
        (len(TOOL_DECLARATIONS), "auto"),
    ]
    assert resp["screen"] == "menu_items"
    assert "Jaggery Coffee" in resp["message"]


def test_stable_tool_cache_blocked_tool_empty_text_uses_verified_summary_without_extra_round(monkeypatch, caplog):
    """
    During verbalization-only Round 2 with stable_tool_cache=True (tool_choice='auto'),
    if the model emits an unexposed tool call with empty text, backend blocking prevents
    execution and immediately returns the verified deterministic outcome summary without
    triggering a Round 3 retry.
    """
    sid = f"test_cap_blocked_empty_{uuid.uuid4().hex[:8]}"
    session_carts[sid] = []
    client.post("/screen", json={"screen": "categories", "session_id": sid})

    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("PRASADAM_STABLE_TOOL_SCHEMA_CACHE", "true")
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "false")
    monkeypatch.setattr(conversation_engine.model_adapter, "primary_provider", "lm_studio", raising=False)
    monkeypatch.setattr(conversation_engine.model_adapter, "llm_provider", "lm_studio", raising=False)

    calls = []

    def _fake_generate(**kwargs):
        calls.append((len(kwargs.get("tools") or []), kwargs.get("tool_choice")))
        if len(calls) == 1:
            return {
                "ok": True,
                "error": None,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c_det_1",
                        "name": "get_item_details",
                        "arguments": {"item_id": "black_coffee"},
                    }
                ],
                "finish_reason": "tool_calls",
            }
        # Round 2 attempts a blocked cart mutation with empty customer-facing text
        return {
            "ok": True,
            "error": None,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "",
            "tool_calls": [
                {
                    "id": "c_blocked_add",
                    "name": "find_and_order_items",
                    "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]},
                }
            ],
            "finish_reason": "tool_calls",
        }

    with caplog.at_level("WARNING"), patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_fake_generate):
        resp = client.post("/message", json={"message": "Tell me about Black Coffee", "session_id": sid}).json()

    assert calls == [
        (len(TOOL_DECLARATIONS), "auto"),
        (len(TOOL_DECLARATIONS), "auto"),
    ]
    assert session_carts[sid] == []
    assert "Blocked 1 unexposed tool call(s) during 0-tool verbalization round." in caplog.text
    assert "counter staff" in resp["message"].lower()


def test_max_rounds_synthesis_preserves_stable_tools_for_lm_studio(monkeypatch):
    """
    When MAX_TOOL_ROUNDS finishes still calling tools under stable_tool_cache=True,
    the fallback synthesis call keeps TOOL_DECLARATIONS + tool_choice='auto' for KV reuse,
    ignores any tool calls returned by synthesis, and verifies or falls back deterministically.
    """
    sid = f"test_max_synth_{uuid.uuid4().hex[:8]}"
    session_carts[sid] = []
    client.post("/screen", json={"screen": "categories", "session_id": sid})

    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("PRASADAM_STABLE_TOOL_SCHEMA_CACHE", "true")
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "false")
    monkeypatch.setattr(conversation_engine.model_adapter, "primary_provider", "lm_studio", raising=False)
    monkeypatch.setattr(conversation_engine.model_adapter, "llm_provider", "lm_studio", raising=False)

    calls = []

    def _fake_generate(**kwargs):
        calls.append((len(kwargs.get("tools") or []), kwargs.get("tool_choice")))
        idx = len(calls)
        if idx <= 4:
            queries = ["dosa", "idly", "vada", "coffee"]
            return {
                "ok": True,
                "error": None,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"r_{idx}",
                        "name": "browse_or_search_menu",
                        "arguments": {"mode": "browse", "query": queries[idx - 1]},
                    }
                ],
                "finish_reason": "tool_calls",
            }
        # Synthesis pass emits a stray tool call + empty content -> must not execute or fail
        return {
            "ok": True,
            "error": None,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "",
            "tool_calls": [
                {
                    "id": "synth_bad",
                    "name": "find_and_order_items",
                    "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]},
                }
            ],
            "finish_reason": "tool_calls",
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_fake_generate):
        resp = client.post("/message", json={"message": "Show me coffee", "session_id": sid}).json()

    assert len(calls) == 5
    assert all(pair == (len(TOOL_DECLARATIONS), "auto") for pair in calls)
    assert session_carts[sid] == []
    assert resp["message"]


def test_new_customer_session_start_isolates_history_cart_and_personal_context(monkeypatch):
    """
    Verifies Customer A -> Customer B isolation across /session/start:
    Customer A introduces personal context ('My name is Alex') + adds an item to cart.
    Customer B starts a new session via POST /session/start and asks 'What did I tell you my name was?'
    -> B must have empty cart, empty Layer B history, zero 'Alex' in LLM prompt/context, and A stays intact.
    """
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setattr(conversation_engine.model_adapter, "primary_provider", "lm_studio", raising=False)
    monkeypatch.setattr(conversation_engine.model_adapter, "llm_provider", "lm_studio", raising=False)

    sid_a = client.post("/session/start").json()["session_id"]
    captured_calls = []

    def _fake_lm_studio(**kwargs):
        captured_calls.append({
            "system_prompt": kwargs.get("system_prompt") or "",
            "messages": list(kwargs.get("messages") or []),
        })
        last_user = (kwargs.get("messages") or [{}])[-1].get("content", "")
        if "CUSTOMER MESSAGE:\nMy name is Alex." in last_user:
            return {
                "ok": True,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "Nice to meet you, Alex! What can I get for you today?",
                "tool_calls": [],
                "finish_reason": "stop",
            }
        if "CUSTOMER MESSAGE:\nAdd one Black Coffee." in last_user:
            return {
                "ok": True,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": "ca_1",
                        "name": "find_and_order_items",
                        "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]},
                    }
                ],
                "finish_reason": "tool_calls",
            }
        # Customer B asks what name was given earlier: answer strictly from supplied messages
        joined_history = json.dumps(kwargs.get("messages") or [], ensure_ascii=False)
        if "Alex" in joined_history:
            return {
                "ok": True,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "You told me your name is Alex.",
                "tool_calls": [],
                "finish_reason": "stop",
            }
        return {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "We are starting a fresh order, so you haven't shared your name yet. How can I help you today?",
            "tool_calls": [],
            "finish_reason": "stop",
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_fake_lm_studio):
        ra1 = client.post("/message", json={"message": "My name is Alex.", "session_id": sid_a}).json()
        ra2 = client.post("/message", json={"message": "Add one Black Coffee.", "session_id": sid_a}).json()

    assert "Alex" in ra1["message"]
    assert ra2["data"]["cart_count"] == 1
    assert len(conversation_engine.memory_manager.get_memory(sid_a).build_history_messages(max_turns=12)) >= 4

    # Customer B presses Touch to Start -> GET / POST /session/start
    sid_b = client.post("/session/start").json()["session_id"]
    assert sid_b != sid_a
    cart_b = client.get(f"/cart?session_id={sid_b}").json()
    assert cart_b["itemCount"] == 0 and cart_b["cart"] == []
    assert conversation_engine.memory_manager.get_memory(sid_b).build_history_messages(max_turns=12) == []

    captured_calls.clear()
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_fake_lm_studio):
        rb = client.post("/message", json={"message": "What did I tell you my name was?", "session_id": sid_b}).json()

    assert len(captured_calls) == 1
    b_payload_str = json.dumps(captured_calls[0], ensure_ascii=False)
    assert "Alex" not in b_payload_str
    assert "Black Coffee" not in json.dumps(captured_calls[0]["messages"], ensure_ascii=False)
    assert len(captured_calls[0]["messages"]) == 1  # Zero Layer B history turns from A
    assert "LIVE AUTHORITATIVE CART:empty" in captured_calls[0]["messages"][0]["content"]
    assert rb["data"]["cart_count"] == 0
    assert "Alex" not in rb["message"]
    # Session A remains isolated and intact
    assert client.get(f"/cart?session_id={sid_a}").json()["itemCount"] == 1


def test_menu_navigation_depth_direct_section_vs_subcategories(monkeypatch):
    """
    Verifies taxonomy-driven navigation depth across Meals, Sweets, Curries, Beverages,
    single-section Breads collapse, genuine multi-section Starters subcategories, and specific items.
    """
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    # 1. Section requests that overlap macro-group names must land directly on menu_items
    #    even if the LLM passes target_screen='subcategories' after browsing the query,
    #    or relies on browse fallback navigation.
    section_cases = [
        ("What do you have in meals?", "meals", "meals_and_rice", "meals", "South Meals"),
        ("What do you have in sweets?", "sweets", "beverages_and_sweets", "sweet_items", "Jamoon"),
        ("Show me the curries.", "curries", "curries_and_main_course", "indian_curries", "Curry"),
        ("Show me the beverages.", "beverages", "beverages_and_sweets", "hot_beverages", "Coffee"),
    ]

    for idx, (utterance, query_txt, parent_cat, expected_sec, expected_spoken_token) in enumerate(section_cases):
        # Pattern A: browse_or_search_menu(query=...) + navigate_kiosk(subcategories, parent_cat)
        sid_a = client.post("/session/start").json()["session_id"]
        scripted_a = [
            {
                "ok": True,
                "provider": "gemini",
                "model": "mock",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"b_{idx}",
                        "name": "browse_or_search_menu",
                        "arguments": {"mode": "browse", "query": query_txt, "category_id": parent_cat},
                    },
                    {
                        "id": f"n_{idx}",
                        "name": "navigate_kiosk",
                        "arguments": {"target_screen": "subcategories", "category_id": parent_cat},
                    },
                ],
                "provider_opaque": {},
                "finish_reason": "STOP",
                "error": None,
            }
        ]
        with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=scripted_a):
            res_a = client.post("/message", json={"message": utterance, "session_id": sid_a, "screen": "categories"}).json()

        assert res_a["screen"] == "menu_items", f"{utterance} -> {res_a}"
        assert res_a["intent"] == "show_section"
        assert res_a["data"]["section_id"] == expected_sec
        assert res_a["data"]["category_id"] == parent_cat
        assert res_a["actions"] == [
            {
                "type": "navigate",
                "payload": {
                    "screen": "menu_items",
                    "section_id": expected_sec,
                    "category_id": parent_cat,
                },
            }
        ]
        assert expected_spoken_token.lower() in res_a["message"].lower()

        # Pattern B: browse_or_search_menu(query=...) only (fallback navigation)
        sid_b = client.post("/session/start").json()["session_id"]
        scripted_b = [
            {
                "ok": True,
                "provider": "gemini",
                "model": "mock",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"fb_{idx}",
                        "name": "browse_or_search_menu",
                        "arguments": {"mode": "browse", "query": query_txt},
                    }
                ],
                "provider_opaque": {},
                "finish_reason": "STOP",
                "error": None,
            }
        ]
        with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=scripted_b):
            res_b = client.post("/message", json={"message": utterance, "session_id": sid_b, "screen": "categories"}).json()

        assert res_b["screen"] == "menu_items"
        assert res_b["intent"] == "show_section"
        assert res_b["data"]["section_id"] == expected_sec
        assert res_b["actions"][0]["payload"]["section_id"] == expected_sec

    # 2. Single-section macro-group ('indian_breads' -> 'indian_breads_roti') collapses automatically
    sid_bread = client.post("/session/start").json()["session_id"]
    with patch.object(
        conversation_engine.model_adapter,
        "generate_with_tools",
        return_value={
            "ok": True,
            "provider": "gemini",
            "model": "mock",
            "content": "",
            "tool_calls": [
                {
                    "id": "br_1",
                    "name": "navigate_kiosk",
                    "arguments": {"target_screen": "subcategories", "category_id": "indian_breads"},
                }
            ],
            "provider_opaque": {},
            "finish_reason": "STOP",
            "error": None,
        },
    ):
        res_bread = client.post("/message", json={"message": "Show me Indian breads.", "session_id": sid_bread, "screen": "categories"}).json()
    assert res_bread["screen"] == "menu_items"
    assert res_bread["intent"] == "show_section"
    assert res_bread["data"]["section_id"] == "indian_breads_roti"
    assert "Indian Breads" in res_bread["message"] or "Roti" in res_bread["message"]

    # 3. Genuine multi-section macro-group ('starters_and_sides') preserves subcategories
    #    and speaks the subsections rather than unrelated individual dishes.
    sid_starters = client.post("/session/start").json()["session_id"]
    with patch.object(
        conversation_engine.model_adapter,
        "generate_with_tools",
        return_value={
            "ok": True,
            "provider": "gemini",
            "model": "mock",
            "content": "",
            "tool_calls": [
                {
                    "id": "st_1",
                    "name": "browse_or_search_menu",
                    "arguments": {"mode": "browse", "query": "starters", "category_id": "starters_and_sides"},
                },
                {
                    "id": "st_2",
                    "name": "navigate_kiosk",
                    "arguments": {"target_screen": "subcategories", "category_id": "starters_and_sides"},
                },
            ],
            "provider_opaque": {},
            "finish_reason": "STOP",
            "error": None,
        },
    ):
        res_starters = client.post("/message", json={"message": "What starters do you have?", "session_id": sid_starters, "screen": "categories"}).json()

    assert res_starters["screen"] == "subcategories"
    assert res_starters["intent"] == "show_category"
    assert res_starters["data"]["category_id"] == "starters_and_sides"
    assert "section_id" not in res_starters["data"]
    assert res_starters["actions"] == [
        {"type": "navigate", "payload": {"screen": "subcategories", "category_id": "starters_and_sides"}}
    ]
    assert "Chinese Starters" in res_starters["message"]
    assert "Indian Starters" in res_starters["message"]
    assert "₹" not in res_starters["message"]

    # 4. Specific item request still adds directly or navigates to product details without disruption
    sid_item = client.post("/session/start").json()["session_id"]
    with patch.object(
        conversation_engine.model_adapter,
        "generate_with_tools",
        return_value={
            "ok": True,
            "provider": "gemini",
            "model": "mock",
            "content": "",
            "tool_calls": [
                {
                    "id": "it_1",
                    "name": "find_and_order_items",
                    "arguments": {"items": [{"query": "Ghee Roast Masala Dosa", "quantity": 1}]},
                }
            ],
            "provider_opaque": {},
            "finish_reason": "STOP",
            "error": None,
        },
    ):
        res_item = client.post("/message", json={"message": "Give me one Ghee Roast Masala Dosa.", "session_id": sid_item, "screen": "categories"}).json()

    assert res_item["intent"] == "add_to_cart"
    assert res_item["data"]["cart_count"] == 1
    assert res_item["data"]["cart"][0]["id"] == "ghee_roast_masala_dosa"


def test_lm_studio_short_timeout_helpers_do_not_poison_message_backoff(monkeypatch):
    """Short-timeout helper calls (endpoint-check, barge-in, warmup) must never trigger 15s backoff on LM Studio."""
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LLM_FALLBACK_ENABLED", "false")
    monkeypatch.setenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b")
    conversation_engine.model_adapter._lm_studio_failed_until = 0.0

    with patch.object(
        conversation_engine.model_adapter,
        "_get_http_session",
    ) as mock_sess:
        mock_sess.return_value.post.side_effect = TimeoutError("timed out")
        ep = conversation_engine.classify_endpoint_completeness(transcript="Show me starters", timeout=0.8)
        bc = conversation_engine.classify_barge_in_utterance(transcript="mm-hm", assistant_spoken_text="Hi", timeout=1.5)
        wm = conversation_engine.warm_prefix_cache(prompt_variant="D", force=True)

    assert ep["status"] == "COMPLETE"
    assert bc["decision"] == "INTERRUPT"
    assert wm["probes"][0]["ok"] is False
    assert conversation_engine.model_adapter._lm_studio_failed_until == 0.0

    # Immediate main turn still attempts LM Studio cleanly instead of failing with backed_off
    sid = client.post("/session/start").json()["session_id"]
    fake_stream_body = [
        b'data: {"model":"qwen3.5-4b","choices":[{"delta":{"content":"Hello! How can I help you?"},"finish_reason":null}]}\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":8}}\n',
        b"data: [DONE]\n",
    ]
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.headers = {"Content-Type": "text/event-stream"}
    fake_resp.iter_lines.return_value = iter(fake_stream_body)
    with patch.object(conversation_engine.model_adapter, "_get_http_session") as mock_sess2:
        mock_sess2.return_value.post.return_value = fake_resp
        msg_resp = client.post("/message", json={"message": "Hello", "session_id": sid}).json()

    assert msg_resp["data"]["provider"] == "lm_studio"
    assert msg_resp["data"].get("provider_outage") is not True


def test_drinks_to_starters_normalizes_category_passed_in_section_id(monkeypatch):
    """When LLM passes macro-category 'starters_and_sides' in section_id while browsing Drinks, browse and navigation normalize to subcategories."""
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    for start_screen, screen_payload in (
        ("subcategories", {"screen": "subcategories", "category_id": "beverages_and_sweets"}),
        ("menu_items", {"screen": "menu_items", "category_id": "beverages_and_sweets", "section_id": "hot_beverages"}),
    ):
        sid = client.post("/session/start").json()["session_id"]
        client.post("/screen", json={**screen_payload, "session_id": sid})
        with patch.object(
            conversation_engine.model_adapter,
            "generate_with_tools",
            return_value={
                "ok": True,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": "st_bad_field",
                        "name": "browse_or_search_menu",
                        "arguments": {"mode": "browse", "query": "", "section_id": "starters_and_sides"},
                    }
                ],
                "provider_opaque": {},
                "finish_reason": "tool_calls",
                "error": None,
            },
        ):
            res = client.post(
                "/message",
                json={"message": "Show me starters.", "session_id": sid, "screen": start_screen},
            ).json()

        assert res["screen"] == "subcategories"
        assert res["intent"] == "show_category"
        assert res["data"]["category_id"] == "starters_and_sides"
        assert "section_id" not in res["data"]
        assert res["actions"] == [
            {"type": "navigate", "payload": {"screen": "subcategories", "category_id": "starters_and_sides"}}
        ]
        assert "Soups" in res["message"] and "Indian Starters" in res["message"]


# ---------------------------------------------------------------------------
# Multi-Item Ordering, Sequential Clarification & Mid-Clarification Corrections
# ---------------------------------------------------------------------------

def _new_multi_item_ctx(sid: Optional[str] = None, cart: Optional[List[Dict[str, Any]]] = None):
    from cashier_tools import TurnExecutionContext

    session_id = sid or f"mi-{uuid.uuid4()}"
    mem = conversation_engine.memory_manager.get_memory(session_id)
    ctx = TurnExecutionContext(
        session_id=session_id,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=conversation_engine.section_items_db,
        initial_cart=cart or [],
        cart_mutator=None,
        orders_store={},
        memory=mem,
        state=conversation_engine.get_session_state(session_id),
    )
    return session_id, mem, ctx


def test_multi_item_clear_orders_exact_quantities_and_totals():
    """Scenarios 1 & 2: Clear multi-item orders add exact quantities and compute exact totals."""
    _, mem, ctx = _new_multi_item_ctx()
    res = ctx.execute_tool(
        "find_and_order_items",
        {
            "items": [
                {"query": "idly 1", "quantity": 2},
                {"query": "Maddur Vada (1)", "quantity": 3},
                {"query": "Badam Milk", "quantity": 1},
            ]
        },
    )
    assert res["success"] is True
    assert len(res["added"]) == 3
    qty_by_id = {it["id"]: it["quantity"] for it in ctx.cart}
    assert qty_by_id == {"idly_1": 2, "maddur_vada_1": 3, "badam_milk": 1}
    assert res["cart_count"] == 6
    assert res["cart_total"] == pytest.approx(20 * 2 + 20 * 3 + 25 * 1)
    assert mem.get_clarification_state() is None


def test_multi_item_mixed_clear_ambiguous_sequential_queue_and_touch_resume():
    """
    Scenarios 3, 4, 5, 8 & 11:
    "Give me two Idly (1), one sweet, one masala dosa, and two coffees."
    - Clear items add immediately without waiting.
    - Ambiguous items clarify strictly ONE at a time while preserving pending_requests.
    - Answering sequentially (via LLM tool OR resolve_session_clarification touch helper)
      resolves every item with exact queued quantities and no duplicates.
    """
    from cashier_tools import resolve_session_clarification

    _, mem, ctx = _new_multi_item_ctx()

    r1 = ctx.execute_tool(
        "find_and_order_items",
        {
            "items": [
                {"query": "Idly (1)", "quantity": 2},
                {"query": "sweet", "quantity": 1},
                {"query": "Masala Dosa", "quantity": 1},
                {"query": "coffee", "quantity": 2},
            ]
        },
    )
    assert r1["success"] is True
    assert r1["clarification"] is not None
    assert [a["id"] for a in r1["added"]] == ["idly_1"]
    assert {it["id"]: it["quantity"] for it in ctx.cart} == {"idly_1": 2}
    assert r1["cart_total"] == pytest.approx(40.0)

    # First active clarification must be ONLY 'sweet' with Masala Dosa (1) and coffee (2) queued
    c1 = mem.get_clarification_state()
    assert c1 is not None and c1["query"] == "sweet"
    assert c1["requested_quantity"] == 1
    assert [p["query"] for p in c1["pending_requests"]] == ["Masala Dosa", "coffee"]
    assert [p["quantity"] for p in c1["pending_requests"]] == [1, 2]
    assert "carrot_halwa" in c1["candidates"]
    assert any(opt["id"] == "carrot_halwa" for opt in c1["options"])

    # Resolve 1st clarification (sweet -> Carrot Halwa) -> advances automatically to Masala Dosa
    r2 = ctx.execute_tool(
        "resolve_clarification",
        {"action": "select", "item_id": "carrot_halwa"},
    )
    assert r2["success"] is True
    assert r2["clarification"] is not None
    assert [a["id"] for a in r2["added_items"]] == ["carrot_halwa"]
    assert r2["added_items"][0]["quantity"] == 1
    c2 = mem.get_clarification_state()
    assert c2 is not None and c2["query"] == "Masala Dosa" and c2["requested_quantity"] == 1
    assert [p["query"] for p in c2["pending_requests"]] == ["coffee"]

    # Resolve 2nd clarification (Masala Dosa -> Ghee Roast Masala Dosa) via touch UI helper -> advances to coffee (qty=2)
    touch_res = resolve_session_clarification(
        item_id="ghee_roast_masala_dosa",
        action="select",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=conversation_engine.section_items_db,
        memory=mem,
        apply_actions_fn=ctx._commit_cart_actions,
    )
    assert touch_res["success"] is True
    assert touch_res["clarification"] is not None
    c3 = mem.get_clarification_state()
    assert c3 is not None and c3["query"] == "coffee" and c3["requested_quantity"] == 2
    assert c3["pending_requests"] == []

    # Resolve 3rd clarification (coffee -> Black Coffee) -> completes queue cleanly with exact qty=2, zero duplicates
    r3 = ctx.execute_tool(
        "resolve_clarification",
        {"action": "select", "item_id": "black_coffee"},
    )
    assert r3["success"] is True
    assert r3.get("clarification") is None
    assert mem.get_clarification_state() is None
    assert {it["id"]: it["quantity"] for it in ctx.cart} == {
        "idly_1": 2,
        "carrot_halwa": 1,
        "ghee_roast_masala_dosa": 1,
        "black_coffee": 2,
    }
    assert r3["cart_count"] == 6
    assert r3["cart_total"] == pytest.approx(40 + 50 + 95 + 50)


def test_mid_clarification_quantity_and_product_corrections_preserve_queue():
    """
    Scenarios 6, 7 & 8:
    - Customer starts with: two Idly (1), one sweet, one Masala Dosa, two coffee.
    - While clarifying 'sweet', customer changes Idly (1) -> 3 in cart, changes coffee -> 3 in pending queue,
      changes Masala Dosa -> Ghee Pudi Masala Dosa (auto-resolves!) via pending_updates, and selects Carrot Halwa x2.
    - Also tests action='skip_current' skipping one pending item without losing the rest.
    """
    _, mem, ctx = _new_multi_item_ctx()
    ctx.execute_tool(
        "find_and_order_items",
        {
            "items": [
                {"query": "Idly (1)", "quantity": 2},
                {"query": "sweet", "quantity": 1},
                {"query": "Masala Dosa", "quantity": 1},
                {"query": "coffee", "quantity": 2},
            ]
        },
    )

    # Modify already-added Idly (1) from 2 -> 3 in cart MUST NOT wipe active 'sweet' clarification
    mc = ctx.execute_tool(
        "modify_cart",
        {"operations": [{"op": "set_quantity", "item_id": "idly_1", "quantity": 3}]},
    )
    assert mc["success"] is True
    assert {it["id"]: it["quantity"] for it in ctx.cart} == {"idly_1": 3}
    c_mid = mem.get_clarification_state()
    assert c_mid is not None and c_mid["query"] == "sweet"
    assert [it["id"] for it in c_mid["resolved_selections"]] == ["idly_1"]
    assert c_mid["resolved_selections"][0]["quantity"] == 3

    # Resolve 'sweet' with order_quantity=2 + update pending 'Masala Dosa' -> 'Ghee Pudi Masala Dosa' + 'coffee' qty=3
    rc = ctx.execute_tool(
        "resolve_clarification",
        {
            "action": "select",
            "item_id": "carrot_halwa",
            "order_quantity": 2,
            "pending_updates": [
                {"target_query": "Masala Dosa", "op": "replace", "new_query": "Ghee Pudi Masala Dosa"},
                {"target_query": "coffee", "op": "set_quantity", "quantity": 3},
            ],
        },
    )
    assert rc["success"] is True
    # Ghee Pudi Masala Dosa auto-resolved into cart as it queued ahead of coffee!
    qty_by_id = {it["id"]: it["quantity"] for it in ctx.cart}
    assert qty_by_id == {"idly_1": 3, "carrot_halwa": 2, "ghee_pudi_masala_dosa": 1}

    # Now active clarification must be 'coffee' with updated requested_quantity=3
    c_cof = mem.get_clarification_state()
    assert c_cof is not None and c_cof["query"] == "coffee" and c_cof["requested_quantity"] == 3

    # Test skip_current on remaining item in fresh session
    _, mem2, ctx2 = _new_multi_item_ctx()
    ctx2.execute_tool(
        "find_and_order_items",
        {"items": [{"query": "sweet", "quantity": 1}, {"query": "coffee", "quantity": 2}]},
    )
    sk = ctx2.execute_tool("resolve_clarification", {"action": "skip_current"})
    assert sk["success"] is True
    c_after_skip = mem2.get_clarification_state()
    assert c_after_skip is not None and c_after_skip["query"] == "coffee" and c_after_skip["requested_quantity"] == 2
    assert ctx2.cart == []

    # Ordering the same ambiguous item ('coffee', qty=3) updates requested_quantity in-place (NO duplicate in pending_requests)
    dup_up = ctx2.execute_tool("find_and_order_items", {"items": [{"query": "coffee", "quantity": 3}]})
    assert dup_up["success"] is True
    c_upd = mem2.get_clarification_state()
    assert c_upd is not None and c_upd["query"] == "coffee" and c_upd["requested_quantity"] == 3
    assert c_upd["pending_requests"] == []

    # Ordering an explicit candidate ('Black Coffee', qty=3) resolves & clears active clarification cleanly
    sat = ctx2.execute_tool("find_and_order_items", {"items": [{"query": "Black Coffee", "quantity": 3}]})
    assert sat["success"] is True and sat.get("clarification") is None
    assert mem2.get_clarification_state() is None
    assert {it["id"]: it["quantity"] for it in ctx2.cart} == {"black_coffee": 3}


def test_multi_item_unavailable_and_nonexistent_do_not_block_valid_or_fact_check():
    """
    Scenarios 9 & 10:
    Unavailable catalog items ('Coffee / Tea') and nonexistent items ('Mysore Pak')
    never block clear valid items or queued clarifications, and _verify_response_facts
    allows honest cashier explanation of unavailable/non-menu items.
    """
    _, _, ctx = _new_multi_item_ctx()
    res = ctx.execute_tool(
        "find_and_order_items",
        {
            "items": [
                {"query": "Idly (1)", "quantity": 2},
                {"query": "Coffee / Tea", "quantity": 1},
                {"query": "Mysore Pak", "quantity": 1},
                {"query": "Badam Milk", "quantity": 1},
            ]
        },
    )
    assert res["success"] is True
    assert res.get("clarification") is None
    assert {it["id"]: it["quantity"] for it in ctx.cart} == {"idly_1": 2, "badam_milk": 1}
    assert res["cart_count"] == 3
    assert res["cart_total"] == pytest.approx(65.0)
    assert len(res["unavailable"]) == 1
    assert res["not_found"] == ["Mysore Pak"]

    # Verify _verify_response_facts allows honest denial alongside added items
    ok, reason = conversation_engine._verify_response_facts(
        "I've added 2 Idly (1) and 1 Badam Milk (₹65 total). Sorry, Coffee / Tea is unavailable and Mysore Pak is not on our menu.",
        ctx,
    )
    assert ok is True, f"Fact validator wrongly rejected valid partial refusal: {reason}"


def test_multi_item_kannada_and_typed_voice_parity_with_capability_gate(monkeypatch):
    """
    Scenarios 12 & 13 + ToolCapabilityRegistry:
    - Kannada multi-item utterance preserves 'kn' language and exact sequential state.
    - Round 1 tool capability gate includes resolve_clarification + modify_cart when active
      clarification co-occurs with a cart correction.
    - Typed (/message input_modality='text') and Voice (/message input_modality='voice')
      yield identical sequential cart/clarification transitions and clean /order/complete reset.
    """
    from tool_schemas import ToolCapabilityRegistry

    # Verify ToolCapabilityRegistry keeps resolve_clarification callable after modify_cart while clarifying
    _, cap_mem, cap_ctx = _new_multi_item_ctx()
    cap_ctx.execute_tool(
        "find_and_order_items",
        {"items": [{"query": "Idly (1)", "quantity": 2}, {"query": "sweet", "quantity": 1}]},
    )
    cap_ctx.begin_round()
    cap_ctx.execute_tool(
        "modify_cart",
        {"operations": [{"op": "set_quantity", "item_id": "idly_1", "quantity": 3}]},
    )
    allowed_r1_tools, _ = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=1,
        current_screen="clarification",
        memory=cap_mem,
        cart_count=3,
        exec_ctx=cap_ctx,
    )
    allowed_names = {t["name"] for t in allowed_r1_tools}
    assert "resolve_clarification" in allowed_names
    assert "modify_cart" in allowed_names

    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")

    for modality in ("text", "voice"):
        sid = client.post("/session/start").json()["session_id"]
        scripted = [
            # Turn 1: Kannada multi-item order (two Idly (1), one sweet, two Black Coffee)
            {"ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "tool_calls": [
                {"id": f"m1_{modality}", "name": "find_and_order_items", "arguments": {
                    "items": [
                        {"query": "Idly (1)", "quantity": 2},
                        {"query": "sweet", "quantity": 1},
                        {"query": "Black Coffee", "quantity": 2},
                    ]
                }},
            ], "provider_opaque": {}, "finish_reason": "tool_calls", "error": None},
            # Turn 2: Mid-clarification cart quantity edit (Idly 2->3) + clarification choice (Carrot Halwa)
            {"ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "tool_calls": [
                {"id": f"m2a_{modality}", "name": "modify_cart", "arguments": {"operations": [{"op": "set_quantity", "item_id": "idly_1", "quantity": 3}]}},
                {"id": f"m2b_{modality}", "name": "resolve_clarification", "arguments": {"action": "select", "item_id": "carrot_halwa"}},
            ], "provider_opaque": {}, "finish_reason": "tool_calls", "error": None},
        ]
        with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=scripted):
            r1 = client.post(
                "/message",
                json={
                    "message": "ಎರಡು ಇಡ್ಲಿ (1), ಒಂದು ಸ್ವೀಟ್ ಮತ್ತೆ ಎರಡು ಬ್ಲಾಕ್ ಕಾಫಿ ಕೊಡಿ",
                    "session_id": sid,
                    "input_modality": modality,
                },
            ).json()
            assert r1["language"] == "kn"
            assert r1["screen"] == "clarification"
            assert {it["id"]: it["quantity"] for it in r1["data"]["cart"]} == {"idly_1": 2, "black_coffee": 2}
            assert r1["data"]["clarification"]["query"] == "sweet"
            assert {s["id"]: s["quantity"] for s in r1["data"]["clarification"]["resolved_selections"]} == {
                "idly_1": 2,
                "black_coffee": 2,
            }

            r2 = client.post(
                "/message",
                json={
                    "message": "ಇಡ್ಲಿ ಮೂರು ಮಾಡಿ, ಕ್ಯಾರೆಟ್ ಹಲ್ವಾ ಕೊಡಿ",
                    "session_id": sid,
                    "screen": "clarification",
                    "input_modality": modality,
                },
            ).json()
            assert r2["language"] == "kn"
            assert r2["screen"] == "home"
            assert r2["data"].get("clarification") is None
            assert {it["id"]: it["quantity"] for it in r2["data"]["cart"]} == {
                "idly_1": 3,
                "black_coffee": 2,
                "carrot_halwa": 1,
            }
            assert r2["data"]["cart_count"] == 6
            assert r2["data"]["cart_total"] == pytest.approx(60 + 50 + 50)
            assert client.get(f"/clarification/current?session_id={sid}").json()["clarification"] is None

        # Order completion wipes cart & clarification state cleanly
        done = client.post("/order/complete", json={"session_id": sid}).json()
        assert done["success"] is True
        assert client.get(f"/clarification/current?session_id={sid}").json()["clarification"] is None


def test_fast_post_tool_reply_skipped_when_browse_navigation_unresolved(monkeypatch):
    """Fix 1: Fast post-tool reply must NOT short-circuit Round 0 if browse discovery needs navigation that fallback could not apply."""
    from ai_prompts import build_fast_post_tool_reply

    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    # Unit check: multi-category browse ('north indian' spans meals_and_rice + curries_and_main_course)
    # has no deterministic single destination -> has_unresolved_browse_navigation=True -> fast reply returns None.
    _, mem, ctx = _new_multi_item_ctx()
    ctx.begin_round()
    ctx.execute_tool("browse_or_search_menu", {"query": "north indian", "mode": "browse"})
    assert ctx.has_unresolved_browse_navigation(
        starting_screen="home",
        starting_category=None,
        starting_section=None,
    ) is True
    assert (
        build_fast_post_tool_reply(
            exec_ctx=ctx,
            memory=mem,
            prefer_kn=False,
            starting_screen="home",
            starting_category=None,
            starting_section=None,
            verify_fn=lambda txt, _c: (True, txt),
        )
        is None
    )

    # Non-navigation browse_selection turn (e.g. 'desserts') MUST still return a fast reply in 1 round
    _, mem_bs, ctx_bs = _new_multi_item_ctx()
    ctx_bs.begin_round()
    ctx_bs.execute_tool("browse_or_search_menu", {"query": "desserts", "mode": "browse"})
    assert ctx_bs.has_unresolved_browse_navigation(
        starting_screen="home",
        starting_category=None,
        starting_section=None,
    ) is False
    fast_bs = build_fast_post_tool_reply(
        exec_ctx=ctx_bs,
        memory=mem_bs,
        prefer_kn=False,
        starting_screen="home",
        starting_category=None,
        starting_section=None,
        verify_fn=lambda txt, _c: (True, txt),
    )
    assert isinstance(fast_bs, str) and fast_bs.strip()


def test_fast_post_tool_reply_applies_deterministic_fallback_navigation_without_extra_round(monkeypatch):
    """Fix 1: When fallback navigation can resolve destination deterministically, fast reply applies it in 1 LLM call."""
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    sid = client.post("/session/start").json()["session_id"]
    client.post("/screen", json={"screen": "subcategories", "category_id": "beverages_and_sweets", "session_id": sid})

    calls = 0

    def _r0_only(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "",
            "tool_calls": [
                {
                    "id": "b_starters",
                    "name": "browse_or_search_menu",
                    "arguments": {"query": "starters", "mode": "browse"},
                }
            ],
            "provider_opaque": {},
            "finish_reason": "tool_calls",
            "error": None,
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_r0_only):
        res = client.post(
            "/message",
            json={"message": "Show me starters.", "session_id": sid, "screen": "subcategories"},
        ).json()

    assert calls == 1
    assert res["screen"] == "subcategories"
    assert res["data"]["category_id"] == "starters_and_sides"
    assert res["actions"] == [{"type": "navigate", "payload": {"screen": "subcategories", "category_id": "starters_and_sides"}}]


def test_browse_fallback_navigation_from_cart_and_order_complete(monkeypatch):
    """Fix 2: Browsing a category/section from /cart or /order-complete navigates cleanly; non-menu stays."""
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")

    for start_screen, extra in (("cart", {}), ("order_complete", {})):
        sid = client.post("/session/start").json()["session_id"]
        client.post("/screen", json={"screen": start_screen, "session_id": sid, **extra})

        with patch.object(
            conversation_engine.model_adapter,
            "generate_with_tools",
            return_value={
                "ok": True,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"from_{start_screen}",
                        "name": "browse_or_search_menu",
                        "arguments": {"query": "starters", "mode": "browse"},
                    }
                ],
                "provider_opaque": {},
                "finish_reason": "tool_calls",
                "error": None,
            },
        ):
            res = client.post(
                "/message",
                json={"message": "Show me starters.", "session_id": sid, "screen": start_screen},
            ).json()

        assert res["screen"] == "subcategories"
        assert res["data"]["category_id"] == "starters_and_sides"
        assert res["actions"] == [
            {"type": "navigate", "payload": {"screen": "subcategories", "category_id": "starters_and_sides"}}
        ]


def test_browse_fallback_navigation_from_readonly_browse_selection_clarification(monkeypatch):
    """Fix 2: From read-only browse_selection /clarification (no pending_clarification), browsing starters navigates away and clears stale browse_selection."""
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    sid = client.post("/session/start").json()["session_id"]
    mem = conversation_engine.memory_manager.get_memory(sid)
    mem.set_browse_selection(
        {
            "active": True,
            "display_mode": "browse_selection",
            "read_only": True,
            "query": "coffee",
            "options": [
                {"id": "black_coffee", "name": ALL_ITEMS_BY_ID["black_coffee"]["name"], "price": float(ALL_ITEMS_BY_ID["black_coffee"]["price"])},
                {"id": "coffee_tea", "name": ALL_ITEMS_BY_ID["coffee_tea"]["name"], "price": float(ALL_ITEMS_BY_ID["coffee_tea"]["price"])},
            ],
            "requested_quantity": 1,
            "origin_screen": "menu_items",
        }
    )
    client.post("/screen", json={"screen": "clarification", "session_id": sid})

    with patch.object(
        conversation_engine.model_adapter,
        "generate_with_tools",
        return_value={
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "",
            "tool_calls": [
                {"id": "bs_nav", "name": "browse_or_search_menu", "arguments": {"query": "starters", "mode": "browse"}}
            ],
            "provider_opaque": {},
            "finish_reason": "tool_calls",
            "error": None,
        },
    ):
        res = client.post(
            "/message",
            json={"message": "Show me starters.", "session_id": sid, "screen": "clarification"},
        ).json()

    assert res["screen"] == "subcategories"
    assert res["data"]["category_id"] == "starters_and_sides"
    assert res["actions"] == [{"type": "navigate", "payload": {"screen": "subcategories", "category_id": "starters_and_sides"}}]
    assert mem.get_browse_selection() is None
    assert mem.get_clarification_state() is None


def test_browse_fallback_navigation_single_category_under_attribute_matches_without_browse_mode():
    """Fix 2: Attribute-matched multi-section query inside one macro-category without mode='browse' navigates via matching_categories."""
    _, _, ctx = _new_multi_item_ctx()
    ctx.begin_round()
    res = ctx.execute_tool("browse_or_search_menu", {"query": "curries", "dietary_filter": "jain"})
    assert res["resolution_status"] == "attribute_matches"
    assert [mc["category_id"] for mc in res["matching_categories"]] == ["curries_and_main_course"]
    assert ctx.maybe_apply_browse_fallback_navigation(
        starting_screen="home",
        starting_category=None,
        starting_section=None,
    ) is True
    assert ctx.target_screen in ("menu_items", "subcategories")
    assert ctx.target_category_id == "curries_and_main_course"


def test_browse_fallback_navigation_with_additional_readonly_tools():
    """Fix 2: Additional read-only tools alongside browse_or_search_menu still allow browse fallback navigation; mutating cart tools do not."""
    for ro_tool, ro_args in (
        ("get_restaurant_policy_or_order", {"topic": "dietary_and_jain"}),
        ("get_cart_and_compare", {}),
        ("get_item_details", {"item_id": "idly_1"}),
    ):
        _, _, ctx_ro = _new_multi_item_ctx()
        ctx_ro.begin_round()
        ctx_ro.execute_tool(ro_tool, ro_args)
        ctx_ro.execute_tool("browse_or_search_menu", {"query": "starters", "mode": "browse"})
        assert ctx_ro.maybe_apply_browse_fallback_navigation(
            starting_screen="home",
            starting_category=None,
            starting_section=None,
        ) is True
        assert ctx_ro.target_screen == "subcategories"
        assert ctx_ro.target_category_id == "starters_and_sides"

    # With a cart mutation tool in the same turn, fallback must NOT navigate over the cart result
    _, _, ctx_mut = _new_multi_item_ctx()
    ctx_mut.begin_round()
    ctx_mut.execute_tool("find_and_order_items", {"items": [{"query": "Idly (1)", "quantity": 1}]})
    ctx_mut.execute_tool("browse_or_search_menu", {"query": "starters", "mode": "browse"})
    assert ctx_mut.maybe_apply_browse_fallback_navigation(
        starting_screen="home",
        starting_category=None,
        starting_section=None,
    ) is False
    assert ctx_mut.target_screen is None


def test_browse_fallback_navigation_guards_never_navigate_on_non_nav_results():
    """Fix 2 guards: not_found, browse_selection (spicy/desserts), and multi-category results must not fallback-navigate to category/section screens."""
    for args, expected_status, expected_screen in (
        ({"query": "no_such_food_item", "mode": "browse"}, "not_found", None),
        ({"spice_level": "spicy", "mode": "browse"}, "browse_selection", "clarification"),
        ({"query": "desserts", "mode": "browse"}, "browse_selection", "clarification"),
        ({"query": "north indian", "mode": "browse"}, "category_browse", None),
    ):
        _, _, ctx = _new_multi_item_ctx()
        ctx.begin_round()
        out = ctx.execute_tool("browse_or_search_menu", args)
        assert out["resolution_status"] == expected_status
        assert ctx.maybe_apply_browse_fallback_navigation(
            starting_screen="home",
            starting_category=None,
            starting_section=None,
        ) is False
        assert ctx.target_screen == expected_screen


def test_cross_category_browse_during_active_order_clarification_preserves_pending_and_resumes(monkeypatch):
    """Fix 3: Active order clarification survives a temporary cross-category browse and resumes cleanly afterward."""
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    sid = client.post("/session/start").json()["session_id"]

    script = [
        # Turn 1: Order ambiguous Masala Dosa -> /clarification with pending_clarification
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "",
            "tool_calls": [{"id": "t1", "name": "find_and_order_items", "arguments": {"items": [{"query": "Masala Dosa", "quantity": 1}]}}],
            "provider_opaque": {}, "finish_reason": "tool_calls", "error": None,
        },
        # Turn 2: Temporary cross-category browse ("Show me starters") -> /Categories?group=starters_and_sides, keeping pending_clarification
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "",
            "tool_calls": [{"id": "t2", "name": "browse_or_search_menu", "arguments": {"query": "starters", "mode": "browse"}}],
            "provider_opaque": {}, "finish_reason": "tool_calls", "error": None,
        },
        # Turn 3: Answer original clarification ("Ghee Roast Masala Dosa") -> completes pending clarification
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "",
            "tool_calls": [{"id": "t3", "name": "resolve_clarification", "arguments": {"action": "select", "item_id": "ghee_roast_masala_dosa"}}],
            "provider_opaque": {}, "finish_reason": "tool_calls", "error": None,
        },
    ]

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script):
        r1 = client.post("/message", json={"message": "One masala dosa please.", "session_id": sid, "screen": "home"}).json()
        assert r1["screen"] == "clarification"
        assert r1["data"]["clarification"]["query"] == "Masala Dosa"

        client.post("/screen", json={"screen": "clarification", "session_id": sid})
        r2 = client.post("/message", json={"message": "Show me starters.", "session_id": sid, "screen": "clarification"}).json()
        assert r2["screen"] == "subcategories"
        assert r2["data"]["category_id"] == "starters_and_sides"
        assert r2["actions"] == [{"type": "navigate", "payload": {"screen": "subcategories", "category_id": "starters_and_sides"}}]

        # Frontend syncScreen on Categories does not destroy pending_clarification
        client.post("/screen", json={"screen": "subcategories", "category_id": "starters_and_sides", "session_id": sid})
        mem = conversation_engine.memory_manager.get_memory(sid)
        pending = mem.get_clarification_state()
        assert pending is not None and pending["query"] == "Masala Dosa"

        r3 = client.post("/message", json={"message": "Ghee Roast Masala Dosa", "session_id": sid, "screen": "subcategories"}).json()
        assert {it["id"]: it["quantity"] for it in r3["data"]["cart"]} == {"ghee_roast_masala_dosa": 1}
        assert mem.get_clarification_state() is None


def test_in_scope_browse_during_active_order_clarification_stays_on_clarification():
    """Fix 3: Browsing within the pending clarification's category keeps the user on /clarification."""
    sid, mem, ctx1 = _new_multi_item_ctx()
    ctx1.execute_tool("find_and_order_items", {"items": [{"query": "Masala Dosa", "quantity": 1}]})
    assert mem.get_clarification_state() is not None

    mem.update_screen_context(screen="clarification")
    _, _, ctx2 = _new_multi_item_ctx(sid=sid)
    ctx2.begin_round()
    ctx2.execute_tool("browse_or_search_menu", {"section_id": "dose_special", "mode": "browse"})
    assert ctx2.maybe_apply_browse_fallback_navigation(
        starting_screen="clarification",
        starting_category=None,
        starting_section=None,
    ) is False
    assert ctx2.target_screen is None
    assert mem.get_clarification_state() is not None


def test_active_section_autolock_widens_for_cross_category_and_keeps_same_section():
    """Phase 1: Auto-locked active_section_id='hot_beverages' stays strictly scoped without silent global fallback."""
    _, mem_c, ctx_coffee = _new_multi_item_ctx()
    mem_c.update_screen_context(screen="menu_items", category="beverages_and_sweets", section="hot_beverages")
    ctx_coffee.begin_round()
    r_coffee = ctx_coffee.execute_tool("browse_or_search_menu", {"query": "coffee", "mode": "browse"})
    assert r_coffee["resolution_status"] != "not_found"
    assert all(it["section_id"] == "hot_beverages" for it in (r_coffee.get("items") or []))

    # Without explicit category_id, 'desserts' inside auto-locked 'hot_beverages' must NOT silently widen globally.
    _, mem_d, ctx_dessert = _new_multi_item_ctx()
    mem_d.update_screen_context(screen="menu_items", category="beverages_and_sweets", section="hot_beverages")
    ctx_dessert.begin_round()
    r_dessert = ctx_dessert.execute_tool("browse_or_search_menu", {"query": "desserts", "mode": "browse"})
    assert r_dessert["resolution_status"] == "not_found"
    assert not (r_dessert.get("items") or [])
    assert "Hot Beverages" in (r_dessert.get("next_action_guidance") or "")

    # Passing category_id='beverages_and_sweets' while active_section='hot_beverages' must search the full category, not trap in hot_beverages
    _, mem_d2, ctx_dessert2 = _new_multi_item_ctx()
    mem_d2.update_screen_context(screen="menu_items", category="beverages_and_sweets", section="hot_beverages")
    ctx_dessert2.begin_round()
    r_dessert2 = ctx_dessert2.execute_tool(
        "browse_or_search_menu",
        {"category_id": "beverages_and_sweets", "query": "desserts", "mode": "browse"},
    )
    assert r_dessert2["resolution_status"] != "not_found"
    dessert_ids2 = {it["id"] for it in (r_dessert2.get("items") or [])}
    assert "carrot_halwa" in dessert_ids2 and "kashi_halwa" in dessert_ids2

    # Phase 1: attribute-only search inside active_section='hot_beverages' must stay strictly scoped
    # (zero spicy drinks -> not_found, ZERO items from other categories).
    _, mem_s, ctx_spicy = _new_multi_item_ctx()
    mem_s.update_screen_context(screen="menu_items", category="beverages_and_sweets", section="hot_beverages")
    ctx_spicy.begin_round()
    r_spicy = ctx_spicy.execute_tool("browse_or_search_menu", {"spice_level": "spicy", "mode": "browse"})
    assert r_spicy["resolution_status"] == "not_found"
    assert not (r_spicy.get("items") or [])
    assert all(it.get("section_id") == "hot_beverages" for it in (r_spicy.get("items") or []))


def test_view_cart_produces_cart_navigation_action(monkeypatch):
    """Fix 5: Opening/viewing the cart yields navigate_kiosk('cart') with screen='cart' & navigate action in empty & non-empty carts."""
    from tool_schemas import TOOL_DECLARATIONS_BY_NAME, ToolCapabilityRegistry

    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")

    # Schema carries explicit cart navigation guidance & Round 1 exposes navigate_kiosk after get_cart_and_compare
    nav_schema = TOOL_DECLARATIONS_BY_NAME["navigate_kiosk"]
    assert "target_screen='cart'" in nav_schema["description"]

    _, cap_mem, cap_ctx = _new_multi_item_ctx()
    cap_mem.update_screen_context(screen="subcategories", category="beverages_and_sweets")
    cap_ctx.begin_round()
    cap_ctx.execute_tool("get_cart_and_compare", {})
    r1_tools, _ = ToolCapabilityRegistry.select_tools_for_turn_round(
        round_idx=1, current_screen="subcategories", memory=cap_mem, cart_count=0, exec_ctx=cap_ctx
    )
    assert "navigate_kiosk" in {t["name"] for t in r1_tools}

    for has_item in (False, True):
        sid = client.post("/session/start").json()["session_id"]
        if has_item:
            client.post("/cart/add", json={"item_id": "idly_1", "quantity": 1, "session_id": sid})
        client.post("/screen", json={"screen": "subcategories", "category_id": "beverages_and_sweets", "session_id": sid})

        with patch.object(
            conversation_engine.model_adapter,
            "generate_with_tools",
            return_value={
                "ok": True,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {"id": "vc_1", "name": "get_cart_and_compare", "arguments": {}},
                    {"id": "vc_2", "name": "navigate_kiosk", "arguments": {"target_screen": "cart"}},
                ],
                "provider_opaque": {},
                "finish_reason": "tool_calls",
                "error": None,
            },
        ):
            res = client.post(
                "/message",
                json={"message": "Open my cart.", "session_id": sid, "screen": "subcategories"},
            ).json()

        assert res["screen"] == "cart"
        assert {"type": "navigate", "payload": {"screen": "cart"}} in res["actions"]


def test_single_section_group_collapse_and_drinks_to_starters_parity_text_and_voice(monkeypatch):
    """Regression parity: indian_breads collapses directly to indian_breads_roti & Drinks -> Starters works identically in text & voice."""
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    # Single-section collapse on indian_breads
    sid_br = client.post("/session/start").json()["session_id"]
    with patch.object(
        conversation_engine.model_adapter,
        "generate_with_tools",
        return_value={
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "",
            "tool_calls": [{"id": "br_1", "name": "browse_or_search_menu", "arguments": {"category_id": "indian_breads", "mode": "browse"}}],
            "provider_opaque": {}, "finish_reason": "tool_calls", "error": None,
        },
    ):
        r_br = client.post("/message", json={"message": "Show me Indian breads.", "session_id": sid_br, "screen": "home"}).json()
    assert r_br["screen"] == "menu_items"
    assert r_br["data"]["section_id"] == "indian_breads_roti"
    assert r_br["data"]["category_id"] == "indian_breads"
    assert r_br["actions"] == [{"type": "navigate", "payload": {"screen": "menu_items", "section_id": "indian_breads_roti", "category_id": "indian_breads"}}]

    # Drinks -> Starters parity across text & voice modalities
    for modality in ("text", "voice"):
        sid = client.post("/session/start").json()["session_id"]
        client.post("/screen", json={"screen": "subcategories", "category_id": "beverages_and_sweets", "session_id": sid})
        with patch.object(
            conversation_engine.model_adapter,
            "generate_with_tools",
            return_value={
                "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "",
                "tool_calls": [{"id": f"ds_{modality}", "name": "browse_or_search_menu", "arguments": {"query": "starters", "mode": "browse"}}],
                "provider_opaque": {}, "finish_reason": "tool_calls", "error": None,
            },
        ):
            r = client.post(
                "/message",
                json={"message": "Show me starters.", "session_id": sid, "screen": "subcategories", "input_modality": modality},
            ).json()
        assert r["screen"] == "subcategories"
        assert r["data"]["category_id"] == "starters_and_sides"
        assert r["actions"] == [{"type": "navigate", "payload": {"screen": "subcategories", "category_id": "starters_and_sides"}}]


def test_meals_repeated_navigation_stale_context_and_toolless_guard(monkeypatch):
    """
    Meals category navigation regressions:
    1. Repeated 'Show me Meals.' still emits navigate(menu_items, section_id='meals') even when already on menu_items/meals.
    2. Returning to /Categories clears stale section_id='meals' from prior screen_context before the next turn.
    3. Tool-less catalogue/section text mentioning Meals without calling a POS tool fails _verify_response_facts.
    """
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    sid = client.post("/session/start").json()["session_id"]

    def _meals_browse(*args, **kwargs):
        return {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "",
            "tool_calls": [
                {"id": "tc_meals", "name": "browse_or_search_menu", "arguments": {"section_id": "meals", "mode": "browse"}}
            ],
            "provider_opaque": {},
            "finish_reason": "tool_calls",
            "error": None,
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_meals_browse):
        r1 = client.post("/message", json={"message": "Show me Meals.", "session_id": sid, "screen": "home"}).json()
        assert r1["screen"] == "menu_items"
        assert r1["intent"] == "show_section"
        assert r1["data"]["section_id"] == "meals"
        assert r1["actions"] == [
            {"type": "navigate", "payload": {"screen": "menu_items", "section_id": "meals", "category_id": "meals_and_rice"}}
        ]

        # Repeat while active screen is already menu_items / meals: navigate action MUST still be emitted
        r2 = client.post(
            "/message",
            json={
                "message": "Show me Meals.",
                "session_id": sid,
                "screen": "menu_items",
                "ui_context": {"route": "/menu-items?section=meals", "section_id": "meals"},
            },
        ).json()
        assert r2["screen"] == "menu_items"
        assert r2["intent"] == "show_section"
        assert r2["data"]["section_id"] == "meals"
        assert r2["actions"] == [
            {"type": "navigate", "payload": {"screen": "menu_items", "section_id": "meals", "category_id": "meals_and_rice"}}
        ]

    # Moving back to /Categories without section_id clears stale section_id='meals' in _prepare_message_turn_state
    from api import MessageRequest, _prepare_message_turn_state

    cur_scr, _, merged_ui, _, _ = _prepare_message_turn_state(
        MessageRequest(
            message="What drinks do you have?",
            session_id=sid,
            screen="categories",
            ui_context={"route": "/Categories"},
        ),
        sid,
    )
    assert cur_scr == "categories"
    assert "section_id" not in merged_ui
    assert "category_id" not in merged_ui

    # Tool-less answer mentioning Meals section/availability fails verification (never accepted with actions=[])
    from cashier_tools import TurnExecutionContext
    from api import ALL_ITEMS_BY_ID, MENU_STRUCTURE, SECTION_ITEMS_DB

    mem = conversation_engine.memory_manager.get_memory(sid)
    ctx_no_tool = TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB,
        initial_cart=[],
        cart_mutator=lambda s, c: None,
        orders_store={},
        memory=mem,
        state={"screen": "categories"},
    )
    ok_meals, _ = conversation_engine._verify_response_facts(
        "You can check our Meals section for available dishes.", ctx_no_tool
    )
    assert ok_meals is False
    ok_greeting, _ = conversation_engine._verify_response_facts(
        "Hello! Welcome to Prasadam. What would you like today?", ctx_no_tool
    )
    assert ok_greeting is True









