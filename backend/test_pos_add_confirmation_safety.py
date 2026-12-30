import json
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from ai_prompts import build_fast_post_tool_reply, format_verified_outcome_summary
from api import app, conversation_engine
from cashier_tools import TurnExecutionContext
from conversation_memory import SessionConversationMemory
from menu_data import ALL_ITEMS_BY_ID, MENU_STRUCTURE, SECTION_ITEMS_DB

client = TestClient(app)


def _fresh_ctx(initial_cart=None) -> TurnExecutionContext:
    sid = f"safety-{uuid.uuid4()}"
    return TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB,
        initial_cart=list(initial_cart or []),
        cart_mutator=None,
        orders_store=None,
        memory=SessionConversationMemory(sid),
        state={"screen": "categories"},
    )


def test_repro_toolless_multi_beverage_hallucination_blocked_and_never_spoken():
    """Exact production bug: if model returns 'Two Jaggery Coffees, three Badam Milks, and four Bournvitas added.'
    without calling any tool, backend MUST block it, force tool_choice='required' retry, and NEVER confirm add if unmutated."""
    prior_boost = {
        "id": "boost_horlicks",
        "name": "Boost / Horlicks",
        "price": 30.0,
        "quantity": 1,
        "section_id": "hot_beverages",
    }

    # Case 1: Model stays plain-text on retry too -> MUST NOT confirm any addition; cart stays 1 Boost/Horlicks
    sid1 = f"safe-block-{uuid.uuid4()}"
    r_seed = client.post(
        "/message",
        json={"message": "Add one Boost", "session_id": sid1, "screen": "categories"},
    )
    assert r_seed.status_code == 200

    # Mock Boost already in cart by patching initial response / testing directly through engine with prior cart
    mem1 = SessionConversationMemory(sid1)
    hallucinated_resp = {
        "ok": True,
        "provider": "llama_server",
        "model": "qwen3.5-4b",
        "content": "Two Jaggery Coffees, three Badam Milks, and four Bournvitas added. What else do you need?",
        "error": None,
        "provider_opaque": {},
        "finish_reason": "stop",
        "tool_calls": [],
    }
    captured_tool_choices = []

    def _always_hallucinate(*args, **kwargs):
        captured_tool_choices.append(kwargs.get("tool_choice"))
        return hallucinated_resp

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_always_hallucinate):
        res_blocked = conversation_engine.process_message(
            message="I would like two Jaggery Coffee, three Badam Milk & four Bournvita.",
            session_id=f"blocked-{uuid.uuid4()}",
            current_screen="menu_items",
            cart_items=[dict(prior_boost)],
            language_preference="en",
            ui_context={"section_id": "hot_beverages", "category_id": "beverages_and_sweets"},
        )

    assert len(captured_tool_choices) >= 2
    assert captured_tool_choices[1] == "required"
    assert "added" not in res_blocked.message.lower()
    assert res_blocked.intent != "add_to_cart"
    assert res_blocked.data["cart_count"] == 1
    assert res_blocked.data["cart"][0]["id"] == "boost_horlicks"
    assert res_blocked.actions == []

    # Case 2: Retry with tool_choice='required' succeeds via find_and_order_items -> POS mutates & confirms cleanly
    calls = []
    script_recover = [
        hallucinated_resp,
        {
            "ok": True,
            "provider": "llama_server",
            "model": "qwen3.5-4b",
            "content": "",
            "error": None,
            "provider_opaque": {},
            "finish_reason": "tool_calls",
            "tool_calls": [
                {
                    "id": "call_rec_1",
                    "name": "find_and_order_items",
                    "arguments": {
                        "items": [
                            {"query": "Jaggery Coffee", "quantity": 2},
                            {"query": "Badam Milk", "quantity": 3},
                            {"query": "Bournvita", "quantity": 4},
                        ]
                    },
                }
            ],
        },
    ]

    def _recover_gen(*args, **kwargs):
        calls.append(kwargs.get("tool_choice"))
        return script_recover[min(len(calls) - 1, len(script_recover) - 1)]

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_recover_gen):
        res_ok = conversation_engine.process_message(
            message="I would like two Jaggery Coffee, three Badam Milk & four Bournvita.",
            session_id=f"rec-{uuid.uuid4()}",
            current_screen="menu_items",
            cart_items=[dict(prior_boost)],
            language_preference="en",
            ui_context={"section_id": "hot_beverages", "category_id": "beverages_and_sweets"},
        )

    assert calls == ["auto", "required"]
    assert res_ok.intent == "add_to_cart"
    assert res_ok.data["cart_count"] == 10
    assert "Jaggery Coffee" in res_ok.message and "Badam Milk" in res_ok.message and "Bournvita" in res_ok.message


def test_no_tool_call_and_culinary_ingredient_distinction():
    """No tool call means no add confirmation; culinary 'without added sugar' remains valid with tool evidence."""
    ctx_no_tool = _fresh_ctx()
    for bad_text in (
        "Two Jaggery Coffees, three Badam Milks, and four Bournvitas added.",
        "Added 1x Black Coffee to your order.",
        "I have placed Black Coffee in your cart.",
        "ಒಂದು ಬ್ಲ್ಯಾಕ್ ಕಾಫಿ ಸೇರಿಸಲಾಗಿದೆ.",
    ):
        ok, _ = conversation_engine._verify_response_facts(bad_text, ctx_no_tool)
        assert ok is False, f"Should reject toolless mutation claim: {bad_text}"

    # Culinary phrase after get_item_details tool execution must NOT be blocked
    ctx_culinary = _fresh_ctx()
    ctx_culinary.execute_tool("get_item_details", {"item_id": "sugarless_tea"})
    ok_culinary, reason = conversation_engine._verify_response_facts(
        "Sugarless Tea (₹25) is prepared without added sugar.",
        ctx_culinary,
    )
    assert ok_culinary is True, reason


def test_tool_failure_and_empty_pos_ops_block_add_confirmation():
    """Tool failure or zero applied POS mutations must never allow an add confirmation."""
    # Failed / unavailable item via find_and_order_items
    ctx_fail = _fresh_ctx()
    out_fail = ctx_fail.execute_tool("find_and_order_items", {"items": [{"query": "Burger", "quantity": 1}]})
    assert out_fail["added"] == []
    assert out_fail.get("not_found") == ["Burger"]
    assert ctx_fail.cart_mutated_in_turn is False

    ok_f, _ = conversation_engine._verify_response_facts("One Burger added. What else do you need?", ctx_fail)
    assert ok_f is False

    # Even if Round 2 model hallucinates 'added' after failed modify_cart, _verify_response_facts rejects it
    ctx_bad_mod = _fresh_ctx()
    out_mod = ctx_bad_mod.execute_tool("modify_cart", {"operations": [{"op": "add", "item_id": "nonexistent_item", "quantity": 1}]})
    assert out_mod["success"] is False
    ok_m, _ = conversation_engine._verify_response_facts("Added to your cart.", ctx_bad_mod)
    assert ok_m is False

    # Fast reply guard refuses to fabricate add confirmation if pos_operations lacks completed ops
    ctx_uncommitted = _fresh_ctx()
    ctx_uncommitted.begin_round()
    ctx_uncommitted.cart_mutated_in_turn = True
    ctx_uncommitted.round_tool_outcomes.append([{"name": "find_and_order_items", "ok": True, "result": {"success": True}, "summary": "order added=0"}])
    fast = build_fast_post_tool_reply(
        exec_ctx=ctx_uncommitted,
        memory=ctx_uncommitted.memory,
        prefer_kn=False,
        starting_screen="categories",
        starting_category=None,
        starting_section=None,
        verify_fn=conversation_engine._verify_response_facts,
    )
    assert fast is None


def test_partial_success_accurately_reports_only_committed_items():
    """Partial success: 1x Black Coffee commits, Filter Coffee / Burger rejected.
    Model claiming Filter Coffee was added must be blocked; accurate partial report & fallback must name committed vs uncommitted."""
    script_partial = [
        {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "part_1",
                "name": "find_and_order_items",
                "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}, {"query": "Burger", "quantity": 1}]},
            }],
        },
        # Round 2 hallucinates Burger was added too -> MUST be rejected by _verify_response_facts
        {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b",
            "content": "One Black Coffee and one Burger added. What else do you need?",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        },
        # Retry with accurate distinction -> accepted
        {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b",
            "content": "One Black Coffee added. Sorry, Burger is not available on our menu and was not added.",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        },
    ]
    calls = []
    def _part_gen(*args, **kwargs):
        calls.append(kwargs.get("tool_choice"))
        return script_partial[min(len(calls) - 1, len(script_partial) - 1)]

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_part_gen):
        res = conversation_engine.process_message(
            message="Add one Black Coffee and one Burger",
            session_id=f"partial-{uuid.uuid4()}",
            current_screen="categories",
            language_preference="en",
        )

    assert res.data["cart_count"] == 1
    assert [c["id"] for c in res.data["cart"]] == ["black_coffee"]
    assert "Black Coffee" in res.message
    assert "not available" in res.message.lower()

    # Deterministic fallback summary on partial success also distinguishes committed vs not added
    ctx_p = _fresh_ctx()
    ctx_p.begin_round()
    ctx_p.execute_tool("find_and_order_items", {"items": [{"query": "Black Coffee", "quantity": 1}, {"query": "Burger", "quantity": 1}]})
    summary = format_verified_outcome_summary(ctx_p, prefer_kn=False)
    assert "One Black Coffee added" in summary
    assert "Burger" in summary and "not added" in summary.lower()


def test_deterministic_fast_post_tool_confirmation_preserves_single_llm_call():
    """Successful POS execution keeps single-round deterministic fast post-tool confirmation without a Round-2 LLM call."""
    call_count = 0
    def _single_round(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "fast_1",
                "name": "find_and_order_items",
                "arguments": {
                    "items": [
                        {"query": "Jaggery Coffee", "quantity": 2},
                        {"query": "Badam Milk", "quantity": 3},
                        {"query": "Bournvita", "quantity": 4},
                    ]
                },
            }],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_single_round):
        res = conversation_engine.process_message(
            message="I would like two Jaggery Coffee, three Badam Milk & four Bournvita.",
            session_id=f"fast-{uuid.uuid4()}",
            current_screen="categories",
            language_preference="en",
        )

    assert call_count == 1
    assert res.intent == "add_to_cart"
    assert res.data["cart_count"] == 9
    assert res.data["cart_total"] == 245.0
    assert res.message == "Two Jaggery Coffees, three Badam Milks, and four Bournvitas added. What else do you need?"


def test_phase2_hybrid_one_added_one_ambiguous_and_followup_no_duplicate():
    """
    Phase 2 Scenarios 2, 7, 8, 9, 10, 11, 12:
    'I would like four black coffees and three masala dosas.'
    - Black Coffee x4 commits deterministically.
    - Round 2 LLM STILL runs ONLY for the unresolved Masala Dosa clarification
      with clarification screen & candidates & qty=3 preserved.
    - Combined response confirms Black Coffee x4 once + LLM clarification once.
    - Follow-up selection adds ONLY 3x Ghee Roast Masala Dosa (no duplicate coffees) in 1 LLM call.
    """
    sid = f"hybrid-1a1c-{uuid.uuid4()}"
    r2_prompts = []

    r2_all_msgs = []

    def _turn1_gen(*args, **kwargs):
        msgs = kwargs.get("messages") or []
        if len(r2_prompts) == 0 and not any(m.get("role") == "tool" for m in msgs):
            return {
                "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
                "provider_opaque": {}, "finish_reason": "tool_calls",
                "tool_calls": [{
                    "id": "hyb_1",
                    "name": "find_and_order_items",
                    "arguments": {"items": [
                        {"query": "Black Coffee", "quantity": 4},
                        {"query": "Masala Dosa", "quantity": 3},
                    ]},
                }],
            }
        r2_all_msgs.append(msgs)
        r2_prompts.append(msgs[-1]["content"] if msgs else "")
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b",
            "content": "For the three masala dosas, which variety would you like?",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_turn1_gen):
        res1 = conversation_engine.process_message(
            message="I would like four black coffees and three masala dosas.",
            session_id=sid,
            current_screen="categories",
            language_preference="en",
        )

    assert len(r2_prompts) == 1
    assert "Do not mention other items or call tools." in r2_prompts[0]
    assert "Black Coffee" not in r2_prompts[0]
    assert "Masala Dosa" in r2_prompts[0] and "qty=3" in r2_prompts[0]
    r2_tool_msg = next(m for m in r2_all_msgs[0] if m.get("role") == "tool")
    assert "black_coffee" not in r2_tool_msg["content"]
    assert "resolved_selections" not in r2_tool_msg["content"]
    assert "cart_total" not in r2_tool_msg["content"]
    assert "ghee_roast_masala_dosa" in r2_tool_msg["content"]
    assert res1.screen == "clarification"
    assert res1.intent == "clarify_item"
    assert res1.data["cart_count"] == 4
    assert {c["id"]: c["quantity"] for c in res1.data["cart"]} == {"black_coffee": 4}
    clar = res1.data["clarification"]
    assert clar["requested_quantity"] == 3
    assert clar["original_query"] == "Masala Dosa"
    assert len(clar["options"]) == 7
    assert res1.message == (
        "I've added four Black Coffees to your cart. "
        "For the three masala dosas, which variety would you like?"
    )
    assert res1.message.lower().count("black coffee") == 1

    # Turn 2: Customer chooses Ghee Roast Masala Dosa -> adds qty=3 ONLY, no duplicate coffees, 1 LLM call
    t2_calls = 0

    def _turn2_gen(*args, **kwargs):
        nonlocal t2_calls
        t2_calls += 1
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "hyb_2",
                "name": "resolve_clarification",
                "arguments": {"action": "select", "item_id": "ghee_roast_masala_dosa"},
            }],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_turn2_gen):
        res2 = conversation_engine.process_message(
            message="Ghee Roast Masala Dosa.",
            session_id=sid,
            current_screen="clarification",
            cart_items=list(res1.data["cart"]),
            language_preference="en",
        )

    assert t2_calls == 1
    assert {c["id"]: c["quantity"] for c in res2.data["cart"]} == {
        "black_coffee": 4,
        "ghee_roast_masala_dosa": 3,
    }
    assert res2.data["cart_count"] == 7


def test_phase2_hybrid_representative_multi_item_mixed_order():
    """
    Phase 2 Scenarios 3, 4, 8, 9, 10, 11, 12:
    'Can I get 4 black coffee, 2 jaggery coffee, 3 bhujis and 3 masala dosa?'
    Verifies exact tool outcomes, separate item-level candidate associations,
    deterministic confirmation prefix for both committed coffees, and clarification-only Round 2.
    """
    sid = f"hybrid-rep-{uuid.uuid4()}"
    r2_sys_msgs = []

    r2_all_rep_msgs = []

    def _gen(*args, **kwargs):
        msgs = kwargs.get("messages") or []
        if not any(m.get("role") == "tool" for m in msgs):
            return {
                "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
                "provider_opaque": {}, "finish_reason": "tool_calls",
                "tool_calls": [{
                    "id": "rep_1",
                    "name": "find_and_order_items",
                    "arguments": {"items": [
                        {"query": "Black Coffee", "quantity": 4},
                        {"query": "Jaggery Coffee", "quantity": 2},
                        {"query": "Bhujis", "quantity": 3},
                        {"query": "Masala Dosa", "quantity": 3},
                    ]},
                }],
            }
        r2_all_rep_msgs.append(msgs)
        r2_sys_msgs.append(msgs[-1]["content"] if msgs else "")
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b",
            "content": "Which option would you like for the three Bhujis? I'll ask about the three Masala Dosas next.",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_gen):
        res = conversation_engine.process_message(
            message="Can I get 4 black coffee, 2 jaggery coffee, 3 bhujis and 3 masala dosa?",
            session_id=sid,
            current_screen="categories",
            language_preference="en",
        )

    assert len(r2_sys_msgs) == 1
    assert "Black Coffee" not in r2_sys_msgs[0]
    assert "Jaggery Coffee" not in r2_sys_msgs[0]
    assert "do not mix options" in r2_sys_msgs[0]
    assert "Masala Dosa (qty=3)" in r2_sys_msgs[0]
    r2_rep_tool = next(m for m in r2_all_rep_msgs[0] if m.get("role") == "tool")
    assert "black_coffee" not in r2_rep_tool["content"]
    assert "jaggery_coffee" not in r2_rep_tool["content"]
    assert '"next":' in r2_rep_tool["content"] and "Masala Dosa" in r2_rep_tool["content"]
    assert res.screen == "clarification"
    assert res.intent == "clarify_item"
    assert {c["id"]: c["quantity"] for c in res.data["cart"]} == {
        "black_coffee": 4,
        "jaggery_coffee": 2,
    }
    clar = res.data["clarification"]
    # Current backend resolves Bhujis (2 candidates) first and preserves Masala Dosa (qty=3) separately in pending_requests
    assert clar["original_query"] == "Bhujis"
    assert clar["requested_quantity"] == 3
    assert len(clar["options"]) == 2
    assert [p["query"] for p in clar["pending_requests"]] == ["Masala Dosa"]
    assert [p["quantity"] for p in clar["pending_requests"]] == [3]
    assert res.message.startswith("I've added four Black Coffees and two Jaggery Coffees to your cart.")
    assert res.message.lower().count("black coffee") == 1
    assert res.message.lower().count("jaggery coffee") == 1


def test_phase2_added_plus_unavailable_and_not_found_single_llm_call():
    """Phase 2 Scenarios 5 & 6: added + unavailable + not_found returns deterministically in 1 LLM call."""
    calls = 0

    def _gen(*args, **kwargs):
        nonlocal calls
        calls += 1
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "unful_1",
                "name": "find_and_order_items",
                "arguments": {"items": [
                    {"query": "Black Coffee", "quantity": 2},
                    {"query": "Coffee / Tea", "quantity": 1},
                    {"query": "Pizza", "quantity": 1},
                ]},
            }],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_gen):
        res = conversation_engine.process_message(
            message="Add 2 Black Coffee, 1 Coffee / Tea, and 1 Pizza",
            session_id=f"unful-{uuid.uuid4()}",
            current_screen="categories",
            language_preference="en",
        )

    assert calls == 1
    assert {c["id"]: c["quantity"] for c in res.data["cart"]} == {"black_coffee": 2}
    assert "I've added two Black Coffees to your cart." in res.message
    assert "Coffee / Tea" in res.message and "unavailable" in res.message.lower()
    assert "Pizza" in res.message and "not available on our menu" in res.message.lower()


def test_phase2_complex_item_details_still_uses_round2_llm():
    """Phase 2 Scenario 13: complex semantic queries (get_item_details) remain on Round 2 LLM path."""
    calls = 0

    def _gen(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
                "provider_opaque": {}, "finish_reason": "tool_calls",
                "tool_calls": [{
                    "id": "det_1",
                    "name": "get_item_details",
                    "arguments": {"item_id": "ghee_roast_masala_dosa"},
                }],
            }
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b",
            "content": "Ghee Roast Masala Dosa is a crispy dosa with spiced potato filling.",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_gen):
        res = conversation_engine.process_message(
            message="Tell me about Ghee Roast Masala Dosa.",
            session_id=f"det-{uuid.uuid4()}",
            current_screen="categories",
            language_preference="en",
        )

    assert calls == 2
    assert "Ghee Roast Masala Dosa" in res.message


def test_phase2_hybrid_deduplicates_if_llm_echoes_prefix():
    """Phase 2 Scenario 12: if Round 2 echoes the exact deterministic prefix, it is never repeated."""
    calls = 0

    def _gen(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
                "provider_opaque": {}, "finish_reason": "tool_calls",
                "tool_calls": [{
                    "id": "echo_1",
                    "name": "find_and_order_items",
                    "arguments": {"items": [
                        {"query": "Black Coffee", "quantity": 4},
                        {"query": "Masala Dosa", "quantity": 3},
                    ]},
                }],
            }
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b",
            "content": "I've added four Black Coffees to your cart. Which Masala Dosa would you like?",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_gen):
        res = conversation_engine.process_message(
            message="4 black coffee and 3 masala dosa",
            session_id=f"echo-{uuid.uuid4()}",
            current_screen="categories",
            language_preference="en",
        )

    assert calls == 2
    assert res.message.count("I've added four Black Coffees to your cart.") == 1


def test_universal_cross_category_interruption_preserves_exact_clarification_and_resumes():
    """
    Groups A, D & F:
    Active Masala Dosa x3 clarification (7 opts) interrupted by cross-category
    ingredient/category queries ('Do you have anything in Paneer?', 'What drinks do you have?'):
    - Uses isolated `browse_selection` (never overwrites `memory.pending_clarification`).
    - Exact 7 original Masala Dosa IDs and qty=3 remain intact.
    - Resuming with Ghee Roast Masala Dosa adds qty=3 ONLY (zero duplicate coffees) in 1 LLM call.
    """
    sid = f"univ-int-{uuid.uuid4()}"
    mem = conversation_engine.memory_manager.get_memory(sid)
    mem.reset_session()

    def _t1(*args, **kwargs):
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "u_t1",
                "name": "find_and_order_items",
                "arguments": {"items": [
                    {"query": "Black Coffee", "quantity": 4},
                    {"query": "Masala Dosa", "quantity": 3},
                ]},
            }],
        }

    def _t1_r2(*args, **kwargs):
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b",
            "content": "Which Masala Dosa variety would you like?",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=[_t1(), _t1_r2()]):
        r1 = conversation_engine.process_message(
            message="4 black coffees and 3 masala dosas",
            session_id=sid, current_screen="categories", language_preference="en", input_modality="voice",
        )
    orig_opts = [o["id"] for o in r1.data["clarification"]["options"]]
    assert len(orig_opts) == 7

    # Interruption 1: cross-category ingredient discovery ("paneer") -> 1 LLM round, isolated browse_selection
    int_calls = 0

    def _t2(*args, **kwargs):
        nonlocal int_calls
        int_calls += 1
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{"id": "u_t2", "name": "browse_or_search_menu", "arguments": {"query": "Paneer", "mode": "browse"}}],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_t2):
        r2 = conversation_engine.process_message(
            message="Do you have anything in Paneer?",
            session_id=sid, current_screen="clarification", cart_items=list(r1.data["cart"]),
            language_preference="en", input_modality="voice",
        )
    assert int_calls == 1
    assert r2.data["tool_trace"][0]["name"] == "browse_or_search_menu"
    assert "browse_selection=" in r2.data["tool_trace"][0]["summary"]
    assert mem.get_browse_selection() is not None
    assert mem.get_browse_selection()["display_mode"] == "browse_selection"
    preserved = mem.get_clarification_state()
    assert [o["id"] for o in preserved["options"]] == orig_opts
    assert preserved["requested_quantity"] == 3
    assert preserved["original_query"] == "Masala Dosa"

    # Interruption 2: voice/touch parity — text-modality drinks browse leaves clarification untouched
    def _t2b(*args, **kwargs):
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{"id": "u_t2b", "name": "browse_or_search_menu", "arguments": {"section_id": "sweet_items", "mode": "browse", "query": ""}}],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_t2b):
        conversation_engine.process_message(
            message="Do you sell desserts?",
            session_id=sid, current_screen="clarification", cart_items=list(r2.data["cart"]),
            language_preference="en", input_modality="text",
        )
    preserved2 = mem.get_clarification_state()
    assert [o["id"] for o in preserved2["options"]] == orig_opts
    assert preserved2["requested_quantity"] == 3

    # Resumption: resolve original clarification -> adds 3x Ghee Roast Masala Dosa ONLY, zero duplicate coffees
    def _t3(*args, **kwargs):
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{"id": "u_t3", "name": "resolve_clarification", "arguments": {"action": "select", "item_id": "ghee_roast_masala_dosa"}}],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_t3):
        r3 = conversation_engine.process_message(
            message="Okay, I'll take the Ghee Roast Masala Dosa.",
            session_id=sid, current_screen="clarification", cart_items=list(r2.data["cart"]),
            language_preference="en", input_modality="voice",
        )
    assert {c["id"]: c["quantity"] for c in r3.data["cart"]} == {
        "black_coffee": 4,
        "ghee_roast_masala_dosa": 3,
    }
    assert mem.get_clarification_state() is None


def test_compact_tool_result_strips_provenance_bloat_for_llm_only():
    """
    Group F: `_compact_tool_result_for_llm` strips `structured_ingredients` /
    `evidence_by_ingredient` from `get_item_details` for the LLM view while preserving
    price, availability, description, allergens, and full authoritative tool output.
    """
    from conversation_service import _compact_tool_result_for_llm

    ctx = _fresh_ctx()
    ctx.begin_round()
    raw_out = ctx.execute_tool("get_item_details", {"item_name": "Paneer Masala Dosa"})
    assert "structured_ingredients" in raw_out["item"]["product_knowledge"]

    slim_no_ing = _compact_tool_result_for_llm("get_item_details", {"item_name": "Paneer Masala Dosa"}, raw_out)
    raw_len = len(json.dumps(raw_out, ensure_ascii=False))
    slim_len = len(json.dumps(slim_no_ing, ensure_ascii=False))
    assert slim_len < raw_len * 0.55
    assert "structured_ingredients" not in slim_no_ing["item"]["product_knowledge"]
    assert slim_no_ing["item"]["price"] == 130.0
    assert slim_no_ing["item"]["available"] is True
    assert "common_ingredients" in slim_no_ing["item"]["product_knowledge"]
    # Authoritative `raw_out` must remain untouched
    assert "evidence_by_ingredient" in raw_out["item"]["product_knowledge"]["structured_ingredients"]

    # When ingredient_query IS specified, compact structured flags are retained without evidence_by_ingredient
    slim_ing = _compact_tool_result_for_llm(
        "get_item_details",
        {"item_name": "Paneer Masala Dosa", "ingredient_query": "paneer"},
        raw_out,
    )
    assert "structured_ingredients" in slim_ing["item"]["product_knowledge"]
    assert "evidence_by_ingredient" not in slim_ing["item"]["product_knowledge"]["structured_ingredients"]


def test_toolless_retry_omits_biased_round1_plaintext_from_round2():
    """
    Group F: When Round 1 returns plain text with zero tool calls, Round 2 retry
    does NOT inject Round 1's unverified guess into `messages` or duplicate temporary `[SYSTEM]` prompt.
    """
    import copy

    seen = []

    def _gen(*args, **kwargs):
        seen.append(copy.deepcopy(kwargs.get("messages") or []))
        if len(seen) == 1:
            return {
                "ok": True, "provider": "llama_server", "model": "qwen3.5-4b",
                "content": "Yes, we have Paneer Masala Dosa available.",
                "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
            }
        return {
            "ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{"id": "nb_1", "name": "browse_or_search_menu", "arguments": {"query": "Paneer", "mode": "browse"}}],
        }

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_gen):
        res = conversation_engine.process_message(
            message="Do you have anything in Paneer?",
            session_id=f"nobias-{uuid.uuid4()}",
            current_screen="categories",
            language_preference="en",
        )
    assert len(seen) == 2
    r2_msgs = seen[1]
    assert not any(
        m.get("role") == "assistant" and "Paneer Masala Dosa" in str(m.get("content") or "")
        for m in r2_msgs
    )
    # No duplicate trailing temporary `[SYSTEM]: Allowed tools...` after `[SYSTEM FACT CHECK]`
    assert r2_msgs[-1]["content"].startswith("[SYSTEM FACT CHECK]:")
    assert res.data["tool_trace"][0]["name"] == "browse_or_search_menu"


def test_phase1_universal_category_context_scoping_across_categories():
    """
    Phase 1 universal category-context-aware search using real catalogue IDs:
    1. Active Dosa clarification + 'Paneer' (no section_id) -> ONLY dose_special paneer items (2),
       original 7 Masala Dosa options & qty=3 preserved untouched.
    2. Active Rice section ('chinese_rice_items') + 'Paneer' -> ONLY chinese_rice_items paneer items.
    3. Active Starters section ('chinese_starters') + spice_level='spicy' -> ONLY chinese_starters items.
    4. Active Drinks section ('hot_beverages') + exclude_ingredients=['sugar'] -> ONLY hot_beverages items.
    5. Active Dosa clarification + non-matching item ('avocado') -> not_found, ZERO global fallback,
       clarification untouched.
    6. Voice & text parity produce identical scoped results.
    """
    # 1. Active Dosa clarification + Paneer (implicit scoping via clarification_section_ids)
    sid_d = f"p1-dosa-{uuid.uuid4()}"
    mem_d = conversation_engine.memory_manager.get_memory(sid_d)
    ctx_d1 = TurnExecutionContext(
        session_id=sid_d, all_items=ALL_ITEMS_BY_ID, menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB, initial_cart=[], cart_mutator=None,
        orders_store=None, memory=mem_d, state={"screen": "categories"},
    )
    ctx_d1.begin_round()
    ctx_d1.execute_tool("find_and_order_items", {"items": [{"query": "Masala Dosa", "quantity": 3}]})
    orig_dosa_opts = [o["id"] for o in mem_d.get_clarification_state()["options"]]
    assert len(orig_dosa_opts) == 7

    ctx_d2 = TurnExecutionContext(
        session_id=sid_d, all_items=ALL_ITEMS_BY_ID, menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB, initial_cart=[], cart_mutator=None,
        orders_store=None, memory=mem_d, state={"screen": "clarification"},
    )
    ctx_d2.begin_round()
    r_dosa_p = ctx_d2.execute_tool("browse_or_search_menu", {"query": "Paneer", "mode": "browse"})
    dosa_p_ids = {it["id"] for it in (r_dosa_p.get("items") or [])}
    assert dosa_p_ids == {"paneer_plain_dosa", "paneer_masala_dosa"}
    assert all(it["section_id"] == "dose_special" for it in (r_dosa_p.get("items") or []))
    # Original clarification untouched (options & qty preserved)
    assert [o["id"] for o in mem_d.get_clarification_state()["options"]] == orig_dosa_opts
    assert mem_d.get_clarification_state()["requested_quantity"] == 3

    # Also verify no global fallback when nothing matches inside active Dosa clarification
    ctx_d3 = TurnExecutionContext(
        session_id=sid_d, all_items=ALL_ITEMS_BY_ID, menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB, initial_cart=[], cart_mutator=None,
        orders_store=None, memory=mem_d, state={"screen": "clarification"},
    )
    ctx_d3.begin_round()
    r_dosa_none = ctx_d3.execute_tool("browse_or_search_menu", {"query": "avocado", "mode": "browse"})
    assert r_dosa_none["resolution_status"] == "not_found"
    assert not (r_dosa_none.get("items") or [])
    assert [o["id"] for o in mem_d.get_clarification_state()["options"]] == orig_dosa_opts

    # 2. Active Rice context + Paneer -> ONLY chinese_rice_items paneer items
    mem_r = SessionConversationMemory(f"p1-rice-{uuid.uuid4()}")
    mem_r.update_screen_context(screen="menu_items", category="meals_and_rice", section="chinese_rice_items")
    ctx_r = TurnExecutionContext(
        session_id=mem_r.session_id, all_items=ALL_ITEMS_BY_ID, menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB, initial_cart=[], cart_mutator=None,
        orders_store=None, memory=mem_r, state={"screen": "menu_items"},
    )
    ctx_r.begin_round()
    r_rice = ctx_r.execute_tool("browse_or_search_menu", {"query": "Paneer", "mode": "browse"})
    assert r_rice.get("items")
    assert all(it["section_id"] == "chinese_rice_items" for it in r_rice["items"])

    # 3. Active Starters context + spice_level='spicy' -> ONLY chinese_starters items
    mem_s = SessionConversationMemory(f"p1-st-{uuid.uuid4()}")
    mem_s.update_screen_context(screen="menu_items", category="starters_and_sides", section="chinese_starters")
    ctx_s = TurnExecutionContext(
        session_id=mem_s.session_id, all_items=ALL_ITEMS_BY_ID, menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB, initial_cart=[], cart_mutator=None,
        orders_store=None, memory=mem_s, state={"screen": "menu_items"},
    )
    ctx_s.begin_round()
    r_st = ctx_s.execute_tool("browse_or_search_menu", {"spice_level": "spicy", "mode": "browse"})
    if r_st.get("items"):
        assert all(it["section_id"] == "chinese_starters" for it in r_st["items"])

    # 4. Active Drinks context + exclude_ingredients=['sugar'] -> ONLY hot_beverages items
    mem_dr = SessionConversationMemory(f"p1-dr-{uuid.uuid4()}")
    mem_dr.update_screen_context(screen="menu_items", category="beverages_and_sweets", section="hot_beverages")
    ctx_dr = TurnExecutionContext(
        session_id=mem_dr.session_id, all_items=ALL_ITEMS_BY_ID, menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB, initial_cart=[], cart_mutator=None,
        orders_store=None, memory=mem_dr, state={"screen": "menu_items"},
    )
    ctx_dr.begin_round()
    r_dr = ctx_dr.execute_tool("browse_or_search_menu", {"exclude_ingredients": ["sugar"], "mode": "browse"})
    if r_dr.get("items"):
        assert all(it["section_id"] == "hot_beverages" for it in r_dr["items"])

    # 5. Voice & touch/text parity produce identical scoped results
    results_by_mod = {}
    for mod in ("voice", "text"):
        sid_p = f"p1-par-{mod}-{uuid.uuid4()}"
        with patch.object(
            conversation_engine.model_adapter,
            "generate_with_tools",
            side_effect=[
                {"ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
                 "provider_opaque": {}, "finish_reason": "tool_calls",
                 "tool_calls": [{"id": f"c1_{mod}", "name": "find_and_order_items", "arguments": {"items": [{"query": "Masala Dosa", "quantity": 3}]}}]},
                {"ok": True, "provider": "llama_server", "model": "qwen3.5-4b", "content": "", "error": None,
                 "provider_opaque": {}, "finish_reason": "tool_calls",
                 "tool_calls": [{"id": f"c2_{mod}", "name": "browse_or_search_menu", "arguments": {"query": "Paneer", "mode": "browse"}}]},
            ],
        ):
            conversation_engine.process_message(message="Three masala dosas", session_id=sid_p, current_screen="categories", input_modality=mod)
            r_int = conversation_engine.process_message(message="Anything in paneer?", session_id=sid_p, current_screen="clarification", input_modality=mod)
        results_by_mod[mod] = {o["id"] for o in (r_int.data.get("clarification") or {}).get("options") or []}
    assert results_by_mod["voice"] == results_by_mod["text"] == {"paneer_plain_dosa", "paneer_masala_dosa"}


def test_phase1_clarification_llm_projection_exposes_scope_ids():
    """Verifies project_clarification_for_llm exposes compact section_ids/category_ids."""
    from conversation_memory import project_clarification_for_llm

    sid = f"p1-proj-{uuid.uuid4()}"
    mem = SessionConversationMemory(sid)
    ctx = TurnExecutionContext(
        session_id=sid, all_items=ALL_ITEMS_BY_ID, menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB, initial_cart=[], cart_mutator=None,
        orders_store=None, memory=mem, state={"screen": "categories"},
    )
    ctx.begin_round()
    ctx.execute_tool("find_and_order_items", {"items": [{"query": "Masala Dosa", "quantity": 3}]})
    proj = project_clarification_for_llm(mem.get_clarification_state())
    assert proj["section_ids"] == ["dose_special"]
    assert proj["category_ids"] == ["south_indian_favourites"]
