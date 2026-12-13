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
