"""Focused regression tests for append-only byte-stable Layer B & delta Layer C KV cache reuse."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from conversation_memory import SessionConversationMemory  # noqa: E402
from conversation_service import PrasadamConversationEngine  # noqa: E402


def _sample_layer_c(
    *,
    screen: str = "menu_items",
    section_id: str = "indian_breads_roti",
    items: list | None = None,
    cart: dict | str = "empty",
    prefs: dict | None = None,
) -> dict:
    disp = {
        "screen": screen,
        "section_id": section_id,
        "items": items
        if items is not None
        else [
            {"idx": 1, "id": "butter_roti", "name": "Butter Roti", "price": 35},
            {"idx": 2, "id": "tandoori_roti", "name": "Tandoori Roti", "price": 30},
        ],
    }
    lc = {
        "CURRENTLY DISPLAYED OPTIONS": disp,
        "INTERACTION STATE": {"customer_language": "en", "language_preference": "en"},
        "LIVE AUTHORITATIVE CART": cart,
        "LANGUAGE PREFERENCE": "en",
    }
    if prefs:
        lc["CUSTOMER PREFERENCES"] = prefs
    return lc


def test_preserve_prompt_user_content_and_delta_unchanged_fields():
    mem = SessionConversationMemory("kv-reuse-test-1", max_turns=8)
    lc1 = _sample_layer_c()
    u1, keys1 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="What Roti do you have?",
        layer_c=lc1,
        language_preference="en",
        previous_layer_c=None,
    )
    assert "Butter Roti" in u1
    assert "CURRENTLY DISPLAYED OPTIONS" in keys1
    assert "LIVE AUTHORITATIVE CART" in keys1

    mem.record_turn(
        user_utterance="What Roti do you have?",
        assistant_response="We have Butter Roti and Tandoori Roti.",
        prompt_user_content=u1,
        prompt_layer_c_snapshot=lc1,
        prompt_layer_c_emitted_keys=keys1,
    )

    # Default build_history_messages keeps bare user_message for backwards compatibility
    hist_legacy = mem.build_history_messages(max_turns=12, preserve_prompt_user_content=False)
    assert hist_legacy[0]["content"] == "What Roti do you have?"

    # Cache-stable build_history_messages preserves Turn 1 byte-for-byte
    hist_stable = mem.build_history_messages(max_turns=12, preserve_prompt_user_content=True)
    assert hist_stable[0]["content"] == u1
    assert hist_stable[1]["content"] == "We have Butter Roti and Tandoori Roti."

    # Turn 2 with unchanged screen & cart uses compact UNCHANGED markers
    retained = mem.get_retained_layer_c_state(max_turns=12)
    u2, keys2 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="How much is Butter Roti?",
        layer_c=lc1,
        language_preference="en",
        previous_layer_c=retained,
    )
    assert "CURRENTLY DISPLAYED OPTIONS:UNCHANGED(screen=menu_items,section=indian_breads_roti,items=2)" in u2
    assert "LIVE AUTHORITATIVE CART:UNCHANGED(empty)" in u2
    assert "Butter Roti\"," not in u2
    assert "CURRENTLY DISPLAYED OPTIONS" not in keys2


def test_changed_cart_or_screen_emits_full_updated_state():
    mem = SessionConversationMemory("kv-reuse-test-2", max_turns=8)
    lc1 = _sample_layer_c()
    u1, keys1 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Show Roti",
        layer_c=lc1,
        language_preference="en",
        previous_layer_c=None,
    )
    mem.record_turn(
        user_utterance="Show Roti",
        assistant_response="Here are the rotis.",
        prompt_user_content=u1,
        prompt_layer_c_snapshot=lc1,
        prompt_layer_c_emitted_keys=keys1,
    )

    # Cart mutates while screen stays identical -> only CART is re-emitted in full
    lc2 = _sample_layer_c(
        cart={"items": [{"id": "butter_roti", "name": "Butter Roti", "quantity": 1}], "item_count": 1, "total": 35}
    )
    retained = mem.get_retained_layer_c_state(max_turns=12)
    u2, keys2 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Add one Butter Roti",
        layer_c=lc2,
        language_preference="en",
        previous_layer_c=retained,
    )
    assert "CURRENTLY DISPLAYED OPTIONS:UNCHANGED(" in u2
    assert '"total":35' in u2
    assert "LIVE AUTHORITATIVE CART" in keys2
    assert "CURRENTLY DISPLAYED OPTIONS" not in keys2


def test_sliding_window_eviction_reemits_evicted_full_block():
    mem = SessionConversationMemory("kv-reuse-test-3", max_turns=2)
    lc = _sample_layer_c()
    # Turn 1 emits full blocks
    u1, k1 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Turn 1", layer_c=lc, language_preference="en", previous_layer_c=None
    )
    mem.record_turn(
        user_utterance="Turn 1",
        assistant_response="Reply 1",
        prompt_user_content=u1,
        prompt_layer_c_snapshot=lc,
        prompt_layer_c_emitted_keys=k1,
    )
    # Turn 2 emits UNCHANGED referencing Turn 1
    u2, k2 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Turn 2",
        layer_c=lc,
        language_preference="en",
        previous_layer_c=mem.get_retained_layer_c_state(max_turns=2),
    )
    assert "CURRENTLY DISPLAYED OPTIONS:UNCHANGED(" in u2
    mem.record_turn(
        user_utterance="Turn 2",
        assistant_response="Reply 2",
        prompt_user_content=u2,
        prompt_layer_c_snapshot=lc,
        prompt_layer_c_emitted_keys=k2,
    )
    # Turn 3 shares window with Turn 1 & Turn 2 -> still UNCHANGED
    u3, k3 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Turn 3",
        layer_c=lc,
        language_preference="en",
        previous_layer_c=mem.get_retained_layer_c_state(max_turns=2),
    )
    assert "CURRENTLY DISPLAYED OPTIONS:UNCHANGED(" in u3
    mem.record_turn(
        user_utterance="Turn 3",
        assistant_response="Reply 3",
        prompt_user_content=u3,
        prompt_layer_c_snapshot=lc,
        prompt_layer_c_emitted_keys=k3,
    )
    # Now max_turns=2 evicted Turn 1! Retained window has ONLY Turn 2 & Turn 3 (both UNCHANGED).
    # get_retained_layer_c_state MUST NOT mark CURRENTLY DISPLAYED OPTIONS as present, forcing full re-emission!
    retained_after_evict = mem.get_retained_layer_c_state(max_turns=2)
    assert "CURRENTLY DISPLAYED OPTIONS" not in (retained_after_evict or {})
    u4, k4 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Turn 4",
        layer_c=lc,
        language_preference="en",
        previous_layer_c=retained_after_evict,
    )
    assert '"name":"Butter Roti"' in u4
    assert "CURRENTLY DISPLAYED OPTIONS" in k4


def test_cart_lifecycle_qty_remove_empty_and_unchanged_count():
    """Verifies cart add, unchanged count accuracy (`cart_count` key), qty change, remove, and empty."""
    mem = SessionConversationMemory("kv-reuse-test-cart", max_turns=8)
    raw1 = mem.build_live_context_snapshot(
        cart_items=[{"id": "butter_roti", "name": "Butter Roti", "quantity": 2, "price": 35.0}],
        cart_count=2,
        cart_total=70.0,
    )
    lc1 = {
        "CURRENTLY DISPLAYED OPTIONS": {"screen": "menu_items", "section_id": "indian_breads_roti", "items": []},
        "INTERACTION STATE": {"customer_language": "en", "language_preference": "en"},
        "LIVE AUTHORITATIVE CART": raw1["cart"],
        "LANGUAGE PREFERENCE": "en",
    }
    u1, k1 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="How much is my cart?", layer_c=lc1, language_preference="en", previous_layer_c=None
    )
    assert '"cart_count":2' in u1
    mem.record_turn(
        user_utterance="How much is my cart?",
        assistant_response="Two Butter Rotis, total ₹70.",
        prompt_user_content=u1,
        prompt_layer_c_snapshot=lc1,
        prompt_layer_c_emitted_keys=k1,
    )

    # Unchanged cart MUST report UNCHANGED(2 items), never 0 items
    _, retained, _ = mem.build_history_and_retained_layer_c(max_turns=12, preserve_prompt_user_content=True)
    u2, k2 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Are you open till 10?", layer_c=lc1, language_preference="en", previous_layer_c=retained
    )
    assert "LIVE AUTHORITATIVE CART:UNCHANGED(2 items)" in u2
    assert "LIVE AUTHORITATIVE CART" not in k2

    # Quantity changes 2 -> 3: emits full updated cart
    raw_qty = mem.build_live_context_snapshot(
        cart_items=[{"id": "butter_roti", "name": "Butter Roti", "quantity": 3, "price": 35.0}],
        cart_count=3,
        cart_total=105.0,
    )
    lc_qty = {**lc1, "LIVE AUTHORITATIVE CART": raw_qty["cart"]}
    u3, k3 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Make it three", layer_c=lc_qty, language_preference="en", previous_layer_c=retained
    )
    assert '"cart_count":3' in u3
    assert "LIVE AUTHORITATIVE CART" in k3

    # Cart becomes empty: explicitly emits LIVE AUTHORITATIVE CART:empty
    lc_empty = {**lc1, "LIVE AUTHORITATIVE CART": "empty"}
    u4, k4 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Clear my cart", layer_c=lc_empty, language_preference="en", previous_layer_c=retained
    )
    assert "LIVE AUTHORITATIVE CART:empty" in u4
    assert "LIVE AUTHORITATIVE CART" in k4


def test_field_populated_to_none_and_new_session_isolation():
    """Verifies optional field clearing (`:none`) and clean new-session isolation."""
    mem_a = SessionConversationMemory("kv-reuse-sess-a", max_turns=8)
    lc_pref = _sample_layer_c(prefs={"diet": "jain"})
    u1, k1 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Show Jain dishes", layer_c=lc_pref, language_preference="en", previous_layer_c=None
    )
    assert "CUSTOMER PREFERENCES & DECLINED:" in u1
    mem_a.record_turn(
        user_utterance="Show Jain dishes",
        assistant_response="Showing Jain options.",
        prompt_user_content=u1,
        prompt_layer_c_snapshot=lc_pref,
        prompt_layer_c_emitted_keys=k1,
    )

    # Preferences cleared on next turn -> emits explicit :none
    lc_cleared = _sample_layer_c(prefs=None)
    _, retained_a, _ = mem_a.build_history_and_retained_layer_c(max_turns=12, preserve_prompt_user_content=True)
    u2, k2 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="Show regular dishes", layer_c=lc_cleared, language_preference="en", previous_layer_c=retained_a
    )
    assert "CUSTOMER PREFERENCES & DECLINED:none" in u2
    assert "CUSTOMER PREFERENCES" not in k2

    # Brand new session begins clean with no retained state from sess-a
    mem_b = SessionConversationMemory("kv-reuse-sess-b", max_turns=8)
    hist_b, ret_b, last_b = mem_b.build_history_and_retained_layer_c(max_turns=12, preserve_prompt_user_content=True)
    assert hist_b == [] and ret_b is None and last_b is None


def test_interleaved_concurrent_turn_and_cancelled_pos_persistence():
    """Verifies concurrent interleaving invalidates delta baseline and incomplete ops persistence does not crash."""
    from api import ALL_ITEMS_BY_ID, MENU_STRUCTURE, SECTION_ITEMS_DB, conversation_engine
    from cashier_tools import TurnExecutionContext

    mem = SessionConversationMemory("kv-reuse-concurrent", max_turns=8)
    lc = _sample_layer_c()
    u1, k1 = PrasadamConversationEngine._format_user_turn_with_layer_c_delta(
        raw_msg="First", layer_c=lc, language_preference="en", previous_layer_c=None
    )
    mem.record_turn(
        user_utterance="First",
        assistant_response="First reply",
        prompt_user_content=u1,
        prompt_layer_c_snapshot=lc,
        prompt_layer_c_emitted_keys=k1,
    )
    _, _, expected_idx = mem.build_history_and_retained_layer_c(max_turns=12, preserve_prompt_user_content=True)

    # Another concurrent turn commits before ours finishes
    mem.record_turn(user_utterance="Concurrent", assistant_response="Concurrent reply")
    # Our turn attempts to commit with enforce_prev_turn_index=True -> clears delta baseline safely
    t_late = mem.record_turn(
        user_utterance="Late",
        assistant_response="Late reply",
        prompt_user_content="UNCHANGED_SHOULD_DROP",
        prompt_layer_c_snapshot=lc,
        prompt_layer_c_emitted_keys=k1,
        expected_prev_turn_index=expected_idx,
        enforce_prev_turn_index=True,
    )
    assert t_late.prompt_user_content is None
    assert mem.get_retained_layer_c_state(max_turns=12) is None

    # Cancelled/post-POS incomplete persistence must not raise NameError and must keep next turn full-context
    exec_ctx = TurnExecutionContext(
        session_id="kv-reuse-concurrent",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB,
        initial_cart=[],
        cart_mutator=lambda s, c: None,
        orders_store={},
        memory=mem,
        state={},
    )
    exec_ctx.begin_round()
    exec_ctx.cart_mutated_in_turn = True
    exec_ctx.record_external_tool_outcome("find_and_order_items", {"items": []}, {"success": True})
    conversation_engine._persist_incomplete_committed_ops(
        memory=mem,
        exec_ctx=exec_ctx,
        turn_key=None,
        raw_msg="Add butter roti",
        norm_utterance="add butter roti",
        input_modality="voice",
        language_preference="en",
        starting_screen="menu_items",
        starting_category="indian_breads",
        starting_section="indian_breads_roti",
        failure_reason="disconnect",
    )
    assert mem.get_retained_layer_c_state(max_turns=12) is None
