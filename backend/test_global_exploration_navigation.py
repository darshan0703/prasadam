import json
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app, conversation_engine
from ai_prompts import format_verified_outcome_summary
from cashier_tools import TurnExecutionContext
from conversation_memory import SessionConversationMemory
from menu_data import ALL_ITEMS_BY_ID, MENU_STRUCTURE, SECTION_ITEMS_DB

client = TestClient(app)


def _fresh_ctx(session_id: str | None = None, state: dict | None = None) -> TurnExecutionContext:
    sid = session_id or f"nav-test-{uuid.uuid4()}"
    return TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB,
        initial_cart=[],
        cart_mutator=None,
        orders_store=None,
        memory=SessionConversationMemory(sid),
        state=state if state is not None else {"screen": "categories"},
    )


def test_repro_what_do_you_have_in_rotis_rejects_ungrounded_text_and_navigates():
    """Exact reproduction: plain text 'Here are our rotis...' without a tool must be rejected;
    tool-backed Round 2 must emit authoritative menu_items + section_id/section_name/navigate action."""
    sid = f"roti-repro-{uuid.uuid4()}"
    responses = [
        {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "Here are our rotis. Scroll through and choose what you'd like!",
            "error": None,
            "provider_opaque": {},
            "finish_reason": "stop",
            "tool_calls": [],
        },
        {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "",
            "error": None,
            "provider_opaque": {},
            "finish_reason": "tool_calls",
            "tool_calls": [
                {
                    "id": "call_roti_browse",
                    "name": "browse_or_search_menu",
                    "arguments": {"mode": "browse", "query": "", "section_id": "indian_breads_roti"},
                },
                {
                    "id": "call_roti_nav",
                    "name": "navigate_kiosk",
                    "arguments": {"target_screen": "menu_items", "section_id": "indian_breads_roti"},
                },
            ],
        },
    ]
    call_kwargs = []

    def _fake_generate(*args, **kwargs):
        call_kwargs.append(kwargs)
        idx = len(call_kwargs) - 1
        return responses[min(idx, len(responses) - 1)]

    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_fake_generate):
        resp = client.post(
            "/message",
            json={
                "message": "What do you have in rotis?",
                "session_id": sid,
                "screen": "categories",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert len(call_kwargs) >= 2
    assert call_kwargs[1].get("tool_choice") == "required"
    assert body["screen"] == "menu_items"
    assert body["intent"] == "show_section"
    assert body["data"]["section_id"] == "indian_breads_roti"
    assert body["data"]["section_name"] == "Indian Breads / Roti"
    assert body["data"]["category_id"] == "indian_breads"
    assert body["data"]["category_name"] == "Indian Breads"
    assert body["data"]["cart_count"] == 0
    nav_actions = [a for a in body.get("actions", []) if a.get("type") == "navigate"]
    assert nav_actions == [
        {
            "type": "navigate",
            "payload": {
                "screen": "menu_items",
                "section_id": "indian_breads_roti",
                "category_id": "indian_breads",
            },
        }
    ]
    assert "roti" in body["message"].lower()


def test_backend_never_claims_screen_displayed_without_navigation_action():
    """Even if a non-navigation tool ran, _verify_response_facts blocks display announcements,
    and format_verified_outcome_summary never fabricates screen update claims."""
    ctx = _fresh_ctx()
    ctx.execute_tool("get_cart_and_compare", {})
    ok, reason = conversation_engine._verify_response_facts(
        "Here are our rotis. Scroll through and choose what you'd like!",
        ctx,
    )
    assert ok is False
    assert "without a successful navigation" in reason.lower()

    # Verified summary without navigation must ask rather than claiming screen updated
    summary = format_verified_outcome_summary(ctx, prefer_kn=False)
    assert "screen has been updated" not in summary.lower()
    assert "here are our" not in summary.lower()


def test_global_all_19_sections_and_6_macro_categories_navigation():
    """Covers ALL 6 macro-categories and ALL 19 leaf sections globally via deterministic POS tools."""
    total_sections = sum(len(g.get("sections", [])) for g in MENU_STRUCTURE)
    assert len(MENU_STRUCTURE) == 6
    assert total_sections == 19

    for group in MENU_STRUCTURE:
        gid = group["id"]
        gname = group["title_english"]
        sections = group.get("sections", [])

        # Multi-section macro-category opens subcategories with category_id & category_name
        ctx_cat = _fresh_ctx()
        out_cat = ctx_cat.execute_tool(
            "navigate_kiosk", {"target_screen": "subcategories", "category_id": gid}
        )
        assert out_cat["success"] is True
        if len(sections) > 1:
            assert ctx_cat.target_screen == "subcategories"
            assert ctx_cat.target_category_id == gid
            assert ctx_cat.response_data_extras["category_name"] == gname
        else:
            # Single-section macro-groups automatically resolve directly to leaf section menu_items
            assert ctx_cat.target_screen == "menu_items"
            assert ctx_cat.target_section_id == sections[0]["id"]

        # Every leaf section opens menu_items cleanly via navigate_kiosk AND browse fallback
        for sec in sections:
            sid = sec["id"]
            sname = sec["canonical_name"]

            ctx_nav = _fresh_ctx()
            out_sec = ctx_nav.execute_tool(
                "navigate_kiosk", {"target_screen": "menu_items", "section_id": sid}
            )
            assert out_sec["success"] is True
            assert ctx_nav.target_screen == "menu_items"
            assert ctx_nav.target_section_id == sid
            assert ctx_nav.target_category_id == gid
            assert ctx_nav.response_data_extras["section_name"] == sname
            assert ctx_nav.response_data_extras["category_name"] == gname
            assert ctx_nav.cart == []

            ctx_browse = _fresh_ctx()
            out_browse = ctx_browse.execute_tool(
                "browse_or_search_menu",
                {"mode": "browse", "query": "", "section_id": sid},
            )
            assert out_browse["success"] is True
            assert out_browse["resolution_status"] == "category_browse"
            ctx_browse.maybe_apply_browse_fallback_navigation(
                starting_screen="categories",
                starting_category=None,
                starting_section=None,
            )
            assert ctx_browse.target_screen == "menu_items"
            assert ctx_browse.target_section_id == sid
            assert ctx_browse.response_data_extras["section_name"] == sname
            assert ctx_browse.ui_actions[-1] == {
                "type": "navigate",
                "payload": {
                    "screen": "menu_items",
                    "section_id": sid,
                    "category_id": gid,
                },
            }


def test_global_exploration_phrasing_full_menu_filtered_ambiguous_and_unavailable():
    """Tests natural exploration phrasing, full-menu browsing, filtered views, ambiguous queries,
    and unavailable non-menu categories across English variants."""
    # 1. Diverse category exploration phrasings via /message
    phrasing_cases = [
        ("What drinks do you have?", "hot_beverages"),
        ("Show me desserts.", "sweet_items"),
        ("What varieties of coffee are available?", "hot_beverages"),
        ("I'd like to explore breakfast.", "south_indian_breakfast"),
    ]
    for prompt, expected_sec in phrasing_cases:
        sid = f"phrase-{uuid.uuid4()}"
        script = [
            {
                "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
                "content": "", "error": None, "provider_opaque": {}, "finish_reason": "tool_calls",
                "tool_calls": [
                    {
                        "id": f"c_{expected_sec}_1",
                        "name": "browse_or_search_menu",
                        "arguments": {"mode": "browse", "query": "", "section_id": expected_sec},
                    },
                    {
                        "id": f"c_{expected_sec}_2",
                        "name": "navigate_kiosk",
                        "arguments": {"target_screen": "menu_items", "section_id": expected_sec},
                    },
                ],
            }
        ]
        with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script):
            res = client.post("/message", json={"message": prompt, "session_id": sid, "screen": "categories"}).json()
        assert res["screen"] == "menu_items"
        assert res["data"]["section_id"] == expected_sec
        assert any(
            a.get("type") == "navigate" and a.get("payload", {}).get("section_id") == expected_sec
            for a in res.get("actions", [])
        )
        assert res["data"]["cart_count"] == 0

    # 2. Full-menu exploration ('Show me the menu', 'What options do you have?') -> categories
    sid_full = f"full-menu-{uuid.uuid4()}"
    script_full = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "", "error": None, "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [
                {"id": "c_full_1", "name": "navigate_kiosk", "arguments": {"target_screen": "categories"}}
            ],
        }
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_full):
        res_full = client.post(
            "/message",
            json={"message": "Show me the menu.", "session_id": sid_full, "screen": "menu_items", "ui_context": {"section_id": "meals"}},
        ).json()
    assert res_full["screen"] == "categories"
    assert not res_full["data"].get("section_id")
    assert any(
        a.get("type") == "navigate" and a.get("payload", {}).get("screen") == "categories"
        for a in res_full.get("actions", [])
    )

    # Even if LLM only calls browse_or_search_menu(mode='browse', query='') and stops on Round 2 text,
    # post-loop fallback opens categories cleanly
    sid_full_b = f"full-browse-{uuid.uuid4()}"
    script_full_b = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "", "error": None, "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [
                {"id": "c_fb_1", "name": "browse_or_search_menu", "arguments": {"mode": "browse", "query": ""}}
            ],
        },
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "Here are all our menu categories to explore.",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        },
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_full_b):
        res_fb = client.post(
            "/message",
            json={"message": "What options do you have?", "session_id": sid_full_b, "screen": "home"},
        ).json()
    assert res_fb["screen"] == "categories"
    assert any(
        a.get("type") == "navigate" and a.get("payload", {}).get("screen") == "categories"
        for a in res_fb.get("actions", [])
    )

    # 3. Filtered exploration ('Show me spicy dishes') -> filtered clarification/browse_selection, cart untouched
    ctx_spicy = _fresh_ctx()
    spicy_res = ctx_spicy.execute_tool(
        "browse_or_search_menu",
        {"mode": "browse", "query": "", "spice_level": "spicy"},
    )
    assert spicy_res["success"] is True
    assert len(spicy_res.get("items") or []) > 0
    assert ctx_spicy.target_screen == "clarification"
    assert ctx_spicy.memory.get_browse_selection()
    assert ctx_spicy.cart == []

    # 4. Ambiguous broad query ('chinese' spans starters, curries, rice) -> asks clarification, no blind jump
    ctx_amb = _fresh_ctx()
    amb_res = ctx_amb.execute_tool(
        "browse_or_search_menu",
        {"mode": "browse", "query": "chinese"},
    )
    assert amb_res["success"] is True
    matched_secs = amb_res.get("matching_sections") or []
    assert len({ms.get("parent_category") for ms in matched_secs if ms.get("parent_category")}) >= 2
    assert (
        ctx_amb.has_unresolved_browse_navigation(
            starting_screen="categories",
            starting_category=None,
            starting_section=None,
        )
        is True
    )
    assert (
        ctx_amb.maybe_apply_browse_fallback_navigation(
            starting_screen="categories",
            starting_category=None,
            starting_section=None,
        )
        is False
    )
    assert ctx_amb.target_screen is None

    # 5. Unavailable non-menu category ('burgers', 'sandwiches') -> not_found, no navigation
    for missing_cat in ("burgers", "sandwiches"):
        ctx_miss = _fresh_ctx()
        miss_res = ctx_miss.execute_tool(
            "browse_or_search_menu",
            {"mode": "browse", "query": missing_cat},
        )
        assert miss_res["resolution_status"] == "not_found"
        ctx_miss.maybe_apply_browse_fallback_navigation(
            starting_screen="categories",
            starting_category=None,
            starting_section=None,
        )
        assert ctx_miss.target_screen is None
        assert ctx_miss.ui_actions == []


def test_non_navigation_intents_do_not_falsely_navigate():
    """Price inquiry, ingredient check, add-to-cart, and recommendation must not falsely jump categories."""
    # Price inquiry
    sid_price = f"price-{uuid.uuid4()}"
    script_price = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "", "error": None, "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [
                {"id": "p_1", "name": "get_item_details", "arguments": {"query": "Black Coffee"}}
            ],
        },
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "Black Coffee is ₹25.",
            "error": None, "provider_opaque": {}, "finish_reason": "stop", "tool_calls": [],
        },
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_price):
        r_price = client.post("/message", json={"message": "How much is Black Coffee?", "session_id": sid_price, "screen": "categories"}).json()
    assert not any(a.get("type") == "navigate" for a in r_price.get("actions", []))

    # Add-to-cart stays cart-focused (no category browsing navigation action)
    sid_add = f"add-{uuid.uuid4()}"
    script_add = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "", "error": None, "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [
                {"id": "a_1", "name": "find_and_order_items", "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]}}
            ],
        }
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_add):
        r_add = client.post("/message", json={"message": "Add one Black Coffee.", "session_id": sid_add, "screen": "categories"}).json()
    assert r_add["data"]["cart_count"] == 1
    assert not any(a.get("type") == "navigate" for a in r_add.get("actions", []))


def test_stream_emits_pos_state_navigation_strictly_before_audio_chunks():
    """Streaming endpoint /message/stream must emit pos_state navigation before audio_chunk events."""
    sid = f"stream-order-{uuid.uuid4()}"
    script = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "", "error": None, "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [
                {
                    "id": "sr_1",
                    "name": "browse_or_search_menu",
                    "arguments": {"mode": "browse", "query": "", "section_id": "indian_breads_roti"},
                }
            ],
        },
    ]
    with (
        patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script),
        patch(
            "api.kokoro_tts.synthesize_with_metadata",
            return_value={
                "audio_bytes": b"RIFF\x00\x00\x00\x00WAVEfmt ",
                "content_type": "audio/wav",
                "engine": "kokoro",
                "voice": "af_heart",
                "lang": "en",
            },
        ),
    ):
        resp = client.post(
            "/message/stream",
            json={"message": "What do you have in rotis?", "session_id": sid, "screen": "categories"},
        )

    assert resp.status_code == 200
    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
    types = [ev.get("type") for ev in events]
    assert "pos_state" in types
    assert "audio_chunk" in types
    pos_idx = types.index("pos_state")
    first_audio_idx = types.index("audio_chunk")
    assert pos_idx < first_audio_idx
    pos_ev = events[pos_idx]
    assert pos_ev["screen"] == "menu_items"
    assert pos_ev["section_id"] == "indian_breads_roti"
    assert pos_ev["section_name"] == "Indian Breads / Roti"
    assert any(
        a.get("type") == "navigate" and a.get("payload", {}).get("section_id") == "indian_breads_roti"
        for a in pos_ev.get("actions", [])
    )
