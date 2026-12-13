"""
Focused Phase 1 tests for Structured Ingredient Foundation & Paneer/Ingredient Matching.

Covers:
1. Canonical structured ingredient records across all 262 items (core, optional/variable, explicit absence, unknown/provenance).
2. Paneer matching across names, descriptions, and ingredient knowledge (no dropping secondary matches).
3. Canonical synonym normalization ('cottage cheese' -> 'paneer') while keeping 'cheese' distinct.
4. Optional/variable paneer distinction and deterministic ordering after definite matches.
5. Section/category scoped filtering and non-matching section honesty.
6. Pagination, default result limits, availability/review rules, and false-positive prevention ('butter' vs 'batter').
7. Preservation of existing compound-dish and category browse behavior ('Fried Rice', 'Masala Dosa', 'coffee').
8. Read-only safety and end-to-end /message API browse_selection workflow (with cart untouched).
"""

import os
import sys
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))

from api import app, conversation_engine
from cashier_tools import TurnExecutionContext
from conversation_memory import ConversationMemoryManager
from ingredient_knowledge import (
    KNOWLEDGE_BASIS,
    canonicalize_ingredient_query,
    evaluate_item_ingredient_match,
    get_item_structured_ingredients,
)
from menu_data import ALL_ITEMS_BY_ID, MENU_STRUCTURE, SECTION_ITEMS_DB

client = TestClient(app)


def _new_ctx(screen: str = "categories") -> TurnExecutionContext:
    mem_mgr = ConversationMemoryManager()
    sid = f"ing-test-{uuid.uuid4().hex[:8]}"
    mem = mem_mgr.get_memory(sid)
    mem.update_screen_context(screen=screen)
    return TurnExecutionContext(
        session_id=sid,
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB,
        initial_cart=[],
        cart_mutator=None,
        orders_store={},
        memory=mem,
        state={},
    )


def test_structured_ingredient_foundation_distinguishes_core_optional_absent_and_unknown():
    assert len(ALL_ITEMS_BY_ID) == 262

    for iid, item in ALL_ITEMS_BY_ID.items():
        pk = item.get("product_knowledge") or {}
        si = pk.get("structured_ingredients")
        assert isinstance(si, dict), f"Missing structured_ingredients on {iid}"
        assert si["knowledge_basis"] == KNOWLEDGE_BASIS
        assert si["kitchen_verified"] is False
        assert si["absence_guarantee"] is False
        assert si["allergen_safe_guarantee"] is False
        assert si["raw_ingredients"] == pk["common_ingredients"]
        assert si["unknown_ingredients_note"]

    # Definite core paneer items (both named and non-name)
    for iid in (
        "paneer_butter_masala",
        "paneer_masala_dosa",
        "veg_malai_kofta",
        "veg_jaipuri",
        "navarathna_kurma",
        "prasadam_special_curry",
        "stuffed_aloo",
        "nargis_kofta",
        "guwahati_kofta",
        "malai_kofta_jain",
    ):
        si = get_item_structured_ingredients(ALL_ITEMS_BY_ID[iid])
        assert "paneer" in si["core_ingredients"], f"Expected core paneer on {iid}"
        assert "paneer" not in si["optional_or_variable_ingredients"]
        assert "paneer" not in si["explicitly_absent_ingredients"]

    # Optional/variable paneer items (hedged ingredient entry or hedged description)
    for iid in (
        "stuffed_naan",
        "stuffed_kulcha",
        "stuffed_parata",
        "kadai_kofta",
        "kadai_kolhapuri",
        "north_meals_limited",
        "roti_curry",
        "kulcha_curry",
        "naan_curry",
        "mughalai_biriyani",
        "kadai_biriyani",
        "chefs_special_biriyani",
        "shajani_biriyani",
    ):
        si = get_item_structured_ingredients(ALL_ITEMS_BY_ID[iid])
        assert "paneer" in si["optional_or_variable_ingredients"], f"Expected optional/variable paneer on {iid}"
        assert "paneer" not in si["core_ingredients"]

    # Explicitly absent ONLY with reliable explicit evidence (never inferred from omission)
    jain_si = get_item_structured_ingredients(ALL_ITEMS_BY_ID["paneer_butter_masala_jain"])
    assert "onion" in jain_si["explicitly_absent_ingredients"]
    assert "garlic" in jain_si["explicitly_absent_ingredients"]
    assert "paneer" in jain_si["core_ingredients"]

    coffee_si = get_item_structured_ingredients(ALL_ITEMS_BY_ID["black_coffee"])
    assert "milk" in coffee_si["explicitly_absent_ingredients"]
    assert "paneer" not in coffee_si["explicitly_absent_ingredients"]

    sugarless_si = get_item_structured_ingredients(ALL_ITEMS_BY_ID["sugarless_tea"])
    assert "sugar" in sugarless_si["explicitly_absent_ingredients"]

    # Canonical ID mapping: cottage cheese -> paneer, distinct from processed cheese
    assert canonicalize_ingredient_query("cottage cheese") == ["paneer"]
    assert canonicalize_ingredient_query("paneer") == ["paneer"]
    assert canonicalize_ingredient_query("cheese") == ["cheese"]
    assert evaluate_item_ingredient_match(ALL_ITEMS_BY_ID["veg_malai_kofta"], ["cheese"]) is None
    assert evaluate_item_ingredient_match(ALL_ITEMS_BY_ID["cheese_masala_dosa"], ["cheese"]) is not None
    assert evaluate_item_ingredient_match(ALL_ITEMS_BY_ID["cheese_masala_dosa"], ["paneer"]) is None


def test_paneer_browse_finds_names_descriptions_and_ingredients_without_dropping():
    for q in (
        "Show me paneer items",
        "Anything with paneer?",
        "I want something that contains paneer",
        "cottage cheese",
    ):
        ctx = _new_ctx()
        ctx.begin_round()
        res = ctx.execute_tool("browse_or_search_menu", {"query": q, "mode": "browse"})
        assert res["success"] is True
        assert res["resolution_status"] == "browse_selection"
        assert res["read_only"] is True
        assert res["total_matches"] == 55
        assert res["returned_count"] == 55
        assert res["has_more"] is False
        assert res["next_offset"] is None
        assert res["definite_match_count"] == 42
        assert res["optional_or_variable_count"] == 13
        assert res["knowledge_basis"] == KNOWLEDGE_BASIS
        assert res["kitchen_verified"] is False
        assert res["absence_guarantee"] is False

        ids = [it["id"] for it in res["items"]]
        id_set = set(ids)
        # Named item
        assert "paneer_butter_masala" in id_set
        assert "paneer_masala_dosa" in id_set
        # Core ingredient-only items (previously dropped!)
        for core_id in (
            "veg_malai_kofta",
            "veg_jaipuri",
            "navarathna_kurma",
            "prasadam_special_curry",
            "stuffed_aloo",
            "nargis_kofta",
            "guwahati_kofta",
            "malai_kofta_jain",
        ):
            assert core_id in id_set, f"{q!r} missed definite core paneer dish {core_id}"
        # Description-only hedged item & optional/variable recipes (previously dropped!)
        for opt_id in (
            "kadai_kolhapuri",
            "stuffed_naan",
            "north_meals_limited",
            "roti_curry",
            "mughalai_biriyani",
            "chefs_special_biriyani",
        ):
            assert opt_id in id_set, f"{q!r} missed optional/variable paneer dish {opt_id}"

        # Deterministic ranking: all definite matches precede optional/variable matches
        by_id = {it["id"]: it for it in res["items"]}
        assert by_id["paneer_masala_dosa"]["ingredient_match"]["confidence"] == "definite"
        assert by_id["veg_malai_kofta"]["ingredient_match"]["confidence"] == "definite"
        assert by_id["kadai_kolhapuri"]["ingredient_match"]["confidence"] == "optional_or_variable"
        assert by_id["stuffed_naan"]["ingredient_match"]["confidence"] == "optional_or_variable"
        first_opt_idx = next(
            idx for idx, it in enumerate(res["items"])
            if it["ingredient_match"]["confidence"] == "optional_or_variable"
        )
        assert all(
            it["ingredient_match"]["confidence"] == "definite"
            for it in res["items"][:first_opt_idx]
        )
        assert all(
            it["ingredient_match"]["confidence"] == "optional_or_variable"
            for it in res["items"][first_opt_idx:]
        )

        # UI browse_selection options match count without 35-item truncation
        opts = res["browse_selection"]["options"]
        assert len(opts) == 55


def test_paneer_section_and_cross_menu_scoping_and_availability_rules():
    # 1. Scoped in dose_special -> 2 paneer dosas
    ctx_dosa = _new_ctx()
    ctx_dosa.begin_round()
    res_dosa = ctx_dosa.execute_tool(
        "browse_or_search_menu",
        {"query": "Show paneer dishes in dosa", "section_id": "dose_special", "mode": "browse"},
    )
    assert [it["id"] for it in res_dosa["items"]] == ["paneer_plain_dosa", "paneer_masala_dosa"]

    # Also works across menu without explicit section_id
    ctx_dosa_cross = _new_ctx()
    ctx_dosa_cross.begin_round()
    res_dosa_cross = ctx_dosa_cross.execute_tool(
        "browse_or_search_menu",
        {"query": "Show paneer dishes in dosa", "mode": "browse"},
    )
    assert [it["id"] for it in res_dosa_cross["items"]] == ["paneer_plain_dosa", "paneer_masala_dosa"]

    # 2. Scoped in indian_curries -> 10 named + 3 core ingredient curries = 13
    ctx_curries = _new_ctx()
    ctx_curries.begin_round()
    res_curries = ctx_curries.execute_tool(
        "browse_or_search_menu",
        {"query": "paneer", "section_id": "indian_curries", "mode": "browse"},
    )
    curry_ids = {it["id"] for it in res_curries["items"]}
    assert res_curries["total_matches"] == 13
    assert {"veg_jaipuri", "navarathna_kurma", "prasadam_special_curry"}.issubset(curry_ids)

    # 3. Scoped in north_indian_rice_items -> 3 definite named + 4 optional/variable biriyanis
    ctx_rice = _new_ctx()
    ctx_rice.begin_round()
    res_rice = ctx_rice.execute_tool(
        "browse_or_search_menu",
        {"query": "paneer", "section_id": "north_indian_rice_items", "mode": "browse"},
    )
    assert res_rice["total_matches"] == 7
    assert res_rice["definite_match_count"] == 3
    assert res_rice["optional_or_variable_count"] == 4
    assert res_rice["items"][0]["ingredient_match"]["confidence"] == "definite"
    assert res_rice["items"][-1]["ingredient_match"]["confidence"] == "optional_or_variable"

    # 4. Scoped in section with zero paneer items -> honest not_found
    ctx_empty = _new_ctx()
    ctx_empty.begin_round()
    res_empty = ctx_empty.execute_tool(
        "browse_or_search_menu",
        {"query": "paneer", "section_id": "south_indian_breakfast", "mode": "browse"},
    )
    assert res_empty["resolution_status"] == "not_found"
    assert res_empty["items"] == []

    # 5. Unavailable / requires_review items ('paneer_gucchi', 'kadai_masala_jain') gated safely
    ctx_unavail = _new_ctx()
    ctx_unavail.begin_round()
    res_all = ctx_unavail.execute_tool(
        "browse_or_search_menu",
        {"query": "paneer", "mode": "browse", "include_unavailable": True},
    )
    all_ids = {it["id"] for it in res_all["items"]}
    assert res_all["total_matches"] == 57
    assert {"paneer_gucchi", "kadai_masala_jain"}.issubset(all_ids)


def test_pagination_limits_and_false_positive_prevention():
    # Explicit pagination reconstructs full 55 paneer items cleanly
    p1 = _new_ctx()
    p1.begin_round()
    r1 = p1.execute_tool("browse_or_search_menu", {"query": "paneer", "mode": "browse", "limit": 20, "offset": 0})
    assert r1["total_matches"] == 55
    assert r1["returned_count"] == 20
    assert r1["has_more"] is True
    assert r1["next_offset"] == 20
    assert len(r1["browse_selection"]["options"]) == 20

    p2 = _new_ctx()
    p2.begin_round()
    r2 = p2.execute_tool("browse_or_search_menu", {"query": "paneer", "mode": "browse", "limit": 20, "offset": 20})
    assert r2["total_matches"] == 55
    assert r2["returned_count"] == 20
    assert r2["has_more"] is True
    assert r2["next_offset"] == 40

    p3 = _new_ctx()
    p3.begin_round()
    r3 = p3.execute_tool("browse_or_search_menu", {"query": "paneer", "mode": "browse", "limit": 20, "offset": 40})
    assert r3["total_matches"] == 55
    assert r3["returned_count"] == 15
    assert r3["has_more"] is False
    assert r3["next_offset"] is None

    combined_ids = [it["id"] for r in (r1, r2, r3) for it in r["items"]]
    assert len(combined_ids) == 55
    assert len(set(combined_ids)) == 55

    # Broad ingredient (>60 items): ghee reports accurate has_more and next_offset
    ghee_ctx = _new_ctx()
    ghee_ctx.begin_round()
    r_ghee = ghee_ctx.execute_tool("browse_or_search_menu", {"query": "ghee", "mode": "browse"})
    assert r_ghee["total_matches"] > 60
    assert r_ghee["returned_count"] == 60
    assert r_ghee["has_more"] is True
    assert r_ghee["next_offset"] == 60

    # 'butter' must NOT fuzzy-match 'batter' (e.g. Maddur Vada / Paneer Manchurian)
    butter_ctx = _new_ctx()
    butter_ctx.begin_round()
    r_butter = butter_ctx.execute_tool("browse_or_search_menu", {"query": "butter", "mode": "browse"})
    butter_ids = {it["id"] for it in r_butter["items"]}
    assert "butter_naan" in butter_ids
    assert "maddur_vada_1" not in butter_ids
    assert "paneer_manchurian_gravy" not in butter_ids

    # 'cheese' returns cheese items only (not cottage cheese / paneer)
    cheese_ctx = _new_ctx()
    cheese_ctx.begin_round()
    r_cheese = cheese_ctx.execute_tool("browse_or_search_menu", {"query": "cheese", "mode": "browse"})
    assert {it["id"] for it in r_cheese["items"]} == {"cheese_plain_dosa", "cheese_masala_dosa", "french_onion_soup"}


def test_existing_dish_and_category_browsing_behavior_preserved():
    # Compound dish browse stays focused without dragging fritters into Fried Rice
    ctx_fr = _new_ctx()
    ctx_fr.begin_round()
    r_fr = ctx_fr.execute_tool("browse_or_search_menu", {"query": "Fried Rice", "mode": "browse"})
    assert r_fr["total_matches"] == 7
    assert "maddur_vada_1" not in {it["id"] for it in r_fr["items"]}

    ctx_md = _new_ctx()
    ctx_md.begin_round()
    r_md = ctx_md.execute_tool("browse_or_search_menu", {"query": "masala dosa", "mode": "browse"})
    assert r_md["total_matches"] == 7

    ctx_cof = _new_ctx()
    ctx_cof.begin_round()
    r_cof = ctx_cof.execute_tool(
        "browse_or_search_menu",
        {"query": "coffee", "category_id": "beverages_and_sweets", "mode": "browse"},
    )
    assert {it["id"] for it in r_cof["items"]} == {"jaggery_coffee", "black_coffee"}


def test_end_to_end_message_paneer_browse_remains_readonly(monkeypatch):
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    sid = client.post("/session/start").json()["session_id"]
    scripted = [
        {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "",
            "tool_calls": [
                {
                    "id": "p_1",
                    "name": "browse_or_search_menu",
                    "arguments": {"query": "paneer", "mode": "browse"},
                }
            ],
            "provider_opaque": {},
            "finish_reason": "tool_calls",
            "error": None,
        }
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=scripted):
        res = client.post(
            "/message",
            json={"message": "Anything with paneer?", "session_id": sid, "screen": "categories"},
        ).json()

    assert res["screen"] == "clarification"
    assert res["data"]["cart_count"] == 0
    assert res["data"]["cart"] == []
    clar = res["data"]["clarification"]
    assert clar["display_mode"] == "browse_selection"
    assert clar["read_only"] is True
    assert clar["total_matches"] == 55
    assert clar["definite_match_count"] == 42
    assert clar["optional_or_variable_count"] == 13
    assert len(clar["options"]) == 55
    assert "vary by preparation" in res["message"].lower()


def test_phase2_natural_language_condition_parsing():
    import json
    from ingredient_conditions import parse_ingredient_conditions

    c1 = parse_ingredient_conditions("Show me dishes with paneer.")
    assert c1.required_ingredients == ("paneer",)
    assert c1.excluded_ingredients == ()

    c2 = parse_ingredient_conditions("What contains spinach?")
    assert c2.required_ingredients == ("spinach",)

    c3 = parse_ingredient_conditions("I want something with cheese.")
    assert c3.required_ingredients == ("cheese",)

    c4 = parse_ingredient_conditions("Find items that have butter.")
    assert c4.required_ingredients == ("butter",)

    c5 = parse_ingredient_conditions("Show paneer dishes in curries.")
    assert c5.required_ingredients == ("paneer",)
    assert "curries" in c5.extra_tokens

    e1 = parse_ingredient_conditions("Show me food without onion.")
    assert e1.excluded_ingredients == ("onion",)

    e2 = parse_ingredient_conditions("Anything without garlic?")
    assert e2.excluded_ingredients == ("garlic",)

    e3 = parse_ingredient_conditions("No paneer, please.")
    assert e3.excluded_ingredients == ("paneer",)

    e4 = parse_ingredient_conditions("Show dishes that don't contain milk.")
    assert e4.excluded_ingredients == ("milk",)

    e5 = parse_ingredient_conditions("Are there any dishes without onion or garlic?")
    assert e5.excluded_ingredients == ("onion", "garlic")

    m1 = parse_ingredient_conditions("Show me dishes with paneer but without onion.")
    assert m1.required_ingredients == ("paneer",)
    assert m1.excluded_ingredients == ("onion",)

    m2 = parse_ingredient_conditions("Find items with spinach and no garlic.")
    assert m2.required_ingredients == ("spinach",)
    assert m2.excluded_ingredients == ("garlic",)

    m3 = parse_ingredient_conditions("I want something with cheese, but not butter.")
    assert m3.required_ingredients == ("cheese",)
    assert m3.excluded_ingredients == ("butter",)

    d1 = parse_ingredient_conditions("Only dishes that definitely contain paneer.")
    assert d1.required_ingredients == ("paneer",)
    assert d1.require_definite is True
    assert d1.allow_optional is False

    o1 = parse_ingredient_conditions("Show dishes where paneer is optional.")
    assert o1.required_ingredients == ("paneer",)
    assert o1.optional_only is True

    u1 = parse_ingredient_conditions("Show me dishes with truffle.")
    assert u1.required_ingredients == ()
    assert "truffle" in u1.unknown_required_terms

    u2 = parse_ingredient_conditions("Anything without truffle?")
    assert u2.excluded_ingredients == ()
    assert "truffle" in u2.unknown_excluded_terms


def test_phase2_tool_execution_combined_constraints_and_single_dish_checks():
    # Combined include + exclude
    ctx = _new_ctx()
    ctx.begin_round()
    res = ctx.execute_tool(
        "browse_or_search_menu",
        {"query": "Show me dishes with paneer but without onion.", "mode": "browse"},
    )
    assert res["resolution_status"] == "browse_selection"
    assert res["total_matches"] == 5
    assert all("paneer_palak_jain" == i["id"] or "jain" in i["id"] for i in res["items"])
    assert res["items"][0]["ingredient_match"]["badge_type"] == "contains"

    # Spinach + no garlic
    ctx_sg = _new_ctx()
    ctx_sg.begin_round()
    res_sg = ctx_sg.execute_tool(
        "browse_or_search_menu",
        {"query": "Find items with spinach and no garlic.", "mode": "browse"},
    )
    assert {i["id"] for i in res_sg["items"]} == {"paneer_palak_jain", "dal_palak_jain"}

    # Contradiction: cheese without butter -> confirmed_absent
    ctx_contra = _new_ctx()
    ctx_contra.begin_round()
    res_contra = ctx_contra.execute_tool(
        "browse_or_search_menu",
        {"query": "I want something with cheese, but not butter.", "mode": "browse"},
    )
    assert res_contra["resolution_status"] == "confirmed_absent"
    assert res_contra["items"] == []

    # Definite vs optional paneer
    ctx_def = _new_ctx()
    ctx_def.begin_round()
    r_def = ctx_def.execute_tool(
        "browse_or_search_menu",
        {"query": "Only dishes that definitely contain paneer.", "mode": "browse"},
    )
    assert r_def["total_matches"] == 42
    assert all(i["ingredient_match"]["badge_type"] == "contains" for i in r_def["items"])

    ctx_opt = _new_ctx()
    ctx_opt.begin_round()
    r_opt = ctx_opt.execute_tool(
        "browse_or_search_menu",
        {"query": "Show dishes where paneer is optional.", "mode": "browse"},
    )
    assert r_opt["total_matches"] == 13
    assert all(i["ingredient_match"]["badge_type"] == "optional_or_variable" for i in r_opt["items"])

    # Milk exclusion -> explicit absence on black_coffee / black_tea / lemon_tea
    ctx_milk = _new_ctx()
    ctx_milk.begin_round()
    r_milk = ctx_milk.execute_tool(
        "browse_or_search_menu",
        {"query": "Show dishes that don't contain milk.", "mode": "browse"},
    )
    assert {i["id"] for i in r_milk["items"]} == {"black_coffee", "black_tea", "lemon_tea"}
    assert all(i["ingredient_match"]["badge_type"] == "explicitly_absent" for i in r_milk["items"])

    # Unknown ingredient & unknown exclusion
    ctx_u1 = _new_ctx()
    ctx_u1.begin_round()
    assert ctx_u1.execute_tool("browse_or_search_menu", {"query": "Show me dishes with truffle.", "mode": "browse"})["resolution_status"] == "not_found"

    ctx_u2 = _new_ctx()
    ctx_u2.begin_round()
    assert ctx_u2.execute_tool("browse_or_search_menu", {"query": "Anything without truffle?", "mode": "browse"})["resolution_status"] == "unverified_attribute"

    # Single-dish ingredient checks across all 4 states + focused item fallback
    ctx_det = _new_ctx(screen="product")
    ctx_det.memory.selected_item_id = "paneer_butter_masala"
    ctx_det.begin_round()
    det_contains = ctx_det.execute_tool("get_item_details", {"ingredient_query": "paneer"})
    assert det_contains["item"]["ingredient_check"]["badge_type"] == "contains"

    det_opt = ctx_det.execute_tool("get_item_details", {"item_id": "kadai_kolhapuri", "ingredient_query": "paneer"})
    assert det_opt["item"]["ingredient_check"]["badge_type"] == "optional_or_variable"

    det_abs = ctx_det.execute_tool("get_item_details", {"item_id": "paneer_palak_jain", "ingredient_query": "onion"})
    assert det_abs["item"]["ingredient_check"]["badge_type"] == "explicitly_absent"

    det_unk = ctx_det.execute_tool("get_item_details", {"item_id": "cheese_masala_dosa", "ingredient_query": "truffle"})
    assert det_unk["item"]["ingredient_check"]["badge_type"] == "unknown"


def test_phase2_api_e2e_english_and_kannada_plus_existing_cart_flows(monkeypatch):
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    sid = client.post("/session/start").json()["session_id"]

    # 1. English combined include + exclude (Round 1 tool + Round 2 honest exclusion verbalization)
    script_1 = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "e2e_1", "name": "browse_or_search_menu",
                "arguments": {"mode": "browse", "include_ingredients": ["paneer"], "exclude_ingredients": ["onion"]},
            }],
        },
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "Here are 5 paneer dishes listed without onion in our Jain catalogue, including Paneer Palak (Jain) and Paneer Butter Masala (Jain). Please confirm with counter staff for allergies.",
            "tool_calls": [], "provider_opaque": {}, "finish_reason": "stop", "error": None,
        },
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_1):
        r1 = client.post("/message", json={"message": "Show me dishes with paneer but without onion.", "session_id": sid, "screen": "categories"}).json()
    assert r1["screen"] == "clarification"
    assert r1["data"]["cart"] == []
    assert r1["data"]["clarification"]["total_matches"] == 5
    first_opt = r1["data"]["clarification"]["options"][0]
    assert first_opt["ingredient_match"]["badge_type"] == "contains"
    assert "onion" in first_opt["ingredient_match"]["verified_absent_ingredients"]

    # 2. English exclusion: don't contain milk
    script_2 = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "e2e_2", "name": "browse_or_search_menu",
                "arguments": {"mode": "browse", "exclude_ingredients": ["milk"]},
            }],
        },
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "Black Coffee, Black Tea, and Lemon Tea are listed without milk in our menu records; please check with counter staff for strict allergies.",
            "tool_calls": [], "provider_opaque": {}, "finish_reason": "stop", "error": None,
        },
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_2):
        r2 = client.post("/message", json={"message": "Show dishes that don't contain milk.", "session_id": sid, "screen": "categories"}).json()
    assert r2["data"]["cart"] == []
    assert r2["data"]["clarification"]["explicitly_absent_count"] == 3
    assert r2["data"]["clarification"]["options"][0]["ingredient_match"]["badge_type"] == "explicitly_absent"

    # 3. English single-dish ingredient check
    client.post("/screen", json={"screen": "product", "item_id": "cheese_masala_dosa", "session_id": sid})
    script_3 = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "e2e_3", "name": "get_item_details",
                "arguments": {"item_id": "cheese_masala_dosa", "ingredient_query": "cheese"},
            }],
        },
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "Cheese Masala Dosa contains cheese in its standard recipe reference (not kitchen-verified for allergies).",
            "tool_calls": [], "provider_opaque": {}, "finish_reason": "stop", "error": None,
        },
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_3):
        r3 = client.post("/message", json={"message": "Does this dish contain cheese?", "session_id": sid, "screen": "product"}).json()
    assert r3["data"]["cart"] == []
    assert r3["data"]["ingredient_check"]["badge_type"] == "contains"
    assert r3["data"]["ingredient_check"]["kitchen_verified"] is False

    # 4. Kannada ingredient query (LLM semantic resolution -> deterministic canonical filter)
    script_kn = [{
        "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
        "provider_opaque": {}, "finish_reason": "tool_calls",
        "tool_calls": [{
            "id": "e2e_kn_1", "name": "browse_or_search_menu",
            "arguments": {"mode": "browse", "include_ingredients": ["paneer"]},
        }],
    }]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_kn):
        r_kn = client.post(
            "/message",
            json={"message": "ಪನೀರ್ ಇರುವ ಖಾದ್ಯಗಳು ತೋರಿಸಿ", "session_id": sid, "screen": "categories", "language_preference": "kn"},
        ).json()
    assert r_kn["data"]["cart"] == []
    assert r_kn["data"]["clarification"]["total_matches"] == 55
    assert r_kn["data"]["clarification"]["options"][0]["ingredient_match"]["badge_type"] == "contains"

    # 5. Kannada without-onion exclusion
    script_kn_excl = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "e2e_kn_2", "name": "browse_or_search_menu",
                "arguments": {"mode": "browse", "exclude_ingredients": ["onion"]},
            }],
        },
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": "ನಮ್ಮ ಜೈನ್ ವಿಭಾಗದಲ್ಲಿ ಈರುಳ್ಳಿ ಇಲ್ಲದ ಖಾದ್ಯಗಳು ಲಭ್ಯವಿವೆ; ಅಲರ್ಜಿಗಾಗಿ ದಯವಿಟ್ಟು ಕೌಂಟರ್ ಸಿಬ್ಬಂದಿಯೊಂದಿಗೆ ಖಚಿತಪಡಿಸಿ.",
            "tool_calls": [], "provider_opaque": {}, "finish_reason": "stop", "error": None,
        },
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_kn_excl):
        r_kn_excl = client.post(
            "/message",
            json={"message": "ಈರುಳ್ಳಿ ಇಲ್ಲದ ಆಹಾರ ತೋರಿಸಿ", "session_id": sid, "screen": "categories", "language_preference": "kn"},
        ).json()
    assert r_kn_excl["data"]["cart"] == []
    assert r_kn_excl["data"]["clarification"]["explicitly_absent_count"] == 10

    # 6. Normal category browse ('Show me Meals') preserves navigation cleanly without ingredient badges
    script_meals = [{
        "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
        "provider_opaque": {}, "finish_reason": "tool_calls",
        "tool_calls": [{
            "id": "e2e_meals_1", "name": "browse_or_search_menu",
            "arguments": {"mode": "browse", "query": "", "section_id": "meals"},
        }],
    }]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_meals):
        r_meals = client.post("/message", json={"message": "Show me Meals.", "session_id": sid, "screen": "categories"}).json()
    assert r_meals["screen"] == "menu_items"
    assert r_meals["data"].get("section_id") == "meals"
    assert r_meals["data"].get("ingredient_check") is None

    # 7. Normal price enquiry preserves authoritative catalogue price
    grm_price = int(ALL_ITEMS_BY_ID["ghee_roast_masala_dosa"]["price"])
    script_price = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{
                "id": "e2e_price_1", "name": "get_item_details",
                "arguments": {"item_id": "ghee_roast_masala_dosa"},
            }],
        },
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b",
            "content": f"Ghee Roast Masala Dosa costs ₹{grm_price}.",
            "tool_calls": [], "provider_opaque": {}, "finish_reason": "stop", "error": None,
        },
    ]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_price):
        r_price = client.post("/message", json={"message": "What is the price of Ghee Roast Masala Dosa?", "session_id": sid, "screen": "categories"}).json()
    assert str(grm_price) in r_price["message"]

    # 8. Regression preservation: normal add-to-cart still mutates cart cleanly at authoritative backend price
    script_order = [{
        "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
        "provider_opaque": {}, "finish_reason": "tool_calls",
        "tool_calls": [{
            "id": "e2e_ord_1", "name": "find_and_order_items",
            "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]},
        }],
    }]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=script_order):
        r_ord = client.post("/message", json={"message": "Add one Black Coffee.", "session_id": sid, "screen": "categories"}).json()
    assert r_ord["data"]["cart_count"] == 1
    assert r_ord["data"]["cart"][0]["id"] == "black_coffee"
    assert r_ord["data"]["cart"][0]["price"] == ALL_ITEMS_BY_ID["black_coffee"]["price"]
    assert r_ord["data"]["cart_total"] == ALL_ITEMS_BY_ID["black_coffee"]["price"]


def test_dairy_free_and_anything_but_negation_and_confirmed_absent_reply():
    """Verifies dairy-free expansion, 'anything but' negation, butter!=ghee, confirmed_absent reply, and R2 truncation."""
    import json
    from ingredient_conditions import parse_ingredient_conditions
    from conversation_memory import SessionConversationMemory
    from cashier_tools import TurnExecutionContext
    from ai_prompts import format_verified_outcome_summary

    dairy_cond = parse_ingredient_conditions(exclude_ingredients=["dairy-free"])
    assert set(["milk", "butter", "ghee", "paneer", "curd", "cream", "cheese"]).issubset(
        set(dairy_cond.excluded_ingredients)
    )

    neg_cond = parse_ingredient_conditions(query="anything but cheese")
    assert "cheese" in neg_cond.excluded_ingredients

    mem = SessionConversationMemory("t-ing-c3")
    ctx = TurnExecutionContext(
        session_id="t-ing-c3",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB,
        initial_cart=[],
        cart_mutator=None,
        orders_store=None,
        memory=mem,
        state={},
    )
    res_dairy = ctx.execute_tool("browse_or_search_menu", {"exclude_ingredients": ["dairy"]})
    assert res_dairy["evidence_summary"]["confirmed_excluded_count"] == 192
    assert res_dairy["evidence_summary"]["unknown_count"] == 64

    mem2 = SessionConversationMemory("t-abs-c3")
    ctx2 = TurnExecutionContext(
        session_id="t-abs-c3",
        all_items=ALL_ITEMS_BY_ID,
        menu_structure=MENU_STRUCTURE,
        section_items_db=SECTION_ITEMS_DB,
        initial_cart=[],
        cart_mutator=None,
        orders_store=None,
        memory=mem2,
        state={},
    )
    res_abs = ctx2.execute_tool(
        "browse_or_search_menu",
        {"include_ingredients": ["paneer"], "query": "Paneer Dosa", "exclude_ingredients": ["onion"]},
    )
    assert res_abs["resolution_status"] == "confirmed_absent"
    msg_en = format_verified_outcome_summary(ctx2, prefer_kn=False)
    assert "Paneer" in msg_en and "onion" in msg_en and "counter staff" in msg_en

    # Round-2 browse items truncation keeps tool JSON compact (prevents 18s Round-2 stalls)
    mem3 = SessionConversationMemory("t-trunc-c3")
    script_meals = [
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{"id": "tr_1", "name": "browse_or_search_menu", "arguments": {"query": "", "mode": "browse"}}],
        },
        {
            "ok": True, "provider": "lm_studio", "model": "qwen3.5-4b", "content": "", "error": None,
            "provider_opaque": {}, "finish_reason": "tool_calls",
            "tool_calls": [{"id": "tr_2", "name": "navigate_kiosk", "arguments": {"target_screen": "menu_items", "section_id": "meals"}}],
        },
    ]
    captured_r2_msgs = []
    def _cap_gen(*args, **kwargs):
        captured_r2_msgs.append(kwargs.get("messages"))
        return script_meals[len(captured_r2_msgs) - 1]
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=_cap_gen):
        r_m = client.post("/message", json={"message": "What meals do you have?", "session_id": f"trunc-{uuid.uuid4()}", "screen": "categories"}).json()
    assert r_m["screen"] == "menu_items"
    tool_msgs = [m for m in captured_r2_msgs[1] if m.get("role") == "tool"]
    assert tool_msgs
    assert len(json.loads(tool_msgs[0]["content"]).get("items", [])) <= 6
