"""
PostgreSQL Integration & Parity Tests for Menu Catalogue & Structured Ingredient Filtering.

Runs strictly against the isolated `prasadam_kiosk_test` database resolved by `resolve_postgres_dsn()`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import api  # noqa: E402
from behavior_events_store import resolve_postgres_dsn  # noqa: E402
from ingredient_conditions import (  # noqa: E402
    IngredientFilterConditions,
    evaluate_pool_with_ingredient_conditions,
    parse_ingredient_conditions,
)
from ingredient_knowledge import CANONICAL_INGREDIENT_IDS  # noqa: E402
from menu_data import ALL_ITEMS_BY_ID, MENU_STRUCTURE, SECTION_ITEMS_DB, build_catalogue_metadata  # noqa: E402
from menu_postgres_store import MenuPostgresStore  # noqa: E402


def _section_meta_lookup() -> dict:
    meta = {}
    for grp in MENU_STRUCTURE:
        for sec in grp.get("sections") or ():
            meta[sec["id"]] = {
                "category_id": grp["id"],
                "canonical_name": sec["canonical_name"],
                "kannada_name": sec.get("kannada_name") or "",
            }
    return meta


def _menu_order_lookup() -> dict:
    order = {}
    idx = 0
    for items in SECTION_ITEMS_DB.values():
        for it in items:
            order[it["id"]] = idx
            idx += 1
    return order


@pytest.fixture(scope="module")
def pg_menu_store():
    dsn = resolve_postgres_dsn()
    if "prasadam_kiosk_test" not in dsn and "test" not in dsn:
        pytest.fail(f"Refusing to run PostgreSQL ingredient tests on non-test DSN: {dsn}")
    store = MenuPostgresStore(dsn=dsn)
    summary = store.sync_catalogue()
    assert summary["ok"] is True
    return store


def test_01_full_catalogue_persistence_and_retrieval(pg_menu_store: MenuPostgresStore):
    loaded = pg_menu_store.load_catalogue()
    assert len(loaded["sections"]) == 19
    assert len(loaded["items_by_id"]) == len(ALL_ITEMS_BY_ID) == 262

    item = pg_menu_store.get_item("paneer_butter_masala")
    assert item is not None
    assert item["price"] == ALL_ITEMS_BY_ID["paneer_butter_masala"]["price"]
    structured = (item.get("product_knowledge") or {}).get("structured_ingredients") or {}
    assert "paneer" in (structured.get("core_ingredients") or [])
    assert structured.get("kitchen_verified") is False


def test_02_idempotent_repeated_sync_and_migrations(pg_menu_store: MenuPostgresStore):
    first = pg_menu_store.sync_catalogue()
    second = pg_menu_store.sync_catalogue()
    assert first["sections"] == second["sections"] == 19
    assert first["items"] == second["items"] == len(ALL_ITEMS_BY_ID)
    assert first["ingredient_links"] == second["ingredient_links"]

    with psycopg.connect(pg_menu_store.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version FROM schema_migrations ORDER BY version")
            versions = [r[0] for r in cur.fetchall()]
    assert 1 in versions and 2 in versions


def test_03_paneer_canonicalization_and_cheese_isolation(pg_menu_store: MenuPostgresStore):
    cottage_cond = parse_ingredient_conditions("Show dishes with cottage cheese")
    assert cottage_cond.required_ingredients == ("paneer",)
    cottage_res = pg_menu_store.query_items_by_ingredient_conditions(cottage_cond)

    paneer_cond = parse_ingredient_conditions("Show me dishes with paneer.")
    paneer_res = pg_menu_store.query_items_by_ingredient_conditions(paneer_cond)
    assert [i["id"] for i in cottage_res["confirmed_matches"]] == [i["id"] for i in paneer_res["confirmed_matches"]]
    assert paneer_res["total_matches"] == 55

    cheese_cond = parse_ingredient_conditions("I want something with cheese.")
    cheese_res = pg_menu_store.query_items_by_ingredient_conditions(cheese_cond)
    cheese_ids = {i["id"] for i in cheese_res["confirmed_matches"]}
    assert cheese_ids == {"cheese_masala_dosa", "cheese_plain_dosa", "french_onion_soup"}
    assert "paneer_butter_masala" not in cheese_ids


def test_04_butter_vs_batter_prevention(pg_menu_store: MenuPostgresStore):
    cond = parse_ingredient_conditions("Find items that have butter.")
    res = pg_menu_store.query_items_by_ingredient_conditions(cond)
    ids = {i["id"] for i in res["confirmed_matches"]}
    assert "paneer_butter_masala" in ids
    assert "plain_dose" not in ids
    assert "neer_dose" not in ids


def test_05_exclude_and_conservative_uncertainty(pg_menu_store: MenuPostgresStore):
    milk_free_cond = parse_ingredient_conditions("Show dishes that don't contain milk.")
    milk_res = pg_menu_store.query_items_by_ingredient_conditions(milk_free_cond)
    milk_ids = {i["id"] for i in milk_res["confirmed_matches"]}
    assert {"lemon_tea", "black_tea", "black_coffee"}.issubset(milk_ids)
    assert "filter_coffee" not in milk_ids

    no_paneer_cond = parse_ingredient_conditions("No paneer, please.")
    no_paneer_res = pg_menu_store.query_items_by_ingredient_conditions(no_paneer_cond)
    assert no_paneer_res["confirmed_matches"] == []
    assert len(no_paneer_res["unknown_candidates"]) > 0
    assert no_paneer_res["absence_proven"] is False


def test_06_combined_include_exclude_queries(pg_menu_store: MenuPostgresStore):
    cond = parse_ingredient_conditions("Show me dishes with paneer but without onion.")
    res = pg_menu_store.query_items_by_ingredient_conditions(cond)
    ids = {i["id"] for i in res["confirmed_matches"]}
    assert "paneer_palak_jain" in ids
    assert "paneer_butter_masala_jain" in ids
    assert "paneer_butter_masala" not in ids

    spinach_no_garlic = parse_ingredient_conditions("Find items with spinach and no garlic.")
    sg_res = pg_menu_store.query_items_by_ingredient_conditions(spinach_no_garlic)
    sg_ids = {i["id"] for i in sg_res["confirmed_matches"]}
    assert sg_ids == {"paneer_palak_jain", "dal_palak_jain"}

    contradiction = parse_ingredient_conditions("I want something with cheese, but not butter.")
    c_res = pg_menu_store.query_items_by_ingredient_conditions(contradiction)
    assert c_res["confirmed_matches"] == []
    assert c_res["absence_proven"] is True


def test_07_definite_vs_optional_recipe_queries(pg_menu_store: MenuPostgresStore):
    def_cond = parse_ingredient_conditions("Only dishes that definitely contain paneer.")
    opt_cond = parse_ingredient_conditions("Show dishes where paneer is optional.")

    def_res = pg_menu_store.query_items_by_ingredient_conditions(def_cond)
    opt_res = pg_menu_store.query_items_by_ingredient_conditions(opt_cond)

    def_ids = {i["id"] for i in def_res["confirmed_matches"]}
    opt_ids = {i["id"] for i in opt_res["confirmed_matches"]}
    assert len(def_ids) == 42
    assert len(opt_ids) == 13
    assert def_ids.isdisjoint(opt_ids)
    assert all(def_res["match_meta_by_id"][iid]["badge_type"] == "contains" for iid in def_ids)
    assert all(opt_res["match_meta_by_id"][iid]["badge_type"] == "optional_or_variable" for iid in opt_ids)


def test_08_unknown_ingredient_and_explicit_absence_rows(pg_menu_store: MenuPostgresStore):
    truffle_res = pg_menu_store.query_items_by_ingredient_conditions(
        parse_ingredient_conditions("Show me dishes with truffle.")
    )
    assert truffle_res["confirmed_matches"] == []

    no_truffle_res = pg_menu_store.query_items_by_ingredient_conditions(
        parse_ingredient_conditions("Anything without truffle?")
    )
    assert no_truffle_res["confirmed_matches"] == []
    assert no_truffle_res["absence_proven"] is False

    with psycopg.connect(pg_menu_store.dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT presence_status FROM menu_item_ingredients
                WHERE item_id = 'paneer_palak_jain' AND canonical_ingredient_id IN ('onion', 'garlic')
                ORDER BY canonical_ingredient_id
                """
            )
            statuses = [r[0] for r in cur.fetchall()]
            assert statuses == ["explicitly_absent", "explicitly_absent"]

            cur.execute(
                """
                SELECT presence_status FROM menu_item_ingredients
                WHERE item_id = 'black_coffee' AND canonical_ingredient_id = 'milk'
                """
            )
            milk_row = cur.fetchone()
            assert milk_row is not None and milk_row[0] == "explicitly_absent"


def test_09_section_category_scoping_and_availability_filtering(pg_menu_store: MenuPostgresStore):
    curries_cond = parse_ingredient_conditions("Show paneer dishes in curries.")
    curries_res = pg_menu_store.query_items_by_ingredient_conditions(curries_cond)
    assert curries_res["total_matches"] == 25
    assert any(i["section_id"] == "indian_curries" for i in curries_res["confirmed_matches"])

    sec_cond = IngredientFilterConditions(required_ingredients=("paneer",), section_id="indian_curries")
    sec_res = pg_menu_store.query_items_by_ingredient_conditions(sec_cond)
    assert sec_res["total_matches"] > 0
    assert all(i["section_id"] == "indian_curries" for i in sec_res["confirmed_matches"])

    cat_cond = IngredientFilterConditions(required_ingredients=("paneer",), category_id="curries_and_main_course")
    cat_res = pg_menu_store.query_items_by_ingredient_conditions(cat_cond)
    assert len(cat_res["confirmed_matches"]) > 25
    valid_secs = {
        "chinese_main_course", "dal_items", "kadai", "kofta", "north_indian_jain_items", "indian_curries"
    }
    assert all(i["section_id"] in valid_secs for i in cat_res["confirmed_matches"])

    all_paneer_avail = pg_menu_store.query_items_by_ingredient_conditions(
        IngredientFilterConditions(required_ingredients=("paneer",)),
        include_unavailable=False,
    )
    all_paneer_incl = pg_menu_store.query_items_by_ingredient_conditions(
        IngredientFilterConditions(required_ingredients=("paneer",)),
        include_unavailable=True,
    )
    assert all(i.get("available") is not False and i.get("requires_review") is not True for i in all_paneer_avail["confirmed_matches"])
    assert all_paneer_incl["total_matches"] >= all_paneer_avail["total_matches"]


def test_10_pagination_parity_with_in_memory_and_api_read_only(pg_menu_store: MenuPostgresStore):
    cond = parse_ingredient_conditions("Show me dishes with paneer.")
    page1 = pg_menu_store.query_items_by_ingredient_conditions(cond, offset=0, limit=20)
    page2 = pg_menu_store.query_items_by_ingredient_conditions(cond, offset=20, limit=20)
    page3 = pg_menu_store.query_items_by_ingredient_conditions(cond, offset=40, limit=20)

    assert page1["total_matches"] == 55
    assert page1["has_more"] is True and page1["next_offset"] == 20
    assert page2["has_more"] is True and page2["next_offset"] == 40
    assert page3["has_more"] is False and page3["next_offset"] is None

    combined_ids = [i["id"] for i in page1["items"] + page2["items"] + page3["items"]]
    assert len(combined_ids) == 55
    assert len(set(combined_ids)) == 55

    # Full parity check against in-memory evaluator across diverse queries (in canonical MENU_STRUCTURE order)
    flat_pool = [
        it
        for grp in MENU_STRUCTURE
        for sec in grp.get("sections") or ()
        for it in SECTION_ITEMS_DB.get(sec["id"], ())
    ]
    sec_meta = _section_meta_lookup()
    order_map = _menu_order_lookup()
    for q in (
        "Show me dishes with paneer.",
        "What contains spinach?",
        "Show me dishes with paneer but without onion.",
        "Only dishes that definitely contain paneer.",
        "Show dishes where paneer is optional.",
        "Show dishes that don't contain milk.",
        "Anything without onion or garlic?",
    ):
        c = parse_ingredient_conditions(q)
        db_eval = pg_menu_store.query_items_by_ingredient_conditions(c)
        mem_eval = evaluate_pool_with_ingredient_conditions(
            flat_pool,
            c,
            section_meta=sec_meta,
            menu_order_map=order_map,
        )
        assert [i["id"] for i in db_eval["confirmed_matches"]] == [i["id"] for i in mem_eval["confirmed_matches"]]
        assert [i["id"] for i in db_eval["unknown_candidates"]] == [i["id"] for i in mem_eval["unknown_candidates"]]
        assert db_eval["absence_proven"] == mem_eval["absence_proven"]
        assert db_eval["definite_count"] == mem_eval["definite_count"]
        assert db_eval["optional_or_variable_count"] == mem_eval["optional_or_variable_count"]

    client = TestClient(api.app)
    status_resp = client.get("/menu/postgres-status?sync=true")
    assert status_resp.status_code == 200
    assert status_resp.json()["menu_postgres"]["counts"]["items"] == 262

    item_resp = client.get("/menu/items/paneer_butter_masala?source=postgres")
    assert item_resp.status_code == 200
    assert item_resp.json()["source"] == "postgres"
    assert item_resp.json()["item"]["price"] == ALL_ITEMS_BY_ID["paneer_butter_masala"]["price"]
    assert client.get("/menu/items/nonexistent_item_id?source=postgres").status_code == 404
