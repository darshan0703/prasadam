"""
Focused verification suite for Prasadam PostgreSQL Anonymous Customer Behaviour
Data Collection (Cold-Start Learning Foundation).
"""

import json
import uuid
from unittest.mock import patch

import psycopg
import pytest
from fastapi.testclient import TestClient

import api
from behavior_events_store import (
    BehaviorEventStore,
    is_behavior_auto_learning_active,
    is_behavior_tracking_enabled,
)
from conversation_service import KioskResponse


@pytest.fixture
def pg_store():
    """Creates an isolated PostgreSQL BehaviorEventStore backed by prasadam_kiosk_test."""
    store = BehaviorEventStore()
    test_prefix = f"testpg-{uuid.uuid4().hex[:8]}"
    yield store, test_prefix
    store.flush(timeout=3.0)
    try:
        with psycopg.connect(store.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM customer_behavior_events WHERE session_id LIKE %s",
                    (f"{test_prefix}%",),
                )
            conn.commit()
    finally:
        store.close(timeout=2.0)


def _fetch_events(dsn: str, session_id: str):
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT event_id::text, session_id, order_id, event_type,
                       item_id, item_name, category_id, category_name,
                       subcategory_id, subcategory_name, quantity, sequence_index,
                       channel, "timestamp", daypart, success,
                       current_page, destination_page, idempotency_key, metadata
                FROM customer_behavior_events
                WHERE session_id = %s
                ORDER BY sequence_index ASC
                """,
                (session_id,),
            )
            cols = [desc[0] for desc in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def test_1_touch_addition_creates_single_idempotent_event(pg_store, monkeypatch):
    store, prefix = pg_store
    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")
    sid = f"{prefix}-touch"

    with patch.object(api, "behavior_event_store", store):
        client = TestClient(api.app)
        api.session_carts[sid] = []
        api.session_screens[sid] = {
            "screen": "menu_items",
            "seq": 1,
            "extra": {"category_id": "south_indian_favourites", "section_id": "dose_special"},
        }

        idem = f"idem-{uuid.uuid4().hex[:8]}"
        r1 = client.post(
            "/cart/add",
            json={"item_id": "ghee_roast_masala_dosa", "quantity": 2, "session_id": sid, "idempotency_key": idem},
        )
        assert r1.status_code == 200
        # Repeat same request with same idempotency_key -> must NOT duplicate DB event
        r2 = client.post(
            "/cart/add",
            json={"item_id": "ghee_roast_masala_dosa", "quantity": 2, "session_id": sid, "idempotency_key": idem},
        )
        assert r2.status_code == 200
        # Also simulate an uncached retry hitting the DB layer directly with the same idempotency_key
        store.record_cart_mutation_batch(
            session_id=sid,
            applied_ops=[{"type": "add_to_cart", "id": "ghee_roast_masala_dosa", "quantity": 2}],
            cart_after=r1.json()["cart"],
            before_qty_by_id={"ghee_roast_masala_dosa": 0},
            current_page="menu_items:dose_special",
            destination_page="menu_items:dose_special",
            channel="touch",
            base_idempotency_key=f"touch_add:{sid}:{idem}",
        )
        assert store.flush(timeout=3.0)

    events = _fetch_events(store.dsn, sid)
    add_events = [e for e in events if e["event_type"] == "product_added"]
    assert len(add_events) == 1
    ev = add_events[0]
    assert ev["item_id"] == "ghee_roast_masala_dosa"
    assert ev["item_name"] == "Ghee Roast Masala Dosa"
    assert ev["category_id"] == "south_indian_favourites"
    assert ev["category_name"] == "South Indian Favourites"
    assert ev["subcategory_id"] == "dose_special"
    assert ev["subcategory_name"] == "Dose Special"
    assert ev["quantity"] == 2
    assert ev["channel"] == "touch"
    assert ev["success"] is True
    assert ev["current_page"] == "menu_items:dose_special"
    assert ev["destination_page"] == "menu_items:dose_special"
    assert ev["daypart"] in {"morning", "lunch", "evening", "dinner", "late"}
    assert ev["metadata"]["cart_snapshot"]["item_count"] == 2


def test_2_voice_addition_creates_single_event_via_shared_recorder(pg_store, monkeypatch):
    store, prefix = pg_store
    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")
    sid = f"{prefix}-voice"

    def _fake_process_message(**kwargs):
        cart_mutator = kwargs["cart_mutator"]
        snap = cart_mutator([{"type": "add_to_cart", "payload": {"id": "black_coffee", "quantity": 1}}])
        assert len(snap["applied"]) == 1
        return KioskResponse(
            message="Added 1 Black Coffee.",
            screen="menu_items",
            intent="add_to_cart",
            language="en",
            data={
                "category_id": "beverages_and_sweets",
                "section_id": "hot_beverages",
                "cart": snap["cart"],
                "cart_count": snap["cart_count"],
                "cart_total": snap["cart_total"],
            },
            actions=[
                {"type": "add_to_cart", "payload": {"id": "black_coffee", "quantity": 1}},
                {"type": "navigate", "payload": {"screen": "menu_items", "section_id": "hot_beverages"}},
            ],
        )

    with patch.object(api, "behavior_event_store", store), patch.object(
        api.conversation_engine, "process_message", side_effect=_fake_process_message
    ):
        client = TestClient(api.app)
        api.session_carts[sid] = []
        api.session_screens[sid] = {"screen": "categories", "seq": 1, "extra": {}}
        turn_key = f"vx-{uuid.uuid4().hex[:8]}"
        res = client.post(
            "/message",
            json={
                "message": "Add one black coffee",
                "session_id": sid,
                "screen": "categories",
                "input_modality": "voice",
                "interaction_id": turn_key,
                "idempotency_key": turn_key,
            },
        )
        assert res.status_code == 200
        assert store.flush(timeout=3.0)

    events = _fetch_events(store.dsn, sid)
    add_events = [e for e in events if e["event_type"] == "product_added"]
    assert len(add_events) == 1
    ev = add_events[0]
    assert ev["channel"] == "voice"
    assert ev["item_id"] == "black_coffee"
    assert ev["category_id"] == "beverages_and_sweets"
    assert ev["subcategory_id"] == "hot_beverages"
    assert ev["current_page"] == "categories"
    assert ev["destination_page"] == "menu_items:hot_beverages"
    assert ev["metadata"]["stayed_on_same_page"] is False


def test_3_failed_additions_create_no_product_added_events(pg_store, monkeypatch):
    store, prefix = pg_store
    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")
    sid = f"{prefix}-failed"

    def _fake_rejected_voice(**kwargs):
        cart_mutator = kwargs["cart_mutator"]
        snap = cart_mutator([
            {"type": "add_to_cart", "payload": {"id": "coffee_tea", "quantity": 1}},
            {"type": "add_to_cart", "payload": {"id": "nonexistent_item", "quantity": 1}},
        ])
        assert snap["applied"] == []
        assert len(snap["rejected"]) == 2
        return KioskResponse(
            message="Sorry, that item is unavailable.",
            screen="categories",
            intent="item_unavailable",
            language="en",
            data={"cart": snap["cart"], "cart_count": 0, "cart_total": 0.0},
            actions=[],
        )

    with patch.object(api, "behavior_event_store", store), patch.object(
        api.conversation_engine, "process_message", side_effect=_fake_rejected_voice
    ):
        client = TestClient(api.app)
        api.session_carts[sid] = []
        api.session_screens[sid] = {"screen": "categories", "seq": 1, "extra": {}}

        # Touch failed: unavailable review item, missing item, invalid quantity
        assert client.post("/cart/add", json={"item_id": "coffee_tea", "quantity": 1, "session_id": sid}).status_code == 400
        assert client.post("/cart/add", json={"item_id": "no_such_dish", "quantity": 1, "session_id": sid}).status_code == 404
        assert client.post("/cart/add", json={"item_id": "ghee_roast_masala_dosa", "quantity": 0, "session_id": sid}).status_code == 400
        assert client.post("/cart/add", json={"item_id": "ghee_roast_masala_dosa", "quantity": 150, "session_id": sid}).status_code == 400

        # Voice failed addition
        assert client.post("/message", json={"message": "Add coffee tea", "session_id": sid, "input_modality": "voice"}).status_code == 200
        assert store.flush(timeout=3.0)

    events = _fetch_events(store.dsn, sid)
    assert [e for e in events if e["event_type"] == "product_added"] == []


def test_4_multi_addition_sequence_and_followup_journey_tracking(pg_store, monkeypatch):
    store, prefix = pg_store
    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")

    def _fake_multi_voice(**kwargs):
        cart_mutator = kwargs["cart_mutator"]
        snap = cart_mutator([
            {"type": "add_to_cart", "payload": {"id": "ghee_roast_masala_dosa", "quantity": 1}},
            {"type": "add_to_cart", "payload": {"id": "jamoon_1", "quantity": 2}},
        ])
        assert len(snap["applied"]) == 2
        return KioskResponse(
            message="Added 1 Ghee Roast Masala Dosa and 2 Jamoon (1).",
            screen="menu_items",
            intent="add_to_cart",
            language="en",
            data={
                "category_id": "south_indian_favourites",
                "section_id": "dose_special",
                "cart": snap["cart"],
                "cart_count": snap["cart_count"],
                "cart_total": snap["cart_total"],
            },
            actions=[],
        )

    with patch.object(api, "behavior_event_store", store), patch.object(
        api.conversation_engine, "process_message", side_effect=_fake_multi_voice
    ):
        client = TestClient(api.app)
        res_start = client.post("/session/start", headers={"X-Previous-Session-ID": f"{prefix}-nonexistent"}).json()
        sid = res_start["session_id"]

        try:
            client.post("/screen", json={"screen": "categories", "seq": 1, "session_id": sid})
            client.post(
                "/screen",
                json={"screen": "menu_items", "category_id": "south_indian_favourites", "section_id": "dose_special", "seq": 2, "session_id": sid},
            )
            client.post(
                "/message",
                json={"message": "Add one ghee roast masala dosa and two jamoon", "session_id": sid, "input_modality": "voice"},
            )
            # Customer manually visits Hot Beverages and adds Black Coffee
            client.post(
                "/screen",
                json={"screen": "menu_items", "category_id": "beverages_and_sweets", "section_id": "hot_beverages", "seq": 3, "session_id": sid},
            )
            client.post("/cart/add", json={"item_id": "black_coffee", "quantity": 1, "session_id": sid})
            # Customer navigates to Cart -> Checkout and completes order (with synthetic name that must NOT be stored)
            client.post("/screen", json={"screen": "cart", "seq": 4, "session_id": sid})
            order_res = client.post(
                "/order/complete",
                json={"session_id": sid, "payment_method": "demo_upi", "customer_name": "CustomerPrivatePII"},
            ).json()
            assert order_res["success"] is True
            order_id = order_res["order"]["order_id"]
            assert store.flush(timeout=3.0)

            events = _fetch_events(store.dsn, sid)
            assert [e["sequence_index"] for e in events] == list(range(1, len(events) + 1))

            types = [e["event_type"] for e in events]
            assert types[0] == "session_started"
            assert "category_viewed" in types
            assert "checkout_started" in types
            assert types[-1] == "order_completed"

            adds = [e for e in events if e["event_type"] == "product_added"]
            assert [a["item_id"] for a in adds] == ["ghee_roast_masala_dosa", "jamoon_1", "black_coffee"]
            assert [a["channel"] for a in adds] == ["voice", "voice", "touch"]

            # Follow-up tracking on second addition (jamoon_1) before customer moved manually to hot_beverages
            assert adds[1]["metadata"]["followup"]["next_event_type"] == "category_viewed"
            assert adds[1]["metadata"]["followup"]["next_subcategory_id"] == "hot_beverages"
            assert adds[1]["metadata"]["followup"]["manual_navigation"] is True
            assert adds[1]["metadata"]["followup"]["next_added_item_id"] == "black_coffee"

            # Final addition ended without another add and proceeded to completed order
            assert adds[2]["metadata"]["followup"]["proceeded_to_checkout"] is True
            assert adds[2]["metadata"]["followup"]["order_completed"] is True
            assert adds[2]["metadata"]["followup"]["ended_without_another_addition"] is True

            # All events in completed session linked to order_id, with zero PII stored
            assert all(e["order_id"] == order_id for e in events)
            serialized = json.dumps(events, default=str)
            assert "CustomerPrivatePII" not in serialized
        finally:
            with psycopg.connect(store.dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM customer_behavior_events WHERE session_id = %s", (sid,))
                conn.commit()


def test_5_quantity_changes_and_removals_represented_accurately(pg_store, monkeypatch):
    store, prefix = pg_store
    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")
    sid = f"{prefix}-qty"

    with patch.object(api, "behavior_event_store", store):
        client = TestClient(api.app)
        api.session_carts[sid] = []
        api.session_screens[sid] = {
            "screen": "menu_items",
            "seq": 1,
            "extra": {"category_id": "indian_breads", "section_id": "indian_breads_roti"},
        }

        client.post("/cart/add", json={"item_id": "butter_naan", "quantity": 1, "session_id": sid})
        client.patch("/cart/item", json={"item_id": "butter_naan", "action": "increase", "session_id": sid})
        client.patch("/cart/item", json={"item_id": "butter_naan", "action": "decrease", "session_id": sid})
        client.patch("/cart/item", json={"item_id": "butter_naan", "action": "set_quantity", "quantity": 4, "session_id": sid})
        client.patch("/cart/item", json={"item_id": "butter_naan", "action": "remove", "session_id": sid})
        assert store.flush(timeout=3.0)

    events = _fetch_events(store.dsn, sid)
    cart_events = [e for e in events if e["event_type"] in ("product_added", "product_removed")]
    assert [(e["event_type"], e["quantity"], e["metadata"]["resulting_quantity"]) for e in cart_events] == [
        ("product_added", 1, 1),
        ("product_added", 1, 2),
        ("product_removed", 1, 1),
        ("product_added", 3, 4),
        ("product_removed", 4, 0),
    ]


def test_6_separate_customer_sessions_stay_isolated_and_mark_abandonment(pg_store, monkeypatch):
    store, prefix = pg_store
    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")

    with patch.object(api, "behavior_event_store", store):
        client = TestClient(api.app)
        s1 = client.post("/session/start").json()["session_id"]
        s2 = None
        try:
            client.post("/screen", json={"screen": "menu_items", "section_id": "meals", "category_id": "meals_and_rice", "seq": 1, "session_id": s1})
            client.post("/cart/add", json={"item_id": "south_meals", "quantity": 1, "session_id": s1})

            # New customer starts fresh on Home passing previous abandoned session ID
            s2 = client.post("/session/start", headers={"X-Previous-Session-ID": s1}).json()["session_id"]
            assert s1 != s2
            client.post("/screen", json={"screen": "menu_items", "section_id": "dose_special", "category_id": "south_indian_favourites", "seq": 1, "session_id": s2})
            client.post("/cart/add", json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": s2})
            assert store.flush(timeout=3.0)

            ev1 = _fetch_events(store.dsn, s1)
            ev2 = _fetch_events(store.dsn, s2)
            assert [e["sequence_index"] for e in ev1] == list(range(1, len(ev1) + 1))
            assert [e["sequence_index"] for e in ev2] == list(range(1, len(ev2) + 1))
            assert ev1[-1]["event_type"] == "session_abandoned"
            assert ev1[-1]["order_id"] is None
            assert [e["item_id"] for e in ev1 if e["event_type"] == "product_added"] == ["south_meals"]
            assert [e["item_id"] for e in ev2 if e["event_type"] == "product_added"] == ["ghee_plain_dosa"]
            assert ev1[2]["metadata"]["followup"]["ended_without_another_addition"] is True
        finally:
            with psycopg.connect(store.dsn) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM customer_behavior_events WHERE session_id = ANY(%s)", ([s for s in (s1, s2) if s],))
                conn.commit()


def test_7_page_views_and_product_views_distinct_from_purchases(pg_store, monkeypatch):
    store, prefix = pg_store
    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")
    sid = f"{prefix}-views"

    with patch.object(api, "behavior_event_store", store):
        client = TestClient(api.app)
        api.session_carts[sid] = []
        api.session_screens[sid] = {"screen": "home", "seq": 0, "extra": {}}

        client.post("/screen", json={"screen": "categories", "seq": 1, "session_id": sid})
        client.post("/screen", json={"screen": "subcategories", "category_id": "south_indian_favourites", "seq": 2, "session_id": sid})
        client.post("/screen", json={"screen": "menu_items", "category_id": "south_indian_favourites", "section_id": "dose_special", "seq": 3, "session_id": sid})
        client.post("/screen", json={"screen": "product", "item_id": "ghee_roast_masala_dosa", "seq": 4, "session_id": sid})
        assert store.flush(timeout=3.0)

    events = _fetch_events(store.dsn, sid)
    assert [e["event_type"] for e in events] == [
        "category_viewed",
        "category_viewed",
        "category_viewed",
        "product_viewed",
    ]
    assert events[-1]["item_id"] == "ghee_roast_masala_dosa"
    assert [e for e in events if e["event_type"] in ("product_added", "order_completed")] == []


def test_8_database_failure_does_not_break_cart_or_order_operations(monkeypatch):
    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")
    broken_store = BehaviorEventStore(dsn="postgresql://invalid@127.0.0.1:5999/nonexistent_db", connect_timeout=0.5)
    sid = f"testpg-broken-{uuid.uuid4().hex[:8]}"

    try:
        with patch.object(api, "behavior_event_store", broken_store):
            client = TestClient(api.app)
            api.session_carts[sid] = []

            add_res = client.post("/cart/add", json={"item_id": "ghee_roast_masala_dosa", "quantity": 1, "session_id": sid})
            assert add_res.status_code == 200
            assert add_res.json()["success"] is True
            assert add_res.json()["itemCount"] == 1

            patch_res = client.patch("/cart/item", json={"item_id": "ghee_roast_masala_dosa", "action": "increase", "session_id": sid})
            assert patch_res.status_code == 200
            assert patch_res.json()["itemCount"] == 2

            order_res = client.post("/order/complete", json={"session_id": sid, "payment_method": "demo_upi"})
            assert order_res.status_code == 200
            assert order_res.json()["success"] is True
    finally:
        broken_store.close(timeout=1.0)


def test_9_and_10_navigation_unchanged_and_auto_learning_locked_off(pg_store, monkeypatch):
    store, prefix = pg_store
    sid = f"{prefix}-nav-lock"

    monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "true")
    monkeypatch.setenv("BEHAVIOR_AUTO_LEARNING_ENABLED", "false")
    assert is_behavior_tracking_enabled() is True
    assert is_behavior_auto_learning_active() is False

    # Even if accidentally set to true in config, phase lock MUST keep auto-learning inactive
    monkeypatch.setenv("BEHAVIOR_AUTO_LEARNING_ENABLED", "true")
    assert is_behavior_auto_learning_active() is False

    monkeypatch.setenv("BEHAVIOR_AUTO_LEARNING_ENABLED", "false")
    with patch.object(api, "behavior_event_store", store):
        client = TestClient(api.app)
        status_res = client.get("/behavior/status").json()
        assert status_res["behavior_tracking_enabled"] is True
        assert status_res["behavior_auto_learning_enabled"] is False
        assert status_res["behavior_auto_learning_active"] is False
        assert status_res["postgres_store"]["connected"] is True

        # Deterministic browse & screen navigation behaves identically with tracking ON vs OFF
        api.session_carts[sid] = []
        api.session_screens[sid] = {"screen": "categories", "seq": 0, "extra": {}}
        s_on = client.post(
            "/screen",
            json={"screen": "menu_items", "category_id": "meals_and_rice", "section_id": "meals", "seq": 1, "session_id": sid},
        ).json()
        monkeypatch.setenv("BEHAVIOR_TRACKING_ENABLED", "false")
        s_off = client.post(
            "/screen",
            json={"screen": "subcategories", "category_id": "south_indian_favourites", "seq": 2, "session_id": sid},
        ).json()
        assert s_on["screen"] == "menu_items" and s_on["section_id"] == "meals"
        assert s_off["screen"] == "subcategories" and s_off["category_id"] == "south_indian_favourites"
        assert store.flush(timeout=3.0)
