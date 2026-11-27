import os
import uuid
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "running"
    assert "service" in data

def test_start_session_contract():
    response = client.post("/session/start")
    assert response.status_code == 200
    data = response.json()
    assert data.get("success") is True
    assert "session_id" in data
    parsed_uuid = uuid.UUID(data["session_id"])
    assert str(parsed_uuid) == data["session_id"]
    assert "Welcome to Prasadam" in data.get("message", "")

def test_menu_sections_endpoint():
    response = client.get("/menu/sections")
    assert response.status_code == 200
    data = response.json()
    assert data.get("success") is True
    assert data.get("total_groups") == 6
    assert data.get("total_sections") == 19
    
    # Verify all 6 group letters A through F
    groups = data.get("groups", [])
    letters = [g["group_letter"] for g in groups]
    assert letters == ["A", "B", "C", "D", "E", "F"]

    # Verify every section has canonical_name and kannada_name
    section_ids = []
    for g in groups:
        for s in g["sections"]:
            assert "canonical_name" in s
            assert "kannada_name" in s
            section_ids.append(s["id"])
    
    assert len(section_ids) == 19
    assert len(set(section_ids)) == 19  # No duplicates

def test_section_items_integrity():
    # 1. Populated dose_special section (22 dishes)
    resp_dose = client.get("/menu/sections/dose_special/items")
    assert resp_dose.status_code == 200
    data_dose = resp_dose.json()
    assert data_dose.get("success") is True
    assert data_dose.get("section_id") == "dose_special"
    assert data_dose.get("item_count") == 22
    assert data_dose.get("status") == "active"
    dosa_names = [i["name"] for i in data_dose["items"]]
    assert "Ghee Pudi Plain Dosa" in dosa_names
    pudi_dosa = next(i for i in data_dose["items"] if i["name"] == "Ghee Pudi Plain Dosa")
    assert pudi_dosa["price"] == 85.0
    assert pudi_dosa["available"] is True

    # 2. Populated south_indian_breakfast section (17 dishes)
    resp_bfast = client.get("/menu/sections/south_indian_breakfast/items")
    assert resp_bfast.status_code == 200
    data_bfast = resp_bfast.json()
    assert data_bfast.get("success") is True
    assert data_bfast.get("section_id") == "south_indian_breakfast"
    assert data_bfast.get("item_count") == 17
    assert data_bfast.get("status") == "active"
    bfast_names = [i["name"] for i in data_bfast["items"]]
    assert "Bisi Bele Bath" in bfast_names
    assert "Chow-chow Bath" in bfast_names
    bisi_bele = next(i for i in data_bfast["items"] if i["name"] == "Bisi Bele Bath")
    assert bisi_bele["price"] == 60.0
    chow_chow = next(i for i in data_bfast["items"] if i["name"] == "Chow-chow Bath")
    assert chow_chow["price"] == 80.0

    # 3. Populated meals section (9 dishes)
    resp_meals = client.get("/menu/sections/meals/items")
    assert resp_meals.status_code == 200
    data_meals = resp_meals.json()
    assert data_meals.get("success") is True
    assert data_meals.get("section_id") == "meals"
    assert data_meals.get("item_count") == 9
    assert data_meals.get("status") == "active"
    assert any(i["name"] == "South Meals" and i["price"] == 100.0 for i in data_meals["items"])

    # 4. Comprehensive verification across all 19 canonical sections
    resp_sections = client.get("/menu/sections")
    all_sections = [s["id"] for g in resp_sections.json()["groups"] for s in g["sections"]]
    assert len(all_sections) == 19
    total_catalogue_dishes = 0
    for sec_id in all_sections:
        r = client.get(f"/menu/sections/{sec_id}/items")
        assert r.status_code == 200
        sec_data = r.json()
        assert sec_data["status"] == "active"
        assert sec_data["item_count"] > 0
        total_catalogue_dishes += sec_data["item_count"]
        # Ensure all items have valid prices and image paths
        for item in sec_data["items"]:
            assert item["price"] > 0
            assert item["image"].startswith("/menu-items/")
    assert total_catalogue_dishes == 262

def test_menu_review_queue():
    response = client.get("/menu/review-queue")
    assert response.status_code == 200
    data = response.json()
    assert data.get("success") is True
    assert data.get("total_review_items") == 6
    assert data.get("sections_requiring_review") == 4
    queue = data.get("review_queue", {})
    assert "hot_beverages" in queue
    assert "south_indian_breakfast" in queue
    assert "north_indian_jain_items" in queue
    assert "indian_curries" in queue
    
    # Verify Coffee / Tea review quarantine
    hot_bev = queue["hot_beverages"]
    assert any(item["name"] == "Coffee / Tea" and item["requires_review"] is True for item in hot_bev)

    # Verify quarantined items are unavailable for checkout
    bfast_items = client.get("/menu/sections/south_indian_breakfast/items").json()["items"]
    idly_vada_1 = next(i for i in bfast_items if i["name"] == "Idly (1) Vada")
    assert idly_vada_1["available"] is False
    assert idly_vada_1["requires_review"] is True

    bev_items = client.get("/menu/sections/hot_beverages/items").json()["items"]
    coffee_tea = next(i for i in bev_items if i["name"] == "Coffee / Tea")
    assert coffee_tea["available"] is False
    assert coffee_tea["requires_review"] is True

def test_menu_item_endpoint():
    # Valid item lookup by stable ID
    resp = client.get("/menu/items/ghee_plain_dosa")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("success") is True
    item = data.get("item")
    assert item["id"] == "ghee_plain_dosa"
    assert item["name"] == "Ghee Plain Dosa"
    assert item["price"] == 70.0
    assert item["section_id"] == "dose_special"

    # Nonexistent item returns 404
    resp_404 = client.get("/menu/items/non_existent_item_xyz")
    assert resp_404.status_code == 404

def test_cart_endpoints():
    test_session = f"test_session_{uuid.uuid4()}"

    # Initially empty
    response = client.get(f"/cart?session_id={test_session}")
    assert response.status_code == 200
    data = response.json()
    assert data.get("cart") == []
    assert data.get("itemCount") == 0
    assert data.get("total") == 0

    # Add item to cart
    add_resp = client.post(
        "/cart/add",
        json={
            "item_id": "ghee_plain_dosa",
            "name": "Ghee Plain Dosa",
            "price": 70.0,
            "quantity": 1,
            "session_id": test_session,
        },
    )
    assert add_resp.status_code == 200
    add_data = add_resp.json()
    assert add_data.get("success") is True
    assert add_data.get("itemCount") == 1
    assert add_data.get("total") == 70.0
    assert len(add_data.get("cart")) == 1

    # Add 2 more of the same item
    add_resp2 = client.post(
        "/cart/add",
        json={
            "item_id": "ghee_plain_dosa",
            "name": "Ghee Plain Dosa",
            "price": 70.0,
            "quantity": 2,
            "session_id": test_session,
        },
    )
    assert add_resp2.status_code == 200
    add_data2 = add_resp2.json()
    assert add_data2.get("itemCount") == 3
    assert add_data2.get("total") == 210.0
    assert len(add_data2.get("cart")) == 1
    assert add_data2["cart"][0]["quantity"] == 3
    assert add_data2["cart"][0]["subtotal"] == 210.0

    # Quantity <= 0 rejected
    bad_qty = client.post(
        "/cart/add",
        json={
            "item_id": "ghee_plain_dosa",
            "name": "Ghee Plain Dosa",
            "price": 70.0,
            "quantity": 0,
            "session_id": test_session,
        },
    )
    assert bad_qty.status_code == 400

    # Unavailable / review quarantined item rejected
    unavail = client.post(
        "/cart/add",
        json={
            "item_id": "coffee_tea",
            "name": "Coffee / Tea",
            "price": 15.0,
            "quantity": 1,
            "session_id": test_session,
        },
    )
    assert unavail.status_code == 400

    # Clear cart
    clear_resp = client.post(f"/cart/clear?session_id={test_session}")
    assert clear_resp.status_code == 200
    assert clear_resp.json().get("success") is True

    # Verify empty after clear
    after_clear = client.get(f"/cart?session_id={test_session}")
    assert after_clear.json().get("itemCount") == 0

def test_cart_item_patch_endpoint():
    test_session = f"test_session_{uuid.uuid4()}"

    # Add item
    client.post(
        "/cart/add",
        json={
            "item_id": "ghee_plain_dosa",
            "name": "Ghee Plain Dosa",
            "price": 70.0,
            "quantity": 2,
            "session_id": test_session,
        },
    )

    # Increase quantity
    inc_resp = client.patch(
        "/cart/item",
        json={
            "item_id": "ghee_plain_dosa",
            "action": "increase",
            "session_id": test_session,
        },
    )
    assert inc_resp.status_code == 200
    assert inc_resp.json()["itemCount"] == 3
    assert inc_resp.json()["total"] == 210.0

    # Decrease quantity
    dec_resp = client.patch(
        "/cart/item",
        json={
            "item_id": "ghee_plain_dosa",
            "action": "decrease",
            "session_id": test_session,
        },
    )
    assert dec_resp.status_code == 200
    assert dec_resp.json()["itemCount"] == 2
    assert dec_resp.json()["total"] == 140.0

    # Remove item
    rem_resp = client.patch(
        "/cart/item",
        json={
            "item_id": "ghee_plain_dosa",
            "action": "remove",
            "session_id": test_session,
        },
    )
    assert rem_resp.status_code == 200
    assert rem_resp.json()["itemCount"] == 0
    assert len(rem_resp.json()["cart"]) == 0

def test_order_complete_endpoint():
    test_session = f"test_session_{uuid.uuid4()}"

    # Empty cart order completion rejected
    bad_order = client.post(
        "/order/complete",
        json={
            "session_id": test_session,
            "payment_method": "demo_upi",
        },
    )
    assert bad_order.status_code == 400

    # Add 2 items
    client.post(
        "/cart/add",
        json={
            "item_id": "ghee_plain_dosa",
            "name": "Ghee Plain Dosa",
            "price": 70.0,
            "quantity": 2,
            "session_id": test_session,
        },
    )
    client.post(
        "/cart/add",
        json={
            "item_id": "bisi_bele_bath",
            "name": "Bisi Bele Bath",
            "price": 60.0,
            "quantity": 1,
            "session_id": test_session,
        },
    )

    # Complete order
    complete_resp = client.post(
        "/order/complete",
        json={
            "session_id": test_session,
            "payment_method": "demo_upi",
            "customer_name": "Devotee Kiosk",
        },
    )
    assert complete_resp.status_code == 200
    comp_data = complete_resp.json()
    assert comp_data["success"] is True
    order = comp_data["order"]
    assert order["order_number"].startswith("P-")
    assert order["itemCount"] == 3
    assert order["total"] == 200.0
    assert len(order["items"]) == 2
    assert order["payment_method"] == "demo_upi"

    # Verify session cart cleared authoritatively
    cart_after = client.get(f"/cart?session_id={test_session}").json()
    assert cart_after["itemCount"] == 0
    assert cart_after["cart"] == []

    # Verify retrieval
    get_order_resp = client.get(f"/order/{order['order_id']}")
    assert get_order_resp.status_code == 200
    assert get_order_resp.json()["order"]["order_number"] == order["order_number"]


def test_menu_invalid_section_id_returns_404():
    resp = client.get("/menu/sections/non_existent_section_id_xyz/items")
    assert resp.status_code == 404
    assert "not found" in resp.json().get("detail", "").lower()


def test_menu_item_optional_fields_and_aliases():
    # Mangalore Buns (2) now carries public culinary description and product_knowledge while preserving kannadaName=None
    resp = client.get("/menu/items/mangalore_buns_2")
    assert resp.status_code == 200
    item = resp.json()["item"]
    assert item["id"] == "mangalore_buns_2"
    assert item["name"] == "Mangalore Bun's (2)"
    assert item["price"] == 60.0
    assert isinstance(item["description"], str) and len(item["description"]) > 20
    pk = item.get("product_knowledge") or {}
    assert pk.get("knowledge_basis") == "public_culinary_reference"
    assert "ripe banana" in pk.get("common_ingredients", [])
    assert pk.get("spice_level") == "none"
    # Both kannadaName and kannada_name should be present
    assert "kannadaName" in item
    assert "kannada_name" in item
    # Dietary type
    assert item["is_veg"] is True
    assert item["dietary_type"] == "pure_veg"
    assert item["section_id"] == "bajji_pakoda_snacks"


def test_all_262_catalogue_items_have_complete_product_knowledge():
    from menu_data import SECTION_ITEMS_DB

    all_items = [it for sec_items in SECTION_ITEMS_DB.values() for it in sec_items]
    assert len(all_items) == 262
    assert len({it["id"] for it in all_items}) == 262

    required_pk_fields = {
        "knowledge_basis",
        "common_ingredients",
        "preparation_method",
        "taste_profile",
        "spice_level",
        "sweetness_level",
        "serving_temperature",
        "regional_context",
        "common_allergens_in_standard_recipe",
        "allergen_and_dietary_note",
    }
    for it in all_items:
        assert isinstance(it.get("description"), str) and it["description"].strip(), f"Missing description on {it['id']}"
        pk = it.get("product_knowledge")
        assert isinstance(pk, dict), f"Missing product_knowledge on {it['id']}"
        assert required_pk_fields.issubset(pk.keys()), f"Incomplete product_knowledge keys on {it['id']}"
        assert pk["common_ingredients"], f"Empty ingredients on {it['id']}"
        assert pk["taste_profile"], f"Empty taste_profile on {it['id']}"
        assert pk["spice_level"] in {"none", "mild", "medium", "spicy"}
        assert pk["sweetness_level"] in {"none", "mild", "medium", "sweet"}
        assert pk["serving_temperature"] in {"hot", "warm", "chilled", "room_temperature"}

    # Ambiguous & review-quarantined items preserve flags and carry explicit clarification notes
    ambiguous_ids = [
        "bajji_pakoda",
        "ghee_ragi_rotti_akki_rotti",
        "boost_horlicks",
        "papad_roasted_fried",
        "coffee_tea",
        "idly_1_vada",
        "idly_2_and_vada_1",
        "peas_palak",
        "paneer_gucchi",
        "kadai_masala_jain",
    ]
    by_id = {it["id"]: it for it in all_items}
    for iid in ambiguous_ids:
        assert by_id[iid]["product_knowledge"].get("ambiguity_or_review_note"), f"Missing note on {iid}"
    for blocked_id in ("coffee_tea", "idly_1_vada", "idly_2_and_vada_1", "peas_palak", "paneer_gucchi", "kadai_masala_jain"):
        assert by_id[blocked_id]["requires_review"] is True
        r = client.post("/cart/add", json={"item_id": blocked_id, "quantity": 1, "session_id": f"rev-{uuid.uuid4()}"})
        assert r.status_code == 400


def test_cart_rejects_uncatalogued_item_id():
    test_session = f"test_session_{uuid.uuid4()}"
    resp = client.post(
        "/cart/add",
        json={
            "item_id": "fake_uncatalogued_dish_123",
            "name": "Fabricated Dish",
            "price": 50.0,
            "quantity": 1,
            "session_id": test_session,
        },
    )
    # Must reject uncatalogued items
    assert resp.status_code in [400, 404]
    # Cart must remain empty
    cart_resp = client.get(f"/cart?session_id={test_session}")
    assert cart_resp.json()["itemCount"] == 0


def test_cart_ignores_client_supplied_price():
    test_session = f"test_session_{uuid.uuid4()}"
    # Ghee Plain Dosa authentic price is 70.0
    # Attempt to spoof price to 1.0
    resp = client.post(
        "/cart/add",
        json={
            "item_id": "ghee_plain_dosa",
            "name": "Ghee Plain Dosa",
            "price": 1.0,  # Client attempting to tamper price
            "quantity": 2,
            "session_id": test_session,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    item = data["cart"][0]
    assert item["price"] == 70.0  # Must be backend authoritative price
    assert item["subtotal"] == 140.0
    assert data["total"] == 140.0


def test_cart_rejects_invalid_quantities():
    test_session = f"test_session_{uuid.uuid4()}"

    # Negative quantity
    resp_neg = client.post(
        "/cart/add",
        json={"item_id": "ghee_plain_dosa", "quantity": -5, "session_id": test_session},
    )
    assert resp_neg.status_code == 400

    # Excessive quantity > 99
    resp_excess = client.post(
        "/cart/add",
        json={"item_id": "ghee_plain_dosa", "quantity": 105, "session_id": test_session},
    )
    assert resp_excess.status_code == 400


def test_cart_patch_set_quantity_and_invalid_actions():
    test_session = f"test_session_{uuid.uuid4()}"

    client.post(
        "/cart/add",
        json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": test_session},
    )

    # set_quantity to 5
    resp_set = client.patch(
        "/cart/item",
        json={
            "item_id": "ghee_plain_dosa",
            "action": "set_quantity",
            "quantity": 5,
            "session_id": test_session,
        },
    )
    assert resp_set.status_code == 200
    assert resp_set.json()["itemCount"] == 5
    assert resp_set.json()["total"] == 350.0

    # set_quantity to 0 removes the item
    resp_zero = client.patch(
        "/cart/item",
        json={
            "item_id": "ghee_plain_dosa",
            "action": "set_quantity",
            "quantity": 0,
            "session_id": test_session,
        },
    )
    assert resp_zero.status_code == 200
    assert resp_zero.json()["itemCount"] == 0
    assert len(resp_zero.json()["cart"]) == 0

    # Unsupported action returns 400
    resp_bad = client.patch(
        "/cart/item",
        json={
            "item_id": "ghee_plain_dosa",
            "action": "invalid_magic_action",
            "session_id": test_session,
        },
    )
    assert resp_bad.status_code in [400, 404]


def test_cart_session_isolation():
    session_a = f"session_alpha_{uuid.uuid4()}"
    session_b = f"session_beta_{uuid.uuid4()}"

    # Add Dosa to session A
    client.post(
        "/cart/add",
        json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": session_a},
    )

    # Add Bisi Bele Bath to session B
    client.post(
        "/cart/add",
        json={"item_id": "bisi_bele_bath", "quantity": 2, "session_id": session_b},
    )

    # Verify session A cart
    cart_a = client.get(f"/cart?session_id={session_a}").json()
    assert cart_a["itemCount"] == 1
    assert cart_a["total"] == 70.0
    assert cart_a["cart"][0]["id"] == "ghee_plain_dosa"

    # Verify session B cart
    cart_b = client.get(f"/cart?session_id={session_b}").json()
    assert cart_b["itemCount"] == 2
    assert cart_b["total"] == 120.0
    assert cart_b["cart"][0]["id"] == "bisi_bele_bath"

    # Clearing session A does not touch session B
    client.post(f"/cart/clear?session_id={session_a}")
    assert client.get(f"/cart?session_id={session_a}").json()["itemCount"] == 0
    assert client.get(f"/cart?session_id={session_b}").json()["itemCount"] == 2


def test_cart_session_header_resolution():
    session_hdr = f"session_hdr_{uuid.uuid4()}"

    # Add item using X-Session-ID header
    resp = client.post(
        "/cart/add",
        json={"item_id": "ghee_plain_dosa", "quantity": 1},
        headers={"X-Session-ID": session_hdr},
    )
    assert resp.status_code == 200
    assert resp.json()["itemCount"] == 1

    # Fetch using X-Session-ID header
    fetch_resp = client.get("/cart", headers={"X-Session-ID": session_hdr})
    assert fetch_resp.status_code == 200
    assert fetch_resp.json()["itemCount"] == 1


def test_cart_idempotency():
    test_session = f"test_session_{uuid.uuid4()}"
    idem_key = f"idem_key_{uuid.uuid4()}"

    # First add with idempotency key
    resp1 = client.post(
        "/cart/add",
        json={
            "item_id": "ghee_plain_dosa",
            "quantity": 1,
            "session_id": test_session,
            "idempotency_key": idem_key,
        },
    )
    assert resp1.status_code == 200
    assert resp1.json()["itemCount"] == 1

    # Exact retry with same idempotency key
    resp2 = client.post(
        "/cart/add",
        json={
            "item_id": "ghee_plain_dosa",
            "quantity": 1,
            "session_id": test_session,
            "idempotency_key": idem_key,
        },
    )
    assert resp2.status_code == 200
    # Must NOT increment quantity again
    assert resp2.json()["itemCount"] == 1


def test_cart_concurrency():
    import concurrent.futures

    test_session = f"test_session_concurrent_{uuid.uuid4()}"
    num_threads = 8
    dishes = ["ghee_plain_dosa", "bisi_bele_bath"]

    def add_concurrent_item(dish_id):
        return client.post(
            "/cart/add",
            json={
                "item_id": dish_id,
                "quantity": 1,
                "session_id": test_session,
            },
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(add_concurrent_item, dishes[i % 2]) for i in range(num_threads)]
        results = [f.result() for f in futures]

    for r in results:
        assert r.status_code == 200

    final_cart = client.get(f"/cart?session_id={test_session}").json()
    assert final_cart["itemCount"] == num_threads
    # 4 Dosa (70 * 4 = 280) + 4 Bisi Bele (60 * 4 = 240) = 520
    assert final_cart["total"] == 520.0


def test_order_unavailable_item_at_checkout_rollback():
    from api import ALL_ITEMS_BY_ID

    test_session = f"test_session_{uuid.uuid4()}"

    # Add available item
    client.post(
        "/cart/add",
        json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": test_session},
    )

    # Temporarily mark item unavailable in database/catalogue
    orig_avail = ALL_ITEMS_BY_ID["ghee_plain_dosa"]["available"]
    ALL_ITEMS_BY_ID["ghee_plain_dosa"]["available"] = False

    try:
        # Checkout should fail with 400
        resp = client.post(
            "/order/complete",
            json={"session_id": test_session, "payment_method": "demo_upi"},
        )
        assert resp.status_code == 400
        assert "unavailable" in resp.json()["detail"].lower()

        # Transaction rollback: Cart must NOT be cleared!
        cart_after = client.get(f"/cart?session_id={test_session}").json()
        assert cart_after["itemCount"] == 1
    finally:
        # Restore original availability
        ALL_ITEMS_BY_ID["ghee_plain_dosa"]["available"] = orig_avail


def test_order_idempotency_avoids_duplicate_orders():
    test_session = f"test_session_{uuid.uuid4()}"
    idem_key = f"order_idem_{uuid.uuid4()}"

    client.post(
        "/cart/add",
        json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": test_session},
    )

    # First checkout
    resp1 = client.post(
        "/order/complete",
        json={
            "session_id": test_session,
            "payment_method": "demo_upi",
            "idempotency_key": idem_key,
        },
    )
    assert resp1.status_code == 200
    order1 = resp1.json()["order"]

    # Second checkout with identical idempotency key
    resp2 = client.post(
        "/order/complete",
        json={
            "session_id": test_session,
            "payment_method": "demo_upi",
            "idempotency_key": idem_key,
        },
    )
    assert resp2.status_code == 200
    order2 = resp2.json()["order"]

    # Must return identical order without duplicating
    assert order1["order_id"] == order2["order_id"]
    assert order1["order_number"] == order2["order_number"]


def test_order_payment_status_distinction():
    # Demo UPI
    sess_upi = f"sess_upi_{uuid.uuid4()}"
    client.post("/cart/add", json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": sess_upi})
    resp_upi = client.post("/order/complete", json={"session_id": sess_upi, "payment_method": "demo_upi"})
    assert resp_upi.status_code == 200
    order_upi = resp_upi.json()["order"]
    assert order_upi["payment_method"] == "demo_upi"
    assert order_upi["payment_status"] == "demo_completed"
    assert order_upi["status"] == "confirmed"

    # Demo Cash at counter
    sess_cash = f"sess_cash_{uuid.uuid4()}"
    client.post("/cart/add", json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": sess_cash})
    resp_cash = client.post("/order/complete", json={"session_id": sess_cash, "payment_method": "demo_cash"})
    assert resp_cash.status_code == 200
    order_cash = resp_cash.json()["order"]
    assert order_cash["payment_method"] == "demo_cash"
    assert order_cash["payment_status"] == "payment_pending_at_counter"
    assert order_cash["status"] == "confirmed"


def test_order_retrieval_by_number_and_hash():
    test_session = f"test_session_{uuid.uuid4()}"
    client.post("/cart/add", json={"item_id": "ghee_plain_dosa", "quantity": 1, "session_id": test_session})
    resp = client.post("/order/complete", json={"session_id": test_session, "payment_method": "demo_upi"})
    assert resp.status_code == 200
    order = resp.json()["order"]
    num = order["order_number"]  # e.g. P-1234

    # Lookup by P-1234
    res1 = client.get(f"/order/{num}")
    assert res1.status_code == 200
    assert res1.json()["order"]["order_id"] == order["order_id"]

    # Lookup by #P-1234
    res2 = client.get(f"/order/%23{num}")
    assert res2.status_code == 200
    assert res2.json()["order"]["order_id"] == order["order_id"]

    # Nonexistent order returns 404
    res_bad = client.get("/order/non_existent_order_id_404")
    assert res_bad.status_code == 404


def test_tts_endpoint(monkeypatch=None):
    from unittest.mock import patch
    fake_wav = b"RIFF" + b"\x00" * 2000
    with patch("elevenlabs_service.ElevenLabsTTSService.synthesize", return_value={
        "audio_bytes": fake_wav,
        "engine": "elevenlabs",
        "voice": "EXAVITQu4vr4xnSDxMaL",
        "lang": "en",
        "sample_rate": 24000,
        "content_type": "audio/wav",
    }):
        resp = client.post("/tts", json={"text": "Welcome to The Atom Prasadam"})
        assert resp.status_code == 200
        assert resp.headers.get("content-type") == "audio/wav"
        assert resp.headers.get("x-tts-engine") == "elevenlabs"
        assert resp.headers.get("x-sample-rate") == "24000"
        assert resp.content[:4] == b"RIFF"
        assert len(resp.content) > 1000


def test_tts_status_endpoint():
    resp = client.get("/tts/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["primary_provider"] == "elevenlabs"
    assert data["active_engine"] == "elevenlabs"
    assert data["fallback_provider"] == "none"
    assert data["kokoro_enabled"] is False
    assert data["sample_rate"] == 24000


def test_tts_empty_request_returns_400():
    resp = client.post("/tts", json={"text": ""})
    assert resp.status_code == 400


def test_stt_empty_file_handling():
    files = {"file": ("empty.webm", b"", "audio/webm")}
    resp = client.post("/stt", files=files)
    assert resp.status_code == 200
    assert resp.json()["success"] is False


def test_screen_sync_endpoint():
    session_id = f"test-screen-{uuid.uuid4()}"
    res1 = client.post("/screen", json={"screen": "categories", "section": None, "session_id": session_id})
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["success"] is True
    assert d1["screen"] == "categories"
    assert d1["seq"] == 1

    res2 = client.post("/screen", json={"screen": "menu_items", "section": "dose_special", "session_id": session_id})
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["screen"] == "menu_items"
    assert d2["section"] == "dose_special"
    assert d2["seq"] == 2


if __name__ == "__main__":
    test_health_endpoint()
    test_start_session_contract()
    test_menu_sections_endpoint()
    test_section_items_integrity()
    test_menu_review_queue()
    test_menu_item_endpoint()
    test_cart_endpoints()
    test_cart_item_patch_endpoint()
    test_order_complete_endpoint()
    test_menu_invalid_section_id_returns_404()
    test_menu_item_optional_fields_and_aliases()
    test_cart_rejects_uncatalogued_item_id()
    test_cart_ignores_client_supplied_price()
    test_cart_rejects_invalid_quantities()
    test_cart_patch_set_quantity_and_invalid_actions()
    test_cart_session_isolation()
    test_cart_session_header_resolution()
    test_cart_idempotency()
    test_cart_concurrency()
    test_order_unavailable_item_at_checkout_rollback()
    test_order_idempotency_avoids_duplicate_orders()
    test_order_payment_status_distinction()
    test_order_retrieval_by_number_and_hash()
    test_tts_endpoint()
    test_tts_status_endpoint()
    test_tts_empty_request_returns_400()
    test_stt_empty_file_handling()
    test_screen_sync_endpoint()
    print("All backend tests passed successfully!")


