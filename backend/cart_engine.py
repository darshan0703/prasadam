"""
Deterministic Cart Execution Engine for TheAtom Prasadam POS.

Pure, authoritative cart math, availability validation, and line-item mutations
shared across tool execution and REST endpoints.
"""

from typing import Any, Dict, List, Optional, Tuple


def calculate_cart_totals(cart: List[Dict[str, Any]]) -> Tuple[int, float]:
    """Computes authoritative item count and sum total from line items."""
    item_count = sum(int(i.get("quantity", 1)) for i in cart)
    total = round(sum(float(i.get("price", 0)) * int(i.get("quantity", 1)) for i in cart), 2)
    return item_count, total


def _make_cart_line(cat_item: Dict[str, Any], quantity: int) -> Dict[str, Any]:
    unit_price = float(cat_item["price"])
    return {
        "id": cat_item["id"],
        "item_id": cat_item["id"],
        "name": cat_item["name"],
        "price": unit_price,
        "quantity": quantity,
        "subtotal": round(unit_price * quantity, 2),
        "image": cat_item.get("image", ""),
        "section_id": cat_item.get("section_id", ""),
        "category": cat_item.get("category"),
        "kannadaName": cat_item.get("kannadaName"),
        "kannada_name": cat_item.get("kannada_name"),
    }


def _find_cart_index(cart: List[Dict[str, Any]], item_id: Optional[str]) -> int:
    if not item_id:
        return -1
    for idx, entry in enumerate(cart):
        if entry.get("id") == item_id or entry.get("item_id") == item_id:
            return idx
    return -1


def apply_cart_actions(
    cart: List[Dict[str, Any]],
    actions: List[Dict[str, Any]],
    all_items_by_id: Dict[str, Dict[str, Any]],
    max_qty: int = 99,
) -> Dict[str, Any]:
    """
    Executes validated cart mutation actions against a working cart copy using
    authoritative server catalogue prices and availability rules.

    Safety invariants:
    - Independent actions support partial success (valid ops apply, invalid ops report in rejected).
    - `replace_cart_item` is internally atomic: both removal and addition must succeed on a clone.
    - `remove_from_cart` and `set_quantity` on items absent from the cart explicitly reject (never silent no-op or silent insert).
    """
    working_cart: List[Dict[str, Any]] = [dict(i) for i in (cart or []) if isinstance(i, dict)]
    applied: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for action in actions or []:
        action_type = action.get("type") if isinstance(action, dict) else getattr(action, "type", None)
        payload = action.get("payload", {}) if isinstance(action, dict) else getattr(action, "payload", {})
        payload = payload or {}

        if action_type == "add_to_cart":
            item_id = payload.get("id")
            try:
                qty = int(payload.get("quantity", 1))
            except (TypeError, ValueError):
                qty = 0

            cat_item = all_items_by_id.get(item_id)
            if not cat_item:
                rejected.append({"type": action_type, "id": item_id, "reason": f"Item '{item_id}' not found in menu catalogue"})
                continue
            if cat_item.get("available") is False or cat_item.get("requires_review") is True:
                rejected.append({"type": action_type, "id": item_id, "name": cat_item["name"], "reason": f"{cat_item['name']} is currently unavailable"})
                continue
            if qty <= 0 or qty > max_qty:
                rejected.append({"type": action_type, "id": item_id, "name": cat_item["name"], "reason": f"Quantity must be between 1 and {max_qty}"})
                continue

            idx = _find_cart_index(working_cart, item_id)
            unit_price = float(cat_item["price"])
            if idx >= 0:
                existing = working_cart[idx]
                new_total_qty = int(existing.get("quantity", 1)) + qty
                if new_total_qty > max_qty:
                    rejected.append({"type": action_type, "id": item_id, "name": cat_item["name"], "reason": f"Maximum quantity ({max_qty}) exceeded"})
                    continue
                existing["quantity"] = new_total_qty
                existing["price"] = unit_price
                existing["subtotal"] = round(new_total_qty * unit_price, 2)
            else:
                working_cart.append(_make_cart_line(cat_item, qty))
            applied.append({"type": action_type, "id": item_id, "quantity": qty, "name": cat_item["name"], "unit_price": unit_price})

        elif action_type == "remove_from_cart":
            rem_id = payload.get("id")
            idx = _find_cart_index(working_cart, rem_id)
            if idx < 0:
                cat_name = (all_items_by_id.get(rem_id) or {}).get("name") or rem_id
                rejected.append({"type": action_type, "id": rem_id, "reason": f"{cat_name} is not in your cart"})
                continue
            removed_entry = working_cart.pop(idx)
            applied.append({
                "type": action_type,
                "id": rem_id,
                "name": removed_entry.get("name", rem_id),
                "removed_quantity": int(removed_entry.get("quantity", 1)),
            })

        elif action_type == "set_quantity":
            target_id = payload.get("id")
            try:
                new_qty = int(payload.get("quantity", 1))
            except (TypeError, ValueError):
                rejected.append({"type": action_type, "id": target_id, "reason": "Invalid quantity"})
                continue

            idx = _find_cart_index(working_cart, target_id)
            if idx < 0:
                cat_name = (all_items_by_id.get(target_id) or {}).get("name") or target_id
                rejected.append({"type": action_type, "id": target_id, "reason": f"{cat_name} is not currently in your cart"})
                continue

            if new_qty < 0 or new_qty > max_qty:
                rejected.append({"type": action_type, "id": target_id, "reason": f"Quantity must be between 0 and {max_qty}"})
                continue

            entry = working_cart[idx]
            if new_qty == 0:
                working_cart.pop(idx)
                applied.append({"type": action_type, "id": target_id, "quantity": 0, "name": entry.get("name", target_id)})
            else:
                cur_qty = int(entry.get("quantity", 1))
                cat_item = all_items_by_id.get(target_id)
                if new_qty > cur_qty and cat_item:
                    if cat_item.get("available") is False or cat_item.get("requires_review") is True:
                        rejected.append({"type": action_type, "id": target_id, "name": cat_item["name"], "reason": f"{cat_item['name']} is currently unavailable"})
                        continue
                unit_price = float(cat_item["price"]) if cat_item else float(entry.get("price", 0))
                entry["price"] = unit_price
                entry["quantity"] = new_qty
                entry["subtotal"] = round(new_qty * unit_price, 2)
                applied.append({"type": action_type, "id": target_id, "quantity": new_qty, "name": entry.get("name", target_id), "unit_price": unit_price})

        elif action_type == "replace_cart_item":
            remove_id = payload.get("remove_id")
            add_id = payload.get("add_id")
            try:
                add_qty = int(payload.get("add_quantity", 1))
            except (TypeError, ValueError):
                add_qty = 0

            rem_idx = _find_cart_index(working_cart, remove_id)
            if rem_idx < 0:
                rem_name = (all_items_by_id.get(remove_id) or {}).get("name") or remove_id
                rejected.append({"type": action_type, "remove_id": remove_id, "add_id": add_id, "reason": f"Cannot replace: {rem_name} is not in your cart"})
                continue

            add_cat = all_items_by_id.get(add_id)
            if not add_cat:
                rejected.append({"type": action_type, "remove_id": remove_id, "add_id": add_id, "reason": f"Replacement item '{add_id}' not found in menu catalogue"})
                continue
            if add_cat.get("available") is False or add_cat.get("requires_review") is True:
                rejected.append({"type": action_type, "remove_id": remove_id, "add_id": add_id, "name": add_cat["name"], "reason": f"Cannot replace: {add_cat['name']} is currently unavailable"})
                continue
            if add_qty <= 0 or add_qty > max_qty:
                rejected.append({"type": action_type, "remove_id": remove_id, "add_id": add_id, "reason": f"Replacement quantity must be between 1 and {max_qty}"})
                continue

            clone_cart = [dict(i) for i in working_cart]
            removed_entry = clone_cart.pop(rem_idx)
            existing_add_idx = _find_cart_index(clone_cart, add_id)
            unit_price = float(add_cat["price"])
            if existing_add_idx >= 0:
                existing_add = clone_cart[existing_add_idx]
                merged_qty = int(existing_add.get("quantity", 1)) + add_qty
                if merged_qty > max_qty:
                    rejected.append({"type": action_type, "remove_id": remove_id, "add_id": add_id, "reason": f"Maximum quantity ({max_qty}) exceeded for {add_cat['name']}"})
                    continue
                existing_add["quantity"] = merged_qty
                existing_add["price"] = unit_price
                existing_add["subtotal"] = round(merged_qty * unit_price, 2)
            else:
                clone_cart.append(_make_cart_line(add_cat, add_qty))

            working_cart = clone_cart
            applied.append({
                "type": action_type,
                "remove_id": remove_id,
                "remove_name": removed_entry.get("name", remove_id),
                "add_id": add_id,
                "add_name": add_cat["name"],
                "add_quantity": add_qty,
                "unit_price": unit_price,
            })

        elif action_type == "clear_cart":
            working_cart = []
            applied.append({"type": action_type})

    item_count, total = calculate_cart_totals(working_cart)
    return {
        "cart": working_cart,
        "cart_count": item_count,
        "cart_total": total,
        "applied": applied,
        "rejected": rejected,
    }
