"""
Deterministic POS Tool Inventory & Validation Boundary for TheAtom Prasadam Cashier.

All menu lookups, pricing calculations, availability checks, cart mutations,
navigation updates, and checkout/clear-cart boundaries live here as strict,
authoritative backend operations invoked via native LLM tool calls.
"""

import re
import time
import json
import difflib
import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, ConfigDict, model_validator

from conversation_memory import SessionConversationMemory, project_clarification_for_llm
from perf_instrumentation import get_current_perf_record, perf_span

logger = logging.getLogger("prasadam.cashier_tools")


# ==============================================================================
# Authoritative Cart Execution Engine
# ==============================================================================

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

            # Perform on a transactional clone first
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


# ==============================================================================
# Strict Pydantic Argument Models for POS Tools
# ==============================================================================

class BrowseOrSearchMenuArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Optional[str] = None
    category_id: Optional[str] = None
    section_id: Optional[str] = None
    dietary_filter: Optional[str] = None  # "jain" or "pure_veg"
    spice_level: Optional[str] = Field(default=None, pattern="^(none|mild|medium|spicy)$")
    serving_temperature: Optional[str] = Field(default=None, pattern="^(hot|warm|chilled|room_temperature)$")
    sort_by: Optional[str] = "relevance"  # "relevance" | "price_asc" | "price_desc"
    max_price: Optional[float] = None
    include_unavailable: bool = False
    mode: str = Field(default="order", pattern="^(order|browse)$")
    intended_quantity: int = Field(default=1, ge=1, le=99)
    limit: int = Field(default=25, ge=1, le=35)


class GetItemDetailsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: Optional[str] = None
    item_name: Optional[str] = None


class GetCartAndCompareArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    compare_item_ids: Optional[List[str]] = None
    budget: Optional[float] = None


class GetRestaurantPolicyOrOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str = Field(
        default="general_info",
        pattern="^(dietary_and_jain|hours_and_service|payment_methods|order_status|general_info)$",
    )
    order_id: Optional[str] = None


class ModifyCartOpArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: str = Field(..., pattern="^(add|remove|set_quantity|replace)$")
    item_id: Optional[str] = None
    quantity: Optional[int] = Field(default=None, ge=0, le=99)
    remove_item_id: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_fields(cls, data: Any) -> Any:
        """Normalizes legacy add_item_id/add_quantity aliases into the canonical contract."""
        if not isinstance(data, dict):
            return data
        d = dict(data)
        op = d.get("op")
        add_item_id = d.pop("add_item_id", None)
        add_quantity = d.pop("add_quantity", None)

        if op in ("add", "set_quantity", "replace"):
            if not d.get("item_id") and add_item_id:
                d["item_id"] = add_item_id
            if op in ("add", "replace") and d.get("quantity") is None and add_quantity is not None:
                d["quantity"] = add_quantity
        elif op == "remove":
            if not d.get("item_id") and d.get("remove_item_id"):
                d["item_id"] = d.pop("remove_item_id")
            else:
                d.pop("remove_item_id", None)
        return d

    @model_validator(mode="after")
    def _validate_op_contract(self) -> "ModifyCartOpArgs":
        if self.op == "add":
            if not (self.item_id and self.item_id.strip()):
                raise ValueError("'item_id' is required for op='add'.")
            if self.remove_item_id is not None:
                raise ValueError("'remove_item_id' is only valid for op='replace'.")
            if self.quantity is not None and self.quantity < 1:
                raise ValueError("'quantity' must be >= 1 for op='add'.")
        elif self.op == "remove":
            if not (self.item_id and self.item_id.strip()):
                raise ValueError("'item_id' is required for op='remove'.")
            if self.remove_item_id is not None:
                raise ValueError("'remove_item_id' is only valid for op='replace'.")
        elif self.op == "set_quantity":
            if not (self.item_id and self.item_id.strip()):
                raise ValueError("'item_id' is required for op='set_quantity'.")
            if self.quantity is None:
                raise ValueError("'quantity' is required for op='set_quantity'.")
            if self.remove_item_id is not None:
                raise ValueError("'remove_item_id' is only valid for op='replace'.")
        elif self.op == "replace":
            if not (self.remove_item_id and self.remove_item_id.strip()):
                raise ValueError("'remove_item_id' is required for op='replace'.")
            if not (self.item_id and self.item_id.strip()):
                raise ValueError("'item_id' (replacement item ID to add) is required for op='replace'.")
            if self.quantity is not None and self.quantity < 1:
                raise ValueError("'quantity' must be >= 1 for op='replace'.")
        return self


class ModifyCartArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operations: List[ModifyCartOpArgs] = Field(..., min_length=1, max_length=10)


class PendingClarificationRequestArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1)
    quantity: int = Field(default=1, ge=1, le=99)


class NavigateKioskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_screen: str = Field(
        ...,
        pattern="^(home|categories|subcategories|menu_items|product|clarification|cart|previous)$",
    )
    category_id: Optional[str] = None
    section_id: Optional[str] = None
    item_id: Optional[str] = None
    clarification_query: Optional[str] = None
    intended_quantity: int = Field(default=1, ge=1, le=99)
    clarification_question: Optional[str] = None
    candidate_item_ids: Optional[List[str]] = None
    pending_requests: Optional[List[PendingClarificationRequestArgs]] = None


class ResolveClarificationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = Field(default="select", pattern="^(select|cancel)$")
    item_id: Optional[str] = None
    order_quantity: Optional[int] = Field(default=None, ge=1, le=99)


class CheckoutControlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = Field(
        ...,
        pattern="^(initiate_checkout|cancel_checkout|request_clear_cart|confirm_clear_cart)$",
    )


class FindAndOrderItemSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1)
    quantity: int = Field(default=1, ge=1, le=99)
    dietary_filter: Optional[str] = Field(default=None, pattern="^(jain|pure_veg)$")
    spice_level: Optional[str] = Field(default=None, pattern="^(none|mild|medium|spicy)$")
    serving_temperature: Optional[str] = Field(default=None, pattern="^(hot|warm|chilled|room_temperature)$")


class FindAndOrderItemsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: List[FindAndOrderItemSpec] = Field(..., min_length=1, max_length=10)


# ==============================================================================
# Clean Flat Tool Declarations (Gemini + Groq Compatible)
# ==============================================================================

TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "find_and_order_items",
        "description": (
            "This is an ADD-ONLY ordering tool. NEVER use it to remove, cancel, delete or reduce quantities of existing cart items. "
            "Use modify_cart for all cart reductions and removals. "
            "Adds unambiguous requested dishes or beverages directly to the cart in ONE step and opens clarification automatically for ambiguous items."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Dish or drink name in English/menu form (e.g. 'Paneer Masala Dosa', 'Masala Dosa', 'Black Coffee')."},
                            "quantity": {"type": "integer", "description": "Quantity (1-99, default 1)."},
                            "dietary_filter": {"type": "string", "enum": ["jain", "pure_veg"]},
                            "spice_level": {"type": "string", "enum": ["none", "mild", "medium", "spicy"]},
                            "serving_temperature": {"type": "string", "enum": ["hot", "warm", "chilled", "room_temperature"]},
                        },
                        "required": ["query"],
                    },
                }
            },
            "required": ["items"],
        },
    },
    {
        "name": "browse_or_search_menu",
        "description": (
            "Browse or filter menu sections, categories, or dishes when customer asks what exists or filters attributes "
            "(NOT for ordering a named dish). Pass section_id whenever a matching leaf section applies; use category_id "
            "only when browsing across a multi-section macro-group. Returns canonical item IDs, names, INR prices, and attributes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Dish, ingredient, or style keywords (e.g. 'Paneer', 'Coffee', 'Masala Dosa'). Empty '' lists full section/category."},
                "category_id": {"type": "string", "description": "Multi-section macro-group ID from CATALOGUE DIRECTORY only when no single leaf section_id covers the request."},
                "section_id": {"type": "string", "description": "Leaf section ID from CATALOGUE DIRECTORY (prefer this whenever a specific section covers the ask, e.g. 'meals', 'sweet_items', 'indian_curries', 'hot_beverages', 'indian_breads_roti', 'dose_special')."},
                "dietary_filter": {"type": "string", "enum": ["jain", "pure_veg"]},
                "spice_level": {"type": "string", "enum": ["none", "mild", "medium", "spicy"]},
                "serving_temperature": {"type": "string", "enum": ["hot", "warm", "chilled", "room_temperature"]},
                "sort_by": {"type": "string", "enum": ["relevance", "price_asc", "price_desc"]},
                "max_price": {"type": "number", "description": "Max unit price in INR."},
                "include_unavailable": {"type": "boolean", "description": "True to include unavailable items."},
                "mode": {
                    "type": "string",
                    "enum": ["order", "browse"],
                    "description": "'browse' when viewing categories, exploring options, or filtering; use find_and_order_items instead when ordering dishes or drinks.",
                },
                "intended_quantity": {"type": "integer", "description": "Requested quantity (default 1) when mode='order'."},
                "limit": {"type": "integer", "description": "Max results (1-35, default 25)."},
            },
        },
    },
    {
        "name": "get_item_details",
        "description": "Answer a question about a dish's ingredients, allergens, spice, or description ONLY (never use to order or add food).",
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {"type": "string", "description": "Canonical item ID."},
                "item_name": {"type": "string", "description": "Catalog dish name if item_id unknown."},
            },
        },
    },
    {
        "name": "get_cart_and_compare",
        "description": "Inspect live cart (items, quantities, prices, total), compare 2+ items, or check a budget.",
        "parameters": {
            "type": "object",
            "properties": {
                "compare_item_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Canonical item IDs to compare.",
                },
                "budget": {"type": "number", "description": "Budget in INR."},
            },
        },
    },
    {
        "name": "get_restaurant_policy_or_order",
        "description": "Get restaurant policies (dietary/Jain, hours, payment) or look up a placed order by UUID or P-xxxx ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "enum": ["dietary_and_jain", "hours_and_service", "payment_methods", "order_status", "general_info"],
                },
                "order_id": {"type": "string", "description": "Order ID / P-xxxx when topic='order_status'."},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "modify_cart",
        "description": (
            "Modify existing cart items or add/swap by canonical item_id from LIVE AUTHORITATIVE CART. "
            "Use op='remove' to delete an entire item line, op='set_quantity' to reduce an item's quantity or set its exact remaining quantity "
            "(e.g., removing 1 unit from quantity 2 -> op='set_quantity', quantity=1; quantity=0 deletes the line), "
            "op='add' to add/increment, or op='replace' to swap items atomically."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": ["remove", "set_quantity", "replace", "add"],
                                "description": "'remove' deletes entire item line; 'set_quantity' reduces or sets exact remaining quantity (0 removes); 'replace' swaps items; 'add' adds units.",
                            },
                            "item_id": {
                                "type": "string",
                                "description": "Canonical item_id from LIVE AUTHORITATIVE CART (or new item_id when op='replace').",
                            },
                            "quantity": {
                                "type": "integer",
                                "description": "Remaining quantity (0-99) for op='set_quantity' (e.g. 1 when lowering 2->1); units to add (1-99) for add/replace.",
                            },
                            "remove_item_id": {
                                "type": "string",
                                "description": "Existing cart item_id to remove when op='replace'.",
                            },
                        },
                        "required": ["op"],
                    },
                }
            },
            "required": ["operations"],
        },
    },
    {
        "name": "navigate_kiosk",
        "description": (
            "Navigate the kiosk screen and update displayed items. "
            "Prefer target_screen='menu_items' with section_id whenever a leaf menu section can be displayed directly "
            "(or a group has only 1 section). Use target_screen='subcategories' with category_id ONLY for broad "
            "multi-section groups needing subsection selection. "
            "Use target_screen='clarification' ONLY for genuinely ambiguous item orders; "
            "never use it for a single unambiguous dish or read-only browse results."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_screen": {
                    "type": "string",
                    "enum": ["home", "categories", "subcategories", "menu_items", "product", "clarification", "cart", "previous"],
                },
                "category_id": {"type": "string", "description": "Required for target_screen='subcategories' (multi-section macro-groups only)."},
                "section_id": {"type": "string", "description": "Required for target_screen='menu_items' (direct item-list section page)."},
                "item_id": {"type": "string", "description": "Required for target_screen='product'."},
                "clarification_query": {"type": "string", "description": "Dish query when target_screen='clarification'."},
                "intended_quantity": {"type": "integer", "description": "Requested quantity (default 1)."},
                "clarification_question": {"type": "string", "description": "Clarification question for customer."},
                "candidate_item_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional canonical candidate item IDs.",
                },
                "pending_requests": {
                    "type": "array",
                    "description": "Optional remaining queued items to clarify next.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Dish query."},
                            "quantity": {"type": "integer", "description": "Quantity (1-99)."},
                        },
                        "required": ["query", "quantity"],
                    },
                },
            },
            "required": ["target_screen"],
        },
    },
    {
        "name": "resolve_clarification",
        "description": "Select or cancel an active clarification option with preserved quantity and advance any queued item.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["select", "cancel"]},
                "item_id": {"type": "string", "description": "Chosen candidate item_id when action='select'."},
                "order_quantity": {"type": "integer", "description": "Override quantity only if customer explicitly changed it."},
            },
            "required": ["action"],
        },
    },
    {
        "name": "checkout_control",
        "description": "Control checkout ('initiate_checkout', 'cancel_checkout') or confirmation-gated clear ('request_clear_cart' before 'confirm_clear_cart'). Never claim payment finished.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["initiate_checkout", "cancel_checkout", "request_clear_cart", "confirm_clear_cart"],
                }
            },
            "required": ["action"],
        },
    },
]

READ_ONLY_TOOLS = {
    "browse_or_search_menu",
    "get_item_details",
    "get_cart_and_compare",
    "get_restaurant_policy_or_order",
}

TOOL_DECLARATIONS_BY_NAME: Dict[str, Dict[str, Any]] = {
    t["name"]: t for t in TOOL_DECLARATIONS
}

# MCP-ready capability metadata for state-aware dynamic exposure
TOOL_CAPABILITY_METADATA: Dict[str, Dict[str, Any]] = {
    "browse_or_search_menu": {"domain": "discovery", "mcp_group": "catalog", "read_only": True},
    "get_item_details": {"domain": "details", "mcp_group": "catalog", "read_only": True},
    "get_cart_and_compare": {"domain": "cart_read", "mcp_group": "cart", "read_only": True},
    "get_restaurant_policy_or_order": {"domain": "policy_order", "mcp_group": "policy", "read_only": True},
    "modify_cart": {"domain": "cart_mutate", "mcp_group": "cart", "read_only": False},
    "navigate_kiosk": {"domain": "navigation", "mcp_group": "navigation", "read_only": False},
    "resolve_clarification": {"domain": "clarification", "mcp_group": "clarification", "read_only": False},
    "checkout_control": {"domain": "checkout", "mcp_group": "checkout", "read_only": False},
    "find_and_order_items": {"domain": "composite_order", "mcp_group": "order", "read_only": False},
}


class ToolCapabilityRegistry:
    """
    Central, MCP-ready capability registry selecting the minimal valid subset of POS tools
    for each LLM round strictly from authoritative session state, pending clarification,
    cart contents, and completed turn outcomes. Never uses utterance keyword/regex matching.
    """

    @staticmethod
    def _filter_decls(names: List[str]) -> List[Dict[str, Any]]:
        seen = set()
        out: List[Dict[str, Any]] = []
        for n in names:
            if n not in seen and n in TOOL_DECLARATIONS_BY_NAME:
                seen.add(n)
                out.append(TOOL_DECLARATIONS_BY_NAME[n])
        return out

    @classmethod
    def get_round1_tool_names(
        cls,
        *,
        current_screen: str,
        memory: SessionConversationMemory,
        cart_count: int,
    ) -> List[str]:
        """Determines state-valid initial capabilities while keeping topic switching open."""
        has_clar = bool(memory.get_clarification_state())
        in_checkout_confirm = (current_screen == "cart" and bool(memory.pending_checkout))
        has_shown_or_discussed = bool(
            memory.last_options_shown
            or memory.selected_item_id
            or memory.recently_discussed_items
            or has_clar
        )

        names: List[str] = ["find_and_order_items", "browse_or_search_menu", "navigate_kiosk"]

        # Product details stay available everywhere except final payment confirmation on cart
        if not in_checkout_confirm:
            names.append("get_item_details")

        # Cart comparison / inspection is relevant when cart has items, checkout/cart is active, or 2+ items shown
        if (
            cart_count > 0
            or current_screen == "cart"
            or memory.pending_checkout
            or len(memory.last_options_shown or []) >= 2
            or len(memory.recently_discussed_items or []) >= 2
        ):
            names.append("get_cart_and_compare")

        # Policy/order lookup omitted during clarification or active checkout confirmation unless order exists
        if (not has_clar and not in_checkout_confirm) or bool(memory.last_order_number):
            names.append("get_restaurant_policy_or_order")

        # Cart mutations require either existing cart items or visible/discussed candidate IDs in context
        if cart_count > 0 or has_shown_or_discussed:
            names.append("modify_cart")

        # Clarification resolution is exposed ONLY when clarification is actively pending
        if has_clar:
            names.append("resolve_clarification")

        # Checkout / clear-cart controls require non-empty cart or pending checkout/clear flag
        if cart_count > 0 or memory.pending_checkout or memory.pending_clear_cart:
            names.append("checkout_control")

        return names

    @classmethod
    def select_tools_for_turn_round(
        cls,
        *,
        round_idx: int,
        current_screen: str,
        memory: SessionConversationMemory,
        cart_count: int,
        exec_ctx: "TurnExecutionContext",
        fact_correction_pending: bool = False,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Returns (tool_declarations, tool_choice) for the given loop round."""
        if fact_correction_pending:
            return [], "none"

        if round_idx == 0:
            return cls._filter_decls(
                cls.get_round1_tool_names(
                    current_screen=current_screen,
                    memory=memory,
                    cart_count=cart_count,
                )
            ), "auto"

        last_outcomes = exec_ctx.round_tool_outcomes[-1] if exec_ctx.round_tool_outcomes else []
        if not last_outcomes:
            return cls._filter_decls(
                cls.get_round1_tool_names(
                    current_screen=current_screen,
                    memory=memory,
                    cart_count=cart_count,
                )
            ), "auto"

        # 1. Self-recovery when any tool call in the prior round failed or returned arg errors
        any_failed = any(not o.get("ok", False) for o in last_outcomes)
        if any_failed:
            recovery = cls.get_round1_tool_names(
                current_screen=current_screen,
                memory=memory,
                cart_count=cart_count,
            )
            for o in last_outcomes:
                if o.get("name") in TOOL_DECLARATIONS_BY_NAME and o["name"] not in recovery:
                    recovery.append(o["name"])
            # Keep browse_or_search_menu available when item lookup by ID/name failed
            if any(o.get("name") == "get_item_details" for o in last_outcomes) and "browse_or_search_menu" not in recovery:
                recovery.append("browse_or_search_menu")
            return cls._filter_decls(recovery), "auto"

        # 2. Analyze successful tool outcomes from the latest round
        names_called = {o["name"] for o in last_outcomes}
        browse_outcomes = [o for o in last_outcomes if o["name"] == "browse_or_search_menu"]
        modified_item_ids: set[str] = set()
        for o in last_outcomes:
            if o["name"] == "modify_cart":
                for ap in (o.get("result") or {}).get("applied") or []:
                    if ap.get("id"):
                        modified_item_ids.add(ap["id"])
                    if ap.get("add_id"):
                        modified_item_ids.add(ap["add_id"])

        next_names: List[str] = []

        # 2a. Clarification cancel may accompany a replacement order in the same utterance
        if any(
            o["name"] == "resolve_clarification" and (o.get("args") or {}).get("action") == "cancel"
            for o in last_outcomes
        ):
            r1 = cls.get_round1_tool_names(
                current_screen=memory.active_screen or current_screen,
                memory=memory,
                cart_count=cart_count,
            )
            r1 = [n for n in r1 if n != "resolve_clarification"]
            return cls._filter_decls(r1), "auto"

        # 2b. Check whether any browse_or_search_menu result requires follow-up action
        browse_order_ambig = False
        browse_order_unadded_exact = False
        browse_order_not_found = False
        browse_discovery_needs_nav = False

        for bo in browse_outcomes:
            b_args = bo.get("args") or {}
            b_res = bo.get("result") or {}
            b_mode = b_args.get("mode", "order")
            r_status = b_res.get("resolution_status")

            if b_mode == "order" and r_status in ("ambiguous", "pack_ambiguity"):
                if "navigate_kiosk" not in names_called:
                    browse_order_ambig = True
            elif b_mode == "order" and r_status == "unambiguous":
                ex_id = b_res.get("exact_item_id")
                if ex_id and ex_id not in modified_item_ids:
                    browse_order_unadded_exact = True
            elif b_mode == "order" and r_status == "not_found":
                browse_order_not_found = True
            elif r_status in ("clarification_refreshed", "browse_selection"):
                # Clarification candidates updated or filtered browse selection already opened; allow detail/cart follow-up without menu_items nav
                if r_status == "browse_selection":
                    next_names.extend(["get_item_details", "modify_cart"])
            elif r_status == "not_found" and b_mode == "browse":
                # Keep current screen intact when a narrowed browse filter finds no matches, while allowing item detail check
                next_names.append("get_item_details")
            elif (
                (b_mode == "browse" and r_status != "not_found")
                or r_status in ("browse", "category_browse", "attribute_matches")
                or (r_status is None and bool(b_args.get("section_id") or b_args.get("category_id")))
            ):
                if (
                    "navigate_kiosk" not in names_called
                    and not exec_ctx.ui_mutated_in_turn
                    and not exec_ctx._clarification_refreshed_in_turn
                    and not exec_ctx._browse_selection_in_turn
                ):
                    browse_discovery_needs_nav = True

        if browse_order_ambig:
            next_names.extend(["navigate_kiosk", "modify_cart", "get_item_details"])
        if browse_order_unadded_exact:
            next_names.extend(["modify_cart", "navigate_kiosk"])
            if cart_count > 0:
                next_names.append("checkout_control")
        if browse_discovery_needs_nav:
            next_names.extend(["navigate_kiosk", "get_item_details", "get_cart_and_compare", "modify_cart"])
        if browse_order_not_found and not next_names and exec_ctx.round_tool_outcomes.__len__() == 1:
            next_names.extend(["browse_or_search_menu", "navigate_kiosk"])

        # 2c. Standalone cart review (get_cart_and_compare without navigation) may open cart next
        if (
            "get_cart_and_compare" in names_called
            and "navigate_kiosk" not in names_called
            and "modify_cart" not in names_called
            and (memory.active_screen or current_screen) != "cart"
            and not exec_ctx.ui_mutated_in_turn
        ):
            next_names.extend(["navigate_kiosk", "modify_cart"])
            if cart_count > 0:
                next_names.append("checkout_control")

        # 2d. Ambiguous get_item_details by name may clarify or inspect individual IDs
        if any(
            o["name"] == "get_item_details" and bool((o.get("result") or {}).get("ambiguous"))
            for o in last_outcomes
        ):
            next_names.extend(["get_item_details", "navigate_kiosk", "browse_or_search_menu"])

        if next_names:
            return cls._filter_decls(next_names), "auto"

        # 3. Deterministic terminal completion: final natural-language verbalization only (0 tool bytes)
        return [], "none"


# ==============================================================================
# Domain-Agnostic Catalog Ranking Helpers (Zero Phrase/Synonym Dictionaries)
# ==============================================================================

def _norm_tokens(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9\u0C80-\u0CFF]+", " ", (text or "").lower()).strip()
    return [t for t in cleaned.split() if t]


def _extract_pack_info(name: str) -> Tuple[str, Optional[int]]:
    """
    Splits trailing structural pack size like 'Idly (2)' -> ('Idly', 2)
    without stripping non-numeric qualifiers such as '(Evening After 4 PM)'.
    """
    raw = (name or "").strip()
    m = re.search(r"\s*\((\d+)\)\s*$", raw)
    if m:
        base = raw[: m.start()].strip()
        return base, int(m.group(1))
    return raw, None


_VOWEL_RE = re.compile(r"[aeiouy]+")


@lru_cache(maxsize=16384)
def _word_similarity(a: str, b: str, *, allow_translit: bool = True) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a.endswith("s") and len(a) > 3 and a[:-1] == b:
        return 0.96
    if b.endswith("s") and len(b) > 3 and b[:-1] == a:
        return 0.96
    if a.endswith("ies") and len(a) > 4 and b.endswith("y") and a[:-3] == b[:-1]:
        return 0.96
    if b.endswith("ies") and len(b) > 4 and a.endswith("y") and b[:-3] == a[:-1]:
        return 0.96
    if a.endswith("es") and len(a) > 4 and a[:-2] == b:
        return 0.95
    if b.endswith("es") and len(b) > 4 and b[:-2] == a:
        return 0.95
    a_sing = a[:-1] if (a.endswith("s") and len(a) > 3) else a
    b_sing = b[:-1] if (b.endswith("s") and len(b) > 3) else b
    ratio = max(
        difflib.SequenceMatcher(None, a, b).ratio(),
        difflib.SequenceMatcher(None, a_sing, b_sing).ratio(),
    )
    if allow_translit:
        # Bounded boost for vowel transliteration differences (dosa/dose, dosas/dose, idli/idly, vada/vade)
        cons_a = _VOWEL_RE.sub("", a_sing)
        cons_b = _VOWEL_RE.sub("", b_sing)
        if cons_a and cons_a == cons_b and a_sing[0] == b_sing[0] and ratio >= 0.72:
            ratio = max(ratio, 0.90)
    return ratio


def _score_name_match(query: str, item: Dict[str, Any]) -> Tuple[float, str, Optional[int], Optional[int]]:
    """
    Computes strict dish-name match tier distinct from broad culinary attributes.
    Returns (score, tier, query_pack, item_pack).
    """
    q_clean = re.sub(r"\s+", " ", (query or "").strip().lower())
    if not q_clean:
        return 0.0, "none", None, None

    q_base, q_pack = _extract_pack_info(q_clean)
    name_raw = item.get("name") or ""
    item_base_raw, item_pack = _extract_pack_info(name_raw)

    name_lower = name_raw.lower()
    base_lower = item_base_raw.lower()
    item_id_clean = (item.get("id") or "").replace("_", " ").lower()
    kname = (item.get("kannadaName") or item.get("kannada_name") or "").lower()

    if q_clean == name_lower or q_clean == (item.get("id") or "").lower() or (kname and q_clean == kname):
        tier = "exact_pack" if (q_pack is not None and item_pack == q_pack) else "exact_base"
        return 1.0, tier, q_pack, item_pack

    q_toks = _norm_tokens(q_base)
    base_toks = _norm_tokens(base_lower)
    if not q_toks:
        return 0.0, "none", q_pack, item_pack

    # Exact base token alignment (handles plural & vowel transliterations like 'maddur vadas' -> 'maddur vada')
    if len(q_toks) == len(base_toks):
        pair_sims = [_word_similarity(qt, bt) for qt, bt in zip(q_toks, base_toks)]
        if all(s >= 0.85 for s in pair_sims):
            avg_sim = sum(pair_sims) / len(pair_sims)
            if q_pack is not None and item_pack == q_pack:
                return min(1.0, 0.995 + 0.005 * avg_sim), "exact_pack", q_pack, item_pack
            if q_pack is not None and item_pack != q_pack:
                return round(0.89 + 0.01 * avg_sim, 4), "phrase", q_pack, item_pack
            return round(0.97 + 0.02 * avg_sim, 4), "exact_base", q_pack, item_pack

    # Contiguous sub-phrase match inside item base name (e.g. 'masala dosa' in all 7 masala dosas)
    if len(q_toks) <= len(base_toks):
        for start in range(len(base_toks) - len(q_toks) + 1):
            window = base_toks[start : start + len(q_toks)]
            if all(_word_similarity(qt, bt) >= 0.85 for qt, bt in zip(q_toks, window)):
                if q_pack is not None and item_pack != q_pack:
                    return 0.87, "all_tokens", q_pack, item_pack
                return 0.93, "phrase", q_pack, item_pack

    # Unordered all-token match across item name tokens (e.g. 'onion masala dosa' -> 'Ghee Rava Onion Masala Dosa')
    id_toks = _norm_tokens(item_id_clean)
    name_all_toks = base_toks if base_toks else id_toks
    per_tok_best = [max((_word_similarity(qt, bt) for bt in name_all_toks), default=0.0) for qt in q_toks]
    if all(s >= 0.86 for s in per_tok_best):
        return round(0.86 + 0.04 * (sum(per_tok_best) / len(per_tok_best)), 4), "all_tokens", q_pack, item_pack

    if kname and q_clean in kname:
        return 0.93, "phrase", q_pack, item_pack

    return 0.0, "none", q_pack, item_pack


def _score_catalog_item(
    query: str,
    item: Dict[str, Any],
    section_names: Dict[str, Dict[str, str]],
) -> float:
    name_score, _, _, _ = _score_name_match(query, item)
    if name_score > 0.0:
        return name_score

    q_clean = re.sub(r"\s+", " ", (query or "").strip().lower())
    if not q_clean:
        return 0.0

    name = (item.get("name") or "").lower()
    item_id = (item.get("id") or "").replace("_", " ").lower()
    kname = (item.get("kannadaName") or item.get("kannada_name") or "").lower()
    sec_id = item.get("section_id") or ""
    sec_meta = section_names.get(sec_id, {})
    sec_en = (sec_meta.get("canonical_name") or "").lower()
    sec_kn = (sec_meta.get("kannada_name") or "").lower()
    cat_name = (item.get("category") or "").lower()

    q_toks = _norm_tokens(q_clean)
    if not q_toks:
        return 0.0

    item_toks = _norm_tokens(f"{name} {item_id} {kname}")
    ctx_toks = _norm_tokens(f"{sec_en} {sec_kn} {cat_name}")
    pk = item.get("product_knowledge") or {}
    pk_text = " ".join([
        str(item.get("description") or ""),
        " ".join(pk.get("common_ingredients") or []),
        str(pk.get("preparation_method") or ""),
        " ".join(pk.get("taste_profile") or []),
        str(pk.get("spice_level") or ""),
        str(pk.get("sweetness_level") or ""),
        str(pk.get("serving_temperature") or ""),
        str(pk.get("regional_context") or ""),
    ])
    pk_toks = _norm_tokens(pk_text)

    best_matches = []
    ctx_hits = 0
    pk_hits = 0
    for qt in q_toks:
        best_it = max((_word_similarity(qt, it_tok) for it_tok in item_toks), default=0.0)
        best_ctx = max((_word_similarity(qt, ct) for ct in ctx_toks), default=0.0)
        best_pk = max((_word_similarity(qt, pt, allow_translit=False) for pt in pk_toks), default=0.0)
        best_matches.append(best_it)
        if best_ctx >= 0.82:
            ctx_hits += 1
        if best_pk >= 0.88:
            pk_hits += 1

    avg_item = sum(best_matches) / len(q_toks)
    strong_item_hits = sum(1 for s in best_matches if s >= 0.78)
    coverage = strong_item_hits / len(q_toks)

    if strong_item_hits > 0:
        return round(
            0.40 * coverage
            + 0.28 * avg_item
            + 0.06 * (ctx_hits / len(q_toks))
            + 0.08 * (pk_hits / len(q_toks)),
            4,
        )
    if pk_hits == len(q_toks) or (len(q_toks) == 1 and pk_hits > 0):
        return round(0.45 + 0.22 * (pk_hits / len(q_toks)) + 0.05 * (ctx_hits / len(q_toks)), 4)
    if ctx_hits > 0 and ctx_hits == len(q_toks):
        return round(0.44 + 0.12 * avg_item, 4)

    seq_score = difflib.SequenceMatcher(None, q_clean, name).ratio()
    return round(seq_score * 0.72, 4) if seq_score >= 0.65 else 0.0


def _build_clarification_question(query: str, intended_quantity: int = 1) -> str:
    clean_q = re.sub(r"\s+", " ", (query or "").strip())
    if not clean_q:
        return "Which option would you like?"
    titled = " ".join(w.capitalize() if not w.isupper() else w for w in clean_q.split())
    return f"Which {titled} would you like?"


_QUERY_FILLER_TOKENS = frozenset({
    "only", "just", "purely", "solely", "with", "based", "items", "item",
    "options", "option", "varieties", "variety", "types", "type", "all",
    "me", "show", "give", "list", "find", "have", "what", "which", "any",
    "the", "a", "an", "in", "of", "for", "do", "you", "and", "or",
})


def _extract_browse_subset_tokens(
    query: str,
    *,
    section_id: Optional[str],
    category_id: Optional[str],
    section_meta: Dict[str, Dict[str, str]],
    category_meta: Dict[str, Dict[str, Any]],
    matching_sections: List[Dict[str, Any]],
    matching_categories: List[Dict[str, Any]],
) -> List[str]:
    """
    Derives discriminating subset tokens at runtime by removing closed-class grammar fillers
    and container tokens when scoped to a section/category or when the entire query
    names a section/category (broad category browse).
    """
    q_toks = _norm_tokens(query)
    if not q_toks:
        return []

    non_filler_toks = [qt for qt in q_toks if qt not in _QUERY_FILLER_TOKENS]
    if not non_filler_toks:
        return []

    if section_id and section_id in section_meta:
        sm = section_meta[section_id]
        sec_container = _norm_tokens(f"{sm.get('canonical_name') or ''} {sm.get('kannada_name') or ''}")
        return [
            qt for qt in non_filler_toks
            if not any(_word_similarity(qt, ct) >= 0.85 for ct in sec_container)
        ]

    if category_id and category_id in category_meta:
        cm = category_meta[category_id]
        cat_en = (cm.get("title_english") or "").lower().strip()
        cat_kn = (cm.get("title_kannada") or "").lower().strip()
        q_clean = re.sub(r"\s+", " ", (query or "").strip().lower())
        if difflib.SequenceMatcher(None, q_clean, cat_en).ratio() >= 0.82 or (cat_kn and q_clean == cat_kn):
            return []
        for sid in cm.get("sections") or []:
            sm = section_meta.get(sid) or {}
            sec_container = _norm_tokens(f"{sm.get('canonical_name') or ''} {sm.get('kannada_name') or ''}")
            if sec_container and all(any(_word_similarity(qt, ct) >= 0.85 for ct in sec_container) for qt in non_filler_toks):
                return []
        return non_filler_toks

    # When no explicit section/category scope was supplied, only strip matched section/category
    # words if the ENTIRE query is a section/category reference (broad browse, e.g. 'dosas' or 'snacks').
    # Multi-term queries like 'masala dosa' or 'paneer curries' retain all tokens so cross-category
    # confusion (e.g. Masala Dosa matching Veg Pepper Masala) cannot happen.
    matched_container_toks: set[str] = set()
    for ms in matching_sections or []:
        sid = ms.get("section_id")
        sm = section_meta.get(sid or "") or {}
        matched_container_toks.update(_norm_tokens(f"{sm.get('canonical_name') or ''} {sm.get('kannada_name') or ''}"))
    for mc in matching_categories or []:
        cid = mc.get("category_id")
        cm = category_meta.get(cid or "") or {}
        matched_container_toks.update(_norm_tokens(f"{cm.get('title_english') or ''} {cm.get('title_kannada') or ''}"))

    if matched_container_toks and all(
        any(_word_similarity(qt, ct) >= 0.85 for ct in matched_container_toks)
        for qt in non_filler_toks
    ):
        return []

    return non_filler_toks


def _filter_browse_subset_items(
    subset_toks: List[str],
    pool: List[Dict[str, Any]],
    section_meta: Dict[str, Dict[str, str]],
    category_meta: Dict[str, Dict[str, Any]],
    menu_order_map: Optional[Dict[str, int]] = None,
    *,
    include_unavailable: bool = False,
) -> List[Dict[str, Any]]:
    """
    Domain-agnostic subset matcher requiring every discriminating token to match
    item names, descriptions, culinary attributes, or item container context, with
    high-precision primary-name separation when multiple primary matches exist.
    """
    if not subset_toks:
        return list(pool)

    ord_map = menu_order_map or {}
    prim_matches: List[Tuple[float, int, Dict[str, Any]]] = []
    sec_matches: List[Tuple[float, int, Dict[str, Any]]] = []

    for it in pool:
        is_avail = it.get("available") is not False and it.get("requires_review") is not True
        if not include_unavailable and not is_avail:
            continue

        base_name, _ = _extract_pack_info(it.get("name") or "")
        id_clean = (it.get("id") or "").replace("_", " ").lower()
        kname = (it.get("kannadaName") or it.get("kannada_name") or "").lower()
        sec_id = it.get("section_id") or ""
        sm = section_meta.get(sec_id) or {}
        pcat = sm.get("parent_category") or ""
        cm = category_meta.get(pcat) or {}

        pk = it.get("product_knowledge") or {}
        desc_text = " ".join([
            str(it.get("description") or ""),
            " ".join(pk.get("common_ingredients") or []),
            str(pk.get("preparation_method") or ""),
            " ".join(pk.get("taste_profile") or []),
            str(pk.get("spice_level") or ""),
            str(pk.get("sweetness_level") or ""),
            str(pk.get("serving_temperature") or ""),
        ])

        prim_toks = _norm_tokens(f"{base_name} {id_clean} {kname}")
        desc_toks = _norm_tokens(desc_text)
        cont_toks = _norm_tokens(
            f"{sm.get('canonical_name') or ''} {sm.get('kannada_name') or ''} "
            f"{it.get('category') or ''} {cm.get('title_english') or ''} {cm.get('title_kannada') or ''}"
        )

        all_ok = True
        any_content_hit = False
        all_primary_or_cont = True
        score_sum = 0.0

        for qt in subset_toks:
            has_kn = any("\u0c80" <= ch <= "\u0cff" for ch in qt)
            s_prim = max((_word_similarity(qt, pt, allow_translit=True) for pt in prim_toks), default=0.0)
            s_desc = max((_word_similarity(qt, dt, allow_translit=False) for dt in desc_toks), default=0.0)
            s_cont = max((_word_similarity(qt, ct, allow_translit=True) for ct in cont_toks), default=0.0)
            if has_kn and kname and qt in kname:
                s_prim = max(s_prim, 0.96)
            if has_kn and qt in (sm.get("kannada_name") or "").lower():
                s_cont = max(s_cont, 0.96)

            prim_ok = s_prim >= 0.86
            desc_ok = s_desc >= 0.90
            cont_ok = s_cont >= 0.86

            if not (prim_ok or desc_ok or cont_ok):
                all_ok = False
                break
            if prim_ok or desc_ok:
                any_content_hit = True
            if not (prim_ok or cont_ok):
                all_primary_or_cont = False
            score_sum += max(s_prim if prim_ok else 0.0, 0.72 * s_desc if desc_ok else 0.0, 0.55 * s_cont if cont_ok else 0.0)

        if not (all_ok and any_content_hit):
            continue

        pos = ord_map.get(it["id"], 9999)
        avg_sc = score_sum / len(subset_toks)
        if all_primary_or_cont:
            prim_matches.append((avg_sc, pos, it))
        else:
            sec_matches.append((avg_sc, pos, it))

    prim_matches.sort(key=lambda r: (-round(r[0], 3), r[1], r[2]["name"]))
    sec_matches.sort(key=lambda r: (-round(r[0], 3), r[1], r[2]["name"]))

    if len(prim_matches) >= 2:
        return [r[2] for r in prim_matches]
    return [r[2] for r in (prim_matches + sec_matches)]


def _build_clarification_option(
    item: Dict[str, Any],
    section_names: Dict[str, Dict[str, str]],
    intended_quantity: int = 1,
) -> Dict[str, Any]:
    view = _compact_item_view(
        item,
        section_names,
        include_section_name=True,
        include_description=True,
        culinary_fields=("taste_profile",),
    )
    view["image"] = item.get("image") or item.get("image_url")
    view["is_veg"] = bool(item.get("is_veg", True))
    _, pack_size = _extract_pack_info(item.get("name") or "")
    view["pack_size"] = pack_size

    qty = max(1, int(intended_quantity or 1))
    if pack_size is not None and pack_size > 1:
        pack_fit = qty // pack_size if (qty >= pack_size and qty % pack_size == 0) else None
        default_qty = pack_fit if pack_fit else 1
        opts: List[Dict[str, Any]] = []
        if pack_fit:
            opts.append({
                "order_quantity": pack_fit,
                "label": f"{pack_fit} pack ({qty} pcs total)",
            })
        if qty != default_qty:
            opts.append({
                "order_quantity": qty,
                "label": f"{qty} packs ({qty * pack_size} pcs total)",
            })
        elif pack_fit is None:
            opts.append({
                "order_quantity": 1,
                "label": f"1 pack ({pack_size} pcs per pack)",
            })
        view["default_order_quantity"] = default_qty
        view["pack_note"] = f"Sold as pack of {pack_size} pieces"
        view["quantity_options"] = opts
    else:
        view["default_order_quantity"] = qty
        view["pack_note"] = "1 piece per unit" if pack_size == 1 else None
        view["quantity_options"] = None
    return view


def _match_products_for_order(
    query: str,
    pool: List[Dict[str, Any]],
    section_names: Dict[str, Dict[str, str]],
    menu_order_map: Optional[Dict[str, int]] = None,
    *,
    intended_quantity: int = 1,
    include_unavailable: bool = True,
    include_attr_matches: bool = False,
) -> Dict[str, Any]:
    """
    Domain-agnostic matcher distinguishing exact single-variety matches from broader
    or multi-variety ambiguities without relying on cheapest-price tie-breaking.
    """
    order_map = menu_order_map or {}
    q_clean = re.sub(r"\s+", " ", (query or "").strip().lower())
    q_base, q_pack = _extract_pack_info(q_clean)
    q_toks = _norm_tokens(q_base)

    name_records: List[Dict[str, Any]] = []
    attr_records: List[Dict[str, Any]] = []

    for it in pool:
        is_avail = it.get("available") is not False and it.get("requires_review") is not True
        n_score, tier, _, item_pack = _score_name_match(query, it)
        pos = order_map.get(it["id"], 9999)
        if n_score >= 0.85:
            if is_avail or include_unavailable:
                base_raw, _ = _extract_pack_info(it.get("name") or "")
                name_records.append({
                    "item": it,
                    "score": n_score,
                    "tier": tier,
                    "base_key": " ".join(_norm_tokens(base_raw)),
                    "pack_size": item_pack,
                    "available": is_avail,
                    "pos": pos,
                })
        else:
            sc = _score_catalog_item(query, it, section_names)
            if is_avail and sc >= 0.42:
                attr_records.append({"item": it, "score": sc, "tier": "attr", "available": is_avail, "pos": pos})
            elif not is_avail and include_unavailable and sc >= 0.72:
                attr_records.append({"item": it, "score": sc, "tier": "attr", "available": is_avail, "pos": pos})

    # If explicit attribute filters are active (e.g. spice_level='mild', max_price), combine
    # name matches and culinary-knowledge attribute matches cleanly for browsing.
    if include_attr_matches and (name_records or attr_records):
        seen_ids = set()
        merged_records: List[Dict[str, Any]] = []
        combined = sorted(
            name_records + attr_records,
            key=lambda r: (0 if r["available"] else 1, -r["score"], r["pos"], r["item"]["name"]),
        )
        for rec in combined:
            iid = rec["item"]["id"]
            if iid not in seen_ids:
                seen_ids.add(iid)
                merged_records.append(rec)
        return {
            "resolution_status": "attribute_matches",
            "exact_item_id": None,
            "effective_quantity": None,
            "candidates": [r["item"] for r in merged_records],
            "all_scores": [(r["score"], r["item"]) for r in merged_records],
            "clarification_question": None,
        }

    # If genuine dish-name matches exist, exclude weaker culinary-description overlaps cleanly
    if name_records:
        name_records.sort(
            key=lambda r: (
                0 if r["available"] else 1,
                -r["score"],
                r["pos"],
                r["item"]["name"],
            )
        )
        avail_recs = [r for r in name_records if r["available"]]
        unavail_recs = [r for r in name_records if not r["available"]]
        exact_recs = [r for r in name_records if r["tier"] in ("exact_pack", "exact_base")]
        exact_avail = [r for r in exact_recs if r["available"]]

        avail_bases = {r["base_key"] for r in avail_recs}
        exact_avail_bases = {r["base_key"] for r in exact_avail}
        all_items_ordered = [r["item"] for r in name_records]

        resolution_status = "ambiguous"
        exact_item_id: Optional[str] = None
        effective_qty: Optional[int] = None
        candidates = all_items_ordered

        # Helper to resolve single-variety pack choices honestly
        def _resolve_single_variety(recs: List[Dict[str, Any]]) -> Tuple[str, Optional[str], Optional[int], List[Dict[str, Any]]]:
            qty = max(1, int(intended_quantity or 1))
            if q_pack is not None:
                pack_hits = [r for r in recs if r["pack_size"] == q_pack]
                if len(pack_hits) == 1:
                    return "unambiguous", pack_hits[0]["item"]["id"], qty, [pack_hits[0]["item"]]
            if len(recs) == 1:
                only = recs[0]
                psz = only["pack_size"]
                if psz is None or psz == 1:
                    return "unambiguous", only["item"]["id"], qty, [only["item"]]
                # Sold only as multi-piece pack (e.g. Rava Vada (2)) -> do not guess piece count vs plate count
                return "pack_ambiguity", None, None, [only["item"]]

            # Multiple SKUs of the exact same variety differing by pack count (e.g. Maddur Vada (1) vs (2))
            single_sku = next((r for r in recs if r["pack_size"] == 1), None)
            multi_skus = [r for r in recs if (r["pack_size"] or 1) > 1]
            if single_sku and qty == 1:
                return "unambiguous", single_sku["item"]["id"], 1, [single_sku["item"]]
            if single_sku and qty > 1 and not any(qty % (m["pack_size"] or 2) == 0 for m in multi_skus):
                return "unambiguous", single_sku["item"]["id"], qty, [single_sku["item"]]
            return "pack_ambiguity", None, None, [r["item"] for r in recs]

        if not avail_recs and unavail_recs:
            resolution_status = "unavailable_only"
            candidates = all_items_ordered
        elif q_pack is not None and len(exact_avail) == 1 and exact_avail[0]["pack_size"] == q_pack:
            resolution_status = "unambiguous"
            exact_item_id = exact_avail[0]["item"]["id"]
            effective_qty = max(1, int(intended_quantity or 1))
            candidates = [exact_avail[0]["item"]]
        elif len(q_toks) == 1 and (len(avail_bases) > 1 or (avail_recs and unavail_recs)):
            # Single-token dish noun with conflicting varieties (e.g. 'vada', 'coffee', 'dosa', 'idli')
            resolution_status = "ambiguous"
            candidates = all_items_ordered
        elif len(exact_avail) > 0 and len(exact_avail_bases) == 1 and (len(q_toks) >= 2 or (len(avail_bases) == 1 and not unavail_recs)):
            # Multi-word exact canonical dish match (e.g. 'Maddur Vada', 'Black Coffee', 'Ghee Plain Dosa', 'Dal Fry')
            # OR single-word unique dish with only 1 SKU (e.g. 'Jamoon')
            resolution_status, exact_item_id, effective_qty, candidates = _resolve_single_variety(exact_avail)
        elif len(avail_recs) == 1 and len(unavail_recs) == 0:
            resolution_status, exact_item_id, effective_qty, candidates = _resolve_single_variety(avail_recs)
        else:
            resolution_status = "ambiguous"
            candidates = all_items_ordered

        return {
            "resolution_status": resolution_status,
            "exact_item_id": exact_item_id,
            "effective_quantity": effective_qty,
            "candidates": candidates,
            "all_scores": [(r["score"], r["item"]) for r in name_records],
            "clarification_question": (
                _build_clarification_question(query, intended_quantity)
                if resolution_status in ("ambiguous", "pack_ambiguity")
                else None
            ),
        }

    # Attribute / category / fallback search when no direct dish-name match exists
    attr_records.sort(key=lambda r: (0 if r["available"] else 1, -r["score"], r["pos"], r["item"]["name"]))
    if attr_records:
        return {
            "resolution_status": "attribute_matches",
            "exact_item_id": None,
            "effective_quantity": None,
            "candidates": [r["item"] for r in attr_records],
            "all_scores": [(r["score"], r["item"]) for r in attr_records],
            "clarification_question": None,
        }

    return {
        "resolution_status": "not_found",
        "exact_item_id": None,
        "effective_quantity": None,
        "candidates": [],
        "all_scores": [],
        "clarification_question": None,
    }


def _compact_item_view(
    item: Dict[str, Any],
    section_names: Dict[str, Dict[str, str]],
    *,
    include_full_knowledge: bool = False,
    include_description: bool = False,
    include_section_name: bool = False,
    culinary_fields: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    available = item.get("available") is not False and item.get("requires_review") is not True
    sec_id = item.get("section_id") or ""
    sec_meta = section_names.get(sec_id, {})
    view: Dict[str, Any] = {
        "id": item["id"],
        "name": item["name"],
        "price": float(item["price"]),
        "section_id": sec_id,
        "available": available,
    }
    if include_section_name:
        view["section_name"] = sec_meta.get("canonical_name") or item.get("category") or sec_id
    if item.get("kannadaName"):
        view["kannadaName"] = item["kannadaName"]
    if item.get("requires_review"):
        view["requires_review"] = True
        if item.get("review_reason"):
            view["review_reason"] = item["review_reason"]
    if include_description and item.get("description"):
        view["description"] = item["description"]

    pk = item.get("product_knowledge")
    if isinstance(pk, dict) and pk:
        if include_full_knowledge:
            view["product_knowledge"] = pk
        elif culinary_fields:
            summary = {k: pk.get(k) for k in culinary_fields if pk.get(k) is not None}
            if summary:
                view["culinary_summary"] = summary
    return view


def _slim_clarification_for_llm(
    clar_payload: Optional[Dict[str, Any]],
    *,
    active_screen: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Delegates to canonical compact clarification projection so tool outputs and
    prompt interaction state stay minimal while preserving authoritative UI data.
    """
    return project_clarification_for_llm(clar_payload, active_screen=active_screen) or {}


# ==============================================================================
# Per-Turn Tool Execution Coordinator & POS Tool Handlers
# ==============================================================================

class TurnExecutionContext:
    """
    Holds isolated state for a single customer /message turn while the unified
    tool loop executes multiple tool calls safely and deterministically.
    """

    def __init__(
        self,
        *,
        session_id: str,
        all_items: Dict[str, Dict[str, Any]],
        menu_structure: List[Dict[str, Any]],
        section_items_db: Dict[str, List[Dict[str, Any]]],
        initial_cart: List[Dict[str, Any]],
        cart_mutator: Optional[Any],
        orders_store: Optional[Dict[str, Any]],
        memory: SessionConversationMemory,
        state: Dict[str, Any],
    ):
        self.session_id = session_id
        self.all_items = all_items
        self.menu_structure = menu_structure
        self.section_items_db = section_items_db
        self.cart: List[Dict[str, Any]] = [dict(i) for i in (initial_cart or []) if isinstance(i, dict)]
        self.cart_mutator = cart_mutator
        self.orders_store = orders_store or {}
        self.memory = memory
        self.state = state

        self.section_meta: Dict[str, Dict[str, str]] = {}
        self.category_meta: Dict[str, Dict[str, Any]] = {}
        self.menu_order_map: Dict[str, int] = {}
        order_idx = 0
        for grp in menu_structure or []:
            gid = grp["id"]
            self.category_meta[gid] = {
                "id": gid,
                "title_english": grp.get("title_english"),
                "title_kannada": grp.get("title_kannada"),
                "sections": [s["id"] for s in grp.get("sections", [])],
            }
            for sec in grp.get("sections", []):
                sid = sec["id"]
                self.section_meta[sid] = {
                    "id": sid,
                    "parent_category": gid,
                    "canonical_name": sec.get("canonical_name"),
                    "kannada_name": sec.get("kannada_name"),
                }
                for raw_it in (section_items_db.get(sid) or []):
                    iid = raw_it.get("id")
                    if iid and iid not in self.menu_order_map:
                        self.menu_order_map[iid] = order_idx
                        order_idx += 1

        self.ui_actions: List[Dict[str, Any]] = []
        self.tool_trace: List[Dict[str, Any]] = []
        self._dedupe_signatures: set[str] = set()
        self._mutated_op_signatures: set[str] = set()
        self.last_intent: Optional[str] = None
        self.target_screen: Optional[str] = None
        self.target_section_id: Optional[str] = None
        self.target_category_id: Optional[str] = None
        self.focused_item_id: Optional[str] = None
        self.last_browse_options: Optional[List[Dict[str, Any]]] = None
        self.requires_confirmation: bool = False
        self.response_data_extras: Dict[str, Any] = {}
        self.cart_mutated_in_turn: bool = False
        self.ui_mutated_in_turn: bool = False
        self._starting_screen: str = memory.active_screen or "home"
        self._clarification_refreshed_in_turn: bool = False
        self._browse_selection_in_turn: bool = False
        self.round_tool_outcomes: List[List[Dict[str, Any]]] = []

    def _clarification_scope_sets(self, clar: Optional[Dict[str, Any]]) -> Tuple[set[str], set[str]]:
        """Derives the section and macro-category IDs associated with an active clarification."""
        if not isinstance(clar, dict):
            return set(), set()
        sec_ids = {s for s in (clar.get("clarification_section_ids") or []) if s}
        cat_ids = {c for c in (clar.get("clarification_category_ids") or []) if c}
        for opt in clar.get("options") or []:
            if not isinstance(opt, dict):
                continue
            sid = opt.get("section_id") or (self.all_items.get(opt.get("id") or "") or {}).get("section_id")
            if sid:
                sec_ids.add(sid)
                pcat = (self.section_meta.get(sid) or {}).get("parent_category")
                if pcat:
                    cat_ids.add(pcat)
        return sec_ids, cat_ids

    def _build_clarification_state_payload(
        self,
        *,
        question: str,
        query: str,
        original_query: str,
        original_qty: int,
        option_views: List[Dict[str, Any]],
        origin_screen: str,
        origin_cat: Optional[str],
        origin_sec: Optional[str],
        pending_queue: List[Dict[str, Any]],
        resolved_so_far: List[Dict[str, Any]],
        discovery_query: Optional[str] = None,
        mode: str = "selecting",
        purpose: str = "disambiguate_order",
        clar_secs: Optional[set[str]] = None,
        clar_cats: Optional[set[str]] = None,
    ) -> Dict[str, Any]:
        """Constructs authoritative UI clarification payload preserving original pending request metadata."""
        inferred_secs: set[str] = set(clar_secs or set())
        inferred_cats: set[str] = set(clar_cats or set())
        for opt in option_views:
            sid = opt.get("section_id")
            if sid:
                inferred_secs.add(sid)
                pcat = (self.section_meta.get(sid) or {}).get("parent_category")
                if pcat:
                    inferred_cats.add(pcat)

        payload: Dict[str, Any] = {
            "active": True,
            "clarification_active": True,
            "question": question,
            "query": query,
            "original_query": original_query,
            "requested_quantity": original_qty,
            "original_requested_quantity": original_qty,
            "discovery_query": discovery_query,
            "mode": mode,
            "purpose": purpose,
            "origin_screen": origin_screen,
            "origin_category_id": origin_cat,
            "origin_section_id": origin_sec,
            "clarification_section_ids": sorted(inferred_secs),
            "clarification_category_ids": sorted(inferred_cats),
            "options": option_views,
            "pending_requests": pending_queue,
            "resolved_selections": resolved_so_far,
        }
        return payload

    def _apply_clarification_state_to_turn(self, clar_payload: Dict[str, Any], *, is_refresh: bool = False) -> None:
        """Applies authoritative clarification payload to memory and turn UI actions cleanly."""
        self.memory.clear_browse_selection()
        option_views = list(clar_payload.get("options") or [])
        prompt_label = clar_payload.get("discovery_query") or clar_payload.get("query") or clar_payload.get("question") or ""
        self.memory.set_pending_clarification(
            [o["id"] for o in option_views if o.get("id")],
            prompt=prompt_label,
            clarification_data=clar_payload,
        )
        self.memory.set_last_options_shown(option_views)
        self.memory.update_screen_context(screen="clarification")
        self.memory.pending_order_quantity = int(
            clar_payload.get("original_requested_quantity") or clar_payload.get("requested_quantity") or 1
        )
        self.target_screen = "clarification"
        self.target_section_id = None
        self.target_category_id = None
        self.last_intent = "clarify_item"
        self.requires_confirmation = True
        self.ui_mutated_in_turn = True
        if is_refresh:
            self._clarification_refreshed_in_turn = True
        # Supersede any stale menu/category navigation action queued earlier in the same turn
        self.ui_actions = [
            a for a in self.ui_actions
            if not (isinstance(a, dict) and a.get("type") == "navigate")
        ]
        self.response_data_extras.pop("section_id", None)
        self.response_data_extras.pop("category_id", None)
        self.response_data_extras.pop("options", None)
        self.response_data_extras["clarification"] = clar_payload
        self.ui_actions.append({
            "type": "navigate",
            "payload": {"screen": "clarification", "clarification": clar_payload},
        })

    def _refresh_clarification_candidates(
        self,
        prior_clar: Dict[str, Any],
        matched_items: List[Dict[str, Any]],
        *,
        discovery_query: str,
        question: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Refreshes active clarification candidate options in place without losing the original pending order."""
        orig_query = prior_clar.get("original_query") or prior_clar.get("query") or "item"
        orig_qty = max(1, int(prior_clar.get("original_requested_quantity") or prior_clar.get("requested_quantity") or 1))
        clar_secs, clar_cats = self._clarification_scope_sets(prior_clar)
        option_views = [
            _build_clarification_option(it, self.section_meta, orig_qty)
            for it in matched_items[:35]
        ]
        q_text = (question or "").strip() or (
            f"Showing options for {discovery_query} (pending: {orig_query} ×{orig_qty}). Which one would you like?"
        )
        clar_payload = self._build_clarification_state_payload(
            question=q_text,
            query=prior_clar.get("query") or orig_query,
            original_query=orig_query,
            original_qty=orig_qty,
            option_views=option_views,
            origin_screen=prior_clar.get("origin_screen") or "categories",
            origin_cat=prior_clar.get("origin_category_id"),
            origin_sec=prior_clar.get("origin_section_id"),
            pending_queue=list(prior_clar.get("pending_requests") or []),
            resolved_so_far=list(prior_clar.get("resolved_selections") or []),
            discovery_query=discovery_query,
            mode="exploring",
            purpose="exploring_alternatives",
            clar_secs=clar_secs,
            clar_cats=clar_cats,
        )
        self._apply_clarification_state_to_turn(clar_payload, is_refresh=True)
        return clar_payload

    def _build_browse_selection_payload(
        self,
        *,
        matched_items: List[Dict[str, Any]],
        label: str,
        query_text: str,
    ) -> Dict[str, Any]:
        """Builds an isolated filtered-browse payload without mutating cart or pending order clarification."""
        prior_browse = self.memory.get_browse_selection()
        prior_clar = self.memory.get_clarification_state()

        if isinstance(prior_browse, dict) and prior_browse.get("origin_screen"):
            origin_screen = prior_browse["origin_screen"]
            origin_cat = prior_browse.get("origin_category_id")
            origin_sec = prior_browse.get("origin_section_id")
        elif self._starting_screen and self._starting_screen != "clarification":
            origin_screen = self._starting_screen
            origin_cat = self.memory.active_category
            origin_sec = self.memory.active_section
        elif prior_clar:
            origin_screen = "clarification"
            origin_cat = prior_clar.get("origin_category_id")
            origin_sec = prior_clar.get("origin_section_id")
        else:
            origin_screen = "categories"
            origin_cat = self.memory.active_category
            origin_sec = self.memory.active_section

        option_views = [
            _build_clarification_option(it, self.section_meta, 1)
            for it in matched_items[:35]
        ]
        inferred_secs = sorted({opt.get("section_id") for opt in option_views if opt.get("section_id")})
        inferred_cats = sorted({
            (self.section_meta.get(sid) or {}).get("parent_category")
            for sid in inferred_secs
            if (self.section_meta.get(sid) or {}).get("parent_category")
        })
        payload: Dict[str, Any] = {
            "active": True,
            "clarification_active": True,
            "display_mode": "browse_selection",
            "mode": "browse_selection",
            "purpose": "browse_filtered_items",
            "read_only": True,
            "question": f"Showing {label}" if label else "Matching Menu Items",
            "query": query_text or label,
            "discovery_query": label,
            "requested_quantity": 1,
            "origin_screen": origin_screen,
            "origin_category_id": origin_cat,
            "origin_section_id": origin_sec,
            "clarification_section_ids": inferred_secs,
            "clarification_category_ids": inferred_cats,
            "options": option_views,
            "pending_requests": [],
            "resolved_selections": [],
        }
        if isinstance(prior_clar, dict) and prior_clar.get("active"):
            payload["has_pending_order"] = True
            payload["pending_order_summary"] = {
                "query": prior_clar.get("original_query") or prior_clar.get("query"),
                "quantity": int(prior_clar.get("original_requested_quantity") or prior_clar.get("requested_quantity") or 1),
            }
        return payload

    def _apply_browse_selection_to_turn(self, browse_payload: Dict[str, Any]) -> None:
        """Applies filtered browse selection to memory & UI navigation without touching pending_clarification."""
        option_views = list(browse_payload.get("options") or [])
        self.memory.set_browse_selection(browse_payload)
        self.memory.set_last_options_shown(option_views)
        self.memory.update_screen_context(screen="clarification")
        self.target_screen = "clarification"
        self.target_section_id = None
        self.target_category_id = None
        self.last_intent = "menu_query"
        self.ui_mutated_in_turn = True
        self._browse_selection_in_turn = True
        self.ui_actions = [
            a for a in self.ui_actions
            if not (isinstance(a, dict) and a.get("type") == "navigate")
        ]
        self.response_data_extras.pop("section_id", None)
        self.response_data_extras.pop("category_id", None)
        self.response_data_extras.pop("options", None)
        self.response_data_extras["clarification"] = browse_payload
        self.ui_actions.append({
            "type": "navigate",
            "payload": {"screen": "clarification", "clarification": browse_payload},
        })

    def begin_round(self) -> None:
        self.round_tool_outcomes.append([])

    def record_external_tool_outcome(
        self,
        name: str,
        raw_args: Optional[Dict[str, Any]],
        result: Dict[str, Any],
    ) -> None:
        if not self.round_tool_outcomes:
            self.round_tool_outcomes.append([])
        self.round_tool_outcomes[-1].append({
            "name": name,
            "args": dict(raw_args or {}),
            "ok": bool(result.get("success", False) or result.get("partial_success", False)),
            "result": result,
        })

    def execute_tool(self, name: str, raw_args: Dict[str, Any]) -> Dict[str, Any]:
        """Validates arguments with Pydantic, enforces per-turn dedupe/idempotency, and runs tool."""
        try:
            canon_args = json.dumps(raw_args or {}, sort_keys=True, ensure_ascii=False)
        except Exception:
            canon_args = str(raw_args)
        dedupe_key = f"{name}:{canon_args}"

        if dedupe_key in self._dedupe_signatures:
            cnt, tot = calculate_cart_totals(self.cart)
            dup_res = {
                "success": True,
                "duplicate_prevented": True,
                "note": f"Identical call to {name} already executed in this turn.",
                "cart_count": cnt,
                "cart_total": tot,
            }
            self.record_external_tool_outcome(name, raw_args, dup_res)
            return dup_res

        handlers = {
            "browse_or_search_menu": (BrowseOrSearchMenuArgs, self._handle_browse_or_search),
            "get_item_details": (GetItemDetailsArgs, self._handle_get_item_details),
            "get_cart_and_compare": (GetCartAndCompareArgs, self._handle_get_cart_and_compare),
            "get_restaurant_policy_or_order": (GetRestaurantPolicyOrOrderArgs, self._handle_get_policy_or_order),
            "modify_cart": (ModifyCartArgs, self._handle_modify_cart),
            "navigate_kiosk": (NavigateKioskArgs, self._handle_navigate_kiosk),
            "resolve_clarification": (ResolveClarificationArgs, self._handle_resolve_clarification),
            "checkout_control": (CheckoutControlArgs, self._handle_checkout_control),
            "find_and_order_items": (FindAndOrderItemsArgs, self._handle_find_and_order_items),
        }

        if name not in handlers:
            err_res = {"success": False, "error": f"Unknown tool '{name}'."}
            self.record_external_tool_outcome(name, raw_args, err_res)
            return err_res

        model_cls, fn = handlers[name]
        try:
            parsed = model_cls.model_validate(raw_args or {})
        except Exception as exc:
            err_msg = f"Invalid arguments for {name}: {exc}"
            self.tool_trace.append({"name": name, "ok": False, "summary": err_msg[:120]})
            err_res = {"success": False, "error": err_msg}
            self.record_external_tool_outcome(name, raw_args, err_res)
            return err_res

        t_tool0 = time.perf_counter()
        with perf_span("tool_execution", f"tool:{name}") as tool_meta:
            result = fn(parsed)
            if tool_meta is not None:
                tool_meta.update({
                    "ok": bool(result.get("success", True)),
                    "summary": (result.get("_trace_summary") or "")[:120],
                })
        tool_dur_ms = (time.perf_counter() - t_tool0) * 1000.0
        perf_rec = get_current_perf_record()
        if perf_rec:
            perf_rec.record_tool_call({
                "name": name,
                "duration_ms": round(tool_dur_ms, 3),
                "ok": bool(result.get("success", True)),
                "summary": (result.get("_trace_summary") or "")[:120],
            })
        if result.get("success") is True or result.get("partial_success") is True:
            self._dedupe_signatures.add(dedupe_key)
        self.tool_trace.append({
            "name": name,
            "ok": bool(result.get("success", True)),
            "summary": result.get("_trace_summary") or "",
        })
        result.pop("_trace_summary", None)
        self.record_external_tool_outcome(name, raw_args, result)
        return result

    def _commit_cart_actions(self, actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        t_cart0 = time.perf_counter()
        with perf_span("cart_modification", "commit_cart_actions", meta={"ops_count": len(actions)}) as c_meta:
            if self.cart_mutator is not None:
                snapshot = self.cart_mutator(actions)
            else:
                snapshot = apply_cart_actions(self.cart, actions, self.all_items)
            self.cart = [dict(i) for i in snapshot.get("cart", [])]
            if self.cart_mutator is None:
                self.state["offline_cart"] = list(self.cart)
            if c_meta is not None:
                c_meta.update({
                    "applied": len(snapshot.get("applied") or []),
                    "rejected": len(snapshot.get("rejected") or []),
                    "cart_count": int(snapshot.get("cart_count") or 0),
                })
        cart_dur_ms = (time.perf_counter() - t_cart0) * 1000.0
        perf_rec = get_current_perf_record()
        if perf_rec:
            perf_rec.record_cart_modification({
                "ops_count": len(actions),
                "applied": len(snapshot.get("applied") or []),
                "rejected": len(snapshot.get("rejected") or []),
                "duration_ms": round(cart_dur_ms, 3),
            })
        return snapshot

    # ------------------------------------------------------------------
    # Read-Only Tool Handlers
    # ------------------------------------------------------------------

    def _handle_browse_or_search(self, args: BrowseOrSearchMenuArgs) -> Dict[str, Any]:
        if args.section_id and args.section_id not in self.section_meta:
            return {
                "success": False,
                "error": f"Unknown section_id '{args.section_id}'.",
                "valid_sections": [
                    {"id": s_id, "name": meta["canonical_name"]}
                    for s_id, meta in self.section_meta.items()
                ],
                "_trace_summary": f"unknown section {args.section_id}",
            }
        if args.category_id and args.category_id not in self.category_meta:
            return {
                "success": False,
                "error": f"Unknown category_id '{args.category_id}'.",
                "valid_categories": list(self.category_meta.keys()),
                "_trace_summary": f"unknown category {args.category_id}",
            }

        query = (args.query or "").strip()
        effective_section_id = args.section_id
        if (
            not effective_section_id
            and args.mode == "browse"
            and query
            and self.memory.active_screen == "menu_items"
            and self.memory.active_section in self.section_meta
        ):
            active_sec = self.memory.active_section
            active_cat = self.section_meta[active_sec].get("parent_category")
            q_toks_pre = _norm_tokens(query)
            matched_sec_ids_pre = set()
            for s_id, s_meta in self.section_meta.items():
                sec_en_pre = (s_meta.get("canonical_name") or "").lower()
                sec_kn_pre = (s_meta.get("kannada_name") or "").lower()
                sec_words_pre = _norm_tokens(f"{sec_en_pre} {sec_kn_pre}")
                if max((_word_similarity(qt, sw) for qt in q_toks_pre for sw in sec_words_pre), default=0.0) >= 0.82:
                    matched_sec_ids_pre.add(s_id)
            if (not args.category_id or args.category_id == active_cat) and (
                not matched_sec_ids_pre or active_sec in matched_sec_ids_pre
            ):
                effective_section_id = active_sec

        # Filter pool strictly from authoritative catalog
        t_db0 = time.perf_counter()
        with perf_span("database", "catalog_pool_lookup", meta={"section_id": effective_section_id, "category_id": args.category_id}):
            if effective_section_id:
                full_pool = [
                    self.all_items[it["id"]]
                    for it in self.section_items_db.get(effective_section_id, [])
                    if it.get("id") in self.all_items
                ]
            elif args.category_id:
                allowed_secs = set(self.category_meta[args.category_id]["sections"])
                full_pool = [it for it in self.all_items.values() if it.get("section_id") in allowed_secs]
            else:
                full_pool = list(self.all_items.values())
        db_ms = (time.perf_counter() - t_db0) * 1000.0
        perf_rec = get_current_perf_record()
        if perf_rec:
            perf_rec.record_db_query("catalog_pool_lookup", db_ms, count=len(full_pool))

        def _passes_filters(it: Dict[str, Any], allow_unavail: bool) -> bool:
            if not allow_unavail and (it.get("available") is False or it.get("requires_review") is True):
                return False
            if args.dietary_filter == "jain":
                if not (it.get("section_id") == "north_indian_jain_items" or "(jain)" in (it.get("name") or "").lower()):
                    return False
            elif args.dietary_filter == "pure_veg":
                if it.get("is_veg", True) is False:
                    return False
            if args.max_price is not None and float(it.get("price", 0)) > float(args.max_price):
                return False
            pk = it.get("product_knowledge") or {}
            if args.spice_level and pk.get("spice_level") != args.spice_level:
                return False
            if args.serving_temperature and pk.get("serving_temperature") != args.serving_temperature:
                return False
            return True

        matching_sections: List[Dict[str, Any]] = []
        matching_categories: List[Dict[str, Any]] = []
        resolution_info: Dict[str, Any] = {}
        has_explicit_filters = bool(
            args.dietary_filter
            or args.spice_level
            or args.serving_temperature
            or args.max_price is not None
            or (args.sort_by and args.sort_by != "relevance")
        )
        subset_toks: List[str] = []
        is_subset_filter = False

        if query:
            q_toks = _norm_tokens(query)
            for s_id, s_meta in self.section_meta.items():
                sec_en = (s_meta.get("canonical_name") or "").lower()
                sec_kn = (s_meta.get("kannada_name") or "").lower()
                sec_words = _norm_tokens(f"{sec_en} {sec_kn}")
                tok_sim = max(
                    (_word_similarity(qt, sw) for qt in q_toks for sw in sec_words),
                    default=0.0,
                )
                s_score = max(
                    _word_similarity(query.lower(), sec_en),
                    tok_sim,
                    1.0 if query.lower() in sec_en else 0.0,
                    1.0 if sec_kn and query.lower() in sec_kn else 0.0,
                )
                if s_score >= 0.72:
                    matching_sections.append({
                        "section_id": s_id,
                        "name": s_meta["canonical_name"],
                        "parent_category": s_meta["parent_category"],
                    })

            for c_id, c_meta in self.category_meta.items():
                cat_en = (c_meta.get("title_english") or "").lower()
                cat_kn = (c_meta.get("title_kannada") or "").lower()
                cat_words = _norm_tokens(f"{cat_en} {cat_kn}")
                tok_sim = max(
                    (_word_similarity(qt, cw) for qt in q_toks for cw in cat_words),
                    default=0.0,
                )
                c_score = max(
                    _word_similarity(query.lower(), cat_en),
                    tok_sim,
                    1.0 if query.lower() in cat_en else 0.0,
                    1.0 if cat_kn and query.lower() in cat_kn else 0.0,
                )
                if c_score >= 0.72:
                    matching_categories.append({
                        "category_id": c_id,
                        "title": c_meta.get("title_english"),
                        "sections": c_meta.get("sections", []),
                    })

            filtered_pool = [it for it in full_pool if _passes_filters(it, allow_unavail=True)]
            subset_toks = _extract_browse_subset_tokens(
                query,
                section_id=effective_section_id,
                category_id=args.category_id,
                section_meta=self.section_meta,
                category_meta=self.category_meta,
                matching_sections=matching_sections,
                matching_categories=matching_categories,
            )
            is_subset_filter = args.mode == "browse" and bool(subset_toks or has_explicit_filters)

            if is_subset_filter:
                if subset_toks:
                    subset_candidates = _filter_browse_subset_items(
                        subset_toks,
                        filtered_pool,
                        self.section_meta,
                        self.category_meta,
                        self.menu_order_map,
                        include_unavailable=args.include_unavailable,
                    )
                else:
                    subset_candidates = [
                        it for it in filtered_pool
                        if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
                    ]
                if args.sort_by == "price_asc":
                    subset_candidates.sort(key=lambda it: (float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
                elif args.sort_by == "price_desc":
                    subset_candidates.sort(key=lambda it: (-float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
                selected = subset_candidates[: args.limit]
                total_matches_count = len(subset_candidates)
                if not selected:
                    resolution_status = "not_found"
                    guidance = (
                        f"No matching dishes found for '{query}'. "
                        "Keep the current screen intact, do NOT navigate to clarification, and honestly tell the customer what is or isn't available."
                    )
                else:
                    resolution_status = "browse_subset_ready"
                    guidance = None
                resolution_info = {
                    "resolution_status": resolution_status,
                    "ambiguous": False,
                    "exact_item_id": None,
                    "effective_quantity": None,
                    "intended_quantity": args.intended_quantity,
                    "clarification_question": None,
                    "next_action_guidance": guidance,
                }
            else:
                has_attribute_filters = has_explicit_filters
                t_match0 = time.perf_counter()
                with perf_span(
                    "product_matching",
                    "_match_products_for_order",
                    meta={"mode": args.mode, "pool_size": len(filtered_pool), "query_chars": len(query)},
                ) as m_meta:
                    match_res = _match_products_for_order(
                        query,
                        filtered_pool,
                        self.section_meta,
                        self.menu_order_map,
                        intended_quantity=args.intended_quantity,
                        include_unavailable=True,
                        include_attr_matches=has_attribute_filters,
                    )
                    if m_meta is not None:
                        m_meta.update({
                            "status": match_res.get("resolution_status"),
                            "candidates": len(match_res.get("candidates") or []),
                        })
                match_ms = (time.perf_counter() - t_match0) * 1000.0
                if perf_rec:
                    perf_rec.record_product_match({
                        "mode": args.mode,
                        "pool_size": len(filtered_pool),
                        "query_chars": len(query),
                        "status": match_res.get("resolution_status"),
                        "candidates": len(match_res.get("candidates") or []),
                        "duration_ms": round(match_ms, 3),
                    })
                resolution_status = match_res["resolution_status"]
                candidates = list(match_res["candidates"])

                if args.mode == "browse":
                    single_matched_sec_id = (
                        matching_sections[0]["section_id"]
                        if (
                            len(matching_sections) == 1
                            and matching_sections[0].get("section_id") in self.section_meta
                            and (
                                not args.category_id
                                or args.category_id == matching_sections[0].get("parent_category")
                            )
                        )
                        else None
                    )
                    if (
                        not effective_section_id
                        and not is_subset_filter
                        and single_matched_sec_id
                    ):
                        sec_pool = [
                            self.all_items[it["id"]]
                            for it in self.section_items_db.get(single_matched_sec_id, [])
                            if it.get("id") in self.all_items
                            and _passes_filters(
                                self.all_items[it["id"]],
                                allow_unavail=args.include_unavailable,
                            )
                        ]
                        avail_only = [
                            it for it in sec_pool
                            if it.get("available") is not False and it.get("requires_review") is not True
                        ]
                        selected = (avail_only or sec_pool)[: args.limit]
                        total_matches_count = len(avail_only or sec_pool)
                    else:
                        avail_only = [
                            it for it in candidates
                            if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
                        ]
                        selected = (avail_only or candidates)[: args.limit]
                        total_matches_count = len(avail_only or candidates)
                    if not selected and not matching_sections and not matching_categories:
                        resolution_status = "not_found"
                        guidance = (
                            f"No matching category or dish found for '{query}' on the Prasadam menu. "
                            "Do NOT open clarification; politely inform the customer it is not on our menu and suggest available categories."
                        )
                    else:
                        resolution_status = "category_browse"
                        rec_section_id = effective_section_id or single_matched_sec_id
                        if not rec_section_id and args.category_id in self.category_meta:
                            c_secs = self.category_meta[args.category_id].get("sections") or []
                            if len(c_secs) == 1:
                                rec_section_id = c_secs[0]
                        if rec_section_id:
                            guidance = (
                                "Category/menu discovery results (customer is browsing, NOT ordering an individual SKU yet). "
                                f"Do NOT navigate to 'clarification' or 'subcategories'. Call navigate_kiosk(target_screen='menu_items', section_id='{rec_section_id}') "
                                "to open the item-list page directly, then describe the options and ask what they would like."
                            )
                        else:
                            guidance = (
                                "Category/menu discovery results (customer is browsing a multi-section group, NOT ordering an individual SKU yet). "
                                "Do NOT navigate to 'clarification'. If the customer asked broadly for a multi-section group, call "
                                "navigate_kiosk(target_screen='subcategories', category_id=...) and mention its subsections; if a single leaf section applies, call "
                                "navigate_kiosk(target_screen='menu_items', section_id=...)."
                            )
                    resolution_info = {
                        "resolution_status": resolution_status,
                        "ambiguous": False,
                        "exact_item_id": None,
                        "effective_quantity": None,
                        "intended_quantity": args.intended_quantity,
                        "clarification_question": None,
                        "next_action_guidance": guidance,
                    }
                else:
                    if resolution_status in ("ambiguous", "pack_ambiguity", "unavailable_only"):
                        selected = candidates[: max(args.limit, min(len(candidates), 35))]
                        total_matches_count = len(candidates)
                    elif args.sort_by == "price_asc":
                        scored_pairs = list(match_res["all_scores"])
                        if not args.include_unavailable:
                            scored_pairs = [
                                p for p in scored_pairs
                                if (p[1].get("available") is not False and p[1].get("requires_review") is not True) or p[0] >= 0.85
                            ]
                        scored_pairs.sort(key=lambda pair: (float(pair[1]["price"]), -pair[0], self.menu_order_map.get(pair[1]["id"], 9999)))
                        selected = [it for _, it in scored_pairs[: args.limit]]
                        total_matches_count = len(scored_pairs)
                    elif args.sort_by == "price_desc":
                        scored_pairs = list(match_res["all_scores"])
                        if not args.include_unavailable:
                            scored_pairs = [
                                p for p in scored_pairs
                                if (p[1].get("available") is not False and p[1].get("requires_review") is not True) or p[0] >= 0.85
                            ]
                        scored_pairs.sort(key=lambda pair: (-float(pair[1]["price"]), -pair[0], self.menu_order_map.get(pair[1]["id"], 9999)))
                        selected = [it for _, it in scored_pairs[: args.limit]]
                        total_matches_count = len(scored_pairs)
                    else:
                        avail_only = [
                            it for it in candidates
                            if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
                        ]
                        selected = (avail_only or candidates)[: args.limit]
                        total_matches_count = len(avail_only or candidates)

                    guidance = ""
                    if resolution_status == "unambiguous":
                        guidance = (
                            f"Exact unambiguous match found: {match_res['exact_item_id']} "
                            f"(recommended order quantity={match_res['effective_quantity']} for customer qty={args.intended_quantity}). "
                            "You may add this directly via modify_cart when customer asked to order it."
                        )
                    elif resolution_status in ("ambiguous", "pack_ambiguity"):
                        guidance = (
                            f"AMBIGUOUS ORDER REQUEST ({len(selected)} plausible matches). "
                            "Do NOT select a default/cheapest item or call modify_cart for this dish yet. "
                            "Only if the customer was ordering a specific dish (not browsing a category), call "
                            "navigate_kiosk(target_screen='clarification', clarification_query=..., intended_quantity=..., pending_requests=[...]) "
                            "to show all matching options on the clarification page and ask the customer to choose."
                        )
                    elif resolution_status == "unavailable_only":
                        guidance = (
                            "All matching catalogue items are currently unavailable or pending review. "
                            "Do NOT add to cart; honestly inform the customer."
                        )
                    elif resolution_status == "not_found":
                        guidance = "No matching item found in the Prasadam catalogue; inform the customer honestly."

                    resolution_info = {
                        "resolution_status": resolution_status,
                        "ambiguous": resolution_status in ("ambiguous", "pack_ambiguity"),
                        "exact_item_id": match_res["exact_item_id"],
                        "effective_quantity": match_res["effective_quantity"],
                        "intended_quantity": args.intended_quantity,
                        "clarification_question": match_res["clarification_question"],
                        "next_action_guidance": guidance or None,
                    }
        else:
            pool = [it for it in full_pool if _passes_filters(it, allow_unavail=args.include_unavailable)]
            if args.sort_by == "price_asc":
                pool.sort(key=lambda it: (float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
            elif args.sort_by == "price_desc":
                pool.sort(key=lambda it: (-float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
            selected = pool[: args.limit]
            total_matches_count = len(pool)
            if args.mode == "browse" and has_explicit_filters:
                is_subset_filter = True
                if not selected:
                    resolution_info = {
                        "resolution_status": "not_found",
                        "ambiguous": False,
                        "exact_item_id": None,
                        "effective_quantity": None,
                        "intended_quantity": args.intended_quantity,
                        "clarification_question": None,
                        "next_action_guidance": (
                            "No items matched those filter criteria. Keep the current screen intact and inform the customer honestly."
                        ),
                    }
                else:
                    resolution_info = {
                        "resolution_status": "browse_subset_ready",
                        "ambiguous": False,
                        "exact_item_id": None,
                        "effective_quantity": None,
                        "intended_quantity": args.intended_quantity,
                        "clarification_question": None,
                        "next_action_guidance": None,
                    }

        culinary_fields_list: List[str] = []
        if args.spice_level:
            culinary_fields_list.append("spice_level")
        if args.serving_temperature:
            culinary_fields_list.append("serving_temperature")
        culinary_fields = tuple(culinary_fields_list) if culinary_fields_list else None
        views = [
            _compact_item_view(it, self.section_meta, culinary_fields=culinary_fields)
            for it in selected
        ]

        if views:
            self.last_browse_options = views
            if args.sort_by == "price_asc":
                avail_views = [v for v in views if v["available"]]
                if avail_views:
                    self.memory.cheapest_item = avail_views[0]
            if len(views) == 1:
                self.memory.record_item_discussion(views[0]["id"])

        self.last_intent = self.last_intent or "menu_query"

        active_clar = self.memory.get_clarification_state()
        clar_on_screen = bool(active_clar) and (
            self._starting_screen == "clarification" or self.memory.active_screen == "clarification"
        ) and not self.memory.get_browse_selection()
        clar_refreshed_payload: Optional[Dict[str, Any]] = None
        browse_selection_payload: Optional[Dict[str, Any]] = None

        if clar_on_screen and selected:
            clar_secs, clar_cats = self._clarification_scope_sets(active_clar)
            has_filter = has_explicit_filters
            has_discovery_term = bool(query or has_filter)
            explicit_cat_outside = bool(args.category_id and clar_cats and args.category_id not in clar_cats)
            explicit_sec_cat = (self.section_meta.get(args.section_id or "") or {}).get("parent_category") if args.section_id else None
            explicit_sec_outside = bool(args.section_id and clar_cats and explicit_sec_cat and explicit_sec_cat not in clar_cats)
            selected_cats = {
                (self.section_meta.get(it.get("section_id") or "") or {}).get("parent_category")
                for it in selected
                if it.get("section_id")
            }
            overlaps_clar_domain = bool(
                not clar_cats
                or (selected_cats & clar_cats)
                or any(it.get("section_id") in clar_secs for it in selected)
            )
            cross_cat_named = bool(
                matching_categories
                and clar_cats
                and all(mc.get("category_id") not in clar_cats for mc in matching_categories)
                and not (selected_cats & clar_cats)
            )
            is_browse_discovery = (
                args.mode == "browse"
                or has_filter
                or resolution_info.get("resolution_status") in ("ambiguous", "attribute_matches", "browse_subset_ready")
            )
            if (
                has_discovery_term
                and is_browse_discovery
                and not explicit_cat_outside
                and not explicit_sec_outside
                and not cross_cat_named
                and overlaps_clar_domain
            ):
                disc_label = query or "matching options"
                clar_refreshed_payload = self._refresh_clarification_candidates(
                    active_clar,
                    selected,
                    discovery_query=disc_label,
                )
                resolution_info["resolution_status"] = "clarification_refreshed"
                resolution_info["ambiguous"] = True
                resolution_info["next_action_guidance"] = (
                    "Active clarification candidates have been refreshed with these matching items while keeping the "
                    "customer on the clarification screen and preserving their original pending order and quantity. "
                    "Do NOT navigate to menu_items and do NOT add any item to the cart; summarize the options naturally "
                    "and ask which item they would like."
                )

        if not clar_refreshed_payload and is_subset_filter and selected:
            label_parts = []
            if query:
                label_parts.append(query)
            if args.spice_level:
                label_parts.append(f"{args.spice_level} items")
            if args.serving_temperature:
                label_parts.append(f"{args.serving_temperature} items")
            if args.dietary_filter:
                label_parts.append(f"{args.dietary_filter} items")
            if args.max_price is not None:
                label_parts.append(f"under ₹{int(args.max_price)}")
            if not label_parts:
                label_parts.append("Filtered Items")
            filter_label = " · ".join(label_parts)
            browse_selection_payload = self._build_browse_selection_payload(
                matched_items=selected,
                label=filter_label,
                query_text=query or filter_label,
            )
            self._apply_browse_selection_to_turn(browse_selection_payload)
            resolution_info["resolution_status"] = "browse_selection"
            resolution_info["ambiguous"] = False
            resolution_info["next_action_guidance"] = (
                "Filtered product selection is now displayed on the 'clarification' screen showing ONLY these matching products "
                "(read-only display; no order placed and no cart item added). Do NOT call navigate_kiosk(clarification) or "
                "navigate_kiosk(menu_items) and do NOT add items to the cart unless the customer explicitly orders one; "
                "concisely mention the displayed options and ask which item they would like to view or order."
            )

        if not clar_refreshed_payload and not browse_selection_payload:
            if args.section_id and resolution_info.get("resolution_status") != "not_found":
                self.response_data_extras["section_id"] = args.section_id
            if args.category_id and resolution_info.get("resolution_status") != "not_found":
                self.response_data_extras["category_id"] = args.category_id

        result_payload: Dict[str, Any] = {
            "success": True,
            "total_matches": total_matches_count,
            "items": views,
            "_trace_summary": (
                f"clarify_refresh={query or 'filter'} -> {len(views)} opts"
                if clar_refreshed_payload
                else (
                    f"browse_selection={query or args.spice_level or 'filter'} -> {len(views)} opts"
                    if browse_selection_payload
                    else f"q={query or args.section_id or args.category_id or 'all'} -> {len(views)} items ({resolution_info.get('resolution_status', 'browse')})"
                )
            ),
        }
        if clar_refreshed_payload:
            result_payload["screen"] = "clarification"
            result_payload["clarification"] = _slim_clarification_for_llm(
                clar_refreshed_payload,
                active_screen="clarification",
            )
        elif browse_selection_payload:
            result_payload["screen"] = "clarification"
            result_payload["display_mode"] = "browse_selection"
            result_payload["read_only"] = True
            result_payload["browse_selection"] = _slim_clarification_for_llm(
                browse_selection_payload,
                active_screen="clarification",
            )
        if query:
            result_payload["query"] = query
        if args.section_id:
            result_payload["section_id"] = args.section_id
        if args.category_id:
            result_payload["category_id"] = args.category_id
        for k, v in resolution_info.items():
            if v is not None:
                result_payload[k] = v
        if matching_sections:
            result_payload["matching_sections"] = matching_sections[:6]
        if matching_categories:
            result_payload["matching_categories"] = matching_categories[:4]
        return result_payload

    def _handle_get_item_details(self, args: GetItemDetailsArgs) -> Dict[str, Any]:
        if args.item_id:
            item = self.all_items.get(args.item_id)
            if not item:
                return {
                    "success": False,
                    "error": f"Menu item '{args.item_id}' does not exist in catalogue.",
                    "_trace_summary": f"item_id={args.item_id} not_found",
                }
            view = _compact_item_view(
                item,
                self.section_meta,
                include_full_knowledge=True,
                include_description=True,
                include_section_name=True,
            )
            view["description_available"] = bool(item.get("description"))
            view["knowledge_basis"] = (item.get("product_knowledge") or {}).get("knowledge_basis", "public_culinary_reference")
            if not view["available"]:
                view["unavailable_reason"] = (
                    "Requires menu verification before ordering"
                    if item.get("requires_review")
                    else "Currently marked unavailable in catalogue"
                )
            self.memory.record_item_discussion(item["id"])
            self.focused_item_id = item["id"]
            return {
                "success": True,
                "item": view,
                "fact_guard": (
                    "Describe the dish clearly from description and product_knowledge (general culinary reference). "
                    "Never invent exact restaurant quantities or guarantee allergen-free, cross-contamination-free, vegan, "
                    "dairy-free, or gluten-free status; advise checking with counter staff for strict allergies."
                ),
                "_trace_summary": f"item={item['id']} avail={view['available']}",
            }

        if not args.item_name:
            return {"success": False, "error": "Provide item_id or item_name."}

        match_res = _match_products_for_order(
            args.item_name,
            list(self.all_items.values()),
            self.section_meta,
            self.menu_order_map,
            intended_quantity=1,
            include_unavailable=True,
        )
        candidates = match_res["candidates"]
        if not candidates:
            return {
                "success": False,
                "error": f"No dish matching '{args.item_name}' found on the menu.",
                "_trace_summary": f"name={args.item_name} -> 0 matches",
            }
        if match_res["resolution_status"] in ("ambiguous", "pack_ambiguity") or (
            match_res["resolution_status"] == "attribute_matches" and len(candidates) > 1
        ):
            cands = [_compact_item_view(c, self.section_meta) for c in candidates[:12]]
            self.memory.set_pending_clarification([c["id"] for c in cands], prompt=args.item_name)
            return {
                "success": True,
                "ambiguous": True,
                "candidates": cands,
                "_trace_summary": f"name={args.item_name} -> ambiguous ({len(cands)})",
            }

        top_item = self.all_items.get(match_res["exact_item_id"] or "") or candidates[0]

        view = _compact_item_view(
            top_item,
            self.section_meta,
            include_full_knowledge=True,
            include_description=True,
            include_section_name=True,
        )
        view["description_available"] = bool(top_item.get("description"))
        view["knowledge_basis"] = (top_item.get("product_knowledge") or {}).get("knowledge_basis", "public_culinary_reference")
        if not view["available"]:
            view["unavailable_reason"] = (
                "Requires menu verification before ordering"
                if top_item.get("requires_review")
                else "Currently marked unavailable in catalogue"
            )
        self.memory.record_item_discussion(top_item["id"])
        self.focused_item_id = top_item["id"]
        return {
            "success": True,
            "item": view,
            "fact_guard": (
                "Describe the dish clearly from description and product_knowledge (general culinary reference). "
                "Never invent exact restaurant quantities or guarantee allergen-free, cross-contamination-free, vegan, "
                "dairy-free, or gluten-free status; advise checking with counter staff for strict allergies."
            ),
            "_trace_summary": f"name={args.item_name} -> {top_item['id']}",
        }

    def _handle_get_cart_and_compare(self, args: GetCartAndCompareArgs) -> Dict[str, Any]:
        cart_count, cart_total = calculate_cart_totals(self.cart)
        lines = []
        for entry in self.cart:
            iid = entry.get("id") or entry.get("item_id")
            cat = self.all_items.get(iid) or {}
            qty = int(entry.get("quantity", 1))
            unit_p = float(cat.get("price", entry.get("price", 0)))
            avail = cat.get("available", True) is not False and cat.get("requires_review") is not True
            lines.append({
                "id": iid,
                "name": cat.get("name", entry.get("name")),
                "quantity": qty,
                "unit_price": unit_p,
                "subtotal": round(unit_p * qty, 2),
                "available": avail,
            })

        comparison: Optional[Dict[str, Any]] = None
        if args.compare_item_ids:
            compared = []
            missing = []
            for cid in args.compare_item_ids[:6]:
                it = self.all_items.get(cid)
                if it:
                    compared.append(
                        _compact_item_view(
                            it,
                            self.section_meta,
                            include_full_knowledge=True,
                            include_description=True,
                            include_section_name=True,
                        )
                    )
                else:
                    missing.append(cid)
            if compared:
                compared_sorted = sorted(compared, key=lambda x: float(x["price"]))
                comparison = {
                    "items": compared_sorted,
                    "cheapest_id": compared_sorted[0]["id"],
                    "most_expensive_id": compared_sorted[-1]["id"],
                    "price_difference": round(
                        float(compared_sorted[-1]["price"]) - float(compared_sorted[0]["price"]),
                        2,
                    ),
                    "missing_ids": missing,
                }
                self.memory.cheapest_item = compared_sorted[0]

        budget_check: Optional[Dict[str, Any]] = None
        if args.budget is not None:
            rem = round(float(args.budget) - cart_total, 2)
            budget_check = {
                "budget": float(args.budget),
                "cart_total": cart_total,
                "remaining_budget": rem,
                "within_budget": rem >= 0,
            }

        self.last_intent = self.last_intent or "view_cart"
        return {
            "success": True,
            "cart": lines,
            "cart_count": cart_count,
            "cart_total": cart_total,
            "is_empty": cart_count == 0,
            "pending_checkout": self.memory.pending_checkout,
            "comparison": comparison,
            "budget_check": budget_check,
            "_trace_summary": f"cart_count={cart_count} total={cart_total:.0f}",
        }

    def _handle_get_policy_or_order(self, args: GetRestaurantPolicyOrOrderArgs) -> Dict[str, Any]:
        topic = args.topic
        if topic == "dietary_and_jain":
            jain_items = [
                _compact_item_view(it, self.section_meta)
                for it in self.section_items_db.get("north_indian_jain_items", [])
                if it.get("available") is not False and it.get("requires_review") is not True
            ]
            self.last_intent = self.last_intent or "dietary_query"
            return {
                "success": True,
                "topic": topic,
                "pure_veg": True,
                "jain_section_id": "north_indian_jain_items",
                "jain_section_name": "North Indian Jain Items",
                "jain_note": "Prepared without onion and garlic in the North Indian Jain Items section.",
                "jain_available_items": jain_items,
                "_trace_summary": f"policy=dietary jain={len(jain_items)}",
            }

        if topic == "hours_and_service":
            evening_items = [
                {"id": it["id"], "name": it["name"], "price": float(it["price"])}
                for it in self.all_items.values()
                if "after 4" in (it.get("name") or "").lower() or "evening" in (it.get("name") or "").lower()
            ]
            self.last_intent = self.last_intent or "general"
            return {
                "success": True,
                "topic": topic,
                "restaurant": "The Atom Prasadam, Bengaluru",
                "opening_hours": "Open daily 6:30 AM to 10:30 PM",
                "evening_specific_items": evening_items,
                "service_mode": "Self-service ordering kiosk",
                "_trace_summary": "policy=hours",
            }

        if topic == "payment_methods":
            self.last_intent = self.last_intent or "general"
            return {
                "success": True,
                "topic": topic,
                "supported_methods": [
                    {"id": "demo_upi", "label": "UPI"},
                    {"id": "demo_card", "label": "Card"},
                    {"id": "demo_cash", "label": "Pay at Counter (Cash)"},
                ],
                "note": "Customers finalize payment directly on the Cart / Checkout screen before an order is confirmed.",
                "_trace_summary": "policy=payment",
            }

        if topic == "order_status":
            lookup_key = (args.order_id or self.memory.last_order_number or "").strip()
            self.last_intent = self.last_intent or "order_status"
            if not lookup_key:
                return {
                    "success": False,
                    "topic": topic,
                    "error": "No order_id or recent session order number found.",
                    "_trace_summary": "order=none",
                }
            order = (
                self.orders_store.get(lookup_key)
                or self.orders_store.get(lookup_key.lstrip("#"))
                or self.orders_store.get(f"#{lookup_key.lstrip('#')}")
            )
            if not order:
                return {
                    "success": False,
                    "topic": topic,
                    "order_id": lookup_key,
                    "error": f"Order '{lookup_key}' was not found.",
                    "_trace_summary": f"order={lookup_key} not_found",
                }
            return {
                "success": True,
                "topic": topic,
                "order": {
                    "order_number": order.get("order_number"),
                    "order_id": order.get("order_id"),
                    "status": order.get("status"),
                    "payment_method": order.get("payment_method"),
                    "payment_status": order.get("payment_status"),
                    "itemCount": order.get("itemCount"),
                    "total": order.get("total"),
                    "items": [
                        {"name": i.get("name"), "quantity": i.get("quantity"), "subtotal": i.get("subtotal")}
                        for i in order.get("items", [])
                    ],
                },
                "_trace_summary": f"order={order.get('order_number')} status={order.get('status')}",
            }

        self.last_intent = self.last_intent or "general"
        return {
            "success": True,
            "topic": "general_info",
            "restaurant": "The Atom Prasadam, Bengaluru",
            "opening_hours": "6:30 AM to 10:30 PM daily",
            "dietary_policy": "100% Pure Vegetarian. Jain items (no onion/garlic) available in 'north_indian_jain_items'.",
            "total_catalog_items": len(self.all_items),
            "macro_categories": [
                {"id": grp["id"], "title": grp["title_english"]}
                for grp in self.menu_structure
            ],
            "_trace_summary": "policy=general",
        }

    # ------------------------------------------------------------------
    # State-Changing POS Tool Handlers
    # ------------------------------------------------------------------

    def _handle_modify_cart(self, args: ModifyCartArgs) -> Dict[str, Any]:
        # Any cart modification cancels a stale pending clear confirmation
        self.memory.pending_clear_cart = False

        cart_actions: List[Dict[str, Any]] = []
        op_sigs: List[str] = []
        op_errors: List[Dict[str, Any]] = []

        for op_spec in args.operations:
            sig = f"{op_spec.op}:{op_spec.item_id}:{op_spec.quantity}:{op_spec.remove_item_id}"
            if sig in self._mutated_op_signatures:
                op_errors.append({
                    "type": op_spec.op,
                    "reason": "Duplicate mutation ignored within the same turn.",
                })
                continue

            if op_spec.op == "add":
                if not op_spec.item_id:
                    op_errors.append({"type": "add_to_cart", "reason": "item_id is required for 'add'."})
                    continue
                qty = 1 if op_spec.quantity is None else int(op_spec.quantity)
                cart_actions.append({"type": "add_to_cart", "payload": {"id": op_spec.item_id, "quantity": qty}})
                op_sigs.append(sig)

            elif op_spec.op == "remove":
                if not op_spec.item_id:
                    op_errors.append({"type": "remove_from_cart", "reason": "item_id is required for 'remove'."})
                    continue
                cart_actions.append({"type": "remove_from_cart", "payload": {"id": op_spec.item_id}})
                op_sigs.append(sig)

            elif op_spec.op == "set_quantity":
                if not op_spec.item_id or op_spec.quantity is None:
                    op_errors.append({"type": "set_quantity", "reason": "item_id and quantity are required for 'set_quantity'."})
                    continue
                cart_actions.append({
                    "type": "set_quantity",
                    "payload": {"id": op_spec.item_id, "quantity": int(op_spec.quantity)},
                })
                op_sigs.append(sig)

            elif op_spec.op == "replace":
                if not op_spec.remove_item_id or not op_spec.item_id:
                    op_errors.append({
                        "type": "replace_cart_item",
                        "reason": "remove_item_id and item_id are required for 'replace'.",
                    })
                    continue
                add_qty = 1 if op_spec.quantity is None else int(op_spec.quantity)
                cart_actions.append({
                    "type": "replace_cart_item",
                    "payload": {
                        "remove_id": op_spec.remove_item_id,
                        "add_id": op_spec.item_id,
                        "add_quantity": add_qty,
                    },
                })
                op_sigs.append(sig)

        snapshot = self._commit_cart_actions(cart_actions) if cart_actions else {
            "cart": self.cart,
            "cart_count": calculate_cart_totals(self.cart)[0],
            "cart_total": calculate_cart_totals(self.cart)[1],
            "applied": [],
            "rejected": [],
        }
        applied = list(snapshot.get("applied") or [])
        rejected = list(op_errors) + list(snapshot.get("rejected") or [])

        # Record only mutations that actually applied so failed/blocked preconditions can be retried cleanly
        applied_signatures = set()
        for ap in applied:
            ap_type = ap.get("type")
            if ap_type == "add_to_cart":
                applied_signatures.add(("add", ap.get("id")))
            elif ap_type == "remove_from_cart":
                applied_signatures.add(("remove", ap.get("id")))
            elif ap_type == "set_quantity":
                applied_signatures.add(("set_quantity", ap.get("id")))
            elif ap_type == "replace_cart_item":
                applied_signatures.add(("replace", ap.get("remove_id"), ap.get("add_id")))

        for sig_str, act in zip(op_sigs, cart_actions):
            atype = act.get("type")
            payload = act.get("payload") or {}
            key = (
                ("replace", payload.get("remove_id"), payload.get("add_id"))
                if atype == "replace_cart_item"
                else ({"add_to_cart": "add", "remove_from_cart": "remove", "set_quantity": "set_quantity"}.get(atype, atype), payload.get("id"))
            )
            if key in applied_signatures:
                self._mutated_op_signatures.add(sig_str)

        # Convert applied backend ops into frontend-compatible UI actions & sync memory strictly from applied ops
        added_ids: List[str] = []
        for ap in applied:
            atype = ap.get("type")
            if atype == "add_to_cart":
                iid = ap["id"]
                added_ids.append(iid)
                self.memory.set_last_added_item(iid)
                self.ui_actions.append({
                    "type": "add_to_cart",
                    "payload": {
                        "id": iid,
                        "name": ap.get("name"),
                        "price": ap.get("unit_price"),
                        "quantity": ap.get("quantity", 1),
                    },
                })
                self.last_intent = "add_to_cart"
            elif atype == "remove_from_cart":
                iid = ap["id"]
                if self.memory.last_added_item_id == iid:
                    self.memory.last_added_item_id = None
                self.ui_actions.append({"type": "remove_from_cart", "payload": {"id": iid}})
                self.last_intent = self.last_intent or "remove_from_cart"
            elif atype == "set_quantity":
                iid = ap["id"]
                qty = int(ap.get("quantity", 0))
                if qty == 0 and self.memory.last_added_item_id == iid:
                    self.memory.last_added_item_id = None
                elif qty > 0:
                    self.memory.set_last_added_item(iid)
                self.ui_actions.append({"type": "set_quantity", "payload": {"id": iid, "quantity": qty}})
                self.last_intent = self.last_intent or "set_quantity"
            elif atype == "replace_cart_item":
                rem_id = ap["remove_id"]
                add_id = ap["add_id"]
                add_qty = int(ap.get("add_quantity", 1))
                added_ids.append(add_id)
                self.memory.set_last_added_item(add_id)
                self.ui_actions.append({"type": "remove_from_cart", "payload": {"id": rem_id}})
                self.ui_actions.append({
                    "type": "add_to_cart",
                    "payload": {
                        "id": add_id,
                        "name": ap.get("add_name"),
                        "price": ap.get("unit_price"),
                        "quantity": add_qty,
                    },
                })
                self.last_intent = "replace_item"

        if applied:
            self.cart_mutated_in_turn = True
            self.memory.clear_pending_clarification()
            if added_ids:
                self.response_data_extras["items_added"] = added_ids
                self.response_data_extras["item_id"] = added_ids[-1]
        if snapshot["cart_count"] == 0:
            self.memory.pending_checkout = False
            self.memory.last_added_item_id = None

        partial = bool(applied and rejected)
        return {
            "success": bool(applied) and not rejected,
            "partial_success": partial,
            "applied": applied,
            "rejected": rejected,
            "cart": [
                {
                    "id": i.get("id"),
                    "name": i.get("name"),
                    "quantity": i.get("quantity"),
                    "unit_price": i.get("price"),
                    "subtotal": i.get("subtotal"),
                }
                for i in self.cart
            ],
            "cart_count": int(snapshot["cart_count"]),
            "cart_total": float(snapshot["cart_total"]),
            "_trace_summary": f"applied={len(applied)} rejected={len(rejected)} total={snapshot['cart_total']:.0f}",
        }

    def _resolve_direct_section_for_category_nav(self, category_id: Optional[str]) -> Optional[str]:
        """
        Determines whether a macro-category navigation can go directly to a single leaf section:
        1) Macro-groups with only 1 child section collapse automatically (e.g. indian_breads -> indian_breads_roti).
        2) Same-turn browse_or_search_menu results that resolved exactly 1 matching leaf section inside
           category_id promote directly to that section instead of stopping on an intermediate subcategories page.
        """
        if not category_id or category_id not in self.category_meta:
            return None
        cat_sections = [
            sid
            for sid in (self.category_meta[category_id].get("sections") or [])
            if sid in self.section_meta
        ]
        if len(cat_sections) == 1:
            return cat_sections[0]

        cat_section_set = set(cat_sections)
        for rnd in reversed(self.round_tool_outcomes):
            for outcome in reversed(rnd):
                if (
                    outcome.get("name") == "browse_or_search_menu"
                    and outcome.get("ok")
                    and isinstance(outcome.get("result"), dict)
                ):
                    b_args = outcome.get("args") or {}
                    b_res = outcome.get("result") or {}
                    if b_res.get("resolution_status") == "not_found":
                        continue
                    arg_sec = b_args.get("section_id")
                    if arg_sec and arg_sec in cat_section_set:
                        return arg_sec
                    matched_secs = list(
                        dict.fromkeys(
                            ms.get("section_id")
                            for ms in (b_res.get("matching_sections") or [])
                            if ms.get("section_id") in cat_section_set
                        )
                    )
                    if len(matched_secs) == 1:
                        return matched_secs[0]
                    return None
        return None

    def _navigate_to_menu_items(self, section_id: str) -> Dict[str, Any]:
        """Executes deterministic navigation to the item-list page for a validated canonical section."""
        sec_meta = self.section_meta[section_id]
        parent_cat = sec_meta.get("parent_category")
        sec_items = [
            _compact_item_view(self.all_items[it["id"]], self.section_meta)
            for it in self.section_items_db.get(section_id, [])
            if it.get("id") in self.all_items
        ]
        avail_items = [i for i in sec_items if i["available"]]

        had_browse_opts = bool(self.last_browse_options)
        self.target_screen = "menu_items"
        self.target_section_id = section_id
        self.target_category_id = parent_cat
        self.memory.update_screen_context(screen="menu_items", category=parent_cat, section=section_id)
        self.memory.set_last_options_shown(avail_items or sec_items)
        self.last_browse_options = list(avail_items or sec_items)
        self.memory.conversational_phase = "browsing"
        self.ui_actions.append({
            "type": "navigate",
            "payload": {"screen": "menu_items", "section_id": section_id, "category_id": parent_cat},
        })
        self.response_data_extras["section_id"] = section_id
        self.response_data_extras["category_id"] = parent_cat
        self.response_data_extras["options"] = list(avail_items or sec_items)[:8]
        self._set_nav_intent("show_section")
        self.ui_mutated_in_turn = True
        nav_result: Dict[str, Any] = {
            "success": True,
            "screen": "menu_items",
            "category_id": parent_cat,
            "section_id": section_id,
            "section_name": sec_meta.get("canonical_name"),
            "item_count": len(avail_items),
            "summary": f"Showing {sec_meta.get('canonical_name')} ({len(avail_items)} available items).",
            "_trace_summary": f"nav=menu_items:{section_id} ({len(avail_items)} avail)",
        }
        if not had_browse_opts:
            nav_result["displayed_items"] = [
                {
                    "id": i["id"],
                    "name": i["name"],
                    "price": i["price"],
                    **({"kannadaName": i["kannadaName"]} if i.get("kannadaName") else {}),
                }
                for i in avail_items[:25]
            ]
        return nav_result

    def _set_nav_intent(self, nav_intent: str) -> None:
        if self.last_intent in (None, "menu_query", "general", "navigation"):
            self.last_intent = nav_intent

    def _handle_navigate_kiosk(self, args: NavigateKioskArgs) -> Dict[str, Any]:
        self.memory.pending_clear_cart = False
        target = args.target_screen

        if self._clarification_refreshed_in_turn and target in ("menu_items", "subcategories"):
            active_view = self.memory.get_active_display_selection()
            self.target_screen = "clarification"
            return {
                "success": True,
                "screen": "clarification",
                "preserved_clarification": True,
                "clarification": _slim_clarification_for_llm(active_view, active_screen="clarification") if active_view else None,
                "note": "Clarification candidates were already refreshed on the clarification screen; stayed on clarification instead of switching to menu browsing.",
                "_trace_summary": "nav=kept_clarification",
            }

        if target == "clarification":
            query = (args.clarification_query or "").strip()
            prior_clar = self.memory.get_clarification_state() or {}

            # Returning to an already active pending clarification (Scenario E return) without replacing it
            if prior_clar.get("active") and not query and not args.candidate_item_ids:
                self._apply_clarification_state_to_turn(prior_clar, is_refresh=False)
                return {
                    "success": True,
                    "screen": "clarification",
                    "clarification": _slim_clarification_for_llm(prior_clar, active_screen="clarification"),
                    "_trace_summary": f"nav=restore_clarification:{prior_clar.get('original_query') or prior_clar.get('query')}",
                }

            qty = max(
                1,
                int(
                    (prior_clar.get("original_requested_quantity") or prior_clar.get("requested_quantity") or 1)
                    if (prior_clar.get("active") and args.intended_quantity == 1)
                    else (args.intended_quantity or 1)
                ),
            )
            origin_screen = (
                prior_clar.get("origin_screen")
                if prior_clar.get("origin_screen")
                else (self.memory.active_screen if self.memory.active_screen and self.memory.active_screen != "clarification" else "categories")
            )
            origin_cat = prior_clar.get("origin_category_id", self.memory.active_category)
            origin_sec = prior_clar.get("origin_section_id", self.memory.active_section)
            resolved_so_far = list(prior_clar.get("resolved_selections") or [])

            pending_queue: List[Dict[str, Any]] = []
            if args.pending_requests is not None:
                for pq in args.pending_requests:
                    q_txt = (pq.query or "").strip()
                    if q_txt:
                        pending_queue.append({"query": q_txt, "quantity": max(1, int(pq.quantity or 1))})
            elif prior_clar.get("pending_requests"):
                pending_queue = list(prior_clar["pending_requests"])

            if (
                not prior_clar.get("active")
                and self.memory.get_browse_selection()
                and not query
                and not args.candidate_item_ids
                and not pending_queue
            ):
                return {
                    "success": False,
                    "error": (
                        "Filtered browse options are display-only; do not convert browse results into an "
                        "order clarification unless the customer explicitly requested an ambiguous dish order."
                    ),
                    "_trace_summary": "nav=clarification blocked_browse_promotion",
                }

            matched_items: List[Dict[str, Any]] = []
            mres: Optional[Dict[str, Any]] = None
            resolved_question = (args.clarification_question or "").strip()
            if query:
                mres = _match_products_for_order(
                    query,
                    list(self.all_items.values()),
                    self.section_meta,
                    self.menu_order_map,
                    intended_quantity=qty,
                    include_unavailable=True,
                )
                matched_items = list(mres["candidates"])
                if not resolved_question:
                    resolved_question = mres.get("clarification_question") or _build_clarification_question(query, qty)
            elif args.candidate_item_ids:
                for cid in args.candidate_item_ids:
                    if cid in self.all_items and all(m["id"] != cid for m in matched_items):
                        matched_items.append(self.all_items[cid])
                if not resolved_question:
                    resolved_question = "Which item would you like?"
            elif self.last_browse_options:
                for view_it in self.last_browse_options:
                    iid = view_it.get("id")
                    if iid in self.all_items and all(m["id"] != iid for m in matched_items):
                        matched_items.append(self.all_items[iid])
                if not resolved_question:
                    resolved_question = "Which option would you like?"

            if not matched_items:
                return {
                    "success": False,
                    "error": f"No matching catalogue items found to clarify for '{query or 'selection'}'.",
                    "_trace_summary": "nav=clarification no_matches",
                }

            if not prior_clar.get("active") and len(matched_items) == 1 and not pending_queue:
                single_item = matched_items[0]
                single_opt = _build_clarification_option(single_item, self.section_meta, qty)
                query_is_unambiguous = (
                    mres.get("resolution_status") not in ("ambiguous", "pack_ambiguity")
                    if mres is not None
                    else True
                )
                if query_is_unambiguous and not single_opt.get("quantity_options"):
                    return {
                        "success": False,
                        "error": (
                            f"Item '{single_item['name']}' is unambiguous (single exact match) and cannot be opened "
                            "as a product clarification. Keep browse-only screens unchanged or use 'product' screen for item details."
                        ),
                        "exact_item_id": single_item["id"],
                        "_trace_summary": f"nav=clarification blocked_unambiguous:{single_item['id']}",
                    }

            if prior_clar.get("active") and args.pending_requests is None:
                clar_payload = self._refresh_clarification_candidates(
                    prior_clar,
                    matched_items,
                    discovery_query=query or "filtered options",
                    question=resolved_question or None,
                )
            else:
                option_views = [
                    _build_clarification_option(it, self.section_meta, qty)
                    for it in matched_items[:35]
                ]
                clar_payload = self._build_clarification_state_payload(
                    question=resolved_question,
                    query=query or "selected options",
                    original_query=query or "selected options",
                    original_qty=qty,
                    option_views=option_views,
                    origin_screen=origin_screen,
                    origin_cat=origin_cat,
                    origin_sec=origin_sec,
                    pending_queue=pending_queue,
                    resolved_so_far=resolved_so_far,
                )
                self._apply_clarification_state_to_turn(clar_payload, is_refresh=False)

            return {
                "success": True,
                "screen": "clarification",
                "clarification": _slim_clarification_for_llm(clar_payload, active_screen="clarification"),
                "_trace_summary": f"nav=clarification:{clar_payload.get('discovery_query') or query or 'options'} ({len(clar_payload.get('options') or [])} opts, qty={clar_payload.get('original_requested_quantity')}, queued={len(pending_queue)})",
            }

        if target == "previous":
            self.ui_actions.append({"type": "go_back", "payload": {}})
            self.target_screen = "previous"
            self._set_nav_intent("go_back")
            self.ui_mutated_in_turn = True
            return {
                "success": True,
                "screen": "previous",
                "pending_clarification_preserved": bool(self.memory.get_clarification_state()),
                "_trace_summary": "nav=previous",
            }

        if target == "subcategories":
            self.memory.clear_browse_selection()
            if not args.category_id or args.category_id not in self.category_meta:
                return {
                    "success": False,
                    "error": f"Valid category_id required for 'subcategories'. Valid IDs: {list(self.category_meta.keys())}",
                    "_trace_summary": f"nav=subcategories invalid_cat={args.category_id}",
                }
            promoted_section_id = self._resolve_direct_section_for_category_nav(args.category_id)
            if promoted_section_id:
                return self._navigate_to_menu_items(promoted_section_id)
            self.last_browse_options = None
            self.target_screen = "subcategories"
            self.target_category_id = args.category_id
            self.target_section_id = None
            self.memory.update_screen_context(screen="subcategories", category=args.category_id, section=None)
            self.memory.active_section = None
            self.memory.set_last_options_shown([])
            self.ui_actions.append({
                "type": "navigate",
                "payload": {"screen": "subcategories", "category_id": args.category_id},
            })
            self.response_data_extras.pop("section_id", None)
            self.response_data_extras.pop("options", None)
            self.response_data_extras["category_id"] = args.category_id
            self._set_nav_intent("show_category")
            self.ui_mutated_in_turn = True
            secs = [
                {
                    "id": sid,
                    "name": self.section_meta[sid]["canonical_name"],
                    **({"kannada_name": self.section_meta[sid]["kannada_name"]} if self.section_meta[sid].get("kannada_name") else {}),
                }
                for sid in self.category_meta[args.category_id]["sections"]
                if sid in self.section_meta
            ]
            return {
                "success": True,
                "screen": "subcategories",
                "category_id": args.category_id,
                "sections": secs,
                "note": "Showing subcategory section tiles (no individual dish cards on this page yet); list ONLY these section names when asking the customer to choose.",
                "_trace_summary": f"nav=subcategories:{args.category_id}",
            }

        if target == "menu_items":
            self.memory.clear_browse_selection()
            if not args.section_id or args.section_id not in self.section_meta:
                return {
                    "success": False,
                    "error": f"Valid section_id required for 'menu_items'. Valid IDs: {list(self.section_meta.keys())}",
                    "_trace_summary": f"nav=menu_items invalid_sec={args.section_id}",
                }
            return self._navigate_to_menu_items(args.section_id)

        if target == "product":
            if not args.item_id or args.item_id not in self.all_items:
                return {
                    "success": False,
                    "error": f"Valid catalog item_id required for 'product'. Unknown '{args.item_id}'.",
                    "_trace_summary": f"nav=product unknown={args.item_id}",
                }
            cat_item = self.all_items[args.item_id]
            sec_id = cat_item.get("section_id")
            parent_cat = (self.section_meta.get(sec_id or "") or {}).get("parent_category")
            self.target_screen = "product"
            self.focused_item_id = args.item_id
            self.memory.update_screen_context(screen="product", category=parent_cat, section=sec_id)
            self.memory.record_item_discussion(args.item_id)
            self.ui_actions.append({"type": "open_product", "payload": {"item": cat_item}})
            self.response_data_extras["item"] = cat_item
            self.response_data_extras["item_id"] = args.item_id
            if sec_id:
                self.response_data_extras["section_id"] = sec_id
            self._set_nav_intent("product_details")
            self.ui_mutated_in_turn = True
            return {
                "success": True,
                "screen": "product",
                "item": _compact_item_view(cat_item, self.section_meta),
                "_trace_summary": f"nav=product:{args.item_id}",
            }

        # home / categories / cart
        self.memory.clear_browse_selection()
        self.target_screen = target
        self.memory.update_screen_context(screen=target)
        if target == "home":
            self.memory.active_category = None
            self.memory.active_section = None
        elif target == "categories":
            self.memory.active_category = None
            self.memory.active_section = None
        elif target == "cart":
            self.memory.conversational_phase = "cart_review"

        self.ui_actions.append({"type": "navigate", "payload": {"screen": target}})
        if target == "cart":
            self._set_nav_intent("view_cart")
        elif target == "categories":
            self._set_nav_intent("show_category")
        else:
            self._set_nav_intent("navigation")
        self.ui_mutated_in_turn = True
        cnt, tot = calculate_cart_totals(self.cart)
        return {
            "success": True,
            "screen": target,
            "cart_count": cnt,
            "cart_total": tot,
            "_trace_summary": f"nav={target}",
        }

    def _handle_checkout_control(self, args: CheckoutControlArgs) -> Dict[str, Any]:
        action = args.action
        cnt, tot = calculate_cart_totals(self.cart)

        if action == "initiate_checkout":
            if cnt <= 0:
                self.last_intent = "checkout_empty"
                return {
                    "success": False,
                    "error": "Your cart is currently empty. Add at least one dish before checking out.",
                    "cart_count": 0,
                    "cart_total": 0.0,
                    "_trace_summary": "checkout=empty_rejected",
                }
            # Re-verify every cart item is currently available
            unavailable_names = []
            for entry in self.cart:
                iid = entry.get("id") or entry.get("item_id")
                cat = self.all_items.get(iid)
                if not cat or cat.get("available") is False or cat.get("requires_review") is True:
                    unavailable_names.append(entry.get("name") or iid)
            if unavailable_names:
                return {
                    "success": False,
                    "error": f"Cannot proceed to checkout while unavailable items are in cart: {', '.join(unavailable_names)}. Please remove or replace them first.",
                    "unavailable_items": unavailable_names,
                    "_trace_summary": f"checkout=unavailable({len(unavailable_names)})",
                }

            self.memory.pending_checkout = True
            self.memory.conversational_phase = "checkout_confirmation"
            self.target_screen = "cart"
            self.memory.update_screen_context(screen="cart")
            self.ui_actions.append({"type": "navigate", "payload": {"screen": "cart"}})
            self.requires_confirmation = True
            self.last_intent = "checkout"
            self.ui_mutated_in_turn = True
            return {
                "success": True,
                "action": "initiate_checkout",
                "requires_confirmation": True,
                "screen": "cart",
                "cart_count": cnt,
                "cart_total": tot,
                "available_payment_methods": ["UPI (demo_upi)", "Card (demo_card)", "Pay at Counter (demo_cash)"],
                "note": "Order is NOT yet placed. Ask customer to review their tray on screen and tap UPI, Card, or Cash to confirm.",
                "_trace_summary": f"checkout=pending total={tot:.0f}",
            }

        if action == "cancel_checkout":
            self.memory.pending_checkout = False
            self.memory.pending_clear_cart = False
            self.memory.conversational_phase = "browsing"
            self.last_intent = "cancel_checkout"
            return {
                "success": True,
                "action": "cancel_checkout",
                "cart_count": cnt,
                "cart_total": tot,
                "_trace_summary": "checkout=cancelled",
            }

        if action == "request_clear_cart":
            if cnt <= 0:
                self.last_intent = "clear_cart_empty"
                return {
                    "success": False,
                    "error": "Your cart is already empty.",
                    "cart_count": 0,
                    "cart_total": 0.0,
                    "_trace_summary": "clear_request=empty",
                }
            self.memory.pending_clear_cart = True
            self.requires_confirmation = True
            self.last_intent = "clear_cart_confirmation"
            return {
                "success": True,
                "action": "request_clear_cart",
                "requires_confirmation": True,
                "cart_count": cnt,
                "cart_total": tot,
                "note": "Ask customer to explicitly confirm clearing all items before calling confirm_clear_cart.",
                "_trace_summary": f"clear_request=pending({cnt} items)",
            }

        if action == "confirm_clear_cart":
            if cnt <= 0:
                self.memory.pending_clear_cart = False
                return {
                    "success": False,
                    "error": "Cart is already empty.",
                    "cart_count": 0,
                    "cart_total": 0.0,
                    "_trace_summary": "clear_confirm=empty",
                }
            if not self.memory.pending_clear_cart:
                return {
                    "success": False,
                    "error": "Confirmation required first. Call request_clear_cart and ask the customer to confirm before clearing the cart.",
                    "requires_confirmation": True,
                    "_trace_summary": "clear_confirm=blocked_unconfirmed",
                }
            snapshot = self._commit_cart_actions([{"type": "clear_cart", "payload": {}}])
            self.memory.pending_clear_cart = False
            self.memory.pending_checkout = False
            self.memory.last_added_item_id = None
            self.memory.conversational_phase = "browsing"
            self.ui_actions.append({"type": "clear_cart", "payload": {}})
            self.cart_mutated_in_turn = True
            self.last_intent = "clear_cart"
            return {
                "success": True,
                "action": "confirm_clear_cart",
                "cart_count": int(snapshot["cart_count"]),
                "cart_total": float(snapshot["cart_total"]),
                "_trace_summary": "clear_confirm=cleared",
            }

        return {"success": False, "error": f"Unsupported action '{action}'."}

    def _handle_resolve_clarification(self, args: ResolveClarificationArgs) -> Dict[str, Any]:
        if args.action == "cancel":
            res = cancel_session_clarification(memory=self.memory, cart=self.cart)
            if not res.get("success"):
                return {**res, "_trace_summary": "clarify=none"}
            self.target_screen = res["screen"]
            self.target_category_id = res.get("category_id")
            self.target_section_id = res.get("section_id")
            self.last_intent = "cancel_clarification"
            self.requires_confirmation = False
            self.ui_mutated_in_turn = True
            self.response_data_extras["clarification"] = res.get("clarification")
            self.ui_actions.append({
                "type": "navigate",
                "payload": {
                    "screen": res["screen"],
                    **({"category_id": res["category_id"]} if res.get("category_id") else {}),
                    **({"section_id": res["section_id"]} if res.get("section_id") else {}),
                    **({"clarification": res["clarification"]} if res.get("clarification") else {}),
                },
            })
            return {**res, "_trace_summary": "clarify=cancelled"}

        if not args.item_id:
            return {
                "success": False,
                "error": "Provide canonical 'item_id' when action='select'.",
                "_trace_summary": "clarify=missing_id",
            }

        clar_state = self.memory.get_clarification_state()
        eff_qty: Optional[int] = args.order_quantity
        if eff_qty is None and isinstance(clar_state, dict):
            chosen_opt = next((o for o in (clar_state.get("options") or []) if o.get("id") == args.item_id), None)
            if chosen_opt and chosen_opt.get("default_order_quantity"):
                eff_qty = int(chosen_opt["default_order_quantity"])
            else:
                eff_qty = int(clar_state.get("original_requested_quantity") or clar_state.get("requested_quantity") or 1)
        clar_sig = f"resolve_clar:{args.item_id}:{eff_qty}"
        if clar_sig in self._mutated_op_signatures:
            cnt, tot = calculate_cart_totals(self.cart)
            return {
                "success": True,
                "duplicate_prevented": True,
                "note": f"Clarification selection for '{args.item_id}' (qty={eff_qty}) was already applied in this turn.",
                "cart_count": cnt,
                "cart_total": tot,
                "_trace_summary": f"clarify_dup={args.item_id}:{eff_qty}",
            }

        res = resolve_session_clarification(
            item_id=args.item_id,
            order_quantity=args.order_quantity,
            all_items=self.all_items,
            menu_structure=self.menu_structure,
            section_items_db=self.section_items_db,
            memory=self.memory,
            apply_actions_fn=self._commit_cart_actions,
            section_meta=self.section_meta,
            menu_order_map=self.menu_order_map,
        )
        if not res.get("success"):
            return {**res, "_trace_summary": f"clarify_err={args.item_id}"}

        self._mutated_op_signatures.add(clar_sig)

        self.cart_mutated_in_turn = True
        self.ui_mutated_in_turn = True
        for added in res.get("added_items") or []:
            self.ui_actions.append({
                "type": "add_to_cart",
                "payload": {
                    "id": added["id"],
                    "name": added["name"],
                    "price": added["unit_price"],
                    "quantity": added["quantity"],
                },
            })
        next_clar = res.get("clarification")
        if next_clar:
            self.target_screen = "clarification"
            self.last_intent = "clarify_item"
            self.requires_confirmation = True
            self.response_data_extras["clarification"] = next_clar
            self.ui_actions.append({
                "type": "navigate",
                "payload": {"screen": "clarification", "clarification": next_clar},
            })
        else:
            self.target_screen = res["screen"]
            self.target_category_id = res.get("category_id")
            self.target_section_id = res.get("section_id")
            self.last_intent = "add_to_cart"
            self.requires_confirmation = False
            self.response_data_extras["clarification"] = None
            if res.get("category_id"):
                self.response_data_extras["category_id"] = res["category_id"]
            if res.get("section_id"):
                self.response_data_extras["section_id"] = res["section_id"]
            self.ui_actions.append({
                "type": "navigate",
                "payload": {
                    "screen": res["screen"],
                    **({"category_id": res["category_id"]} if res.get("category_id") else {}),
                    **({"section_id": res["section_id"]} if res.get("section_id") else {}),
                },
            })
        added_ids = [a["id"] for a in (res.get("added_items") or [])]
        if added_ids:
            self.response_data_extras["items_added"] = added_ids
            self.response_data_extras["item_id"] = added_ids[-1]
        llm_res = dict(res)
        if isinstance(res.get("clarification"), dict):
            llm_res["clarification"] = _slim_clarification_for_llm(res["clarification"])
        if isinstance(res.get("cart"), list):
            llm_res["cart"] = [
                {
                    "id": c.get("id"),
                    "name": c.get("name"),
                    "quantity": c.get("quantity"),
                    "price": c.get("price"),
                    "subtotal": c.get("subtotal"),
                }
                for c in res["cart"]
            ]
        return {
            **llm_res,
            "_trace_summary": f"clarify_resolved={','.join(added_ids)} next={'yes' if next_clar else 'done'} total={res.get('cart_total', 0):.0f}",
        }

    def _handle_find_and_order_items(self, args: FindAndOrderItemsArgs) -> Dict[str, Any]:
        """
        Composite single-round ordering capability:
        1. Resolves each requested item against authoritative catalogue & pack semantics.
        2. Validates availability, pricing, and idempotent mutation signatures.
        3. Commits all unambiguous additions immediately to cart (safe partial execution).
        4. Opens authoritative clarification UI for the first ambiguous/pack-uncertain item
           while queuing remaining ambiguous items without duplicating already-added items.
        """
        self.memory.pending_clear_cart = False

        full_pool = list(self.all_items.values())
        cart_actions: List[Dict[str, Any]] = []
        op_sigs: List[str] = []
        unavailable_items: List[Dict[str, Any]] = []
        not_found_items: List[str] = []
        ambiguous_queue: List[Dict[str, Any]] = []
        duplicate_skipped: List[Dict[str, Any]] = []
        browse_views: List[Dict[str, Any]] = []

        for spec in args.items:
            q = (spec.query or "").strip()
            qty = max(1, int(spec.quantity or 1))
            pool = full_pool
            if spec.dietary_filter or spec.spice_level or spec.serving_temperature:
                pool = [
                    it for it in full_pool
                    if (not spec.dietary_filter or it.get("dietary_type") == spec.dietary_filter or (spec.dietary_filter == "jain" and it.get("section_id") == "north_indian_jain_items"))
                    and (not spec.spice_level or (it.get("product_knowledge") or {}).get("spice_level") == spec.spice_level)
                    and (not spec.serving_temperature or (it.get("product_knowledge") or {}).get("serving_temperature") == spec.serving_temperature)
                ]

            mres = _match_products_for_order(
                q,
                pool,
                self.section_meta,
                self.menu_order_map,
                intended_quantity=qty,
                include_unavailable=True,
                include_attr_matches=bool(spec.dietary_filter or spec.spice_level or spec.serving_temperature),
            )
            status = mres["resolution_status"]
            cands = list(mres.get("candidates") or [])

            if status == "unambiguous" and mres.get("exact_item_id"):
                ex_id = mres["exact_item_id"]
                eff_qty = int(mres.get("effective_quantity") or qty)
                cat_it = self.all_items.get(ex_id)
                if cat_it:
                    browse_views.append(_compact_item_view(cat_it, self.section_meta))
                sig = f"add:{ex_id}:{eff_qty}"
                if sig in self._mutated_op_signatures or sig in op_sigs:
                    duplicate_skipped.append({"id": ex_id, "name": (cat_it or {}).get("name", ex_id), "quantity": eff_qty})
                    continue
                cart_actions.append({"type": "add_to_cart", "payload": {"id": ex_id, "quantity": eff_qty}})
                op_sigs.append(sig)
            elif status in ("ambiguous", "pack_ambiguity") or (status == "attribute_matches" and len(cands) >= 2):
                for c in cands[:12]:
                    browse_views.append(_compact_item_view(c, self.section_meta))
                ambiguous_queue.append({
                    "query": q,
                    "quantity": qty,
                    "candidates": cands,
                    "question": mres.get("clarification_question") or _build_clarification_question(q, qty),
                })
            elif status == "attribute_matches" and len(cands) == 1:
                only = cands[0]
                browse_views.append(_compact_item_view(only, self.section_meta))
                ex_id = only["id"]
                sig = f"add:{ex_id}:{qty}"
                if sig in self._mutated_op_signatures or sig in op_sigs:
                    duplicate_skipped.append({"id": ex_id, "name": only.get("name", ex_id), "quantity": qty})
                    continue
                cart_actions.append({"type": "add_to_cart", "payload": {"id": ex_id, "quantity": qty}})
                op_sigs.append(sig)
            elif status == "unavailable_only":
                for c in cands[:3]:
                    browse_views.append(_compact_item_view(c, self.section_meta))
                unavailable_items.append({
                    "query": q,
                    "matches": [{"id": c["id"], "name": c["name"]} for c in cands[:3]],
                    "reason": "Currently unavailable or pending review",
                })
            else:
                not_found_items.append(q)

        snapshot = self._commit_cart_actions(cart_actions) if cart_actions else {
            "cart": self.cart,
            "cart_count": calculate_cart_totals(self.cart)[0],
            "cart_total": calculate_cart_totals(self.cart)[1],
            "applied": [],
            "rejected": [],
        }

        applied = list(snapshot.get("applied") or [])
        rejected = list(snapshot.get("rejected") or [])
        added_summary: List[Dict[str, Any]] = []
        added_ids: List[str] = []

        applied_ids = {ap.get("id") for ap in applied if ap.get("type") == "add_to_cart"}
        for sig_str, act in zip(op_sigs, cart_actions):
            if (act.get("payload") or {}).get("id") in applied_ids:
                self._mutated_op_signatures.add(sig_str)

        for ap in applied:
            if ap.get("type") == "add_to_cart":
                iid = ap["id"]
                added_ids.append(iid)
                self.memory.set_last_added_item(iid)
                self.ui_actions.append({
                    "type": "add_to_cart",
                    "payload": {
                        "id": iid,
                        "name": ap.get("name"),
                        "price": ap.get("unit_price"),
                        "quantity": ap.get("quantity", 1),
                    },
                })
                added_summary.append({
                    "id": iid,
                    "name": ap.get("name"),
                    "quantity": int(ap.get("quantity", 1)),
                    "unit_price": float(ap.get("unit_price", 0)),
                })

        if applied:
            self.cart_mutated_in_turn = True
            self.response_data_extras["items_added"] = added_ids
            self.response_data_extras["item_id"] = added_ids[-1]

        for r in rejected:
            unavailable_items.append({
                "query": r.get("name") or r.get("id") or "item",
                "reason": r.get("reason") or "Unavailable",
            })

        if browse_views:
            self.last_browse_options = browse_views

        clar_llm: Optional[Dict[str, Any]] = None
        if ambiguous_queue:
            first_amb = ambiguous_queue[0]
            rest_queue = [
                {"query": a["query"], "quantity": a["quantity"]}
                for a in ambiguous_queue[1:]
            ]
            prior_clar = self.memory.get_clarification_state() or {}
            origin_screen = (
                prior_clar.get("origin_screen")
                if prior_clar.get("origin_screen")
                else (self.memory.active_screen if self.memory.active_screen and self.memory.active_screen != "clarification" else "categories")
            )
            origin_cat = prior_clar.get("origin_category_id", self.memory.active_category)
            origin_sec = prior_clar.get("origin_section_id", self.memory.active_section)
            # Only carry already-added items in resolved_selections (not duplicates from pending_requests)
            resolved_so_far = list(added_summary)
            first_qty = first_amb["quantity"]
            option_views = [
                _build_clarification_option(it, self.section_meta, first_qty)
                for it in first_amb["candidates"][:35]
            ]
            clar_payload = self._build_clarification_state_payload(
                question=first_amb["question"],
                query=first_amb["query"],
                original_query=first_amb["query"],
                original_qty=first_qty,
                option_views=option_views,
                origin_screen=origin_screen,
                origin_cat=origin_cat,
                origin_sec=origin_sec,
                pending_queue=rest_queue,
                resolved_so_far=resolved_so_far,
            )
            self._apply_clarification_state_to_turn(clar_payload, is_refresh=False)
            clar_llm = _slim_clarification_for_llm(clar_payload, active_screen="clarification")
        elif applied:
            self.memory.clear_pending_clarification()
            self.last_intent = "add_to_cart"
        elif unavailable_items:
            self.last_intent = self.last_intent or "item_unavailable"
        else:
            self.last_intent = self.last_intent or "menu_query"

        cnt = int(snapshot["cart_count"])
        tot = float(snapshot["cart_total"])
        res: Dict[str, Any] = {
            "success": bool(applied or clar_llm),
            "added": added_summary,
            "cart_count": cnt,
            "cart_total": tot,
            "_trace_summary": f"order added={len(added_summary)} ambig={len(ambiguous_queue)} unavail={len(unavailable_items)} not_found={len(not_found_items)} total={tot:.0f}",
        }
        if clar_llm:
            res["clarification"] = clar_llm
        if unavailable_items:
            res["unavailable"] = unavailable_items
        if not_found_items:
            res["not_found"] = not_found_items
        if duplicate_skipped:
            res["duplicate_skipped"] = duplicate_skipped
        if not res["success"] and (unavailable_items or not_found_items):
            # Mark tool outcome cleanly succeeded from a deterministic search perspective if not malformed args
            res["success"] = True
        return res

    def maybe_apply_browse_fallback_navigation(
        self,
        *,
        starting_screen: Optional[str],
        starting_category: Optional[str],
        starting_section: Optional[str],
    ) -> bool:
        """
        Synchronizes the kiosk screen when a pure category/section discovery turn
        via browse_or_search_menu resolves a unique destination but no explicit
        navigate_kiosk call was issued in that turn.
        """
        if (
            starting_screen in ("cart", "clarification", "order_complete")
            or self.target_screen is not None
            or self.ui_mutated_in_turn
            or self.cart_mutated_in_turn
            or self.focused_item_id is not None
            or self.last_intent != "menu_query"
        ):
            return False

        all_outcomes = [o for rnd in self.round_tool_outcomes for o in rnd]
        if not all_outcomes or any(o.get("name") != "browse_or_search_menu" for o in all_outcomes):
            return False

        browse_outcomes = [
            o for o in all_outcomes
            if o.get("ok") and (o.get("result") or {}).get("success")
        ]
        if not browse_outcomes:
            return False

        last_bo = browse_outcomes[-1]
        b_args = last_bo.get("args") or {}
        b_res = last_bo.get("result") or {}
        b_mode = b_args.get("mode", "order")
        r_status = b_res.get("resolution_status")

        if (
            b_args.get("spice_level")
            or b_args.get("serving_temperature")
            or b_args.get("max_price") is not None
            or (b_args.get("sort_by") or "relevance") != "relevance"
            or r_status in ("browse_selection", "clarification_refreshed", "not_found")
        ):
            return False

        has_explicit_scope = bool(b_args.get("section_id") or b_args.get("category_id"))
        is_discovery = (
            b_mode == "browse"
            or r_status == "category_browse"
            or (not (b_args.get("query") or "").strip() and has_explicit_scope)
            or (r_status == "attribute_matches" and len(b_res.get("matching_sections") or []) == 1)
        )
        if not is_discovery or r_status == "not_found":
            return False

        nav_target: Optional[str] = None
        nav_section_id: Optional[str] = None
        nav_category_id: Optional[str] = None

        arg_sec = b_args.get("section_id")
        arg_cat = b_args.get("category_id")
        matched_secs = b_res.get("matching_sections") or []
        matched_cats = b_res.get("matching_categories") or []

        if arg_sec and arg_sec in self.section_meta:
            nav_target = "menu_items"
            nav_section_id = arg_sec
            nav_category_id = self.section_meta[arg_sec].get("parent_category")
        elif len(matched_secs) == 1 and matched_secs[0].get("section_id") in self.section_meta:
            nav_target = "menu_items"
            nav_section_id = matched_secs[0]["section_id"]
            nav_category_id = self.section_meta[nav_section_id].get("parent_category")
        elif arg_cat and arg_cat in self.category_meta:
            promoted_sec = self._resolve_direct_section_for_category_nav(arg_cat)
            if promoted_sec:
                nav_target = "menu_items"
                nav_section_id = promoted_sec
                nav_category_id = arg_cat
            else:
                nav_target = "subcategories"
                nav_category_id = arg_cat
        elif len(matched_cats) == 1 and matched_cats[0].get("category_id") in self.category_meta:
            cand_cat = matched_cats[0]["category_id"]
            promoted_sec = self._resolve_direct_section_for_category_nav(cand_cat)
            if promoted_sec:
                nav_target = "menu_items"
                nav_section_id = promoted_sec
                nav_category_id = cand_cat
            else:
                nav_target = "subcategories"
                nav_category_id = cand_cat
        elif b_mode == "browse" and starting_screen in ("home", "categories", "subcategories"):
            item_secs = {
                it.get("section_id")
                for it in (b_res.get("items") or [])
                if it.get("section_id") in self.section_meta
            }
            if len(item_secs) == 1:
                nav_target = "menu_items"
                nav_section_id = next(iter(item_secs))
                nav_category_id = self.section_meta[nav_section_id].get("parent_category")

        if not nav_target:
            return False
        if nav_target == "menu_items" and starting_screen == "menu_items" and starting_section == nav_section_id:
            return False
        if nav_target == "subcategories" and starting_screen == "subcategories" and starting_category == nav_category_id:
            return False

        self._handle_navigate_kiosk(
            NavigateKioskArgs(
                target_screen=nav_target,
                section_id=nav_section_id,
                category_id=nav_category_id,
            )
        )
        return True


# ==============================================================================
# Shared Clarification Resolution & Queue Helpers (Used by Both Voice Tools & REST)
# ==============================================================================

def _build_section_meta_and_order(
    menu_structure: List[Dict[str, Any]],
    section_items_db: Dict[str, List[Dict[str, Any]]],
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, int]]:
    section_meta: Dict[str, Dict[str, str]] = {}
    menu_order_map: Dict[str, int] = {}
    idx = 0
    for grp in menu_structure or []:
        gid = grp["id"]
        for sec in grp.get("sections", []):
            sid = sec["id"]
            section_meta[sid] = {
                "id": sid,
                "parent_category": gid,
                "canonical_name": sec.get("canonical_name"),
                "kannada_name": sec.get("kannada_name"),
            }
            for it in (section_items_db.get(sid) or []):
                iid = it.get("id")
                if iid and iid not in menu_order_map:
                    menu_order_map[iid] = idx
                    idx += 1
    return section_meta, menu_order_map


def cancel_session_clarification(
    *,
    memory: SessionConversationMemory,
    cart: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Cancels active browse_selection (preserving pending_clarification) or pending clarification cleanly."""
    browse_sel = memory.get_browse_selection()
    if browse_sel:
        origin_screen = browse_sel.get("origin_screen") or "categories"
        origin_cat = browse_sel.get("origin_category_id")
        origin_sec = browse_sel.get("origin_section_id")
        memory.clear_browse_selection()
        restored_clar = memory.get_clarification_state() if origin_screen == "clarification" else None
        if restored_clar:
            memory.update_screen_context(screen="clarification")
            cnt, tot = calculate_cart_totals(cart)
            return {
                "success": True,
                "clarification": restored_clar,
                "screen": "clarification",
                "category_id": origin_cat,
                "section_id": origin_sec,
                "cart": list(cart),
                "cart_count": cnt,
                "cart_total": tot,
                "message": "Returned to your pending selection.",
            }
        memory.update_screen_context(screen=origin_screen, category=origin_cat, section=origin_sec)
        cnt, tot = calculate_cart_totals(cart)
        return {
            "success": True,
            "clarification": None,
            "screen": origin_screen,
            "category_id": origin_cat,
            "section_id": origin_sec,
            "cart": list(cart),
            "cart_count": cnt,
            "cart_total": tot,
            "message": "Returned to menu view.",
        }

    clar = memory.get_clarification_state()
    origin_screen = (clar or {}).get("origin_screen") or "categories"
    origin_cat = (clar or {}).get("origin_category_id")
    origin_sec = (clar or {}).get("origin_section_id")
    memory.clear_pending_clarification()
    memory.update_screen_context(screen=origin_screen, category=origin_cat, section=origin_sec)
    cnt, tot = calculate_cart_totals(cart)
    return {
        "success": True,
        "clarification": None,
        "screen": origin_screen,
        "category_id": origin_cat,
        "section_id": origin_sec,
        "cart": list(cart),
        "cart_count": cnt,
        "cart_total": tot,
        "message": "Selection cancelled. Your cart remains unchanged.",
    }


def resolve_session_clarification(
    *,
    item_id: str,
    order_quantity: Optional[int],
    all_items: Dict[str, Dict[str, Any]],
    menu_structure: List[Dict[str, Any]],
    section_items_db: Dict[str, List[Dict[str, Any]]],
    memory: SessionConversationMemory,
    apply_actions_fn: Any,
    section_meta: Optional[Dict[str, Dict[str, str]]] = None,
    menu_order_map: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Validates a customer's clarification choice, executes authoritative cart add
    with preserved quantity (and pack-size awareness), and advances through any
    pending queued ambiguous items cleanly without losing prior selections.
    """
    clar = memory.get_clarification_state()
    if not clar:
        return {"success": False, "error": "No active product clarification is pending."}

    sec_meta = section_meta
    ord_map = menu_order_map
    if sec_meta is None or ord_map is None:
        sec_meta, ord_map = _build_section_meta_and_order(menu_structure, section_items_db)

    allowed_ids = {o.get("id") for o in (clar.get("options") or []) if o.get("id")}
    if not allowed_ids or item_id not in allowed_ids:
        return {"success": False, "error": f"Item '{item_id}' is not part of the active clarification options."}

    cat_item = all_items.get(item_id)
    if not cat_item:
        return {"success": False, "error": f"Menu item '{item_id}' not found in catalogue."}
    if cat_item.get("available") is False or cat_item.get("requires_review") is True:
        return {"success": False, "error": f"{cat_item['name']} is currently unavailable for ordering."}

    chosen_opt = next((o for o in (clar.get("options") or []) if o.get("id") == item_id), None)
    if order_quantity is not None:
        qty_to_add = int(order_quantity)
    elif chosen_opt and chosen_opt.get("default_order_quantity"):
        qty_to_add = int(chosen_opt["default_order_quantity"])
    else:
        qty_to_add = int(clar.get("original_requested_quantity") or clar.get("requested_quantity") or 1)

    if qty_to_add <= 0 or qty_to_add > 99:
        return {"success": False, "error": "Quantity must be between 1 and 99."}

    snapshot = apply_actions_fn([{"type": "add_to_cart", "payload": {"id": item_id, "quantity": qty_to_add}}])
    applied = list(snapshot.get("applied") or [])
    rejected = list(snapshot.get("rejected") or [])
    if not applied or rejected:
        reason = rejected[0].get("reason") if rejected else "Could not add selected item."
        return {"success": False, "error": reason}

    memory.set_last_added_item(item_id)
    added_items: List[Dict[str, Any]] = [{
        "id": item_id,
        "name": cat_item["name"],
        "quantity": qty_to_add,
        "unit_price": float(cat_item["price"]),
    }]
    resolved_selections = list(clar.get("resolved_selections") or []) + added_items
    unfulfilled_notes: List[str] = []

    origin_screen = clar.get("origin_screen") or "categories"
    origin_cat = clar.get("origin_category_id")
    origin_sec = clar.get("origin_section_id")
    pending_queue = list(clar.get("pending_requests") or [])

    # Advance through remaining queued items from a multi-item utterance
    while pending_queue:
        nxt = pending_queue.pop(0)
        nq = (nxt.get("query") or "").strip()
        nqty = max(1, int(nxt.get("quantity") or 1))
        if not nq:
            continue

        mres = _match_products_for_order(
            nq,
            list(all_items.values()),
            sec_meta,
            ord_map,
            intended_quantity=nqty,
            include_unavailable=True,
        )
        r_status = mres["resolution_status"]

        if r_status == "unambiguous" and mres.get("exact_item_id"):
            ex_id = mres["exact_item_id"]
            ex_qty = int(mres.get("effective_quantity") or nqty)
            snap2 = apply_actions_fn([{"type": "add_to_cart", "payload": {"id": ex_id, "quantity": ex_qty}}])
            if snap2.get("applied") and not snap2.get("rejected"):
                ex_cat = all_items[ex_id]
                memory.set_last_added_item(ex_id)
                rec = {"id": ex_id, "name": ex_cat["name"], "quantity": ex_qty, "unit_price": float(ex_cat["price"])}
                added_items.append(rec)
                resolved_selections.append(rec)
                snapshot = snap2
            else:
                rej_reason = (snap2.get("rejected") or [{}])[0].get("reason") or f"{nq} is unavailable."
                unfulfilled_notes.append(rej_reason)
            continue

        if r_status in ("ambiguous", "pack_ambiguity") and mres.get("candidates"):
            option_views = [
                _build_clarification_option(it, sec_meta, nqty)
                for it in mres["candidates"][:35]
            ]
            question = mres.get("clarification_question") or _build_clarification_question(nq, nqty)
            next_clar: Dict[str, Any] = {
                "active": True,
                "clarification_active": True,
                "question": question,
                "query": nq,
                "original_query": nq,
                "requested_quantity": nqty,
                "original_requested_quantity": nqty,
                "discovery_query": None,
                "mode": "selecting",
                "purpose": "disambiguate_order",
                "origin_screen": origin_screen,
                "origin_category_id": origin_cat,
                "origin_section_id": origin_sec,
                "options": option_views,
                "pending_requests": pending_queue,
                "resolved_selections": resolved_selections,
            }
            memory.set_pending_clarification(
                [o["id"] for o in option_views],
                prompt=nq,
                clarification_data=next_clar,
            )
            memory.set_last_options_shown(option_views)
            memory.update_screen_context(screen="clarification")
            added_summary = ", ".join(f"{a['quantity']} {a['name']}" for a in added_items)
            msg = f"Added {added_summary}. {question}"
            return {
                "success": True,
                "added_items": added_items,
                "clarification": next_clar,
                "screen": "clarification",
                "cart": list(snapshot.get("cart") or []),
                "cart_count": int(snapshot.get("cart_count") or 0),
                "cart_total": float(snapshot.get("cart_total") or 0.0),
                "message": msg,
            }

        if r_status == "unavailable_only":
            unavail_names = ", ".join(c["name"] for c in mres["candidates"][:3])
            unfulfilled_notes.append(f"{unavail_names or nq} is currently unavailable.")
        else:
            unfulfilled_notes.append(f"Could not find '{nq}' on the menu.")

    # Queue complete: clear clarification state and return smoothly
    memory.clear_pending_clarification()
    memory.update_screen_context(screen=origin_screen, category=origin_cat, section=origin_sec)
    added_summary = ", ".join(f"{a['quantity']} {a['name']}" for a in added_items)
    total_val = float(snapshot.get("cart_total") or 0.0)
    msg = f"Added {added_summary} to your cart (total ₹{total_val:.0f})."
    if unfulfilled_notes:
        msg = f"{msg} {' '.join(unfulfilled_notes)}"

    return {
        "success": True,
        "added_items": added_items,
        "clarification": None,
        "screen": origin_screen,
        "category_id": origin_cat,
        "section_id": origin_sec,
        "cart": list(snapshot.get("cart") or []),
        "cart_count": int(snapshot.get("cart_count") or 0),
        "cart_total": total_val,
        "message": msg,
    }
