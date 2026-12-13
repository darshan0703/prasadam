"""
Pydantic POS Tool Argument Schemas, Provider Declarations & Capability Gating Registry.
"""

from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING
from pydantic import BaseModel, ConfigDict, Field, model_validator

from conversation_memory import SessionConversationMemory

if TYPE_CHECKING:
    from cashier_tools import TurnExecutionContext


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
    exclude_keywords: Optional[List[str]] = None
    include_ingredients: Optional[List[str]] = None
    exclude_ingredients: Optional[List[str]] = None
    require_definite: bool = False
    allow_optional: bool = True
    optional_only: bool = False
    mode: str = Field(default="browse", pattern="^(order|browse)$")
    intended_quantity: int = Field(default=1, ge=1, le=99)
    limit: int = Field(default=60, ge=1, le=200)
    offset: int = Field(default=0, ge=0)


class GetItemDetailsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item_id: Optional[str] = None
    item_name: Optional[str] = None
    ingredient_query: Optional[str] = None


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


class PendingRequestUpdateSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_query: str = Field(..., min_length=1)
    op: str = Field(default="set_quantity", pattern="^(set_quantity|replace|remove)$")
    quantity: Optional[int] = Field(default=None, ge=0, le=99)
    new_query: Optional[str] = None
    dietary_filter: Optional[str] = Field(default=None, pattern="^(jain|pure_veg)$")
    spice_level: Optional[str] = Field(default=None, pattern="^(none|mild|medium|spicy)$")
    serving_temperature: Optional[str] = Field(default=None, pattern="^(hot|warm|chilled|room_temperature)$")


class ResolveClarificationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = Field(default="select", pattern="^(select|cancel|skip_current|update_pending)$")
    item_id: Optional[str] = None
    order_quantity: Optional[int] = Field(default=None, ge=1, le=99)
    pending_updates: Optional[List[PendingRequestUpdateSpec]] = None


class CheckoutControlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: str = Field(
        ...,
        pattern="^(initiate_checkout|confirm_checkout|select_payment_method|cancel_checkout|request_clear_cart|confirm_clear_cart)$",
    )
    payment_method: Optional[str] = Field(
        default=None,
        description="Required when action='select_payment_method': 'cash', 'card', 'upi', 'demo_cash', 'demo_card', or 'demo_upi'.",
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


TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "name": "find_and_order_items",
        "description": (
            "ALWAYS call this ADD-ONLY ordering tool for any request with ordering intent or dish quantities "
            "(even broad asks like 'one sweet', 'two coffees', or Kannada/Kanglish orders)—NEVER call browse_or_search_menu when ordering, "
            "and NEVER use it to remove, cancel, delete or reduce quantities of existing cart items (use modify_cart). "
            "Extracts ALL requested items & quantities from an utterance in ONE call, adds all clear available dishes to the cart, "
            "opens ONE clarification question at a time for ambiguous items while preserving the remaining queue, "
            "and reports unavailable/non-menu items cleanly without blocking valid ones."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Concise dish or category keyword in clean English menu form (always translate Kannada/Kanglish terms to English catalog terms and keep pack counts like 'Idly (1)', e.g. 'Idly (1)', 'sweet', 'Masala Dosa', 'Black Coffee')."},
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
                "query": {"type": "string", "description": "Narrowed dish, ingredient, or style keyword (e.g. 'Paneer', 'Coffee', 'Masala Dosa'). Leave empty '' when browsing or opening a full section or category (such as meals, drinks/beverages, sweets/desserts, dosas, starters, or curries)."},
                "category_id": {"type": "string", "description": "Multi-section macro-group ID from CATALOGUE DIRECTORY (e.g. 'starters_and_sides', 'south_indian_favourites', 'curries_and_main_course', 'meals_and_rice') ONLY when browsing the combined macro-group and no single leaf section_id (such as 'meals') covers the request."},
                "section_id": {"type": "string", "description": "Leaf section ID from CATALOGUE DIRECTORY (prefer this whenever a specific section covers the ask, e.g. 'meals' for Meals—not 'meals_and_rice', 'sweet_items' for sweets/desserts, 'indian_curries', 'hot_beverages' for drinks/coffee/tea, 'indian_breads_roti', 'dose_special' for dosas)."},
                "dietary_filter": {"type": "string", "enum": ["jain", "pure_veg"]},
                "spice_level": {"type": "string", "enum": ["none", "mild", "medium", "spicy"]},
                "serving_temperature": {"type": "string", "enum": ["hot", "warm", "chilled", "room_temperature"]},
                "sort_by": {"type": "string", "enum": ["relevance", "price_asc", "price_desc"]},
                "max_price": {"type": "number", "description": "Max unit price in INR."},
                "include_unavailable": {"type": "boolean", "description": "True to include unavailable items."},
                "exclude_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional excluded ingredients/terms (e.g. ['ghee', 'onion']).",
                },
                "include_ingredients": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Required ingredients in canonical or natural form (e.g. ['paneer'], ['spinach']).",
                },
                "exclude_ingredients": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Excluded ingredients in canonical or natural form (e.g. ['onion', 'garlic', 'milk']).",
                },
                "require_definite": {
                    "type": "boolean",
                    "description": "True when customer wants only dishes that definitely contain the ingredient (excludes optional/variable recipes).",
                },
                "allow_optional": {
                    "type": "boolean",
                    "description": "Whether optional/variable ingredient recipes are allowed (default true).",
                },
                "optional_only": {
                    "type": "boolean",
                    "description": "True when customer specifically asks for dishes where the ingredient is optional or variable.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["order", "browse"],
                    "description": "'browse' (default) when viewing categories, exploring options, or filtering; use find_and_order_items instead when ordering dishes or drinks.",
                },
                "intended_quantity": {"type": "integer", "description": "Requested quantity (default 1) when mode='order'."},
                "limit": {"type": "integer", "description": "Max results per page (1-200, default 60)."},
                "offset": {"type": "integer", "description": "Zero-based pagination offset (default 0)."},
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
                "ingredient_query": {"type": "string", "description": "Optional specific ingredient asked about on this dish (e.g. 'paneer', 'cheese', 'milk')."},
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
            "Use target_screen='cart' when the customer asks to view, open, or go to their cart or tray. "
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
        "description": (
            "Resolve, skip, update, or cancel active pending_clarification with preserved quantity, "
            "apply corrections to queued pending_requests if needed, and advance automatically to the next pending item."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["select", "cancel", "skip_current", "update_pending"],
                    "description": "'select' adds chosen item_id and advances queue; 'skip_current' drops current pending item and advances queue; 'update_pending' modifies current order_quantity or queued pending_requests without resolving current item yet; 'cancel' exits clarification.",
                },
                "item_id": {"type": "string", "description": "Chosen canonical candidate item_id when action='select'."},
                "order_quantity": {"type": "integer", "description": "Override quantity when customer specifies/corrects quantity for the active pending item."},
                "pending_updates": {
                    "type": "array",
                    "description": "Optional modifications to queued items in INTERACTION STATE.pending_clarification.pending_requests (not yet in cart).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "target_query": {"type": "string", "description": "Existing query in pending_requests (e.g. 'coffee', 'Masala Dosa')."},
                            "op": {"type": "string", "enum": ["set_quantity", "replace", "remove"]},
                            "quantity": {"type": "integer", "description": "Updated quantity (0-99)."},
                            "new_query": {"type": "string", "description": "Replacement dish query when op='replace'."},
                        },
                        "required": ["target_query", "op"],
                    },
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "checkout_control",
        "description": "Control voice-driven checkout ('initiate_checkout', 'confirm_checkout', 'select_payment_method', 'cancel_checkout') or confirmation-gated clear ('request_clear_cart' before 'confirm_clear_cart'). Never claim payment finished.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "initiate_checkout",
                        "confirm_checkout",
                        "select_payment_method",
                        "cancel_checkout",
                        "request_clear_cart",
                        "confirm_clear_cart",
                    ],
                },
                "payment_method": {
                    "type": "string",
                    "description": "Payment method when action='select_payment_method': 'cash', 'card', or 'upi'.",
                },
            },
            "required": ["action"],
        },
    },
]

TOOL_DECLARATIONS_BY_NAME: Dict[str, Dict[str, Any]] = {
    t["name"]: t for t in TOOL_DECLARATIONS
}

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
        """Determines state-valid initial capabilities while giving active clarification precedence."""
        has_clar = bool(memory.get_clarification_state())
        has_browse_sel = bool(memory.get_browse_selection())
        in_checkout_confirm = (current_screen == "cart" and bool(memory.pending_checkout))
        has_shown_or_discussed = bool(
            memory.last_options_shown
            or memory.selected_item_id
            or memory.recently_discussed_items
            or has_clar
            or has_browse_sel
        )

        if has_clar:
            names: List[str] = ["resolve_clarification", "find_and_order_items", "browse_or_search_menu", "navigate_kiosk"]
        else:
            names = ["find_and_order_items", "browse_or_search_menu", "navigate_kiosk"]

        if not in_checkout_confirm:
            names.append("get_item_details")

        if (
            cart_count > 0
            or current_screen == "cart"
            or memory.pending_checkout
            or len(memory.last_options_shown or []) >= 2
            or len(memory.recently_discussed_items or []) >= 2
        ):
            names.append("get_cart_and_compare")

        if (not has_clar and not in_checkout_confirm) or bool(memory.last_order_number):
            names.append("get_restaurant_policy_or_order")

        if cart_count > 0 or has_shown_or_discussed:
            names.append("modify_cart")

        if has_browse_sel and "resolve_clarification" not in names:
            names.append("resolve_clarification")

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
        require_tool_call: bool = False,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Returns (tool_declarations, tool_choice) for the given loop round."""
        if fact_correction_pending:
            return [], "none"

        if require_tool_call:
            return cls._filter_decls(
                cls.get_round1_tool_names(
                    current_screen=current_screen,
                    memory=memory,
                    cart_count=cart_count,
                )
            ), "required"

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
            if any(o.get("name") == "get_item_details" for o in last_outcomes) and "browse_or_search_menu" not in recovery:
                recovery.append("browse_or_search_menu")
            return cls._filter_decls(recovery), "auto"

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
                if r_status == "browse_selection":
                    next_names.extend(["get_item_details", "modify_cart"])
            elif r_status == "not_found" and b_mode == "browse":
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
            if bool(memory.get_clarification_state()):
                next_names.append("resolve_clarification")
            next_names.extend(["navigate_kiosk", "modify_cart", "get_item_details"])
        if browse_order_unadded_exact:
            if bool(memory.get_clarification_state()):
                next_names.append("resolve_clarification")
            next_names.extend(["modify_cart", "navigate_kiosk"])
            if cart_count > 0:
                next_names.append("checkout_control")
        if browse_discovery_needs_nav:
            next_names.extend(["navigate_kiosk", "get_item_details", "get_cart_and_compare", "modify_cart"])
        if browse_order_not_found and not next_names and len(exec_ctx.round_tool_outcomes) == 1:
            next_names.extend(["browse_or_search_menu", "navigate_kiosk"])

        if any(
            o["name"] == "get_item_details" and bool((o.get("result") or {}).get("ambiguous"))
            for o in last_outcomes
        ):
            next_names.extend(["get_item_details", "navigate_kiosk", "browse_or_search_menu"])

        if (
            "modify_cart" in names_called
            and "resolve_clarification" not in names_called
            and bool(memory.get_clarification_state())
        ):
            next_names.extend(["resolve_clarification", "modify_cart"])

        if next_names:
            return cls._filter_decls(next_names), "auto"

        return [], "none"
