"""
Deterministic POS Tool Execution Coordinator & Session Clarification Helpers
for TheAtom Prasadam Cashier.

Cart math lives in `cart_engine.py`, tool schemas & capability gating live in
`tool_schemas.py`, and catalog ranking/subset matching lives in `catalog_matcher.py`.
This module re-exports those symbols for full backward compatibility.
"""

import json
import re
import time
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel

from cart_engine import _make_cart_line, apply_cart_actions, calculate_cart_totals
from catalog_matcher import (
    _build_clarification_option,
    _build_clarification_question,
    _compact_item_view,
    _extract_browse_subset_tokens,
    _extract_pack_info,
    _filter_browse_subset_items,
    _match_products_for_order,
    _norm_tokens,
    _score_catalog_item,
    _score_name_match,
    _word_similarity,
    build_item_attribute_evidence,
    evaluate_exclusion_evidence,
)
from conversation_memory import SessionConversationMemory, project_clarification_for_llm
from ingredient_conditions import (
    IngredientFilterConditions,
    check_item_ingredient,
    evaluate_pool_with_ingredient_conditions,
    parse_ingredient_conditions,
)
from ingredient_knowledge import KNOWLEDGE_BASIS
from menu_data import build_catalogue_metadata
from perf_instrumentation import get_current_perf_record, perf_span
from tool_schemas import (
    BrowseOrSearchMenuArgs,
    CheckoutControlArgs,
    FindAndOrderItemSpec,
    FindAndOrderItemsArgs,
    GetCartAndCompareArgs,
    GetItemDetailsArgs,
    GetRestaurantPolicyOrOrderArgs,
    ModifyCartArgs,
    ModifyCartOpArgs,
    NavigateKioskArgs,
    PendingClarificationRequestArgs,
    PendingRequestUpdateSpec,
    ResolveClarificationArgs,
    TOOL_CAPABILITY_METADATA,
    TOOL_DECLARATIONS,
    TOOL_DECLARATIONS_BY_NAME,
    ToolCapabilityRegistry,
)

logger = logging.getLogger("prasadam.cashier_tools")

_SENSITIVE_ARG_WORDS = ("api_key", "secret", "token", "password", "authorization", "credential")


def _sanitize_tool_trace_args(raw_args: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Produces a compact, secret-free copy of tool arguments for browser/backend diagnostics."""
    if not isinstance(raw_args, dict):
        return {}
    clean: Dict[str, Any] = {}
    for k, v in raw_args.items():
        if v is None:
            continue
        kl = str(k).lower()
        if any(bad in kl for bad in _SENSITIVE_ARG_WORDS):
            clean[k] = "[REDACTED]"
            continue
        if isinstance(v, str):
            clean[k] = v if len(v) <= 180 else (v[:180] + "...")
        elif isinstance(v, list):
            clean[k] = [_sanitize_tool_trace_args(x) if isinstance(x, dict) else x for x in v[:8]]
        elif isinstance(v, dict):
            clean[k] = _sanitize_tool_trace_args(v)
        else:
            clean[k] = v
    return clean


def _serialize_pending_entry(spec: Any) -> Dict[str, Any]:
    """Serializes a pending order item cleanly without extra keys when attributes are unset."""
    if isinstance(spec, BaseModel):
        q = (getattr(spec, "query", "") or "").strip()
        qty = max(1, int(getattr(spec, "quantity", 1) or 1))
        d_f = getattr(spec, "dietary_filter", None)
        s_l = getattr(spec, "spice_level", None)
        s_t = getattr(spec, "serving_temperature", None)
    else:
        q = (spec.get("query") or "").strip()
        qty = max(1, int(spec.get("quantity") or 1))
        d_f = spec.get("dietary_filter")
        s_l = spec.get("spice_level")
        s_t = spec.get("serving_temperature")
    entry: Dict[str, Any] = {"query": q, "quantity": qty}
    if d_f:
        entry["dietary_filter"] = d_f
    if s_l:
        entry["spice_level"] = s_l
    if s_t:
        entry["serving_temperature"] = s_t
    return entry


def _resolve_order_request_spec(
    spec: Any,
    all_items: Dict[str, Dict[str, Any]],
    section_meta: Dict[str, Dict[str, str]],
    menu_order_map: Dict[str, int],
) -> Dict[str, Any]:
    """
    Shared deterministic resolution for a single requested order item against the
    authoritative catalogue, honoring optional attributes and pack semantics.
    """
    if isinstance(spec, BaseModel):
        q = (getattr(spec, "query", "") or "").strip()
        qty = max(1, int(getattr(spec, "quantity", 1) or 1))
        d_f = getattr(spec, "dietary_filter", None)
        s_l = getattr(spec, "spice_level", None)
        s_t = getattr(spec, "serving_temperature", None)
    else:
        q = (spec.get("query") or "").strip()
        qty = max(1, int(spec.get("quantity") or 1))
        d_f = spec.get("dietary_filter")
        s_l = spec.get("spice_level")
        s_t = spec.get("serving_temperature")

    full_pool = list(all_items.values())
    has_attrs = bool(d_f or s_l or s_t)
    if has_attrs:
        pool = [
            it for it in full_pool
            if (not d_f or it.get("dietary_type") == d_f or (d_f == "jain" and it.get("section_id") == "north_indian_jain_items"))
            and (not s_l or (it.get("product_knowledge") or {}).get("spice_level") == s_l)
            and (not s_t or (it.get("product_knowledge") or {}).get("serving_temperature") == s_t)
        ]
    else:
        pool = full_pool

    mres = _match_products_for_order(
        q,
        pool,
        section_meta,
        menu_order_map,
        intended_quantity=qty,
        include_unavailable=True,
        include_attr_matches=has_attrs,
    )
    status = mres["resolution_status"]
    cands = list(mres.get("candidates") or [])

    if status == "unambiguous" and mres.get("exact_item_id"):
        return {
            "outcome": "exact",
            "query": q,
            "quantity": int(mres.get("effective_quantity") or qty),
            "item_id": mres["exact_item_id"],
            "candidates": cands,
        }
    if status == "attribute_matches" and len(cands) == 1:
        return {
            "outcome": "exact",
            "query": q,
            "quantity": qty,
            "item_id": cands[0]["id"],
            "candidates": cands,
        }
    if status in ("ambiguous", "pack_ambiguity") or (status == "attribute_matches" and len(cands) >= 2):
        return {
            "outcome": "ambiguous",
            "query": q,
            "quantity": qty,
            "candidates": cands,
            "question": mres.get("clarification_question") or _build_clarification_question(q, qty),
        }
    if status == "unavailable_only":
        return {
            "outcome": "unavailable",
            "query": q,
            "quantity": qty,
            "candidates": cands,
        }
    return {
        "outcome": "not_found",
        "query": q,
        "quantity": qty,
        "candidates": [],
    }


def _apply_pending_request_updates(
    pending_queue: List[Dict[str, Any]],
    pending_updates: Optional[List[Any]],
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """
    Deterministically updates/replaces/removes queued items in `pending_requests`
    (items from a multi-item order not yet added to cart).
    Returns (updated_queue, applied_notes, unmatched_notes).
    """
    queue = [dict(p) for p in (pending_queue or []) if isinstance(p, dict)]
    if not pending_updates:
        return queue, [], []

    applied_notes: List[str] = []
    unmatched_notes: List[str] = []

    def _find_best_idx(target_q: str) -> Optional[int]:
        tq_clean = re.sub(r"\s+", " ", (target_q or "").strip().lower())
        if not tq_clean or not queue:
            return None
        for idx, entry in enumerate(queue):
            eq = re.sub(r"\s+", " ", (entry.get("query") or "").strip().lower())
            if eq == tq_clean:
                return idx
        tq_toks = _norm_tokens(tq_clean)
        best_idx: Optional[int] = None
        best_score = 0.0
        for idx, entry in enumerate(queue):
            eq_toks = _norm_tokens(entry.get("query") or "")
            if not eq_toks or not tq_toks:
                continue
            fwd = sum(max((_word_similarity(tt, et) for et in eq_toks), default=0.0) for tt in tq_toks) / len(tq_toks)
            bwd = sum(max((_word_similarity(et, tt) for tt in tq_toks), default=0.0) for et in eq_toks) / len(eq_toks)
            score = max(fwd, bwd)
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_idx if best_score >= 0.72 else None

    for upd in pending_updates:
        if isinstance(upd, BaseModel):
            target_q = (getattr(upd, "target_query", "") or "").strip()
            op = getattr(upd, "op", "set_quantity")
            qty = getattr(upd, "quantity", None)
            new_q = getattr(upd, "new_query", None)
            d_f = getattr(upd, "dietary_filter", None)
            s_l = getattr(upd, "spice_level", None)
            s_t = getattr(upd, "serving_temperature", None)
        elif isinstance(upd, dict):
            target_q = (upd.get("target_query") or "").strip()
            op = upd.get("op") or "set_quantity"
            qty = upd.get("quantity")
            new_q = upd.get("new_query")
            d_f = upd.get("dietary_filter")
            s_l = upd.get("spice_level")
            s_t = upd.get("serving_temperature")
        else:
            continue

        idx = _find_best_idx(target_q)
        if idx is None:
            unmatched_notes.append(f"No queued item matching '{target_q}' was found.")
            continue

        cur = queue[idx]
        old_label = cur.get("query") or target_q
        if op == "remove" or (op == "set_quantity" and qty is not None and int(qty) == 0):
            queue.pop(idx)
            applied_notes.append(f"removed pending {old_label}")
        elif op == "set_quantity":
            if qty is None or int(qty) < 1:
                unmatched_notes.append(f"Valid quantity is required to update pending '{old_label}'.")
                continue
            cur["quantity"] = min(99, int(qty))
            applied_notes.append(f"updated {old_label} quantity to {cur['quantity']}")
        elif op == "replace":
            if not (new_q and str(new_q).strip()):
                unmatched_notes.append(f"Replacement query is required for pending '{old_label}'.")
                continue
            cur["query"] = str(new_q).strip()
            if qty is not None and int(qty) >= 1:
                cur["quantity"] = min(99, int(qty))
            for k, val in (("dietary_filter", d_f), ("spice_level", s_l), ("serving_temperature", s_t)):
                if val is not None:
                    cur[k] = val
                else:
                    cur.pop(k, None)
            applied_notes.append(f"changed pending {old_label} to {cur['query']} x{cur['quantity']}")

    return queue, applied_notes, unmatched_notes


def _sync_resolved_selections_with_cart(
    resolved_selections: Optional[List[Dict[str, Any]]],
    cart: List[Dict[str, Any]],
    all_items: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Keeps active clarification's resolved_selections in sync after mid-clarification cart edits."""
    cart_by_id: Dict[str, Dict[str, Any]] = {
        str(c.get("id") or c.get("item_id")): c
        for c in (cart or [])
        if isinstance(c, dict) and (c.get("id") or c.get("item_id"))
    }
    synced: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in resolved_selections or []:
        if not isinstance(r, dict) or not r.get("id"):
            continue
        rid = str(r["id"])
        if rid in cart_by_id and rid not in seen_ids:
            c_line = cart_by_id[rid]
            cat_it = all_items.get(rid) or {}
            synced.append({
                "id": rid,
                "name": c_line.get("name") or cat_it.get("name") or r.get("name"),
                "quantity": int(c_line.get("quantity") or 1),
                "unit_price": float(c_line.get("price") or r.get("unit_price") or 0.0),
            })
            seen_ids.add(rid)
    for iid, c_line in cart_by_id.items():
        if iid not in seen_ids:
            cat_it = all_items.get(iid) or {}
            synced.append({
                "id": iid,
                "name": c_line.get("name") or cat_it.get("name") or iid,
                "quantity": int(c_line.get("quantity") or 1),
                "unit_price": float(c_line.get("price") or 0.0),
            })
            seen_ids.add(iid)
    return synced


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

@dataclass
class TurnDecision:
    """Single authoritative per-turn interaction decision driving UI state, actions, and spoken reply."""

    decision_type: str  # navigate | clarify | add_item | update_cart | checkout | conversational_response
    target_screen: str
    intent: str
    category_id: Optional[str] = None
    section_id: Optional[str] = None
    clarification: Optional[Dict[str, Any]] = None
    actions: List[Dict[str, Any]] = field(default_factory=list)
    cart_outcome: Dict[str, Any] = field(default_factory=dict)
    provenance: List[str] = field(default_factory=list)
    allowed_facts: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "decision_type": self.decision_type,
            "target_screen": self.target_screen,
            "intent": self.intent,
            "category_id": self.category_id,
            "section_id": self.section_id,
            "has_clarification": bool(isinstance(self.clarification, dict) and self.clarification.get("active")),
            "actions_count": len(self.actions),
            "cart_outcome": dict(self.cart_outcome),
            "provenance": list(self.provenance),
        }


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

        self.section_meta, self.category_meta, self.menu_order_map = build_catalogue_metadata(
            menu_structure, section_items_db
        )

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
        self._extra_provenance: List[str] = []
        self.pos_operations: List[Dict[str, Any]] = []
        self.last_operation_state: str = "not_started"
        self.round_tool_outcomes: List[List[Dict[str, Any]]] = []
        self.attribute_evidence: List[Dict[str, Any]] = []
        self.evidence_flags: Dict[str, Any] = {}

    def add_provenance(self, source: str) -> None:
        if source and source not in self._extra_provenance:
            self._extra_provenance.append(source)

    def resolve_turn_decision(self, *, starting_screen: Optional[str] = None) -> TurnDecision:
        """
        Derives one authoritative structured TurnDecision from committed tool outcomes,
        clarification state, cart mutations, and screen transitions so spoken text,
        KioskResponse fields, and UI actions cannot diverge.
        """
        eff_start = starting_screen or self._starting_screen or "home"
        cnt, tot = calculate_cart_totals(self.cart)
        clar_payload = self.response_data_extras.get("clarification")
        clar_active = bool(isinstance(clar_payload, dict) and clar_payload.get("active"))
        has_nav_action = lambda acts: any(
            isinstance(a, dict) and a.get("type") in {"navigate", "open_product", "go_back"}
            for a in acts
        )

        if (
            clar_active
            or self.target_screen == "clarification"
            or (self.last_intent == "clarify_item" and self.target_screen is None)
            or (self._browse_selection_in_turn and self.target_screen in (None, "clarification"))
        ):
            decision_type = "clarify"
            final_screen = "clarification"
            active_clar = clar_payload if clar_active else self.memory.get_active_display_selection()
            is_browse_sel = bool(
                isinstance(active_clar, dict) and active_clar.get("display_mode") == "browse_selection"
            )
            final_intent = "menu_query" if is_browse_sel else "clarify_item"
            final_cat = None
            final_sec = None
            if active_clar and not has_nav_action(self.ui_actions):
                self.ui_actions.append({
                    "type": "navigate",
                    "payload": {"screen": "clarification", "clarification": active_clar},
                })
            if active_clar:
                self.response_data_extras["clarification"] = active_clar
        elif self.last_intent in ("checkout", "cancel_checkout", "checkout_empty"):
            decision_type = "checkout"
            final_intent = self.last_intent
            final_screen = "cart" if final_intent == "checkout" else (self.target_screen or self.memory.active_screen or eff_start)
            final_cat = self.target_category_id
            final_sec = self.target_section_id
            if final_intent == "checkout" and not has_nav_action(self.ui_actions):
                self.ui_actions.append({"type": "navigate", "payload": {"screen": "cart"}})
            active_clar = clar_payload
        elif self.last_intent in (
            "remove_from_cart",
            "set_quantity",
            "replace_item",
            "clear_cart",
            "clear_cart_confirmation",
            "clear_cart_empty",
        ):
            decision_type = "update_cart"
            final_intent = self.last_intent
            final_screen = self.target_screen or self.memory.active_screen or eff_start
            final_cat = self.target_category_id or (self.memory.active_category if final_screen in {"subcategories", "menu_items"} else None)
            final_sec = self.target_section_id or (self.memory.active_section if final_screen == "menu_items" else None)
            active_clar = clar_payload
            if self.target_screen and not has_nav_action(self.ui_actions):
                nav_payload: Dict[str, Any] = {"screen": final_screen}
                if final_cat and final_screen in {"subcategories", "menu_items"}:
                    nav_payload["category_id"] = final_cat
                if final_sec and final_screen == "menu_items":
                    nav_payload["section_id"] = final_sec
                self.ui_actions.append({"type": "navigate", "payload": nav_payload})
        elif self.last_intent == "add_to_cart" or self.cart_mutated_in_turn:
            decision_type = "add_item"
            final_intent = self.last_intent or "add_to_cart"
            active_clar = clar_payload
            if final_intent == "add_to_cart":
                had_non_categories_target = self.target_screen not in (None, "categories")
                final_screen = "categories"
                final_cat = None
                final_sec = None
                self.memory.update_screen_context(screen="categories", category=None, section=None)
                self.response_data_extras.pop("category_id", None)
                self.response_data_extras.pop("section_id", None)
                self.ui_actions = [
                    a for a in self.ui_actions
                    if not (
                        isinstance(a, dict)
                        and a.get("type") in {"navigate", "open_product", "go_back"}
                        and (a.get("payload") or {}).get("screen") != "categories"
                    )
                ]
                if (eff_start != "categories" or had_non_categories_target) and not has_nav_action(self.ui_actions):
                    self.ui_actions.append({"type": "navigate", "payload": {"screen": "categories"}})
            else:
                final_screen = self.target_screen or self.memory.active_screen or eff_start
                final_cat = self.target_category_id or (self.memory.active_category if final_screen in {"subcategories", "menu_items"} else None)
                final_sec = self.target_section_id or (self.memory.active_section if final_screen == "menu_items" else None)
                if self.target_screen and not has_nav_action(self.ui_actions):
                    nav_payload = {"screen": final_screen}
                    if final_cat and final_screen in {"subcategories", "menu_items"}:
                        nav_payload["category_id"] = final_cat
                    if final_sec and final_screen == "menu_items":
                        nav_payload["section_id"] = final_sec
                    self.ui_actions.append({"type": "navigate", "payload": nav_payload})
        elif (
            self.target_screen is not None
            or self.ui_mutated_in_turn
            or self.last_intent in {
                "show_section",
                "show_category",
                "show_subcategories",
                "product_details",
                "go_back",
                "navigation",
                "cancel_clarification",
            }
        ):
            decision_type = "navigate"
            final_screen = self.target_screen or self.memory.active_screen or eff_start
            final_intent = self.last_intent or "navigation"
            final_cat = self.target_category_id or (self.memory.active_category if final_screen in {"subcategories", "menu_items"} else None)
            final_sec = self.target_section_id or (self.memory.active_section if final_screen == "menu_items" else None)
            active_clar = clar_payload
            if self.target_screen and not has_nav_action(self.ui_actions):
                nav_payload = {"screen": final_screen}
                if final_cat and final_screen in {"subcategories", "menu_items"}:
                    nav_payload["category_id"] = final_cat
                    cat_meta_row = self.category_meta.get(final_cat) or {}
                    if cat_meta_row.get("title_english"):
                        self.response_data_extras.setdefault("category_name", cat_meta_row["title_english"])
                if final_sec and final_screen == "menu_items":
                    nav_payload["section_id"] = final_sec
                    sec_meta_row = self.section_meta.get(final_sec) or {}
                    if sec_meta_row.get("canonical_name"):
                        self.response_data_extras.setdefault("section_name", sec_meta_row["canonical_name"])
                self.ui_actions.append({"type": "navigate", "payload": nav_payload})
        else:
            decision_type = "conversational_response"
            final_screen = self.memory.active_screen or eff_start
            final_intent = self.last_intent or "conversational_response"
            final_cat = self.memory.active_category if final_screen in {"subcategories", "menu_items"} else None
            final_sec = self.memory.active_section if final_screen == "menu_items" else None
            active_clar = None

        provenance = [t["name"] for t in self.tool_trace if t.get("ok") and t.get("name")]
        for ep in self._extra_provenance:
            if ep not in provenance:
                provenance.append(ep)
        if not provenance:
            provenance = ["llm_conversational_turn"]

        verified_items: List[Dict[str, Any]] = []
        seen_item_ids: set[str] = set()
        for src_list in (
            self.last_browse_options or [],
            (active_clar.get("options") if isinstance(active_clar, dict) else []) or [],
            ([self.response_data_extras["item"]] if isinstance(self.response_data_extras.get("item"), dict) else []),
            self.cart or [],
        ):
            for it in src_list:
                if not isinstance(it, dict):
                    continue
                iid = it.get("id") or it.get("item_id")
                nm = it.get("name")
                if iid and iid not in seen_item_ids and nm:
                    seen_item_ids.add(iid)
                    verified_items.append({
                        "id": iid,
                        "name": nm,
                        "price": it.get("price"),
                        "section_id": it.get("section_id"),
                    })

        return TurnDecision(
            decision_type=decision_type,
            target_screen=final_screen,
            intent=final_intent,
            category_id=final_cat,
            section_id=final_sec,
            clarification=active_clar if isinstance(active_clar, dict) else None,
            actions=list(self.ui_actions),
            cart_outcome={
                "mutated": bool(self.cart_mutated_in_turn),
                "cart_count": int(cnt),
                "cart_total": float(tot),
                "items_added": list(self.response_data_extras.get("items_added") or []),
            },
            provenance=provenance,
            allowed_facts={
                "has_tool_provenance": bool(self.tool_trace),
                "verified_items": verified_items,
                "section_id": final_sec,
                "category_id": final_cat,
                "cart_count": int(cnt),
                "cart_total": float(tot),
                "clarification_active": bool(isinstance(active_clar, dict) and active_clar.get("active")),
                "pending_order_clarification": bool(self.memory.get_clarification_state()),
                "evidence_records": list(self.attribute_evidence),
                "evidence_flags": dict(self.evidence_flags),
            },
        )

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
        ingredient_matches: Optional[Dict[str, Dict[str, Any]]] = None,
        pagination_meta: Optional[Dict[str, Any]] = None,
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

        ing_map = ingredient_matches or {}
        option_views = [
            _build_clarification_option(
                it,
                self.section_meta,
                1,
                ingredient_match=ing_map.get(it["id"]),
            )
            for it in matched_items[:200]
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
        if isinstance(pagination_meta, dict):
            payload.update(pagination_meta)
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
            self.tool_trace.append({
                "name": name,
                "ok": True,
                "status": "skipped",
                "summary": dup_res["note"],
                "args": _sanitize_tool_trace_args(raw_args),
                "pos_mutation": False,
            })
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
        sanitized_args = _sanitize_tool_trace_args(raw_args)
        try:
            parsed = model_cls.model_validate(raw_args or {})
        except Exception as exc:
            err_msg = f"Invalid arguments for {name}: {exc}"
            self.tool_trace.append({
                "name": name,
                "ok": False,
                "status": "failed",
                "summary": err_msg[:120],
                "args": sanitized_args,
                "pos_mutation": False,
            })
            err_res = {"success": False, "error": err_msg}
            self.record_external_tool_outcome(name, raw_args, err_res)
            return err_res

        t_tool0 = time.perf_counter()
        is_mutating_tool = name in {
            "find_and_order_items",
            "modify_cart",
            "resolve_clarification",
            "checkout_control",
            "navigate_kiosk",
        }
        if is_mutating_tool:
            self.last_operation_state = "executing"
        with perf_span("tool_execution", f"tool:{name}") as tool_meta:
            try:
                result = fn(parsed)
            except Exception:
                if is_mutating_tool and not any(op.get("state") == "completed" for op in self.pos_operations):
                    self.last_operation_state = "failed"
                raise
            if tool_meta is not None:
                tool_meta.update({
                    "ok": bool(result.get("success", True)),
                    "summary": (result.get("_trace_summary") or "")[:120],
                })
        op_id: Optional[str] = None
        op_ok = bool(result.get("success", False) or result.get("partial_success", False))
        if is_mutating_tool:
            if op_ok:
                self.last_operation_state = "completed"
            elif not any(op.get("state") == "completed" for op in self.pos_operations):
                self.last_operation_state = "failed"
            op_id = f"tool_{len(self.pos_operations) + 1}_{name}"
            self.pos_operations.append({
                "op_id": op_id,
                "tool": name,
                "state": "completed" if op_ok else "failed",
                "summary": (result.get("_trace_summary") or "")[:120],
                "ts": time.time(),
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
        pos_mut = bool(
            op_ok and name in {"find_and_order_items", "modify_cart", "resolve_clarification", "checkout_control"}
        )
        res_count = result.get("count")
        if res_count is None and isinstance(result.get("options"), list):
            res_count = len(result["options"])
        elif res_count is None and isinstance(result.get("items"), list):
            res_count = len(result["items"])
        trace_entry: Dict[str, Any] = {
            "name": name,
            "ok": bool(result.get("success", True)),
            "status": "success" if bool(result.get("success", True)) else "failed",
            "summary": result.get("_trace_summary") or "",
            "args": sanitized_args,
            "pos_mutation": pos_mut,
            "duration_ms": round(tool_dur_ms, 3),
        }
        if op_id is not None:
            trace_entry["op_id"] = op_id
        if res_count is not None:
            trace_entry["count"] = int(res_count)
        self.tool_trace.append(trace_entry)
        result.pop("_trace_summary", None)
        self.record_external_tool_outcome(name, raw_args, result)
        return result

    def _commit_cart_actions(self, actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        t_cart0 = time.perf_counter()
        cart_op = {
            "op_id": f"cart_{len(self.pos_operations) + 1}",
            "tool": "cart_mutation",
            "state": "executing" if actions else "not_started",
            "ops_count": len(actions),
            "ts": time.time(),
        }
        if actions:
            self.last_operation_state = "executing"
            self.pos_operations.append(cart_op)
        with perf_span("cart_modification", "commit_cart_actions", meta={"ops_count": len(actions)}) as c_meta:
            try:
                if self.cart_mutator is not None:
                    snapshot = self.cart_mutator(actions)
                else:
                    snapshot = apply_cart_actions(self.cart, actions, self.all_items)
            except Exception:
                if actions:
                    cart_op["state"] = "failed"
                    if not any(op.get("state") == "completed" for op in self.pos_operations):
                        self.last_operation_state = "failed"
                raise
            self.cart = [dict(i) for i in snapshot.get("cart", [])]
            if self.cart_mutator is None:
                self.state["offline_cart"] = list(self.cart)
            if actions:
                applied_ops = list(snapshot.get("applied") or [])
                cart_op["state"] = "completed" if applied_ops else "failed"
                cart_op["applied_count"] = len(applied_ops)
                cart_op["rejected_count"] = len(snapshot.get("rejected") or [])
                cart_op["cart_count"] = int(snapshot.get("cart_count") or 0)
                cart_op["cart_total"] = float(snapshot.get("cart_total") or 0.0)
                if applied_ops:
                    self.last_operation_state = "completed"
                elif not any(op.get("state") == "completed" for op in self.pos_operations):
                    self.last_operation_state = "failed"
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
            if args.section_id in self.category_meta:
                if args.category_id and args.category_id in self.section_meta:
                    args = args.model_copy(
                        update={
                            "section_id": args.category_id,
                            "category_id": args.section_id,
                        }
                    )
                elif not args.category_id or args.category_id == args.section_id:
                    args = args.model_copy(
                        update={
                            "category_id": args.section_id,
                            "section_id": None,
                        }
                    )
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
            if not args.section_id and args.category_id in self.section_meta:
                args = args.model_copy(
                    update={
                        "section_id": args.category_id,
                        "category_id": self.section_meta[args.category_id].get("parent_category"),
                    }
                )
            else:
                return {
                    "success": False,
                    "error": f"Unknown category_id '{args.category_id}'.",
                    "valid_categories": list(self.category_meta.keys()),
                    "_trace_summary": f"unknown category {args.category_id}",
                }

        query = (args.query or "").strip()
        effective_section_id = args.section_id
        effective_category_id = args.category_id
        auto_locked_active_section = False
        auto_locked_clar_scope = False
        matched_sec_ids_pre: set[str] = set()
        has_attr_filter_pre = bool(
            args.dietary_filter
            or args.spice_level
            or args.serving_temperature
            or args.max_price is not None
            or args.include_ingredients
            or args.exclude_ingredients
            or args.exclude_keywords
            or args.require_definite
            or args.optional_only
        )
        # Priority 2: active browsing section/category context
        if (
            not effective_section_id
            and args.mode == "browse"
            and (query or has_attr_filter_pre)
            and self.memory.active_screen == "menu_items"
            and self.memory.active_section in self.section_meta
        ):
            active_sec = self.memory.active_section
            active_cat = self.section_meta[active_sec].get("parent_category")
            q_toks_pre = _norm_tokens(query)
            if q_toks_pre:
                for s_id, s_meta in self.section_meta.items():
                    sec_en_pre = (s_meta.get("canonical_name") or "").lower()
                    sec_kn_pre = (s_meta.get("kannada_name") or "").lower()
                    sec_words_pre = _norm_tokens(f"{sec_en_pre} {sec_kn_pre}")
                    if max((_word_similarity(qt, sw) for qt in q_toks_pre for sw in sec_words_pre), default=0.0) >= 0.82:
                        matched_sec_ids_pre.add(s_id)
            if (
                not effective_category_id
                or (effective_category_id == active_cat and active_sec in matched_sec_ids_pre)
            ) and (not matched_sec_ids_pre or active_sec in matched_sec_ids_pre):
                effective_section_id = active_sec
                auto_locked_active_section = not matched_sec_ids_pre
        elif (
            not effective_section_id
            and not effective_category_id
            and args.mode == "browse"
            and (query or has_attr_filter_pre)
            and self.memory.active_screen in ("subcategories", "menu_items")
            and self.memory.active_category in self.category_meta
        ):
            effective_category_id = self.memory.active_category
            auto_locked_active_section = True
        # Priority 3: pending clarification's authoritative category/section scope
        elif (
            not effective_section_id
            and not effective_category_id
            and args.mode == "browse"
            and (query or has_attr_filter_pre)
            and (self.memory.active_screen == "clarification" or self._starting_screen == "clarification")
        ):
            active_clar_pre = self.memory.get_clarification_state()
            if isinstance(active_clar_pre, dict) and active_clar_pre.get("active"):
                clar_secs_pre, clar_cats_pre = self._clarification_scope_sets(active_clar_pre)
                valid_clar_secs = [s for s in sorted(clar_secs_pre) if s in self.section_meta]
                valid_clar_cats = [c for c in sorted(clar_cats_pre) if c in self.category_meta]
                # Do not trap explicit category/section-name navigation (e.g. "Show me starters") inside the clarification domain,
                # while keeping ingredient/attribute queries (e.g. "rice", "paneer", "cheese") strictly locked to it.
                q_toks_clar = _norm_tokens(query)
                names_other_domain = False
                if q_toks_clar:
                    from ingredient_knowledge import resolve_active_ingredient_ids
                    is_ingredient_query = bool(resolve_active_ingredient_ids(q_toks_clar, primary_match_count=0))
                    if not is_ingredient_query:
                        for s_id, s_meta in self.section_meta.items():
                            sec_words_c = _norm_tokens(f"{s_meta.get('canonical_name') or ''} {s_meta.get('kannada_name') or ''}")
                            if max((_word_similarity(qt, sw) for qt in q_toks_clar for sw in sec_words_c), default=0.0) >= 0.85:
                                if s_id not in clar_secs_pre:
                                    names_other_domain = True
                                    break
                        if not names_other_domain:
                            for c_id, c_meta in self.category_meta.items():
                                cat_words_c = _norm_tokens(f"{c_meta.get('title_english') or ''} {c_meta.get('title_kannada') or ''}")
                                if max((_word_similarity(qt, cw) for qt in q_toks_clar for cw in cat_words_c), default=0.0) >= 0.85:
                                    if c_id not in clar_cats_pre:
                                        names_other_domain = True
                                        break
                if not names_other_domain:
                    if len(valid_clar_secs) == 1:
                        effective_section_id = valid_clar_secs[0]
                        effective_category_id = self.section_meta[effective_section_id].get("parent_category")
                        auto_locked_clar_scope = True
                    elif len(valid_clar_cats) == 1:
                        effective_category_id = valid_clar_cats[0]
                        auto_locked_clar_scope = True

        widened_scope = False

        # Filter pool strictly from authoritative catalog
        t_db0 = time.perf_counter()
        with perf_span("database", "catalog_pool_lookup", meta={"section_id": effective_section_id, "category_id": effective_category_id}):
            if effective_section_id:
                full_pool = [
                    self.all_items[it["id"]]
                    for it in self.section_items_db.get(effective_section_id, [])
                    if it.get("id") in self.all_items
                ]
            elif effective_category_id:
                allowed_secs = set(self.category_meta[effective_category_id]["sections"])
                full_pool = [it for it in self.all_items.values() if it.get("section_id") in allowed_secs]
            else:
                full_pool = list(self.all_items.values())
        db_ms = (time.perf_counter() - t_db0) * 1000.0
        perf_rec = get_current_perf_record()
        if perf_rec:
            perf_rec.record_db_query("catalog_pool_lookup", db_ms, count=len(full_pool))

        merged_excl_args = list(args.exclude_keywords or []) + list(args.exclude_ingredients or [])
        base_ing_conditions = parse_ingredient_conditions(
            query or "",
            include_ingredients=args.include_ingredients,
            exclude_ingredients=merged_excl_args,
            require_definite=bool(args.require_definite),
            allow_optional=bool(args.allow_optional),
            optional_only=bool(args.optional_only),
            category_id=effective_category_id,
            section_id=effective_section_id,
        )
        excluded_toks = _norm_tokens(" ".join(str(x) for x in merged_excl_args if x))
        has_any_excl = bool(
            excluded_toks
            or base_ing_conditions.excluded_ingredients
            or base_ing_conditions.unknown_excluded_terms
        )

        def _passes_non_exclusion_filters(it: Dict[str, Any], allow_unavail: bool) -> bool:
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

        def _passes_filters(it: Dict[str, Any], allow_unavail: bool) -> bool:
            if not _passes_non_exclusion_filters(it, allow_unavail=allow_unavail):
                return False
            if excluded_toks:
                pk = it.get("product_knowledge") or {}
                ex_haystack = " ".join([
                    str(it.get("name") or ""),
                    str(it.get("id") or "").replace("_", " "),
                    str(it.get("description") or ""),
                    " ".join(pk.get("common_ingredients") or []),
                    str(pk.get("preparation_method") or ""),
                ])
                ex_item_toks = _norm_tokens(ex_haystack)
                if any(
                    _word_similarity(ext, it_tok, allow_translit=False) >= 0.88
                    for ext in excluded_toks
                    for it_tok in ex_item_toks
                ):
                    return False
            return True

        matching_sections: List[Dict[str, Any]] = []
        matching_categories: List[Dict[str, Any]] = []
        resolution_info: Dict[str, Any] = {}
        cond_state: Dict[str, Any] = {}
        pure_veg_narrows = (args.dietary_filter == "pure_veg") and any(
            it.get("is_veg", True) is False for it in self.all_items.values()
        )
        narrows_dietary = bool(
            args.dietary_filter and (args.dietary_filter != "pure_veg" or pure_veg_narrows)
        )
        has_explicit_filters = bool(
            narrows_dietary
            or has_any_excl
            or base_ing_conditions.has_ingredient_filter
            or args.spice_level
            or args.serving_temperature
            or args.max_price is not None
            or (args.sort_by and args.sort_by != "relevance")
        )
        subset_toks: List[str] = []
        is_subset_filter = False

        def _resolve_exclusion_outcome(
            candidate_pool: List[Dict[str, Any]],
            *,
            cond: Optional[IngredientFilterConditions] = None,
        ) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any]]:
            avail_pool = [
                it for it in candidate_pool
                if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
            ]
            active_cond = cond or base_ing_conditions
            if cond is not None and (active_cond.excluded_ingredients or active_cond.unknown_excluded_terms):
                res = evaluate_pool_with_ingredient_conditions(
                    avail_pool,
                    active_cond,
                    section_meta=self.section_meta,
                    menu_order_map=self.menu_order_map,
                    include_unavailable=args.include_unavailable,
                    sort_by=args.sort_by or "relevance",
                    apply_extra_tokens=bool(active_cond.extra_tokens and active_cond.required_ingredients),
                )
                matched = list(res["confirmed_matches"])
                unknown_cands = list(res["unknown_candidates"])
                conf_excl = list(res["confirmed_excluded"])
                excl_terms = list(active_cond.excluded_ingredients) + list(active_cond.unknown_excluded_terms)
                ev_summary = {
                    "constraint_type": "exclude_attribute",
                    "excluded_terms": excl_terms,
                    "required_terms": list(active_cond.required_ingredients),
                    "total_evaluated": int(res.get("total_evaluated", 0)),
                    "confirmed_match_count": len(matched),
                    "unknown_count": len(unknown_cands),
                    "confirmed_excluded_count": len(conf_excl),
                    "absence_proven": bool(res.get("absence_proven")),
                    "knowledge_basis": KNOWLEDGE_BASIS,
                    "unknown_candidate_names": [it["name"] for it in unknown_cands[:8] if it.get("name")],
                    "confirmed_excluded_names": [it["name"] for it in conf_excl[:6] if it.get("name")],
                }
                match_meta_map = dict(res.get("match_meta_by_id") or {})
            else:
                excl_terms_arg = list(active_cond.excluded_ingredients) + list(active_cond.unknown_excluded_terms) or excluded_toks
                excl_eval = evaluate_exclusion_evidence(avail_pool, excl_terms_arg, self.section_meta)
                ev_summary = excl_eval["evidence_summary"]
                matched = list(excl_eval["confirmed_matches"])
                unknown_cands = list(excl_eval["unknown_candidates"])
                conf_excl = list(excl_eval["confirmed_excluded"])
                match_meta_map = dict(excl_eval.get("match_meta_by_id") or {})
                res = {
                    "definite_count": 0,
                    "optional_or_variable_count": 0,
                    "explicitly_absent_count": len(matched),
                }

            self.attribute_evidence.append(ev_summary)
            self.evidence_flags["absence_proven"] = ev_summary["absence_proven"]
            if ev_summary["unknown_count"] > 0:
                self.evidence_flags["has_unknown_attributes"] = True
            if ev_summary["confirmed_match_count"] == 0 and not ev_summary["absence_proven"]:
                self.evidence_flags["unverified_exclusion"] = True

            if args.sort_by == "price_asc":
                matched.sort(key=lambda it: (float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
            elif args.sort_by == "price_desc":
                matched.sort(key=lambda it: (-float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
            start_off = max(0, int(getattr(args, "offset", 0) or 0))
            sel = matched[start_off : start_off + args.limit]
            tot = len(matched)
            cond_state["conditions"] = active_cond
            cond_state["match_meta_by_id"] = match_meta_map
            cond_state["eval"] = res
            cond_state["evidence_summary"] = ev_summary

            if sel:
                info = {
                    "resolution_status": "browse_subset_ready",
                    "ambiguous": False,
                    "exact_item_id": None,
                    "effective_quantity": None,
                    "intended_quantity": args.intended_quantity,
                    "clarification_question": None,
                    "evidence_summary": ev_summary,
                    "next_action_guidance": (
                        f"{tot} item(s) match your criteria based on explicit menu records; "
                        f"{ev_summary['unknown_count']} other item(s) have unconfirmed kitchen preparation. "
                        "Do not claim kitchen-verified allergen or cross-contamination guarantees; advise confirming with counter staff."
                    ),
                }
            elif ev_summary["absence_proven"]:
                info = {
                    "resolution_status": "confirmed_absent",
                    "ambiguous": False,
                    "exact_item_id": None,
                    "effective_quantity": None,
                    "intended_quantity": args.intended_quantity,
                    "clarification_question": None,
                    "evidence_summary": ev_summary,
                    "next_action_guidance": (
                        f"All {ev_summary['total_evaluated']} evaluated items explicitly involve the excluded ingredient in catalogue reference records ({', '.join(ev_summary['confirmed_excluded_names'][:5])}). "
                        "Do not promise kitchen omission or allergen safety; advise checking with counter staff."
                    ),
                }
            else:
                unk_names = ", ".join(ev_summary["unknown_candidate_names"][:6])
                info = {
                    "resolution_status": "unverified_attribute",
                    "ambiguous": False,
                    "exact_item_id": None,
                    "effective_quantity": None,
                    "intended_quantity": args.intended_quantity,
                    "clarification_question": None,
                    "evidence_summary": ev_summary,
                    "unknown_candidates": [
                        {
                            **_compact_item_view(
                                it,
                                self.section_meta,
                                include_description=True,
                                culinary_fields=("common_allergens_in_standard_recipe",),
                                ingredient_match=match_meta_map.get(it["id"]) or {
                                    "badge_type": "unknown",
                                    "confidence": "unknown",
                                    "status": "unknown",
                                    "matched_ingredients": list(active_cond.required_ingredients),
                                    "knowledge_basis": KNOWLEDGE_BASIS,
                                    "kitchen_verified": False,
                                    "absence_guarantee": False,
                                },
                            ),
                            "evidence_status": "unknown",
                        }
                        for it in unknown_cands[:10]
                    ],
                    "next_action_guidance": (
                        f"UNVERIFIED EXCLUSION EVIDENCE: Evaluated {ev_summary['total_evaluated']} item(s); "
                        f"{ev_summary['confirmed_excluded_count']} explicitly list {', '.join(ev_summary['excluded_terms'])}, "
                        f"while {ev_summary['unknown_count']} item(s) ({unk_names}) have variable or unspecified kitchen preparation "
                        "(public culinary reference, NOT kitchen-verified absence). Do NOT claim none exist or guarantee any dish is free of it; "
                        "state honestly what the menu explicitly lists vs what is unconfirmed, and advise confirming with counter staff."
                    ),
                }
            return sel, tot, info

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

            selected: List[Dict[str, Any]] = []
            total_matches_count = 0

            def _evaluate_query_pool(
                pool_items: List[Dict[str, Any]],
                cur_sec_id: Optional[str],
                cur_cat_id: Optional[str],
            ) -> Tuple[List[Dict[str, Any]], int, Dict[str, Any], bool, List[str]]:
                f_pool = [it for it in pool_items if _passes_non_exclusion_filters(it, allow_unavail=True)]
                s_toks = _extract_browse_subset_tokens(
                    query,
                    section_id=cur_sec_id,
                    category_id=cur_cat_id,
                    section_meta=self.section_meta,
                    category_meta=self.category_meta,
                    matching_sections=matching_sections,
                    matching_categories=matching_categories,
                )
                pool_cond = parse_ingredient_conditions(
                    query,
                    include_ingredients=args.include_ingredients,
                    exclude_ingredients=merged_excl_args,
                    require_definite=bool(args.require_definite),
                    allow_optional=bool(args.allow_optional),
                    optional_only=bool(args.optional_only),
                    category_id=cur_cat_id,
                    section_id=cur_sec_id,
                    subset_tokens=s_toks,
                )
                sub_filter = args.mode == "browse" and bool(s_toks or has_explicit_filters or pool_cond.has_ingredient_filter)

                if sub_filter:
                    if pool_cond.has_ingredient_filter:
                        if pool_cond.excluded_ingredients or pool_cond.unknown_excluded_terms:
                            sel_excl, tot_excl, r_excl = _resolve_exclusion_outcome(f_pool, cond=pool_cond)
                            return sel_excl, tot_excl, r_excl, bool(sel_excl), s_toks
                        ing_res = evaluate_pool_with_ingredient_conditions(
                            f_pool,
                            pool_cond,
                            section_meta=self.section_meta,
                            menu_order_map=self.menu_order_map,
                            include_unavailable=args.include_unavailable,
                            sort_by=args.sort_by or "relevance",
                            apply_extra_tokens=True,
                        )
                        sub_cands = list(ing_res["confirmed_matches"])
                        cond_state["conditions"] = pool_cond
                        cond_state["match_meta_by_id"] = dict(ing_res["match_meta_by_id"])
                        cond_state["eval"] = ing_res
                    elif s_toks:
                        sub_cands = _filter_browse_subset_items(
                            s_toks,
                            f_pool,
                            self.section_meta,
                            self.category_meta,
                            self.menu_order_map,
                            include_unavailable=args.include_unavailable,
                        )
                    else:
                        sub_cands = [
                            it for it in f_pool
                            if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
                        ]
                    if excluded_toks:
                        sel_excl, tot_excl, r_excl = _resolve_exclusion_outcome(sub_cands, cond=pool_cond)
                        return sel_excl, tot_excl, r_excl, bool(sel_excl), s_toks
                    if args.sort_by == "price_asc":
                        sub_cands.sort(key=lambda it: (float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
                    elif args.sort_by == "price_desc":
                        sub_cands.sort(key=lambda it: (-float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
                    start_off = max(0, int(getattr(args, "offset", 0) or 0))
                    sel_out = sub_cands[start_off : start_off + args.limit]
                    tot_out = len(sub_cands)
                    if not sel_out:
                        r_stat = "not_found"
                        self.evidence_flags["absence_proven"] = False
                        self.evidence_flags["has_unknown_attributes"] = True
                        self.attribute_evidence.append({
                            "constraint_type": "subset_query_no_match",
                            "query": query,
                            "total_evaluated": len(f_pool),
                            "confirmed_match_count": 0,
                            "absence_proven": False,
                            "knowledge_basis": "public_culinary_reference",
                        })
                        g_txt = (
                            f"No catalogue entries explicitly matched '{query}'. "
                            "Keep the current screen intact, do NOT navigate to clarification, and state honestly what the menu does or does not list without claiming unverified kitchen absence."
                        )
                    else:
                        r_stat = "browse_subset_ready"
                        g_txt = None
                    r_info = {
                        "resolution_status": r_stat,
                        "ambiguous": False,
                        "exact_item_id": None,
                        "effective_quantity": None,
                        "intended_quantity": args.intended_quantity,
                        "clarification_question": None,
                        "next_action_guidance": g_txt,
                    }
                    return sel_out, tot_out, r_info, sub_filter, s_toks

                has_attr_filters = has_explicit_filters
                t_m0 = time.perf_counter()
                with perf_span(
                    "product_matching",
                    "_match_products_for_order",
                    meta={"mode": args.mode, "pool_size": len(f_pool), "query_chars": len(query)},
                ) as m_meta:
                    m_res = _match_products_for_order(
                        query,
                        f_pool,
                        self.section_meta,
                        self.menu_order_map,
                        intended_quantity=args.intended_quantity,
                        include_unavailable=True,
                        include_attr_matches=has_attr_filters,
                    )
                    if m_meta is not None:
                        m_meta.update({
                            "status": m_res.get("resolution_status"),
                            "candidates": len(m_res.get("candidates") or []),
                        })
                match_ms = (time.perf_counter() - t_m0) * 1000.0
                if perf_rec:
                    perf_rec.record_product_match({
                        "mode": args.mode,
                        "pool_size": len(f_pool),
                        "query_chars": len(query),
                        "status": m_res.get("resolution_status"),
                        "candidates": len(m_res.get("candidates") or []),
                        "duration_ms": round(match_ms, 3),
                    })
                r_stat = m_res["resolution_status"]
                cands = list(m_res["candidates"])

                if args.mode == "browse":
                    single_matched_sec_id = (
                        matching_sections[0]["section_id"]
                        if (
                            len(matching_sections) == 1
                            and matching_sections[0].get("section_id") in self.section_meta
                            and (
                                not cur_cat_id
                                or cur_cat_id == matching_sections[0].get("parent_category")
                            )
                        )
                        else None
                    )
                    if (
                        not cur_sec_id
                        and not sub_filter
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
                        sel_out = (avail_only or sec_pool)[: args.limit]
                        tot_out = len(avail_only or sec_pool)
                    elif not sub_filter and not s_toks and (cur_sec_id or cur_cat_id):
                        avail_only = [
                            it for it in f_pool
                            if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
                        ]
                        sel_out = (avail_only or f_pool)[: args.limit]
                        tot_out = len(avail_only or f_pool)
                    else:
                        avail_only = [
                            it for it in cands
                            if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
                        ]
                        sel_out = (avail_only or cands)[: args.limit]
                        tot_out = len(avail_only or cands)
                    if not sel_out and not matching_sections and not matching_categories:
                        r_stat = "not_found"
                        g_txt = (
                            f"No matching category or dish found for '{query}' on the Prasadam menu. "
                            "Do NOT open clarification; politely inform the customer it is not on our menu and suggest available categories."
                        )
                    else:
                        r_stat = "category_browse"
                        rec_section_id = cur_sec_id or single_matched_sec_id
                        if not rec_section_id and cur_cat_id in self.category_meta:
                            c_secs = self.category_meta[cur_cat_id].get("sections") or []
                            if len(c_secs) == 1:
                                rec_section_id = c_secs[0]
                        if rec_section_id:
                            g_txt = (
                                "Category/menu discovery results (customer is browsing, NOT ordering an individual SKU yet). "
                                f"Do NOT navigate to 'clarification' or 'subcategories'. Call navigate_kiosk(target_screen='menu_items', section_id='{rec_section_id}') "
                                "to open the item-list page directly, then describe the options and ask what they would like."
                            )
                        else:
                            g_txt = (
                                "Category/menu discovery results (customer is browsing a multi-section group, NOT ordering an individual SKU yet). "
                                "Do NOT navigate to 'clarification'. If the customer asked broadly for a multi-section group, call "
                                "navigate_kiosk(target_screen='subcategories', category_id=...) and mention its subsections; if a single leaf section applies, call "
                                "navigate_kiosk(target_screen='menu_items', section_id=...)."
                            )
                    r_info = {
                        "resolution_status": r_stat,
                        "ambiguous": False,
                        "exact_item_id": None,
                        "effective_quantity": None,
                        "intended_quantity": args.intended_quantity,
                        "clarification_question": None,
                        "next_action_guidance": g_txt,
                    }
                    return sel_out, tot_out, r_info, sub_filter, s_toks

                if excluded_toks and args.mode != "browse":
                    excl_pool = [
                        it for it in cands
                        if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
                    ]
                    sel_excl, tot_excl, r_excl = _resolve_exclusion_outcome(excl_pool)
                    return sel_excl, tot_excl, r_excl, bool(sel_excl), s_toks

                if r_stat in ("ambiguous", "pack_ambiguity", "unavailable_only"):
                    sel_out = cands[: max(args.limit, min(len(cands), 35))]
                    tot_out = len(cands)
                elif args.sort_by == "price_asc":
                    scored_pairs = list(m_res["all_scores"])
                    if not args.include_unavailable:
                        scored_pairs = [
                            p for p in scored_pairs
                            if (p[1].get("available") is not False and p[1].get("requires_review") is not True) or p[0] >= 0.85
                        ]
                    scored_pairs.sort(key=lambda pair: (float(pair[1]["price"]), -pair[0], self.menu_order_map.get(pair[1]["id"], 9999)))
                    sel_out = [it for _, it in scored_pairs[: args.limit]]
                    tot_out = len(scored_pairs)
                elif args.sort_by == "price_desc":
                    scored_pairs = list(m_res["all_scores"])
                    if not args.include_unavailable:
                        scored_pairs = [
                            p for p in scored_pairs
                            if (p[1].get("available") is not False and p[1].get("requires_review") is not True) or p[0] >= 0.85
                        ]
                    scored_pairs.sort(key=lambda pair: (-float(pair[1]["price"]), -pair[0], self.menu_order_map.get(pair[1]["id"], 9999)))
                    sel_out = [it for _, it in scored_pairs[: args.limit]]
                    tot_out = len(scored_pairs)
                else:
                    avail_only = [
                        it for it in cands
                        if args.include_unavailable or (it.get("available") is not False and it.get("requires_review") is not True)
                    ]
                    sel_out = (avail_only or cands)[: args.limit]
                    tot_out = len(avail_only or cands)

                g_txt = ""
                if r_stat == "unambiguous":
                    g_txt = (
                        f"Exact unambiguous match found: {m_res['exact_item_id']} "
                        f"(recommended order quantity={m_res['effective_quantity']} for customer qty={args.intended_quantity}). "
                        "You may add this directly via modify_cart when customer asked to order it."
                    )
                elif r_stat in ("ambiguous", "pack_ambiguity"):
                    g_txt = (
                        f"AMBIGUOUS ORDER REQUEST ({len(sel_out)} plausible matches). "
                        "Do NOT select a default/cheapest item or call modify_cart for this dish yet. "
                        "Only if the customer was ordering a specific dish (not browsing a category), call "
                        "navigate_kiosk(target_screen='clarification', clarification_query=..., intended_quantity=..., pending_requests=[...]) "
                        "to show all matching options on the clarification page and ask the customer to choose."
                    )
                elif r_stat == "unavailable_only":
                    g_txt = (
                        "All matching catalogue items are currently unavailable or pending review. "
                        "Do NOT add to cart; honestly inform the customer."
                    )
                elif r_stat == "not_found":
                    g_txt = "No matching item found in the Prasadam catalogue; inform the customer honestly."

                r_info = {
                    "resolution_status": r_stat,
                    "ambiguous": r_stat in ("ambiguous", "pack_ambiguity"),
                    "exact_item_id": m_res["exact_item_id"],
                    "effective_quantity": m_res["effective_quantity"],
                    "intended_quantity": args.intended_quantity,
                    "clarification_question": m_res["clarification_question"],
                    "next_action_guidance": g_txt or None,
                }
                return sel_out, tot_out, r_info, sub_filter, s_toks

            selected, total_matches_count, resolution_info, is_subset_filter, subset_toks = _evaluate_query_pool(
                full_pool, effective_section_id, effective_category_id
            )
            cross_domain_match = bool(
                any(
                    ms.get("section_id") != effective_section_id
                    and (not effective_category_id or ms.get("parent_category") != effective_category_id)
                    for ms in matching_sections
                )
                or any(mc.get("category_id") != effective_category_id for mc in matching_categories)
            )
            if (
                not auto_locked_clar_scope
                and cross_domain_match
                and not has_explicit_filters
                and not selected
            ):
                # Only widen active menu_items browse context when the query explicitly names another domain/category.
                # NEVER silently widen an auto-locked attribute/ingredient search (browse or clarification) to global.
                effective_section_id = None
                effective_category_id = None
                widened_scope = True
                selected, total_matches_count, resolution_info, is_subset_filter, subset_toks = _evaluate_query_pool(
                    list(self.all_items.values()), None, None
                )
            elif (auto_locked_clar_scope or auto_locked_active_section) and not selected:
                scope_label = (
                    (self.section_meta.get(effective_section_id or "") or {}).get("canonical_name")
                    or (self.category_meta.get(effective_category_id or "") or {}).get("title_english")
                    or effective_section_id
                    or effective_category_id
                    or "this category"
                )
                resolution_info["resolution_status"] = "not_found"
                resolution_info["next_action_guidance"] = (
                    f"No matching items were found in '{scope_label}' for '{query or 'those criteria'}'. "
                    "Do NOT search globally and do NOT invent items. Tell the customer clearly there are no matching options in that category"
                    + (" and let them continue their pending clarification." if auto_locked_clar_scope else ".")
                )
        else:
            subset_toks = []
            if has_any_excl:
                pre_excl_pool = [
                    it for it in full_pool
                    if _passes_non_exclusion_filters(it, allow_unavail=args.include_unavailable)
                ]
                selected, total_matches_count, resolution_info = _resolve_exclusion_outcome(pre_excl_pool, cond=base_ing_conditions)
                is_subset_filter = bool(selected)
            elif base_ing_conditions.has_ingredient_filter:
                pre_ing_pool = [
                    it for it in full_pool
                    if _passes_non_exclusion_filters(it, allow_unavail=args.include_unavailable)
                ]
                ing_res = evaluate_pool_with_ingredient_conditions(
                    pre_ing_pool,
                    base_ing_conditions,
                    section_meta=self.section_meta,
                    menu_order_map=self.menu_order_map,
                    include_unavailable=args.include_unavailable,
                    sort_by=args.sort_by or "relevance",
                    apply_extra_tokens=False,
                )
                matched = list(ing_res["confirmed_matches"])
                cond_state["conditions"] = base_ing_conditions
                cond_state["match_meta_by_id"] = dict(ing_res["match_meta_by_id"])
                cond_state["eval"] = ing_res
                start_off = max(0, int(getattr(args, "offset", 0) or 0))
                selected = matched[start_off : start_off + args.limit]
                total_matches_count = len(matched)
                is_subset_filter = bool(selected)
                if not selected:
                    self.evidence_flags["absence_proven"] = False
                    self.evidence_flags["has_unknown_attributes"] = True
                    resolution_info = {
                        "resolution_status": "not_found",
                        "ambiguous": False,
                        "exact_item_id": None,
                        "effective_quantity": None,
                        "intended_quantity": args.intended_quantity,
                        "clarification_question": None,
                        "next_action_guidance": "No items matched those ingredient criteria. Keep the current screen intact and inform the customer honestly.",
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
            else:
                pool = [it for it in full_pool if _passes_filters(it, allow_unavail=args.include_unavailable)]
                if args.sort_by == "price_asc":
                    pool.sort(key=lambda it: (float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
                elif args.sort_by == "price_desc":
                    pool.sort(key=lambda it: (-float(it["price"]), self.menu_order_map.get(it["id"], 9999)))
                start_off = max(0, int(getattr(args, "offset", 0) or 0))
                selected = pool[start_off : start_off + args.limit]
                total_matches_count = len(pool)
                if args.mode == "browse" and not has_explicit_filters and not effective_section_id and not args.category_id:
                    # Unfiltered, unscoped browse (e.g. "Show me the menu" / "What options do you have?") -> full menu entry
                    selected = []
                    total_matches_count = len(self.category_meta)
                    matching_categories = [
                        {
                            "category_id": cid,
                            "title": c_meta.get("title_english"),
                            "sections": c_meta.get("sections", []),
                        }
                        for cid, c_meta in self.category_meta.items()
                    ]
                    resolution_info = {
                        "resolution_status": "full_menu_browse",
                        "ambiguous": False,
                        "exact_item_id": None,
                        "effective_quantity": None,
                        "intended_quantity": args.intended_quantity,
                        "clarification_question": None,
                        "next_action_guidance": (
                            "Full menu exploration requested. Call navigate_kiosk(target_screen='categories') "
                            "to display all main menu categories, then summarize them concisely."
                        ),
                    }
            if not has_any_excl and not base_ing_conditions.has_ingredient_filter and args.mode == "browse" and (has_explicit_filters or effective_section_id or args.category_id):
                is_subset_filter = has_explicit_filters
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
                    resolution_status = "browse_subset_ready" if has_explicit_filters else "category_browse"
                    if resolution_status == "browse_subset_ready":
                        guidance = None
                    else:
                        rec_section_id = effective_section_id
                        if not rec_section_id and args.category_id in self.category_meta:
                            c_secs = self.category_meta[args.category_id].get("sections") or []
                            if len(c_secs) == 1:
                                rec_section_id = c_secs[0]
                            elif c_secs:
                                matching_sections = [
                                    {
                                        "section_id": sid,
                                        "name": self.section_meta[sid]["canonical_name"],
                                        "parent_category": args.category_id,
                                    }
                                    for sid in c_secs
                                    if sid in self.section_meta
                                ]
                        if rec_section_id:
                            guidance = (
                                "Category/menu discovery results (customer is browsing, NOT ordering an individual SKU yet). "
                                f"Call navigate_kiosk with target_screen='menu_items' and section_id='{rec_section_id}' "
                                "to open the item-list page directly, then describe the options and ask what they would like."
                            )
                        elif args.category_id:
                            guidance = (
                                "Category/menu discovery results (customer is browsing a multi-section group, NOT ordering an individual SKU yet). "
                                f"Call navigate_kiosk with target_screen='subcategories' and category_id='{args.category_id}' "
                                "to display its section tiles and summarize its subsections."
                            )
                        else:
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

        from ingredient_knowledge import (
            evaluate_item_ingredient_match,
            resolve_active_ingredient_ids,
        )

        active_cond = cond_state.get("conditions")
        ing_matches_by_id: Dict[str, Dict[str, Any]] = dict(cond_state.get("match_meta_by_id") or {})
        cond_eval_rec = cond_state.get("eval")
        active_ing_ids: List[str] = list(active_cond.required_ingredients) if active_cond else []

        if not ing_matches_by_id and is_subset_filter and subset_toks and selected:
            prim_sel_cnt = 0
            for it in selected:
                nm_toks = _norm_tokens(it.get("name") or "")
                if all(any(_word_similarity(t, nt) >= 0.85 for nt in nm_toks) for t in subset_toks):
                    prim_sel_cnt += 1
            active_ing_ids = resolve_active_ingredient_ids(subset_toks, primary_match_count=prim_sel_cnt)
            if active_ing_ids:
                for it in selected:
                    m_info = evaluate_item_ingredient_match(it, active_ing_ids)
                    if m_info:
                        ing_matches_by_id[it["id"]] = m_info

        definite_cnt = 0
        opt_var_cnt = 0
        absent_cnt = 0
        if cond_eval_rec:
            definite_cnt = int(cond_eval_rec.get("definite_count") or 0)
            opt_var_cnt = int(cond_eval_rec.get("optional_or_variable_count") or 0)
            absent_cnt = int(cond_eval_rec.get("explicitly_absent_count") or 0)
        elif ing_matches_by_id and selected:
            for it in selected:
                m_info = ing_matches_by_id.get(it["id"])
                if not m_info:
                    continue
                if m_info.get("confidence") == "optional_or_variable":
                    opt_var_cnt += 1
                elif m_info.get("confidence") == "explicitly_absent":
                    absent_cnt += 1
                else:
                    definite_cnt += 1

        start_off = max(0, int(getattr(args, "offset", 0) or 0))
        returned_cnt = len(selected)
        has_more = (start_off + returned_cnt) < total_matches_count
        next_offset = (start_off + returned_cnt) if has_more else None
        pagination_meta: Dict[str, Any] = {
            "total_matches": total_matches_count,
            "matched_count": total_matches_count,
            "returned_count": returned_cnt,
            "offset": start_off,
            "limit": args.limit,
            "has_more": has_more,
            "next_offset": next_offset,
        }
        has_ing_filter_meta = bool(
            ing_matches_by_id
            or (active_cond and active_cond.has_ingredient_filter)
        )
        if has_ing_filter_meta:
            excl_list = list(active_cond.excluded_ingredients) if active_cond else []
            ev_sum = cond_state.get("evidence_summary") or {}
            pagination_meta.update({
                "matched_ingredients": active_ing_ids,
                "excluded_ingredients": excl_list,
                "ingredient_certainty": active_cond.certainty_mode if active_cond else "include_optional",
                "ingredient_conditions": active_cond.to_dict() if active_cond else None,
                "definite_match_count": definite_cnt,
                "optional_or_variable_count": opt_var_cnt,
                "explicitly_absent_count": absent_cnt,
                "unknown_count": int(ev_sum.get("unknown_count") or 0),
                "knowledge_basis": KNOWLEDGE_BASIS,
                "kitchen_verified": False,
                "absence_guarantee": False,
            })

        culinary_fields_list: List[str] = []
        if args.spice_level:
            culinary_fields_list.append("spice_level")
        if args.serving_temperature:
            culinary_fields_list.append("serving_temperature")
        culinary_fields = tuple(culinary_fields_list) if culinary_fields_list else None
        views = [
            _compact_item_view(
                it,
                self.section_meta,
                culinary_fields=culinary_fields,
                ingredient_match=ing_matches_by_id.get(it["id"]),
            )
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
            explicit_in_clar_scope = bool(
                (args.category_id and clar_cats and args.category_id in clar_cats)
                or (args.section_id and clar_secs and args.section_id in clar_secs)
            )
            # Only treat a browse query as an in-place refinement of the active clarification
            # when explicitly scoped to it OR when all matched categories stay inside it.
            # Cross-category ingredient/attribute questions (e.g. "anything in paneer?" during
            # a dosa clarification) must use isolated `browse_selection` so the original
            # pending clarification options and quantity remain 100% untouched.
            scoped_to_clar_domain = bool(
                not clar_cats
                or explicit_in_clar_scope
                or (bool(selected_cats) and selected_cats <= clar_cats)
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
                and not auto_locked_clar_scope
                and not explicit_cat_outside
                and not explicit_sec_outside
                and not cross_cat_named
                and scoped_to_clar_domain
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
            else:
                if args.include_ingredients:
                    label_parts.append(f"with {', '.join(args.include_ingredients)}")
                if args.require_definite:
                    label_parts.append("definite recipes only")
                if args.optional_only:
                    label_parts.append("optional ingredient recipes")
            if args.spice_level:
                label_parts.append(f"{args.spice_level} items")
            if args.serving_temperature:
                label_parts.append(f"{args.serving_temperature} items")
            if args.dietary_filter:
                label_parts.append(f"{args.dietary_filter} items")
            excl_labels = list((active_cond.excluded_ingredients if active_cond else ()) or ())
            if not excl_labels and excluded_toks:
                excl_labels = list(excluded_toks)
            if excl_labels and not (query and "without" in query.lower()):
                label_parts.append(f"without {', '.join(excl_labels)}")
            if args.max_price is not None:
                label_parts.append(f"under ₹{int(args.max_price)}")
            if not label_parts:
                label_parts.append("Filtered Items")
            filter_label = " · ".join(label_parts)
            browse_selection_payload = self._build_browse_selection_payload(
                matched_items=selected,
                label=filter_label,
                query_text=query or filter_label,
                ingredient_matches=ing_matches_by_id,
                pagination_meta=pagination_meta,
            )
            self._apply_browse_selection_to_turn(browse_selection_payload)
            resolution_info["resolution_status"] = "browse_selection"
            resolution_info["ambiguous"] = False
            var_guidance = (
                " Distinguish definite ingredient matches from optional/variable recipes "
                "(marked optional_or_variable), never claim kitchen-verified ingredient presence or allergen safety, "
                "and suggest counter confirmation for strict dietary needs."
                if opt_var_cnt > 0
                else ""
            )
            resolution_info["next_action_guidance"] = (
                "Filtered product selection is now displayed on the 'clarification' screen showing ONLY these matching products "
                "(read-only display; no order placed and no cart item added). Do NOT call navigate_kiosk(clarification) or "
                "navigate_kiosk(menu_items) and do NOT add items to the cart unless the customer explicitly orders one; "
                "concisely mention the displayed options and ask which item they would like to view or order."
                + var_guidance
            )

        if not clar_refreshed_payload and not browse_selection_payload:
            if args.section_id and resolution_info.get("resolution_status") not in ("not_found", "unverified_attribute", "confirmed_absent"):
                self.response_data_extras["section_id"] = args.section_id
            if args.category_id and resolution_info.get("resolution_status") not in ("not_found", "unverified_attribute", "confirmed_absent"):
                self.response_data_extras["category_id"] = args.category_id

        result_payload: Dict[str, Any] = {
            "success": True,
            **pagination_meta,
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
        if widened_scope:
            result_payload["section_id"] = None
            result_payload["category_id"] = None
        else:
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

    def _build_item_details_payload(
        self,
        item: Dict[str, Any],
        *,
        ingredient_query: Optional[str],
        trace_summary: str,
    ) -> Dict[str, Any]:
        ing_check = check_item_ingredient(item, ingredient_query) if ingredient_query else None
        view = _compact_item_view(
            item,
            self.section_meta,
            include_full_knowledge=True,
            include_description=True,
            include_section_name=True,
            ingredient_match=ing_check,
        )
        view["description_available"] = bool(item.get("description"))
        view["knowledge_basis"] = (item.get("product_knowledge") or {}).get("knowledge_basis", "public_culinary_reference")
        item_ev = build_item_attribute_evidence(item)
        view["attribute_evidence"] = item_ev
        if ing_check:
            ing_payload = {"item_id": item["id"], "item_name": item["name"], **ing_check}
            view["ingredient_check"] = ing_check
            self.attribute_evidence.append({"constraint_type": "item_ingredient_check", **ing_payload})
            self.response_data_extras["ingredient_check"] = ing_payload
        else:
            self.attribute_evidence.append({"constraint_type": "item_details", "item_id": item["id"], **item_ev})
        self.evidence_flags["has_unknown_attributes"] = True
        self.evidence_flags.setdefault("absence_proven", False)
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
                "Describe the dish clearly from description, structured_ingredients, and ingredient_check "
                "(public culinary reference). Distinguish Contains vs Optional/varies vs Explicitly absent vs "
                "Not listed/unknown; never claim allergen-free or kitchen verification."
            ),
            "_trace_summary": trace_summary,
        }

    def _handle_get_item_details(self, args: GetItemDetailsArgs) -> Dict[str, Any]:
        target_item_id = args.item_id
        if not target_item_id and not args.item_name:
            target_item_id = self.focused_item_id or self.memory.selected_item_id or self.memory.last_added_item_id
        if target_item_id:
            item = self.all_items.get(target_item_id)
            if not item:
                return {
                    "success": False,
                    "error": f"Menu item '{target_item_id}' does not exist in catalogue.",
                    "_trace_summary": f"item_id={target_item_id} not_found",
                }
            return self._build_item_details_payload(
                item,
                ingredient_query=args.ingredient_query,
                trace_summary=f"item={item['id']} avail={item.get('available') is not False and item.get('requires_review') is not True}",
            )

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
            self.memory.set_last_options_shown(cands)
            return {
                "success": True,
                "ambiguous": True,
                "candidates": cands,
                "note": "Multiple matching dishes exist. Ask which dish the customer wants to know about, or call navigate_kiosk(clarification) only if they intend to order.",
                "_trace_summary": f"name={args.item_name} -> ambiguous ({len(cands)})",
            }

        top_item = self.all_items.get(match_res["exact_item_id"] or "") or candidates[0]
        return self._build_item_details_payload(
            top_item,
            ingredient_query=args.ingredient_query,
            trace_summary=f"name={args.item_name} -> {top_item['id']}",
        )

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
            self.evidence_flags["pure_veg_confirmed"] = True
            self.evidence_flags["jain_policy_confirmed"] = True
            self.evidence_flags["has_unknown_attributes"] = True
            self.evidence_flags.setdefault("absence_proven", False)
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
            active_clar = self.memory.get_clarification_state()
            if active_clar:
                # Preserve active clarification and queued pending_requests across cart corrections
                active_clar["resolved_selections"] = _sync_resolved_selections_with_cart(
                    active_clar.get("resolved_selections"),
                    self.cart,
                    self.all_items,
                )
                self.memory.pending_clarification["resolved_selections"] = active_clar["resolved_selections"]
                if "clarification" in self.response_data_extras and isinstance(self.response_data_extras["clarification"], dict):
                    self.response_data_extras["clarification"]["resolved_selections"] = list(active_clar["resolved_selections"])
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
        sec_name = sec_meta.get("canonical_name")
        cat_name = (self.category_meta.get(parent_cat or "") or {}).get("title_english")
        self.response_data_extras["section_id"] = section_id
        if sec_name:
            self.response_data_extras["section_name"] = sec_name
        self.response_data_extras["category_id"] = parent_cat
        if cat_name:
            self.response_data_extras["category_name"] = cat_name
        self.response_data_extras["options"] = list(avail_items or sec_items)[:8]
        self._set_nav_intent("show_section")
        self.ui_mutated_in_turn = True
        nav_result: Dict[str, Any] = {
            "success": True,
            "screen": "menu_items",
            "category_id": parent_cat,
            **({"category_name": cat_name} if cat_name else {}),
            "section_id": section_id,
            "section_name": sec_name,
            "item_count": len(avail_items),
            "summary": f"Showing {sec_name} ({len(avail_items)} available items).",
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

    def _navigate_to_subcategories(self, category_id: str) -> Dict[str, Any]:
        """Executes deterministic navigation to a multi-section macro-category screen (or collapses single-section groups)."""
        promoted_section_id = self._resolve_direct_section_for_category_nav(category_id)
        if promoted_section_id:
            return self._navigate_to_menu_items(promoted_section_id)
        self.last_browse_options = None
        self.target_screen = "subcategories"
        self.target_category_id = category_id
        self.target_section_id = None
        self.memory.update_screen_context(screen="subcategories", category=category_id, section=None)
        self.memory.active_section = None
        self.memory.set_last_options_shown([])
        self.ui_actions.append({
            "type": "navigate",
            "payload": {"screen": "subcategories", "category_id": category_id},
        })
        cat_name = (self.category_meta.get(category_id) or {}).get("title_english")
        self.response_data_extras.pop("section_id", None)
        self.response_data_extras.pop("section_name", None)
        self.response_data_extras.pop("options", None)
        self.response_data_extras["category_id"] = category_id
        if cat_name:
            self.response_data_extras["category_name"] = cat_name
        self._set_nav_intent("show_category")
        self.ui_mutated_in_turn = True
        secs = [
            {
                "id": sid,
                "name": self.section_meta[sid]["canonical_name"],
                **({"kannada_name": self.section_meta[sid]["kannada_name"]} if self.section_meta[sid].get("kannada_name") else {}),
            }
            for sid in self.category_meta[category_id]["sections"]
            if sid in self.section_meta
        ]
        return {
            "success": True,
            "screen": "subcategories",
            "category_id": category_id,
            **({"category_name": cat_name} if cat_name else {}),
            "sections": secs,
            "note": "Showing subcategory section tiles (no individual dish cards on this page yet); list ONLY these section names when asking the customer to choose.",
            "_trace_summary": f"nav=subcategories:{category_id}",
        }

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
            cat_id = args.category_id
            if not cat_id and args.section_id:
                cat_id = args.section_id
            if cat_id and cat_id not in self.category_meta and cat_id in self.section_meta:
                return self._navigate_to_menu_items(cat_id)
            if not cat_id or cat_id not in self.category_meta:
                return {
                    "success": False,
                    "error": f"Valid category_id required for 'subcategories'. Valid IDs: {list(self.category_meta.keys())}",
                    "_trace_summary": f"nav=subcategories invalid_cat={cat_id}",
                }
            return self._navigate_to_subcategories(cat_id)

        if target == "menu_items":
            self.memory.clear_browse_selection()
            if args.section_id and args.section_id in self.section_meta:
                return self._navigate_to_menu_items(args.section_id)
            fallback_cat = (
                args.section_id
                if (args.section_id and args.section_id in self.category_meta)
                else (args.category_id if (args.category_id and args.category_id in self.category_meta) else None)
            )
            if fallback_cat:
                return self._navigate_to_subcategories(fallback_cat)
            return {
                "success": False,
                "error": f"Valid section_id required for 'menu_items'. Valid IDs: {list(self.section_meta.keys())}",
                "_trace_summary": f"nav=menu_items invalid_sec={args.section_id}",
            }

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
        self.target_category_id = None
        self.target_section_id = None
        self.response_data_extras.pop("category_id", None)
        self.response_data_extras.pop("category_name", None)
        self.response_data_extras.pop("section_id", None)
        self.response_data_extras.pop("section_name", None)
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
            self.memory.checkout_order_confirmed = False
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
                "available_payment_methods": ["Cash (demo_cash)", "Card (demo_card)", "UPI (demo_upi)"],
                "note": (
                    "Order is NOT yet placed. State item_count and cart_total, ask the customer to review the summary "
                    "and confirm they are happy with it before choosing Cash, Card, or UPI."
                ),
                "_trace_summary": f"checkout=pending total={tot:.0f}",
            }

        if action == "confirm_checkout":
            if cnt <= 0:
                return {
                    "success": False,
                    "error": "Your cart is currently empty. Add at least one dish before confirming checkout.",
                    "cart_count": 0,
                    "cart_total": 0.0,
                    "_trace_summary": "checkout_confirm=empty_rejected",
                }
            self.memory.pending_checkout = True
            self.memory.checkout_order_confirmed = True
            self.memory.conversational_phase = "payment_selection"
            self.target_screen = "cart"
            self.memory.update_screen_context(screen="cart")
            self.ui_actions.append({"type": "navigate", "payload": {"screen": "cart"}})
            self.requires_confirmation = True
            self.last_intent = "checkout_confirmed"
            self.ui_mutated_in_turn = True
            return {
                "success": True,
                "action": "confirm_checkout",
                "checkout_order_confirmed": True,
                "screen": "cart",
                "cart_count": cnt,
                "cart_total": tot,
                "available_payment_methods": ["Cash (demo_cash)", "Card (demo_card)", "UPI (demo_upi)"],
                "note": "Order summary confirmed. Ask the customer which payment method they prefer: Cash, Card, or UPI.",
                "_trace_summary": f"checkout=confirmed total={tot:.0f}",
            }

        if action == "select_payment_method":
            if cnt <= 0:
                return {
                    "success": False,
                    "error": "Your cart is currently empty. Add at least one dish before selecting a payment method.",
                    "cart_count": 0,
                    "cart_total": 0.0,
                    "_trace_summary": "payment_select=empty_rejected",
                }
            raw_pm = str(args.payment_method or "").strip().lower()
            pm_map = {
                "cash": ("demo_cash", "Cash (Pay at Counter)"),
                "demo_cash": ("demo_cash", "Cash (Pay at Counter)"),
                "pay_at_counter": ("demo_cash", "Cash (Pay at Counter)"),
                "counter": ("demo_cash", "Cash (Pay at Counter)"),
                "card": ("demo_card", "Card"),
                "demo_card": ("demo_card", "Card"),
                "credit_card": ("demo_card", "Card"),
                "debit_card": ("demo_card", "Card"),
                "upi": ("demo_upi", "UPI"),
                "demo_upi": ("demo_upi", "UPI"),
            }
            if raw_pm not in pm_map:
                return {
                    "success": False,
                    "error": (
                        f"Unsupported payment method '{args.payment_method}'. "
                        "Supported payment methods are Cash, Card, or UPI."
                    ),
                    "available_payment_methods": ["Cash", "Card", "UPI"],
                    "_trace_summary": f"payment_select=unsupported({raw_pm})",
                }
            canonical_pm, pm_label = pm_map[raw_pm]
            self.memory.pending_checkout = True
            self.memory.checkout_order_confirmed = True
            self.memory.selected_payment_method = canonical_pm
            self.memory.conversational_phase = "payment_selected"
            self.target_screen = "cart"
            self.memory.update_screen_context(screen="cart")
            self.ui_actions.append({"type": "navigate", "payload": {"screen": "cart"}})
            self.ui_actions.append({"type": "select_payment", "payload": canonical_pm})
            self.response_data_extras["selected_payment_method"] = canonical_pm
            self.last_intent = "select_payment"
            self.ui_mutated_in_turn = True
            return {
                "success": True,
                "action": "select_payment_method",
                "payment_method": canonical_pm,
                "payment_label": pm_label,
                "payment_completed": False,
                "screen": "cart",
                "cart_count": cnt,
                "cart_total": tot,
                "note": f"{pm_label} selected. Payment is NOT yet completed; guide the customer to complete payment.",
                "_trace_summary": f"payment_select={canonical_pm}",
            }

        if action == "cancel_checkout":
            self.memory.pending_checkout = False
            self.memory.checkout_order_confirmed = False
            self.memory.selected_payment_method = None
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

        if args.action == "select" and not args.item_id:
            return {
                "success": False,
                "error": "Provide canonical 'item_id' when action='select'.",
                "_trace_summary": "clarify=missing_id",
            }

        clar_state = self.memory.get_clarification_state()
        if args.action == "select" and not clar_state:
            browse_sel = self.memory.get_browse_selection()
            if isinstance(browse_sel, dict):
                allowed_browse_ids = {o.get("id") for o in (browse_sel.get("options") or []) if o.get("id")}
                if args.item_id in allowed_browse_ids and args.item_id in self.all_items:
                    qty_to_add = max(1, min(99, int(args.order_quantity or 1)))
                    clar_sig = f"resolve_browse:{args.item_id}:{qty_to_add}"
                    if clar_sig not in self._mutated_op_signatures:
                        snap_b = self._commit_cart_actions([
                            {"type": "add_to_cart", "payload": {"id": args.item_id, "quantity": qty_to_add}}
                        ])
                        applied_b = list(snap_b.get("applied") or [])
                        rejected_b = list(snap_b.get("rejected") or [])
                        if not applied_b or rejected_b:
                            reason_b = rejected_b[0].get("reason") if rejected_b else "Could not add selected item."
                            return {"success": False, "error": reason_b, "_trace_summary": f"browse_sel_err={args.item_id}"}
                        self._mutated_op_signatures.add(clar_sig)
                        ap_b = applied_b[0]
                        self.memory.set_last_added_item(args.item_id)
                        self.cart_mutated_in_turn = True
                        self.ui_mutated_in_turn = True
                        self.last_intent = "add_to_cart"
                        self.ui_actions.append({
                            "type": "add_to_cart",
                            "payload": {
                                "id": args.item_id,
                                "name": ap_b.get("name"),
                                "price": ap_b.get("unit_price"),
                                "quantity": ap_b.get("quantity", qty_to_add),
                            },
                        })
                        self.response_data_extras["items_added"] = [args.item_id]
                        self.response_data_extras["item_id"] = args.item_id
                    self.memory.clear_browse_selection()
                    self.memory.update_screen_context(screen="categories", category=None, section=None)
                    self.target_screen = "categories"
                    self.target_category_id = None
                    self.target_section_id = None
                    self.response_data_extras["clarification"] = None
                    self.ui_actions.append({
                        "type": "navigate",
                        "payload": {"screen": "categories"},
                    })
                    cnt_b, tot_b = calculate_cart_totals(self.cart)
                    return {
                        "success": True,
                        "added_items": [{"id": args.item_id, "name": self.all_items[args.item_id]["name"], "quantity": qty_to_add}],
                        "screen": "categories",
                        "cart_count": int(cnt_b),
                        "cart_total": float(tot_b),
                        "_trace_summary": f"browse_sel_add={args.item_id} total={tot_b:.0f}",
                    }
        eff_qty: Optional[int] = args.order_quantity
        if args.action == "select" and eff_qty is None and isinstance(clar_state, dict):
            chosen_opt = next((o for o in (clar_state.get("options") or []) if o.get("id") == args.item_id), None)
            if chosen_opt and chosen_opt.get("default_order_quantity"):
                eff_qty = int(chosen_opt["default_order_quantity"])
            else:
                eff_qty = int(clar_state.get("original_requested_quantity") or clar_state.get("requested_quantity") or 1)
        if args.action == "select":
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
        else:
            clar_sig = None

        res = resolve_session_clarification(
            item_id=args.item_id,
            order_quantity=args.order_quantity,
            action=args.action,
            pending_updates=args.pending_updates,
            all_items=self.all_items,
            menu_structure=self.menu_structure,
            section_items_db=self.section_items_db,
            memory=self.memory,
            apply_actions_fn=self._commit_cart_actions,
            section_meta=self.section_meta,
            menu_order_map=self.menu_order_map,
        )
        if not res.get("success"):
            return {**res, "_trace_summary": f"clarify_err={args.item_id or args.action}"}

        if clar_sig:
            self._mutated_op_signatures.add(clar_sig)

        added_list = res.get("added_items") or []
        if added_list:
            self.cart_mutated_in_turn = True
        self.ui_mutated_in_turn = True
        for added in added_list:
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
            self.ui_actions = [
                a for a in self.ui_actions
                if not (isinstance(a, dict) and a.get("type") == "navigate")
            ]
            self.ui_actions.append({
                "type": "navigate",
                "payload": {"screen": "clarification", "clarification": next_clar},
            })
        else:
            self.target_screen = res["screen"]
            self.target_category_id = res.get("category_id")
            self.target_section_id = res.get("section_id")
            self.last_intent = "add_to_cart" if added_list else "clarification_resolved"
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
        added_ids = [a["id"] for a in added_list]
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
        unavail_cnt = len(res.get("unavailable") or [])
        not_found_cnt = len(res.get("not_found") or [])
        return {
            **llm_res,
            "_trace_summary": (
                f"clarify_{args.action}={','.join(added_ids) or 'none'} "
                f"next={'yes' if next_clar else 'done'} "
                f"unavail={unavail_cnt} not_found={not_found_cnt} total={res.get('cart_total', 0):.0f}"
            ),
        }

    def _handle_find_and_order_items(self, args: FindAndOrderItemsArgs) -> Dict[str, Any]:
        """
        Composite single-round ordering capability:
        1. Resolves each requested item against authoritative catalogue & pack semantics.
        2. Validates availability, pricing, and idempotent mutation signatures.
        3. Commits all unambiguous additions immediately to cart (safe partial execution).
        4. Opens authoritative clarification UI for the first ambiguous/pack-uncertain item
           while queuing remaining ambiguous items without duplicating already-added items.
           Preserves any previously active clarification queue when adding extra items mid-clarification.
        """
        self.memory.pending_clear_cart = False

        cart_actions: List[Dict[str, Any]] = []
        op_sigs: List[str] = []
        unavailable_items: List[Dict[str, Any]] = []
        not_found_items: List[str] = []
        ambiguous_queue: List[Dict[str, Any]] = []
        duplicate_skipped: List[Dict[str, Any]] = []
        browse_views: List[Dict[str, Any]] = []

        for spec in args.items:
            resolved_spec = _resolve_order_request_spec(
                spec, self.all_items, self.section_meta, self.menu_order_map
            )
            q = resolved_spec["query"]
            qty = resolved_spec["quantity"]
            outcome = resolved_spec["outcome"]
            cands = resolved_spec.get("candidates") or []

            if outcome == "exact" and resolved_spec.get("item_id"):
                ex_id = resolved_spec["item_id"]
                cat_it = self.all_items.get(ex_id)
                if cat_it:
                    browse_views.append(_compact_item_view(cat_it, self.section_meta))
                sig = f"add:{ex_id}:{qty}"
                if sig in self._mutated_op_signatures or sig in op_sigs:
                    duplicate_skipped.append({"id": ex_id, "name": (cat_it or {}).get("name", ex_id), "quantity": qty})
                    continue
                cart_actions.append({"type": "add_to_cart", "payload": {"id": ex_id, "quantity": qty}})
                op_sigs.append(sig)
            elif outcome == "ambiguous":
                for c in cands[:12]:
                    browse_views.append(_compact_item_view(c, self.section_meta))
                entry = _serialize_pending_entry(spec)
                entry["candidates"] = cands
                entry["question"] = resolved_spec["question"]
                ambiguous_queue.append(entry)
            elif outcome == "unavailable":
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

        prior_clar = self.memory.get_clarification_state()
        clar_llm: Optional[Dict[str, Any]] = None

        if isinstance(prior_clar, dict) and prior_clar.get("active") and (
            ambiguous_queue or prior_clar.get("pending_requests") or not applied
        ):
            # Synchronize active clarification & pending_requests when additional items are ordered mid-clarification
            updated_pending = list(prior_clar.get("pending_requests") or [])
            prior_norm = " ".join(_norm_tokens(prior_clar.get("query") or ""))
            prior_cand_ids = {str(c) for c in (prior_clar.get("candidates") or []) if c}

            for extra_amb in ambiguous_queue:
                extra_norm = " ".join(_norm_tokens(extra_amb["query"]))
                extra_cand_ids = {c["id"] for c in (extra_amb.get("candidates") or []) if c.get("id")}
                if prior_norm and (extra_norm == prior_norm or (extra_cand_ids and extra_cand_ids == prior_cand_ids)):
                    new_qty = max(1, min(99, int(extra_amb["quantity"])))
                    prior_clar["requested_quantity"] = new_qty
                    prior_clar["original_requested_quantity"] = new_qty
                    rebuilt_opts = []
                    for opt in prior_clar.get("options") or []:
                        cid = opt.get("id")
                        cat_it = self.all_items.get(cid) if cid else None
                        rebuilt_opts.append(_build_clarification_option(cat_it, self.section_meta, new_qty) if cat_it else opt)
                    if rebuilt_opts:
                        prior_clar["options"] = rebuilt_opts
                    continue

                matched_idx = next(
                    (i for i, p in enumerate(updated_pending) if " ".join(_norm_tokens(p.get("query") or "")) == extra_norm),
                    None,
                )
                if matched_idx is not None:
                    updated_pending[matched_idx] = _serialize_pending_entry(extra_amb)
                else:
                    updated_pending.append(_serialize_pending_entry(extra_amb))

            added_id_set = set(added_ids)
            if added_id_set and updated_pending:
                filtered_pending = []
                for p in updated_pending:
                    spec_p = _resolve_order_request_spec(p, self.all_items, self.section_meta, self.menu_order_map)
                    cand_ids_p = {c.get("id") for c in (spec_p.get("candidates") or []) if isinstance(c, dict) and c.get("id")}
                    if spec_p.get("item_id"):
                        cand_ids_p.add(spec_p["item_id"])
                    if cand_ids_p & added_id_set:
                        continue
                    filtered_pending.append(p)
                updated_pending = filtered_pending

            updated_resolved = _sync_resolved_selections_with_cart(
                prior_clar.get("resolved_selections") or added_summary,
                self.cart,
                self.all_items,
            )
            prior_clar["pending_requests"] = updated_pending
            prior_clar["resolved_selections"] = updated_resolved

            if prior_cand_ids & added_id_set:
                adv = _advance_pending_clarification_queue(
                    pending_queue=updated_pending,
                    resolved_selections=updated_resolved,
                    origin_screen=prior_clar.get("origin_screen") or "categories",
                    origin_cat=prior_clar.get("origin_category_id"),
                    origin_sec=prior_clar.get("origin_section_id"),
                    all_items=self.all_items,
                    sec_meta=self.section_meta,
                    ord_map=self.menu_order_map,
                    memory=self.memory,
                    apply_actions_fn=self._commit_cart_actions,
                    snapshot=snapshot,
                )
                snapshot = adv["snapshot"]
                if adv["extra_added"]:
                    self.cart_mutated_in_turn = True
                    added_summary.extend(adv["extra_added"])
                    for ex_rec in adv["extra_added"]:
                        added_ids.append(ex_rec["id"])
                        self.ui_actions.append({
                            "type": "add_to_cart",
                            "payload": {
                                "id": ex_rec["id"],
                                "name": ex_rec["name"],
                                "price": ex_rec["unit_price"],
                                "quantity": ex_rec["quantity"],
                            },
                        })
                    self.response_data_extras["items_added"] = list(added_ids)
                    self.response_data_extras["item_id"] = added_ids[-1]
                unavailable_items.extend(adv["unavailable_list"])
                not_found_items.extend(adv["not_found_list"])
                next_clar = adv["next_clar"]
                if next_clar is not None:
                    self._apply_clarification_state_to_turn(next_clar, is_refresh=True)
                    clar_llm = _slim_clarification_for_llm(next_clar, active_screen="clarification")
                else:
                    self.memory.clear_pending_clarification()
                    self.memory.update_screen_context(
                        screen="categories",
                        category=None,
                        section=None,
                    )
                    self.response_data_extras.pop("clarification", None)
                    self.target_screen = "categories"
                    self.target_category_id = None
                    self.target_section_id = None
                    self.requires_confirmation = False
                    self.last_intent = "add_to_cart"
            else:
                self.memory.set_pending_clarification(
                    [o.get("id") for o in (prior_clar.get("options") or []) if o.get("id")] or list(prior_clar.get("candidates") or []),
                    prompt=prior_clar.get("query") or prior_clar.get("question") or "",
                    clarification_data=prior_clar,
                )
                self.memory.set_last_options_shown(prior_clar.get("options") or [])
                self.target_screen = "clarification"
                self.last_intent = "clarify_item"
                self.requires_confirmation = True
                self.response_data_extras["clarification"] = prior_clar
                clar_llm = _slim_clarification_for_llm(prior_clar, active_screen="clarification")
        elif ambiguous_queue:
            first_amb = ambiguous_queue[0]
            rest_queue = [_serialize_pending_entry(a) for a in ambiguous_queue[1:]]
            origin_screen = (
                self.memory.active_screen
                if self.memory.active_screen and self.memory.active_screen != "clarification"
                else "categories"
            )
            origin_cat = self.memory.active_category
            origin_sec = self.memory.active_section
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
            had_clar = bool(self.memory.get_clarification_state()) or self.memory.active_screen == "clarification"
            self.memory.clear_pending_clarification()
            browse_sel = self.memory.get_browse_selection()
            was_browse_sel = isinstance(browse_sel, dict)
            if was_browse_sel or had_clar:
                if was_browse_sel:
                    self.memory.clear_browse_selection()
                self.memory.update_screen_context(screen="categories", category=None, section=None)
                self.target_screen = "categories"
                self.target_category_id = None
                self.target_section_id = None
                self.ui_mutated_in_turn = True
                self.response_data_extras["clarification"] = None
                self.ui_actions.append({
                    "type": "navigate",
                    "payload": {"screen": "categories"},
                })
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

    def _resolve_browse_fallback_plan(
        self,
        *,
        starting_screen: Optional[str],
        starting_category: Optional[str],
        starting_section: Optional[str],
    ) -> Tuple[Optional[str], Optional[str], Optional[str], bool]:
        """
        Inspects turn tool outcomes to determine if browse_or_search_menu resolved a
        unique navigation target not yet acted upon.
        Returns (nav_target, nav_section_id, nav_category_id, already_on_target_or_scoped_stay).
        """
        if (
            self.target_screen is not None
            or self.ui_mutated_in_turn
            or self.cart_mutated_in_turn
            or self.last_intent not in (None, "menu_query", "view_cart", "dietary_query", "general", "order_status")
        ):
            return None, None, None, True

        all_outcomes = [o for rnd in self.round_tool_outcomes for o in rnd]
        if not all_outcomes:
            return None, None, None, True

        disallowed_for_fallback = {
            "modify_cart",
            "find_and_order_items",
            "resolve_clarification",
            "navigate_kiosk",
            "checkout_control",
        }
        if any(o.get("name") in disallowed_for_fallback for o in all_outcomes):
            return None, None, None, True

        browse_outcomes = [
            o for o in all_outcomes
            if o.get("name") == "browse_or_search_menu" and o.get("ok") and (o.get("result") or {}).get("success")
        ]
        if not browse_outcomes:
            return None, None, None, True

        last_bo = browse_outcomes[-1]
        b_args = last_bo.get("args") or {}
        b_res = last_bo.get("result") or {}
        b_mode = b_args.get("mode", "order")
        r_status = b_res.get("resolution_status")

        if (
            b_args.get("spice_level")
            or b_args.get("serving_temperature")
            or b_args.get("exclude_keywords")
            or b_args.get("max_price") is not None
            or (b_args.get("sort_by") or "relevance") != "relevance"
            or r_status in ("browse_selection", "clarification_refreshed", "not_found", "unverified_attribute", "confirmed_absent")
        ):
            return None, None, None, True

        matched_secs = b_res.get("matching_sections") or []
        matched_cats = b_res.get("matching_categories") or []
        has_explicit_scope = bool(b_args.get("section_id") or b_args.get("category_id"))
        arg_query = (b_args.get("query") or "").strip()
        matched_sec_cats_count = len({
            ms.get("parent_category") for ms in matched_secs if ms.get("parent_category") in self.category_meta
        })
        is_order_category_browse = bool(
            b_mode == "order"
            and r_status in ("ambiguous", "attribute_matches", "category_browse")
            and int(b_res.get("total_matches") or 0) >= 3
            and (
                has_explicit_scope
                or len(matched_secs) == 1
                or len(matched_cats) == 1
                or matched_sec_cats_count == 1
            )
        )
        is_discovery = (
            b_mode == "browse"
            or r_status in ("category_browse", "full_menu_browse")
            or (not arg_query and has_explicit_scope)
            or (r_status == "attribute_matches" and (len(matched_secs) == 1 or len(matched_cats) == 1))
            or is_order_category_browse
        )
        if not is_discovery:
            return None, None, None, True

        nav_target: Optional[str] = None
        nav_section_id: Optional[str] = None
        nav_category_id: Optional[str] = None

        arg_sec = b_res["section_id"] if "section_id" in b_res else b_args.get("section_id")
        arg_cat = b_res["category_id"] if "category_id" in b_res else b_args.get("category_id")
        if arg_sec and arg_sec not in self.section_meta and arg_sec in self.category_meta and not arg_cat:
            arg_cat = arg_sec
            arg_sec = None

        if r_status == "full_menu_browse" and not arg_sec and not arg_cat:
            nav_target = "categories"
        elif arg_sec and arg_sec in self.section_meta:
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
        else:
            matched_sec_cats = list(
                dict.fromkeys(
                    ms.get("parent_category")
                    for ms in matched_secs
                    if ms.get("parent_category") in self.category_meta
                )
            )
            item_secs = {
                it.get("section_id")
                for it in (b_res.get("items") or [])
                if it.get("section_id") in self.section_meta
            }
            item_cats = {
                (self.section_meta.get(sid) or {}).get("parent_category")
                for sid in item_secs
                if (self.section_meta.get(sid) or {}).get("parent_category") in self.category_meta
            }
            if len(matched_sec_cats) == 1:
                cand_cat = matched_sec_cats[0]
                promoted_sec = self._resolve_direct_section_for_category_nav(cand_cat)
                if promoted_sec:
                    nav_target = "menu_items"
                    nav_section_id = promoted_sec
                    nav_category_id = cand_cat
                else:
                    nav_target = "subcategories"
                    nav_category_id = cand_cat
            elif (b_mode == "browse" or is_order_category_browse) and starting_screen in (
                "home", "categories", "subcategories", "menu_items", "product", "cart", "order_complete", "clarification"
            ):
                if len(item_secs) == 1:
                    nav_target = "menu_items"
                    nav_section_id = next(iter(item_secs))
                    nav_category_id = self.section_meta[nav_section_id].get("parent_category")
                elif len(item_cats) == 1:
                    cand_cat = next(iter(item_cats))
                    promoted_sec = self._resolve_direct_section_for_category_nav(cand_cat)
                    if promoted_sec:
                        nav_target = "menu_items"
                        nav_section_id = promoted_sec
                        nav_category_id = cand_cat
                    else:
                        nav_target = "subcategories"
                        nav_category_id = cand_cat

        if not nav_target:
            return None, None, None, False
        # Preserve navigation actions even when starting_screen/section/category already matches
        # for explicit browse/category discovery turns so repeated asks or client/backend desyncs
        # always emit the authoritative navigate action; the frontend safely deduplicates if already on target.
        if (
            b_mode != "browse"
            and r_status not in ("category_browse", "full_menu_browse")
            and (
                (nav_target == "menu_items" and starting_screen == "menu_items" and starting_section == nav_section_id)
                or (nav_target == "subcategories" and starting_screen == "subcategories" and starting_category == nav_category_id)
            )
        ):
            return None, None, None, True

        # Active order clarification guard: when the customer is actively on clarification,
        # only navigate away when browse clearly targets another category outside its scope.
        clar_actively_shown = starting_screen == "clarification" or self.memory.active_screen == "clarification"
        active_order_clar = self.memory.get_clarification_state() if clar_actively_shown else None
        if isinstance(active_order_clar, dict) and active_order_clar.get("active"):
            _, clar_cats = self._clarification_scope_sets(active_order_clar)
            dest_cat = nav_category_id or (
                (self.section_meta.get(nav_section_id or "") or {}).get("parent_category")
                if nav_section_id
                else None
            )
            if clar_cats and (not dest_cat or dest_cat in clar_cats):
                return None, None, None, True

        return nav_target, nav_section_id, nav_category_id, False

    def has_unresolved_browse_navigation(
        self,
        *,
        starting_screen: Optional[str],
        starting_category: Optional[str],
        starting_section: Optional[str],
    ) -> bool:
        """
        Returns True when a successful browse/discovery result still lacks a navigation action
        and should not be short-circuited before Round 1 LLM tool selection.
        """
        nav_target, _, _, no_nav_needed = self._resolve_browse_fallback_plan(
            starting_screen=starting_screen,
            starting_category=starting_category,
            starting_section=starting_section,
        )
        return not no_nav_needed and nav_target is None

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
        nav_target, nav_section_id, nav_category_id, _ = self._resolve_browse_fallback_plan(
            starting_screen=starting_screen,
            starting_category=starting_category,
            starting_section=starting_section,
        )
        if not nav_target:
            return False

        if self.last_intent == "view_cart":
            self.last_intent = "menu_query"
        self.add_provenance("browse_fallback_navigation")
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
    section_meta, _, menu_order_map = build_catalogue_metadata(menu_structure, section_items_db)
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


def _advance_pending_clarification_queue(
    *,
    pending_queue: List[Dict[str, Any]],
    resolved_selections: List[Dict[str, Any]],
    origin_screen: str,
    origin_cat: Optional[str],
    origin_sec: Optional[str],
    all_items: Dict[str, Dict[str, Any]],
    sec_meta: Dict[str, Dict[str, str]],
    ord_map: Dict[str, int],
    memory: SessionConversationMemory,
    apply_actions_fn: Any,
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Advances through queued multi-item clarification requests: auto-adds unambiguous matches,
    records unavailable/not_found notes, and returns the next active clarification or None.
    """
    extra_added: List[Dict[str, Any]] = []
    unfulfilled_notes: List[str] = []
    unavailable_list: List[Dict[str, Any]] = []
    not_found_list: List[str] = []
    next_clar: Optional[Dict[str, Any]] = None

    while pending_queue:
        nxt = pending_queue.pop(0)
        nq = (nxt.get("query") or "").strip()
        if not nq:
            continue

        resolved_spec = _resolve_order_request_spec(nxt, all_items, sec_meta, ord_map)
        outcome = resolved_spec["outcome"]
        cands = resolved_spec.get("candidates") or []

        if outcome == "exact" and resolved_spec.get("item_id"):
            ex_id = resolved_spec["item_id"]
            ex_qty = int(resolved_spec["quantity"] or 1)
            snap2 = apply_actions_fn([{"type": "add_to_cart", "payload": {"id": ex_id, "quantity": ex_qty}}])
            if snap2.get("applied") and not snap2.get("rejected"):
                ex_cat = all_items[ex_id]
                memory.set_last_added_item(ex_id)
                rec = {"id": ex_id, "name": ex_cat["name"], "quantity": ex_qty, "unit_price": float(ex_cat["price"])}
                extra_added.append(rec)
                snapshot = snap2
                resolved_selections = _sync_resolved_selections_with_cart(
                    resolved_selections + [rec],
                    snapshot.get("cart") or [],
                    all_items,
                )
            else:
                rej_reason = (snap2.get("rejected") or [{}])[0].get("reason") or f"{nq} is unavailable."
                unfulfilled_notes.append(rej_reason)
                unavailable_list.append({"query": nq, "reason": rej_reason})
            continue

        if outcome == "ambiguous" and cands:
            nqty = int(resolved_spec["quantity"] or 1)
            option_views = [
                _build_clarification_option(it, sec_meta, nqty)
                for it in cands[:35]
            ]
            inferred_secs = sorted({o.get("section_id") for o in option_views if o.get("section_id")})
            inferred_cats = sorted({
                (sec_meta.get(sid) or {}).get("parent_category")
                for sid in inferred_secs
                if (sec_meta.get(sid) or {}).get("parent_category")
            })
            question = resolved_spec.get("question") or _build_clarification_question(nq, nqty)
            next_clar = {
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
                "clarification_section_ids": inferred_secs,
                "clarification_category_ids": inferred_cats,
                "options": option_views,
                "pending_requests": pending_queue,
                "resolved_selections": resolved_selections,
            }
            break

        if outcome == "unavailable":
            unavail_names = ", ".join(c["name"] for c in cands[:3])
            unfulfilled_notes.append(f"{unavail_names or nq} is currently unavailable.")
            unavailable_list.append({
                "query": nq,
                "matches": [{"id": c["id"], "name": c["name"]} for c in cands[:3]],
                "reason": "Currently unavailable or pending review",
            })
        else:
            unfulfilled_notes.append(f"Could not find '{nq}' on the menu.")
            not_found_list.append(nq)

    return {
        "next_clar": next_clar,
        "extra_added": extra_added,
        "resolved_selections": resolved_selections,
        "unfulfilled_notes": unfulfilled_notes,
        "unavailable_list": unavailable_list,
        "not_found_list": not_found_list,
        "snapshot": snapshot,
    }


def resolve_session_clarification(
    *,
    item_id: Optional[str] = None,
    order_quantity: Optional[int] = None,
    action: str = "select",
    pending_updates: Optional[List[Any]] = None,
    all_items: Dict[str, Dict[str, Any]],
    menu_structure: List[Dict[str, Any]],
    section_items_db: Dict[str, List[Dict[str, Any]]],
    memory: SessionConversationMemory,
    apply_actions_fn: Any,
    section_meta: Optional[Dict[str, Dict[str, str]]] = None,
    menu_order_map: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Validates a customer's clarification choice (or skip/pending-queue update),
    executes authoritative cart add with preserved quantity, and advances sequentially
    through any remaining queued items without losing prior selections.
    """
    clar = memory.get_clarification_state()
    if not clar:
        return {"success": False, "error": "No active product clarification is pending."}

    sec_meta = section_meta
    ord_map = menu_order_map
    if sec_meta is None or ord_map is None:
        sec_meta, ord_map = _build_section_meta_and_order(menu_structure, section_items_db)

    origin_screen = clar.get("origin_screen") or "categories"
    origin_cat = clar.get("origin_category_id")
    origin_sec = clar.get("origin_section_id")
    raw_pending = list(clar.get("pending_requests") or [])
    pending_queue, update_notes, update_errors = _apply_pending_request_updates(raw_pending, pending_updates)
    resolved_selections = list(clar.get("resolved_selections") or [])
    added_items: List[Dict[str, Any]] = []
    unfulfilled_notes: List[str] = list(update_errors)
    unavailable_list: List[Dict[str, Any]] = []
    not_found_list: List[str] = []

    if action == "update_pending":
        updated_clar = dict(clar)
        if order_quantity is not None and int(order_quantity) >= 1:
            new_qty = min(99, int(order_quantity))
            updated_clar["requested_quantity"] = new_qty
            updated_clar["original_requested_quantity"] = new_qty
            rebuilt_opts = []
            for opt in clar.get("options") or []:
                oid = opt.get("id")
                cat_it = all_items.get(oid) if oid else None
                if cat_it:
                    rebuilt_opts.append(_build_clarification_option(cat_it, sec_meta, new_qty))
                elif isinstance(opt, dict):
                    rebuilt_opts.append(opt)
            if rebuilt_opts:
                updated_clar["options"] = rebuilt_opts
        updated_clar["pending_requests"] = pending_queue
        updated_clar["resolved_selections"] = resolved_selections
        memory.set_pending_clarification(
            [o["id"] for o in (updated_clar.get("options") or []) if o.get("id")],
            prompt=updated_clar.get("query") or updated_clar.get("question") or "",
            clarification_data=updated_clar,
        )
        memory.set_last_options_shown(updated_clar.get("options") or [])
        memory.update_screen_context(screen="clarification")
        snap_now = apply_actions_fn([])
        msg = (
            f"Updated ({'; '.join(update_notes)}). {updated_clar.get('question') or ''}".strip()
            if update_notes
            else str(updated_clar.get("question") or "Which option would you like?")
        )
        return {
            "success": True,
            "added_items": [],
            "clarification": updated_clar,
            "screen": "clarification",
            "cart": list(snap_now.get("cart") or []),
            "cart_count": int(snap_now.get("cart_count") or 0),
            "cart_total": float(snap_now.get("cart_total") or 0.0),
            "update_notes": update_notes,
            "unfulfilled_notes": unfulfilled_notes,
            "message": msg,
        }

    if action == "skip_current":
        skipped_label = clar.get("query") or clar.get("original_query") or "current item"
        unfulfilled_notes.append(f"Skipped {skipped_label}.")
        snapshot = apply_actions_fn([])
    else:
        if not item_id:
            return {"success": False, "error": "Provide canonical 'item_id' when action='select'."}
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
        added_items.append({
            "id": item_id,
            "name": cat_item["name"],
            "quantity": qty_to_add,
            "unit_price": float(cat_item["price"]),
        })
        resolved_selections = _sync_resolved_selections_with_cart(
            resolved_selections + added_items,
            snapshot.get("cart") or [],
            all_items,
        )

    # Advance sequentially through remaining queued items from a multi-item utterance
    adv = _advance_pending_clarification_queue(
        pending_queue=pending_queue,
        resolved_selections=resolved_selections,
        origin_screen=origin_screen,
        origin_cat=origin_cat,
        origin_sec=origin_sec,
        all_items=all_items,
        sec_meta=sec_meta,
        ord_map=ord_map,
        memory=memory,
        apply_actions_fn=apply_actions_fn,
        snapshot=snapshot,
    )
    snapshot = adv["snapshot"]
    added_items.extend(adv["extra_added"])
    resolved_selections = adv["resolved_selections"]
    unfulfilled_notes.extend(adv["unfulfilled_notes"])
    unavailable_list.extend(adv["unavailable_list"])
    not_found_list.extend(adv["not_found_list"])
    next_clar = adv["next_clar"]

    if next_clar is not None:
        option_views = next_clar["options"]
        nq = next_clar["query"]
        question = next_clar["question"]
        memory.set_pending_clarification(
            [o["id"] for o in option_views],
            prompt=nq,
            clarification_data=next_clar,
        )
        memory.set_last_options_shown(option_views)
        memory.update_screen_context(screen="clarification")
        parts: List[str] = []
        if added_items:
            added_desc = ", ".join(f"{a['quantity']} {a['name']}" for a in added_items)
            parts.append(f"Added {added_desc}.")
        if unfulfilled_notes:
            parts.append(" ".join(unfulfilled_notes))
        parts.append(question)
        out_next: Dict[str, Any] = {
            "success": True,
            "added_items": added_items,
            "clarification": next_clar,
            "screen": "clarification",
            "cart": list(snapshot.get("cart") or []),
            "cart_count": int(snapshot.get("cart_count") or 0),
            "cart_total": float(snapshot.get("cart_total") or 0.0),
            "message": " ".join(parts).strip(),
        }
        if unavailable_list:
            out_next["unavailable"] = unavailable_list
        if not_found_list:
            out_next["not_found"] = not_found_list
        if unfulfilled_notes:
            out_next["unfulfilled_notes"] = unfulfilled_notes
        if update_notes:
            out_next["update_notes"] = update_notes
        return out_next

    # Queue complete: clear clarification state and return to categories if items were added
    dest_screen = "categories" if added_items else origin_screen
    dest_cat = None if added_items else origin_cat
    dest_sec = None if added_items else origin_sec
    memory.clear_pending_clarification()
    memory.update_screen_context(screen=dest_screen, category=dest_cat, section=dest_sec)
    total_val = float(snapshot.get("cart_total") or 0.0)
    if added_items:
        added_summary = ", ".join(f"{a['quantity']} {a['name']}" for a in added_items)
        msg = f"Added {added_summary} to your cart (total ₹{total_val:.0f})."
    else:
        msg = f"Your cart currently totals ₹{total_val:.0f}."
    if unfulfilled_notes:
        msg = f"{msg} {' '.join(unfulfilled_notes)}"

    out_done: Dict[str, Any] = {
        "success": True,
        "added_items": added_items,
        "clarification": None,
        "screen": dest_screen,
        "category_id": dest_cat,
        "section_id": dest_sec,
        "cart": list(snapshot.get("cart") or []),
        "cart_count": int(snapshot.get("cart_count") or 0),
        "cart_total": total_val,
        "message": msg,
    }
    if unavailable_list:
        out_done["unavailable"] = unavailable_list
    if not_found_list:
        out_done["not_found"] = not_found_list
    if unfulfilled_notes:
        out_done["unfulfilled_notes"] = unfulfilled_notes
    if update_notes:
        out_done["update_notes"] = update_notes
    return out_done
