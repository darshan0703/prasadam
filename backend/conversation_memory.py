"""
Prasadam Session-Isolated Conversation Memory Engine
Maintains structured dialogue history, entity references, pending clarifications,
and customer preferences across multiple turns for TheAtom Prasadam kiosk.
"""

import copy
import threading
import time
from typing import Dict, List, Optional, Any, Tuple
from pydantic import BaseModel, Field


def project_clarification_for_llm(
    clar_payload: Optional[Dict[str, Any]],
    *,
    active_screen: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Projects full authoritative UI clarification state into a minimal LLM-safe payload.
    Retains canonical IDs, names, prices, availability, and pack/quantity distinctions while
    stripping UI-only presentation fields (images, full descriptions, section labels,
    duplicate candidate arrays, origin routes, and timestamps). Never mutates input.
    """
    if not isinstance(clar_payload, dict):
        return None
    if not clar_payload.get("active"):
        cands = clar_payload.get("candidates")
        if cands:
            out_min: Dict[str, Any] = {"candidates": list(cands)}
            if clar_payload.get("prompt"):
                out_min["prompt"] = clar_payload["prompt"]
            return out_min
        return None

    req_qty = int(clar_payload.get("requested_quantity") or 1)
    orig_query = clar_payload.get("original_query") or clar_payload.get("query")
    orig_qty = int(clar_payload.get("original_requested_quantity") or req_qty)
    disc_query = clar_payload.get("discovery_query")
    display_mode = clar_payload.get("display_mode") or "order_clarification"
    if display_mode == "browse_selection":
        slim_opts_browse: List[Dict[str, Any]] = []
        for opt in clar_payload.get("options") or []:
            if not isinstance(opt, dict) or not opt.get("id"):
                continue
            entry_b: Dict[str, Any] = {
                "id": opt["id"],
                "name": opt["name"],
                "price": opt["price"],
                "available": bool(opt.get("available", True)),
            }
            if opt.get("kannadaName"):
                entry_b["kannadaName"] = opt["kannadaName"]
            if opt.get("section_name"):
                entry_b["section_name"] = opt["section_name"]
            if isinstance(opt.get("ingredient_match"), dict):
                im = opt["ingredient_match"]
                entry_b["ingredient_match"] = {
                    "badge_type": im.get("badge_type"),
                    "confidence": im.get("confidence"),
                    "matched_ingredients": list(im.get("matched_ingredients") or []),
                    "verified_absent_ingredients": list(im.get("verified_absent_ingredients") or []),
                }
            slim_opts_browse.append(entry_b)
        out_browse: Dict[str, Any] = {
            "clarification_active": True,
            "active": True,
            "display_mode": "browse_selection",
            "purpose": "browse_filtered_items",
            "clarification_screen": active_screen or clar_payload.get("screen") or "clarification",
            "question": clar_payload.get("question"),
            "browse_query": disc_query or clar_payload.get("query"),
            "options": slim_opts_browse,
        }
        for summary_k in (
            "matched_ingredients",
            "excluded_ingredients",
            "ingredient_certainty",
            "definite_match_count",
            "optional_or_variable_count",
            "explicitly_absent_count",
            "total_matches",
        ):
            if summary_k in clar_payload and clar_payload[summary_k] is not None:
                out_browse[summary_k] = clar_payload[summary_k]
        if clar_payload.get("has_pending_order"):
            out_browse["has_pending_order"] = True
            if clar_payload.get("pending_order_summary"):
                out_browse["pending_order_summary"] = dict(clar_payload["pending_order_summary"])
        return out_browse

    mode = clar_payload.get("mode") or ("exploring" if disc_query else "selecting")
    purpose = clar_payload.get("purpose") or (
        "exploring_alternatives" if disc_query else "disambiguate_order"
    )
    slim_opts: List[Dict[str, Any]] = []
    for opt in clar_payload.get("options") or []:
        if not isinstance(opt, dict) or not opt.get("id"):
            continue
        entry: Dict[str, Any] = {
            "id": opt["id"],
            "name": opt["name"],
            "price": opt["price"],
            "available": bool(opt.get("available", True)),
        }
        if opt.get("kannadaName"):
            entry["kannadaName"] = opt["kannadaName"]
        if opt.get("requires_review"):
            entry["requires_review"] = True
        pack_sz = opt.get("pack_size")
        if pack_sz and int(pack_sz) > 1:
            entry["pack_size"] = int(pack_sz)
        def_qty = opt.get("default_order_quantity")
        if def_qty is not None and (int(def_qty) != req_qty or (pack_sz and int(pack_sz) > 1)):
            entry["default_order_quantity"] = int(def_qty)
        if opt.get("quantity_options"):
            entry["quantity_options"] = [
                {"order_quantity": qo.get("order_quantity"), "label": qo.get("label")}
                for qo in (opt.get("quantity_options") or [])
                if isinstance(qo, dict)
            ]
        slim_opts.append(entry)

    out: Dict[str, Any] = {
        "clarification_active": True,
        "active": True,
        "pending_item": orig_query,
        "pending_quantity": orig_qty,
        "purpose": purpose,
        "clarification_screen": active_screen or clar_payload.get("screen") or "clarification",
        "interaction_mode": mode,
        "question": clar_payload.get("question"),
        "query": clar_payload.get("query"),
        "requested_quantity": req_qty,
        "options": slim_opts,
    }
    if disc_query:
        out["latest_discovery_query"] = disc_query
    clar_sec_ids = [s for s in (clar_payload.get("clarification_section_ids") or []) if s]
    if clar_sec_ids:
        out["section_ids"] = clar_sec_ids
    clar_cat_ids = [c for c in (clar_payload.get("clarification_category_ids") or []) if c]
    if clar_cat_ids:
        out["category_ids"] = clar_cat_ids
    pending = clar_payload.get("pending_requests") or []
    if pending:
        out["pending_requests"] = list(pending)
    resolved = clar_payload.get("resolved_selections") or []
    if resolved:
        out["resolved_selections"] = [
            {"id": r.get("id"), "name": r.get("name"), "quantity": r.get("quantity")}
            for r in resolved
            if isinstance(r, dict)
        ]
    return out


class DialogueTurn(BaseModel):
    """Represents a single conversational turn between customer and cashier."""
    turn_index: int
    user_message: str
    assistant_response: str
    prompt_user_content: Optional[str] = None
    prompt_layer_c_snapshot: Optional[Dict[str, Any]] = None
    prompt_layer_c_emitted_keys: List[str] = Field(default_factory=list)
    intent: Optional[str] = None
    target_id: Optional[str] = None
    action_type: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    tool_results_summary: Optional[str] = None
    input_modality: Optional[str] = None
    screen: Optional[str] = None
    operation_state: Optional[str] = None
    response_delivered: bool = True
    timestamp: float = Field(default_factory=time.time)


class SessionConversationMemory:
    """
    Structured, session-isolated memory for a kiosk customer.
    Maintains a sliding window of raw dialogue turns combined with
    durable structured references and executed tool trace across turns.
    """

    def __init__(self, session_id: str, max_turns: int = 8):
        self.session_id: str = session_id
        self.max_turns: int = max_turns
        self._turns_lock = threading.RLock()
        self.dialogue_turns: List[DialogueTurn] = []
        self.active_screen: str = "home"
        self.active_category: Optional[str] = None
        self.active_section: Optional[str] = None
        self.previous_screen: Optional[str] = None
        self.previous_category: Optional[str] = None
        self.previous_section: Optional[str] = None
        self.recently_discussed_items: List[str] = []  # Item IDs in recency order (max 6)
        self.selected_item_id: Optional[str] = None     # Current item in focus/detail
        self.last_added_item_id: Optional[str] = None   # Last item successfully added to cart
        self.last_action_result: Optional[Dict[str, Any]] = None
        self.pending_clarification: Optional[Dict[str, Any]] = None  # E.g. {"candidates": ["ghee_plain_dosa", ...]}
        self.browse_selection: Optional[Dict[str, Any]] = None       # Separate filtered discovery selection view
        self.pending_order_quantity: int = 1
        self.customer_preferences: Dict[str, Any] = {}  # E.g. {"diet": "jain", "taste_mood": "crispy"}
        self.last_options_shown: List[Dict[str, Any]] = []
        self.cheapest_item: Optional[Dict[str, Any]] = None
        self.rejected_items: List[str] = []
        self.pending_checkout: bool = False
        self.checkout_order_confirmed: bool = False
        self.selected_payment_method: Optional[str] = None
        self.pending_clear_cart: bool = False
        self.last_order_number: Optional[str] = None
        self.conversational_phase: str = "browsing"
        self.customer_language: str = "en"              # "en" or "kn"
        self.language_preference: str = "AUTO"
        self.last_input_modality: Optional[str] = None
        self.gemini_interaction_id: Optional[str] = None
        self.gemini_interaction_updated_at: Optional[float] = None
        self.completed_turn_operations: Dict[str, Dict[str, Any]] = {}
        self.pending_undelivered_operation: Optional[Dict[str, Any]] = None
        self.created_at: float = time.time()
        self.updated_at: float = time.time()

    def record_turn(
        self,
        user_message: Optional[str] = None,
        assistant_response: str = "",
        intent: Optional[str] = None,
        target_id: Optional[str] = None,
        action_type: Optional[str] = None,
        user_utterance: Optional[str] = None,
        actions: Optional[List[str]] = None,
        items_mentioned: Optional[List[str]] = None,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        tool_results_summary: Optional[str] = None,
        input_modality: Optional[str] = None,
        screen: Optional[str] = None,
        operation_state: Optional[str] = None,
        response_delivered: bool = True,
        prompt_user_content: Optional[str] = None,
        prompt_layer_c_snapshot: Optional[Dict[str, Any]] = None,
        prompt_layer_c_emitted_keys: Optional[List[str]] = None,
        expected_prev_turn_index: Optional[int] = None,
        enforce_prev_turn_index: bool = False,
        **kwargs
    ) -> DialogueTurn:
        """Appends a completed dialogue turn and shifts window if max size exceeded."""
        msg = (user_utterance or user_message or "").strip()
        act = action_type or (actions[0] if actions else None)
        tgt = target_id or (items_mentioned[0] if items_mentioned else None)
        with self._turns_lock:
            cur_last_idx = self.last_turn_index()
            if enforce_prev_turn_index and cur_last_idx != expected_prev_turn_index:
                # Another concurrent turn committed on this session while in flight;
                # clear delta tracking on this turn so the next turn re-emits full context.
                eff_prompt_user = None
                eff_layer_c_snap = None
                eff_emitted_keys: List[str] = []
            else:
                eff_prompt_user = prompt_user_content
                eff_layer_c_snap = (
                    copy.deepcopy(prompt_layer_c_snapshot)
                    if prompt_layer_c_snapshot is not None
                    else None
                )
                eff_emitted_keys = list(prompt_layer_c_emitted_keys or [])
            next_index = (int(self.dialogue_turns[-1].turn_index) + 1) if self.dialogue_turns else 1
            turn = DialogueTurn(
                turn_index=next_index,
                user_message=msg,
                assistant_response=assistant_response.strip(),
                prompt_user_content=eff_prompt_user,
                prompt_layer_c_snapshot=eff_layer_c_snap,
                prompt_layer_c_emitted_keys=eff_emitted_keys,
                intent=intent,
                target_id=tgt,
                action_type=act,
                tool_calls=list(tool_calls or []),
                tool_results_summary=tool_results_summary,
                input_modality=input_modality,
                screen=screen or self.active_screen,
                operation_state=operation_state,
                response_delivered=bool(response_delivered),
                timestamp=time.time(),
            )
            self.dialogue_turns.append(turn)
            if len(self.dialogue_turns) > self.max_turns:
                self.dialogue_turns = self.dialogue_turns[-self.max_turns:]
        if items_mentioned:
            for itm in items_mentioned:
                self.record_item_discussion(itm)
        if input_modality:
            self.last_input_modality = input_modality
        self.updated_at = time.time()
        return turn

    def last_turn_index(self) -> Optional[int]:
        """Returns the authoritative turn_index of the latest DialogueTurn, or None when empty."""
        return self.dialogue_turns[-1].turn_index if self.dialogue_turns else None

    def find_turn_by_index(self, turn_index: Optional[int]) -> Optional[DialogueTurn]:
        """Finds a DialogueTurn in the active window by its turn_index."""
        if turn_index is None:
            return None
        for dt in reversed(self.dialogue_turns):
            if dt.turn_index == turn_index:
                return dt
        return None

    def record_item_discussion(self, item_id: str):
        """Records an item ID as recently discussed, keeping the 6 most recent unique items."""
        if not item_id:
            return
        if item_id in self.recently_discussed_items:
            self.recently_discussed_items.remove(item_id)
        self.recently_discussed_items.insert(0, item_id)
        if len(self.recently_discussed_items) > 6:
            self.recently_discussed_items = self.recently_discussed_items[:6]
        self.selected_item_id = item_id
        self.updated_at = time.time()

    def set_last_added_item(self, item_id: str):
        """Tracks the last item successfully added to the customer's cart."""
        self.last_added_item_id = item_id
        self.record_item_discussion(item_id)
        self.updated_at = time.time()

    def set_pending_clarification(
        self,
        candidates: List[str],
        prompt: str = "",
        *,
        clarification_data: Optional[Dict[str, Any]] = None,
    ):
        """Sets a pending clarification choice with candidate IDs and structured state."""
        if isinstance(clarification_data, dict):
            payload = dict(clarification_data)
            payload["candidates"] = list(candidates)
            payload.setdefault("prompt", prompt)
            payload["timestamp"] = time.time()
            self.pending_clarification = payload
        else:
            self.pending_clarification = {
                "candidates": candidates,
                "prompt": prompt,
                "timestamp": time.time(),
            }
        self.updated_at = time.time()

    def get_clarification_state(self) -> Optional[Dict[str, Any]]:
        """Returns active structured clarification state when in a multi-option workflow."""
        if isinstance(self.pending_clarification, dict) and self.pending_clarification.get("active"):
            return self.pending_clarification
        return None

    def clear_pending_clarification(self):
        """Clears any active clarification request once resolved."""
        self.pending_clarification = None
        self.updated_at = time.time()

    def set_browse_selection(self, selection_data: Optional[Dict[str, Any]]):
        """Stores isolated filtered product-discovery view without overwriting pending_clarification."""
        if isinstance(selection_data, dict):
            payload = dict(selection_data)
            payload["timestamp"] = time.time()
            self.browse_selection = payload
        else:
            self.browse_selection = None
        self.updated_at = time.time()

    def get_browse_selection(self) -> Optional[Dict[str, Any]]:
        """Returns active filtered browse selection payload when active."""
        if isinstance(self.browse_selection, dict) and self.browse_selection.get("active"):
            return self.browse_selection
        return None

    def clear_browse_selection(self):
        """Clears filtered browse selection without touching pending_clarification."""
        self.browse_selection = None
        self.updated_at = time.time()

    def get_active_display_selection(self) -> Optional[Dict[str, Any]]:
        """Returns active foreground browse selection or active order clarification."""
        return self.get_browse_selection() or self.get_clarification_state()

    def set_last_options_shown(self, options: Optional[List[Dict[str, Any]]]):
        """Tracks items recently presented on screen or recommended."""
        self.last_options_shown = [it for it in (options or []) if isinstance(it, dict)][:30]
        self.updated_at = time.time()

    def get_repeat_count(self, intent: Optional[str], target_id: Optional[str] = None) -> int:
        """Counts how many prior turns in this session already asked about the same intent/target."""
        if not intent:
            return 1
        hits = 0
        for turn in self.dialogue_turns:
            if turn.intent == intent and (not target_id or not turn.target_id or turn.target_id == target_id):
                hits += 1
        return hits + 1

    def reset_session(self):
        """Clears all session-specific dialogue turns, items, and state."""
        self.dialogue_turns.clear()
        self.recently_discussed_items.clear()
        self.selected_item_id = None
        self.last_added_item_id = None
        self.last_action_result = None
        self.pending_clarification = None
        self.browse_selection = None
        self.pending_order_quantity = 1
        self.customer_preferences.clear()
        self.last_options_shown = []
        self.cheapest_item = None
        self.rejected_items = []
        self.pending_checkout = False
        self.checkout_order_confirmed = False
        self.selected_payment_method = None
        self.pending_clear_cart = False
        self.last_order_number = None
        self.conversational_phase = "browsing"
        self.customer_language = "en"
        self.language_preference = "AUTO"
        self.last_input_modality = None
        self.active_screen = "home"
        self.active_category = None
        self.active_section = None
        self.previous_screen = None
        self.previous_category = None
        self.previous_section = None
        self.gemini_interaction_id = None
        self.gemini_interaction_updated_at = None
        self.completed_turn_operations.clear()
        self.pending_undelivered_operation = None
        self.updated_at = time.time()

    def update_screen_context(
        self,
        screen: Optional[str] = None,
        category: Optional[str] = None,
        section: Optional[str] = None
    ):
        """Updates the visible kiosk navigation context while tracking previous page."""
        old_state = (self.active_screen, self.active_category, self.active_section)
        if screen:
            self.active_screen = screen
            if screen in ("home", "categories", "cart", "order_complete"):
                if category is None and screen in ("home", "categories"):
                    self.active_category = None
                if section is None and screen in ("home", "categories", "subcategories"):
                    self.active_section = None
        if category is not None:
            self.active_category = category
        if section is not None:
            self.active_section = section
        new_state = (self.active_screen, self.active_category, self.active_section)
        if new_state != old_state and old_state[0]:
            self.previous_screen, self.previous_category, self.previous_section = old_state
        self.updated_at = time.time()

    def build_history_messages(
        self,
        max_turns: int = 6,
        preserve_prompt_user_content: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Exports completed dialogue turns in chronological alternating user/assistant messages
        for structured `contents[]` (Layer B). Preserves natural assistant turns without
        leaking `[POS Tools: ...]` bracketed signatures that local models may imitate as plain text.
        When preserve_prompt_user_content=True, emits the verbatim prompt_user_content from prior
        turns so KV-cached runtimes preserve exact prefix tokens byte-for-byte.
        """
        with self._turns_lock:
            turns = list(self.dialogue_turns[-max_turns:])
        messages: List[Dict[str, Any]] = []
        for t in turns:
            u_msg = (t.prompt_user_content or "") if preserve_prompt_user_content else ""
            if not u_msg.strip():
                u_msg = (t.user_message or "").strip()
            if not u_msg:
                continue
            messages.append({"role": "user", "content": u_msg})
            tool_note = (t.tool_results_summary or "").strip()
            if not tool_note and t.tool_calls:
                tool_note = "; ".join(
                    f"{tc.get('name')}({tc.get('summary') or ''})".rstrip("()")
                    for tc in t.tool_calls[:4]
                )
            a_msg = (t.assistant_response or "").strip()
            if a_msg:
                combined_assistant = a_msg
            elif tool_note:
                combined_assistant = f"Completed action ({tool_note})."
            else:
                combined_assistant = "Responded to customer."
            messages.append({"role": "assistant", "content": combined_assistant})
        return messages

    def get_retained_layer_c_state(self, max_turns: int = 6) -> Optional[Dict[str, Any]]:
        """
        Returns the subset of Layer C fields whose full JSON values remain visible inside the
        retained `dialogue_turns[-max_turns:]` window, provided the latest turn preserved its
        exact `prompt_user_content`. Prevents delta references to evicted or untracked turns.
        """
        with self._turns_lock:
            turns = list(self.dialogue_turns[-max_turns:])
        if not turns:
            return None
        latest = turns[-1]
        if not latest.prompt_user_content or latest.prompt_layer_c_snapshot is None:
            return None
        full_keys_in_window = set()
        for t in turns:
            if t.prompt_user_content and t.prompt_layer_c_emitted_keys:
                full_keys_in_window.update(t.prompt_layer_c_emitted_keys)
        return {
            key: copy.deepcopy(val)
            for key, val in latest.prompt_layer_c_snapshot.items()
            if key in full_keys_in_window
        }

    def build_history_and_retained_layer_c(
        self,
        *,
        max_turns: int = 6,
        preserve_prompt_user_content: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], Optional[int]]:
        """
        Atomically snapshots Layer B history messages, retained Layer C baseline state, and the
        observed `last_turn_index` under `_turns_lock` so concurrent same-session requests
        cannot interleave mismatched history and delta context.
        """
        with self._turns_lock:
            history = self.build_history_messages(
                max_turns=max_turns,
                preserve_prompt_user_content=preserve_prompt_user_content,
            )
            retained = (
                self.get_retained_layer_c_state(max_turns=max_turns)
                if preserve_prompt_user_content
                else None
            )
            last_idx = self.last_turn_index()
        return history, retained, last_idx

    def format_history_for_prompt(self, max_turns: int = 6) -> str:
        """
        Formats recent turns (including executed tool summaries) into a compact
        conversation transcript for debugging or legacy single-string inspection.
        """
        turns = self.dialogue_turns[-max_turns:]
        if not turns:
            return "No previous dialogue in this session."

        formatted_lines = []
        for t in turns:
            formatted_lines.append(f"Customer: {t.user_message}")
            if t.tool_results_summary:
                formatted_lines.append(f"  [POS Tools]: {t.tool_results_summary}")
            elif t.tool_calls:
                brief = "; ".join(
                    f"{tc.get('name')}({tc.get('summary') or ''})".rstrip("()")
                    for tc in t.tool_calls[:4]
                )
                formatted_lines.append(f"  [POS Tools]: {brief}")
            formatted_lines.append(f"Cashier: {t.assistant_response}")
        return "\n".join(formatted_lines)

    def build_live_context_snapshot(
        self,
        *,
        cart_items: List[Dict[str, Any]],
        cart_count: int,
        cart_total: float,
        ui_context: Optional[Dict[str, Any]] = None,
        repeat_count: int = 1,
    ) -> Dict[str, Any]:
        """
        Builds relevance-filtered Layer C live transactional & UI snapshot for the current turn.
        Never includes static restaurant rules, full catalogue directory, or raw dialogue history.
        """
        focused_id = (ui_context or {}).get("item_id") or (
            self.selected_item_id if self.active_screen == "product" else None
        )
        # Screen-relevance gating: only inject displayed menu items when customer is on an option-list/product screen
        if self.active_screen == "menu_items":
            displayed_items = [
                {
                    "index": idx + 1,
                    "id": it.get("id"),
                    "name": it.get("name"),
                    "price": it.get("price"),
                    **({"available": False} if (it.get("available") is False or it.get("requires_review") is True) else {}),
                }
                for idx, it in enumerate((self.last_options_shown or [])[:25])
                if isinstance(it, dict) and it.get("id")
            ]
        elif self.active_screen == "product" and focused_id:
            focused_match = next(
                (it for it in (self.last_options_shown or []) if isinstance(it, dict) and it.get("id") == focused_id),
                None,
            )
            displayed_items = (
                [{
                    "index": 1,
                    "id": focused_match.get("id"),
                    "name": focused_match.get("name"),
                    "price": focused_match.get("price"),
                    **({"available": False} if (focused_match.get("available") is False or focused_match.get("requires_review") is True) else {}),
                }]
                if focused_match
                else []
            )
        else:
            displayed_items = []

        cart_lines = [
            {
                "id": it.get("id") or it.get("item_id"),
                "name": it.get("name"),
                "quantity": int(it.get("quantity", 1)),
                "unit_price": float(it.get("price", 0)),
                "subtotal": round(float(it.get("price", 0)) * int(it.get("quantity", 1)), 2),
            }
            for it in (cart_items or [])
            if isinstance(it, dict)
        ]

        interaction_state: Dict[str, Any] = {
            "conversational_phase": self.conversational_phase,
            "customer_language": self.customer_language,
            "language_preference": self.language_preference,
        }
        proj_clar = project_clarification_for_llm(
            self.pending_clarification,
            active_screen=self.active_screen,
        )
        if proj_clar is not None:
            interaction_state["pending_clarification"] = proj_clar
        proj_browse = project_clarification_for_llm(
            self.get_browse_selection(),
            active_screen=self.active_screen,
        )
        if proj_browse is not None:
            interaction_state["browse_selection"] = proj_browse
        if self.pending_checkout:
            interaction_state["pending_checkout"] = True
            interaction_state["checkout_order_confirmed"] = bool(self.checkout_order_confirmed)
        if self.selected_payment_method:
            interaction_state["selected_payment_method"] = self.selected_payment_method
        if self.pending_clear_cart:
            interaction_state["pending_clear_cart"] = True
        if self.last_order_number:
            interaction_state["last_order_number"] = self.last_order_number
        if repeat_count > 1:
            interaction_state["repeat_count"] = repeat_count
        if self.last_input_modality and self.last_input_modality != "unknown":
            interaction_state["input_modality"] = self.last_input_modality
        if isinstance(self.pending_undelivered_operation, dict):
            interaction_state["prior_undelivered_operation"] = {
                "status": "completed_before_disconnect",
                "summary": self.pending_undelivered_operation.get("summary"),
                "cart_count": self.pending_undelivered_operation.get("cart_count"),
                "cart_total": self.pending_undelivered_operation.get("cart_total"),
            }

        prefs: Dict[str, Any] = dict(self.customer_preferences)
        if self.rejected_items:
            prefs["rejected_items"] = list(self.rejected_items)

        refs: Dict[str, Any] = {}
        if self.selected_item_id:
            refs["selected_item_id"] = self.selected_item_id
        if self.last_added_item_id:
            refs["last_added_item_id"] = self.last_added_item_id
        if self.recently_discussed_items:
            refs["recently_discussed_items"] = list(self.recently_discussed_items)
        if self.cheapest_item:
            refs["cheapest_item"] = self.cheapest_item

        disp: Dict[str, Any] = {
            "screen": self.active_screen,
            "category_id": self.active_category,
            "section_id": self.active_section,
        }
        if focused_id is not None:
            disp["focused_item_id"] = focused_id
        if displayed_items:
            disp["displayed_items"] = displayed_items

        return {
            "currently_displayed_options": disp,
            "interaction_state": interaction_state,
            "customer_preferences": prefs,
            "conversation_references": refs,
            "cart": {
                "items": cart_lines,
                "cart_count": int(cart_count),
                "cart_total": float(cart_total),
            },
        }

    def to_state_dict(self) -> Dict[str, Any]:
        """Exports structured state dictionary synced with live session memory."""
        return {
            "dialogue_turn": len(self.dialogue_turns),
            "last_intent": self.dialogue_turns[-1].intent if self.dialogue_turns else None,
            "last_mentioned_item": self.selected_item_id or (self.recently_discussed_items[0] if self.recently_discussed_items else None),
            "last_added_item_id": self.last_added_item_id,
            "last_added_items": [self.last_added_item_id] if self.last_added_item_id else [],
            "last_options_shown": list(self.last_options_shown),
            "cheapest_item": self.cheapest_item,
            "pending_clarification": self.pending_clarification.get("candidates") if isinstance(self.pending_clarification, dict) else self.pending_clarification,
            "clarification": self.get_clarification_state(),
            "browse_selection": self.get_browse_selection(),
            "active_clarification_view": self.get_active_display_selection(),
            "pending_order_quantity": self.pending_order_quantity,
            "pending_checkout": self.pending_checkout,
            "checkout_order_confirmed": self.checkout_order_confirmed,
            "selected_payment_method": self.selected_payment_method,
            "last_order_number": self.last_order_number,
            "rejected_items": list(self.rejected_items),
            "customer_preferences": dict(self.customer_preferences),
            "customer_language": self.customer_language,
            "language_preference": self.language_preference,
            "conversational_phase": self.conversational_phase,
            "active_screen": self.active_screen,
            "active_section": self.active_section,
            "active_category": self.active_category,
            "recently_discussed_items": list(self.recently_discussed_items),
        }


class ConversationMemoryManager:
    """Thread-safe manager holding isolated SessionConversationMemory instances."""

    def __init__(self):
        self._memories: Dict[str, SessionConversationMemory] = {}

    def get_memory(self, session_id: str) -> SessionConversationMemory:
        sid = (session_id or "default-kiosk-session").strip()
        if sid not in self._memories:
            self._memories[sid] = SessionConversationMemory(session_id=sid)
        return self._memories[sid]

    def reset_session(self, session_id: str):
        sid = (session_id or "").strip()
        if sid in self._memories:
            del self._memories[sid]


# Global Singleton Manager
memory_manager = ConversationMemoryManager()
