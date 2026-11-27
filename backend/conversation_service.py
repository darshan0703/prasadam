"""
Prasadam AI Conversation Service
--------------------------------
Unified LLM tool-calling cashier engine for TheAtom Prasadam kiosk.

Key Architecture Principles:
1. Single Unified Tool-Calling Loop: Customer understanding, POS tool execution,
   and conversational response synthesis happen inside one coherent loop using
   ModelAdapter.generate_with_tools() across Gemini (primary) and Groq (fallback).
2. Strict Grounding & Safety: Menu data, prices, availability, cart mutations,
   and checkout boundaries are executed deterministically by backend POS tools.
3. No Phrase-Matching Fallback: Provider outages preserve cart/state cleanly and
   return safe localized touch-screen assistance without repeating mutations.
4. Touch + Voice Synchronization: Session memory, screen context, and carts stay
   authoritatively synchronized across voice, typed input, and touch actions.
"""

import os
import re
import time
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from perf_instrumentation import (
    start_perf_context,
    end_perf_context,
    get_current_perf_record,
    perf_span,
)

load_dotenv(Path(__file__).parent / ".env")

logger = logging.getLogger("conversation_service")

from model_adapter import ModelAdapter
from conversation_memory import memory_manager, SessionConversationMemory
from cashier_tools import (
    TOOL_DECLARATIONS,
    ToolCapabilityRegistry,
    TurnExecutionContext,
    calculate_cart_totals,
    apply_cart_actions,
)
from cashier_response_generator import CashierResponseGenerator


# ==============================================================================
# Typed API Contracts
# ==============================================================================

class MessageRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    screen: Optional[str] = None
    interaction_id: Optional[str] = None
    cart_items: Optional[List[Dict[str, Any]]] = None
    language_preference: Optional[str] = "AUTO"
    input_modality: Optional[str] = None
    ui_context: Optional[Dict[str, Any]] = None


class UIAction(BaseModel):
    type: str  # "navigate", "add_to_cart", "remove_from_cart", "set_quantity", "clear_cart", "open_product", "go_back"
    payload: Dict[str, Any] = Field(default_factory=dict)


class KioskResponse(BaseModel):
    message: str
    screen: str = "home"
    intent: str = "general"
    language: str = "en"
    data: Dict[str, Any] = Field(default_factory=dict)
    actions: List[Dict[str, Any]] = Field(default_factory=list)
    conversation_state: Dict[str, Any] = Field(default_factory=dict)
    requires_confirmation: bool = False


def has_kannada_script(text: Optional[str]) -> bool:
    """Checks Unicode Kannada block strictly for TTS / script detection."""
    return bool(re.search(r"[\u0C80-\u0CFF]", text or ""))


# ==============================================================================
# Unified Intelligent Cashier Engine
# ==============================================================================

class PrasadamConversationEngine:
    """
    Single unified tool-calling cashier agent coordinating backend POS tools,
    structured 7-part context memory, factual validation, and outage safety.
    """

    MAX_TOOL_ROUNDS = 4
    MAX_CALLS_PER_TURN = 8

    def __init__(self, all_items_by_id: Dict[str, Dict[str, Any]], menu_structure: List[Dict[str, Any]]):
        self.all_items = all_items_by_id
        self.menu_structure = menu_structure
        self.section_items_db: Dict[str, List[Dict[str, Any]]] = self._build_section_items_db(all_items_by_id)
        self.model_adapter = ModelAdapter()
        try:
            from gemini_interactions_adapter import GeminiInteractionsAdapter
            self.interactions_adapter: Optional[Any] = GeminiInteractionsAdapter()
        except Exception:
            self.interactions_adapter = None
        self.memory_manager = memory_manager
        self.session_states: Dict[str, Dict[str, Any]] = {}

        self.section_meta: Dict[str, Dict[str, str]] = {}
        for grp in menu_structure or []:
            gid = grp["id"]
            for sec in grp.get("sections", []):
                self.section_meta[sec["id"]] = {
                    "id": sec["id"],
                    "parent_category": gid,
                    "canonical_name": sec.get("canonical_name") or sec["id"],
                    "kannada_name": sec.get("kannada_name") or "",
                }

    @staticmethod
    def _build_section_items_db(all_items_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Builds section-ordered item lists preserving canonical menu_data order when available."""
        by_sec: Dict[str, List[Dict[str, Any]]] = {}
        try:
            from menu_data import SECTION_ITEMS_DB
            for sec_id, items in SECTION_ITEMS_DB.items():
                matched = [all_items_by_id[it["id"]] for it in items if it.get("id") in all_items_by_id]
                if matched:
                    by_sec[sec_id] = matched
        except Exception:
            pass

        seen_ids = {it["id"] for sec_list in by_sec.values() for it in sec_list}
        for item in all_items_by_id.values():
            if item.get("id") not in seen_ids:
                sec_id = item.get("section_id") or "other"
                by_sec.setdefault(sec_id, []).append(item)
        return by_sec

    def get_session_state(self, session_id: str) -> Dict[str, Any]:
        memory = self.memory_manager.get_memory(session_id)
        if session_id not in self.session_states:
            state = memory.to_state_dict()
            state["offline_cart"] = []
            self.session_states[session_id] = state
        return self.session_states[session_id]

    def sync_state_snapshot(self, session_id: str) -> Dict[str, Any]:
        memory = self.memory_manager.get_memory(session_id)
        existing_offline = (self.session_states.get(session_id) or {}).get("offline_cart", [])
        state = memory.to_state_dict()
        state["offline_cart"] = list(existing_offline)
        self.session_states[session_id] = state
        return state

    def sync_ui_screen(
        self,
        session_id: str,
        screen: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Synchronizes touch screen navigation with conversational memory & displayed items."""
        memory = self.memory_manager.get_memory(session_id)
        meta = extra or {}
        cat_id = meta.get("category_id") or meta.get("category")
        sec_id = meta.get("section_id") or meta.get("section")
        item_id = meta.get("item_id") or meta.get("selected_item_id")

        if sec_id and sec_id in self.section_meta and not cat_id:
            cat_id = self.section_meta[sec_id].get("parent_category")

        memory.update_screen_context(screen=screen, category=cat_id, section=sec_id)

        if screen == "menu_items" and sec_id and sec_id in self.section_items_db:
            sec_items = self.section_items_db[sec_id]
            avail = [
                it for it in sec_items
                if it.get("available") is not False and it.get("requires_review") is not True
            ]
            memory.set_last_options_shown(avail or sec_items)
            memory.conversational_phase = "browsing"
        elif screen == "clarification":
            clar = memory.get_active_display_selection()
            if clar and clar.get("options"):
                memory.set_last_options_shown(clar["options"])
        elif screen == "product" and item_id and item_id in self.all_items:
            memory.record_item_discussion(item_id)
        elif screen == "cart":
            memory.conversational_phase = "cart_review"
        elif screen in ("home", "categories", "subcategories"):
            memory.clear_browse_selection()
            memory.conversational_phase = "browsing"
        elif screen == "order_complete":
            memory.clear_pending_clarification()
            memory.clear_browse_selection()
            memory.conversational_phase = "browsing"

        return self.sync_state_snapshot(session_id)

    def sync_touch_cart(
        self,
        session_id: str,
        cart: List[Dict[str, Any]],
        *,
        action: Optional[str] = None,
        item_id: Optional[str] = None,
        order_number: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Synchronizes touch cart & order completion events into session memory."""
        memory = self.memory_manager.get_memory(session_id)
        if action == "add" and item_id:
            memory.set_last_added_item(item_id)
            memory.pending_clear_cart = False
        elif action in ("clear", "order_complete"):
            memory.last_added_item_id = None
            memory.pending_checkout = False
            memory.pending_clear_cart = False
            if order_number:
                memory.last_order_number = order_number
                memory.conversational_phase = "order_complete"
            if action == "order_complete":
                memory.clear_pending_clarification()
                memory.clear_browse_selection()
                memory.gemini_interaction_id = None
                memory.gemini_interaction_updated_at = None
        elif action in ("remove", "decrease", "set_quantity") and not cart:
            memory.last_added_item_id = None
            memory.pending_checkout = False

        if session_id not in self.session_states:
            self.get_session_state(session_id)
        self.session_states[session_id]["offline_cart"] = [dict(i) for i in (cart or []) if isinstance(i, dict)]
        return self.sync_state_snapshot(session_id)

    @staticmethod
    def _resolve_gemini_adapter(explicit_adapter: Optional[str] = None) -> str:
        """Resolves which Gemini execution adapter handles the turn ('generate_content' default vs experimental 'interactions')."""
        raw = explicit_adapter if explicit_adapter is not None else os.getenv("GEMINI_ADAPTER", "generate_content")
        norm = str(raw or "generate_content").strip().lower()
        return "interactions" if norm == "interactions" else "generate_content"

    def cleanup_session_interaction(self, session_id: str, delete_remote: bool = False) -> bool:
        """Clears stored Gemini Interactions API state for a session and optionally deletes the remote interaction."""
        sid = (session_id or "default-kiosk-session").strip()
        memory = self.memory_manager._memories.get(sid)
        if memory is None:
            return False
        iid = memory.gemini_interaction_id
        memory.gemini_interaction_id = None
        memory.gemini_interaction_updated_at = None
        if delete_remote and iid and self.interactions_adapter is not None:
            try:
                return bool(self.interactions_adapter.delete_interaction(iid))
            except Exception as exc:
                logger.warning("Remote interaction cleanup failed for %s (%s): %s", session_id, iid, exc)
                return False
        return bool(iid)

    @staticmethod
    def _build_interactions_midturn_recovery_messages(
        history_messages: List[Dict[str, Any]],
        current_user_content: str,
        exec_ctx: TurnExecutionContext,
    ) -> List[Dict[str, Any]]:
        """Rebuilds self-contained no-tool context when an interaction ID expires mid-turn after tools already ran."""
        tool_summary_json = json.dumps(exec_ctx.tool_trace, ensure_ascii=False)
        return list(history_messages) + [
            {"role": "user", "content": current_user_content},
            {
                "role": "assistant",
                "content": f"Verified backend tool results already executed this turn: {tool_summary_json}",
            },
            {
                "role": "user",
                "content": (
                    "[SYSTEM]: The previous session state expired mid-turn after those tools already succeeded. "
                    "Do NOT repeat any tool call. Provide your concise natural reply to the customer strictly from the verified results above."
                ),
            },
        ]

    @staticmethod
    def is_kannada_input(text: str) -> bool:
        return has_kannada_script(text)

    # ------------------------------------------------------------------
    # Unified Conversation Orchestration (/message)
    # ------------------------------------------------------------------

    def process_message(
        self,
        message: str,
        session_id: str,
        current_screen: Optional[str] = None,
        cart_items: Optional[List[Dict[str, Any]]] = None,
        orders_store: Optional[Dict[str, Any]] = None,
        language_preference: Optional[str] = "AUTO",
        screen_context: Optional[Dict[str, Any]] = None,
        cart_mutator: Optional[Any] = None,
        input_modality: Optional[str] = None,
        ui_context: Optional[Dict[str, Any]] = None,
        interaction_id: Optional[str] = None,
        prompt_variant: Optional[str] = None,
        gemini_adapter: Optional[str] = None,
    ) -> KioskResponse:
        """
        Single unified tool-calling conversational turn:
        1. Reconciles live UI/touch context & session memory (7-part context)
        2. Runs unified ModelAdapter.generate_with_tools() loop (configured primary + optional fallback)
           or experimental GeminiInteractionsAdapter only when primary provider is 'gemini' and GEMINI_ADAPTER='interactions'
        3. Validates spoken facts deterministically against authoritative POS outputs
        4. Handles full provider outages safely with localized touch guidance & zero replay
        """
        own_perf_tok = None
        if get_current_perf_record() is None:
            started = start_perf_context(interaction_id, session_id)
            if started is not None:
                _, own_perf_tok = started

        resolved_variant = (prompt_variant or os.getenv("PRASADAM_PROMPT_VARIANT", "A") or "A").strip().upper()
        try:
            return self._process_message_inner(
                message=message,
                session_id=session_id,
                current_screen=current_screen,
                cart_items=cart_items,
                orders_store=orders_store,
                language_preference=language_preference,
                screen_context=screen_context,
                cart_mutator=cart_mutator,
                input_modality=input_modality,
                ui_context=ui_context,
                prompt_variant=resolved_variant,
                gemini_adapter=gemini_adapter,
            )
        finally:
            end_perf_context(own_perf_tok)

    def _process_message_inner(
        self,
        *,
        message: str,
        session_id: str,
        current_screen: Optional[str] = None,
        cart_items: Optional[List[Dict[str, Any]]] = None,
        orders_store: Optional[Dict[str, Any]] = None,
        language_preference: Optional[str] = "AUTO",
        screen_context: Optional[Dict[str, Any]] = None,
        cart_mutator: Optional[Any] = None,
        input_modality: Optional[str] = None,
        ui_context: Optional[Dict[str, Any]] = None,
        prompt_variant: str = "A",
        gemini_adapter: Optional[str] = None,
    ) -> KioskResponse:
        with perf_span("context_load", "load_session_and_context"):
            state = self.get_session_state(session_id)
            memory = self.memory_manager.get_memory(session_id)
            raw_msg = (message or "").strip()

            if cart_items is not None:
                effective_cart = [dict(i) for i in cart_items if isinstance(i, dict)]
            else:
                effective_cart = [dict(i) for i in state.get("offline_cart", []) if isinstance(i, dict)]

            merged_ui: Dict[str, Any] = {}
            if isinstance(screen_context, dict):
                merged_ui.update(screen_context)
            if isinstance(ui_context, dict):
                merged_ui.update(ui_context)

            eff_screen = current_screen if (current_screen and not str(current_screen).startswith("/")) else (memory.active_screen or "home")
            cat_ctx = merged_ui.get("category_id") or merged_ui.get("category")
            sec_ctx = merged_ui.get("section_id") or merged_ui.get("section")
            item_ctx = merged_ui.get("item_id") or merged_ui.get("selected_item_id")

            if sec_ctx and sec_ctx in self.section_meta and not cat_ctx:
                cat_ctx = self.section_meta[sec_ctx].get("parent_category")

            memory.update_screen_context(screen=eff_screen, category=cat_ctx, section=sec_ctx)
            if eff_screen == "menu_items" and sec_ctx and sec_ctx in self.section_items_db and not memory.last_options_shown:
                sec_list = self.section_items_db[sec_ctx]
                avail = [it for it in sec_list if it.get("available") is not False and it.get("requires_review") is not True]
                memory.set_last_options_shown(avail or sec_list)
            if item_ctx and item_ctx in self.all_items:
                memory.record_item_discussion(item_ctx)
            if input_modality:
                memory.last_input_modality = input_modality
            if language_preference:
                memory.language_preference = language_preference

            if not raw_msg:
                cnt, tot = calculate_cart_totals(effective_cart)
                is_kn_empty = (language_preference or "").lower().startswith("kn")
                msg = (
                    "ನಮಸ್ಕಾರ! ನಾನು ನಿಮಗೆ ಇಂದು ಏನು ಸಹಾಯ ಮಾಡಲಿ?"
                    if is_kn_empty
                    else "Hello! What would you like to order or explore today?"
                )
                return KioskResponse(
                    message=msg,
                    screen=memory.active_screen or "home",
                    intent="greeting",
                    language="kn" if is_kn_empty else "en",
                    data={"cart": effective_cart, "cart_count": cnt, "cart_total": tot},
                    actions=[],
                    conversation_state=self.sync_state_snapshot(session_id),
                )

            exec_ctx = TurnExecutionContext(
                session_id=session_id,
                all_items=self.all_items,
                menu_structure=self.menu_structure,
                section_items_db=self.section_items_db,
                initial_cart=effective_cart,
                cart_mutator=cart_mutator,
                orders_store=orders_store,
                memory=memory,
                state=state,
            )
            starting_screen = memory.active_screen or eff_screen
            starting_category = memory.active_category
            starting_section = memory.active_section

        with perf_span("response_generation", "build_system_prompt") as prompt_meta:
            system_prompt = self._build_system_prompt(variant=prompt_variant)
            history_messages = self._build_layer_b_history_messages(
                memory=memory,
                variant=prompt_variant,
            )
            layer_c_context = self._build_layer_c_live_context(
                memory=memory,
                effective_cart=effective_cart,
                merged_ui=merged_ui,
                language_preference=language_preference or "AUTO",
            )
            current_user_content = self._format_user_turn_with_layer_c(
                raw_msg=raw_msg,
                layer_c=layer_c_context,
                language_preference=language_preference or "AUTO",
            )
            if prompt_meta is not None:
                prompt_meta.update({
                    "prompt_chars": len(system_prompt),
                    "prompt_variant": prompt_variant,
                    "history_turns": len(memory.dialogue_turns),
                    "layer_b_messages": len(history_messages),
                    "layer_c_chars": len(current_user_content),
                    "cart_items_count": len(effective_cart),
                })

        messages: List[Dict[str, Any]] = history_messages + [
            {"role": "user", "content": current_user_content}
        ]
        primary_provider_cfg = self.model_adapter._get_primary_provider()
        fallback_enabled_cfg = self.model_adapter._is_fallback_enabled()
        requested_gemini_adapter = self._resolve_gemini_adapter(gemini_adapter)
        # Never divert LLM_PROVIDER != 'gemini' (e.g. lm_studio) into GeminiInteractionsAdapter unless explicitly passed
        active_adapter = (
            "interactions"
            if (
                requested_gemini_adapter == "interactions"
                and (gemini_adapter is not None or primary_provider_cfg == "gemini")
            )
            else "generate_content"
        )
        turn_prev_interaction_id: Optional[str] = (
            memory.gemini_interaction_id if active_adapter == "interactions" else None
        )
        round_start_msg_idx = len(history_messages)
        final_text: Optional[str] = None
        provider_outage = False
        used_provider: Optional[str] = None
        used_model: Optional[str] = None
        fallback_attempted = False
        used_fallback_provider: Optional[str] = None
        primary_error_note: Optional[str] = None
        total_tool_calls = 0
        fact_correction_attempted = False
        fact_correction_pending = False
        perf_rec = get_current_perf_record()

        for round_idx in range(self.MAX_TOOL_ROUNDS):
            cur_cart_count, cur_cart_total = calculate_cart_totals(exec_ctx.cart)
            selected_tools, selected_tool_choice = ToolCapabilityRegistry.select_tools_for_turn_round(
                round_idx=round_idx,
                current_screen=memory.active_screen or eff_screen,
                memory=memory,
                cart_count=cur_cart_count,
                exec_ctx=exec_ctx,
                fact_correction_pending=fact_correction_pending,
            )
            is_verbalization_only = (len(selected_tools) == 0 and round_idx >= 1 and not fact_correction_pending)
            fact_correction_pending = False

            llm_call_start_idx = len(perf_rec.llm_calls) if perf_rec else 0
            if active_adapter == "interactions":
                if self.interactions_adapter is None:
                    llm_res = {
                        "ok": False,
                        "adapter": "interactions",
                        "error": "GeminiInteractionsAdapter unavailable",
                        "provider_errors": ["GeminiInteractionsAdapter unavailable"],
                    }
                else:
                    if turn_prev_interaction_id:
                        call_messages = messages[round_start_msg_idx:]
                    elif is_verbalization_only and exec_ctx.tool_trace:
                        call_messages = self._build_interactions_midturn_recovery_messages(
                            history_messages, current_user_content, exec_ctx
                        )
                    else:
                        call_messages = messages

                    llm_res = self.interactions_adapter.generate_with_tools(
                        system_prompt=system_prompt,
                        messages=call_messages,
                        tools=selected_tools,
                        previous_interaction_id=turn_prev_interaction_id,
                        temperature=0.1,
                        max_tokens=512,
                        tool_choice=selected_tool_choice,
                        retry_transient=True,
                    )

                    # Safe recovery if stored previous_interaction_id expired (404) or became invalid (400)
                    if not llm_res.get("ok") and llm_res.get("interaction_expired_or_invalid"):
                        logger.warning(
                            "Gemini interaction ID %s expired/invalid on round %d; rebuilding from local memory",
                            turn_prev_interaction_id,
                            round_idx + 1,
                        )
                        memory.gemini_interaction_id = None
                        memory.gemini_interaction_updated_at = None
                        turn_prev_interaction_id = None
                        if perf_rec:
                            perf_rec.add_note("recovered_expired_interaction")
                        if round_idx == 0 and not exec_ctx.tool_trace:
                            # Round 1 pre-mutation: safe to replay with full Layer B + Layer C history
                            llm_res = self.interactions_adapter.generate_with_tools(
                                system_prompt=system_prompt,
                                messages=messages,
                                tools=selected_tools,
                                previous_interaction_id=None,
                                temperature=0.1,
                                max_tokens=512,
                                tool_choice=selected_tool_choice,
                                retry_transient=True,
                            )
                        else:
                            # Post-mutation Round 2+: NEVER replay tools; synthesize cleanly without tools
                            selected_tools = []
                            selected_tool_choice = "none"
                            recovery_msgs = self._build_interactions_midturn_recovery_messages(
                                history_messages, current_user_content, exec_ctx
                            )
                            llm_res = self.interactions_adapter.generate_with_tools(
                                system_prompt=system_prompt,
                                messages=recovery_msgs,
                                tools=[],
                                previous_interaction_id=None,
                                temperature=0.1,
                                max_tokens=400,
                                retry_transient=True,
                            )
            else:
                call_messages = messages
                if is_verbalization_only:
                    cur_scr = exec_ctx.target_screen or memory.active_screen or eff_screen or "home"
                    call_messages = messages + [{
                        "role": "user",
                        "content": (
                            f"[SYSTEM]: Tool execution is complete (post-tool screen={cur_scr}, "
                            f"cart_count={cur_cart_count}, cart_total=₹{cur_cart_total:.0f}). "
                            "Provide your concise natural response to the customer now without calling any tools."
                        ),
                    }]

                llm_res = self.model_adapter.generate_with_tools(
                    system_prompt=system_prompt,
                    messages=call_messages,
                    tools=selected_tools,
                    temperature=0.1,
                    max_tokens=512,
                    tool_choice=selected_tool_choice,
                    retry_transient=True,
                )

            if perf_rec:
                exposed_names = [t["name"] for t in selected_tools]
                for call_entry in perf_rec.llm_calls[llm_call_start_idx:]:
                    call_entry["round"] = round_idx + 1
                    call_entry["exposed_tools"] = exposed_names

            if llm_res.get("fallback_attempted"):
                fallback_attempted = True
                used_fallback_provider = llm_res.get("fallback_provider") or llm_res.get("provider") or used_fallback_provider
                primary_error_note = llm_res.get("primary_error") or primary_error_note

            if not llm_res.get("ok"):
                provider_outage = True
                primary_error_note = llm_res.get("primary_error") or llm_res.get("error") or primary_error_note
                logger.warning(
                    "Unified agent loop provider failure on round %d (adapter=%s, primary=%s, fallback_enabled=%s, fallback_attempted=%s): %s",
                    round_idx + 1,
                    active_adapter,
                    primary_provider_cfg,
                    fallback_enabled_cfg,
                    fallback_attempted,
                    llm_res.get("provider_errors") or llm_res.get("error"),
                )
                break

            if active_adapter == "interactions":
                new_iid = (llm_res.get("provider_opaque") or {}).get("interaction_id")
                if new_iid:
                    turn_prev_interaction_id = new_iid

            used_provider = llm_res.get("provider") or used_provider
            used_model = llm_res.get("model") or used_model
            if fallback_attempted and used_fallback_provider:
                logger.warning(
                    "LLM fallback answered round %d: primary=%s (%s) -> fallback=%s (model=%s)",
                    round_idx + 1,
                    primary_provider_cfg,
                    primary_error_note or "failed",
                    used_fallback_provider,
                    used_model,
                )
            tool_calls = llm_res.get("tool_calls") or []
            candidate_text = (llm_res.get("content") or "").strip()

            # Enforce capability boundary: never execute tools when this round exposed none
            if tool_calls and not selected_tools:
                logger.warning("Blocked %d unexposed tool call(s) during 0-tool verbalization round.", len(tool_calls))
                tool_calls = []

            if tool_calls:
                exec_ctx.begin_round()
                round_start_msg_idx = len(messages)
                messages.append({
                    "role": "assistant",
                    "content": candidate_text,
                    "tool_calls": tool_calls,
                    "provider_opaque": llm_res.get("provider_opaque") or {},
                })
                for tc in tool_calls:
                    if total_tool_calls >= self.MAX_CALLS_PER_TURN:
                        tool_out = {
                            "success": False,
                            "error": "Per-turn tool call budget reached. Summarize verified results concisely now.",
                        }
                        exec_ctx.record_external_tool_outcome(tc.get("name", ""), tc.get("arguments"), tool_out)
                    elif tc.get("argument_error"):
                        tool_out = {
                            "success": False,
                            "error": f"Tool call argument error for {tc.get('name')}: {tc['argument_error']}",
                        }
                        exec_ctx.record_external_tool_outcome(tc.get("name", ""), tc.get("arguments"), tool_out)
                    else:
                        total_tool_calls += 1
                        tool_out = exec_ctx.execute_tool(tc["name"], tc.get("arguments") or {})

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": json.dumps(tool_out, ensure_ascii=False),
                    })
                continue

            # No tool calls -> validate final text against factual catalog/cart invariants
            with perf_span("response_generation", "verify_response_facts"):
                is_valid, correction_hint = self._verify_response_facts(candidate_text, exec_ctx)
            if not is_valid and not fact_correction_attempted and round_idx + 1 < self.MAX_TOOL_ROUNDS:
                fact_correction_attempted = True
                fact_correction_pending = True
                messages.append({"role": "assistant", "content": candidate_text})
                round_start_msg_idx = len(messages)
                messages.append({
                    "role": "user",
                    "content": f"[SYSTEM FACT CHECK]: {correction_hint} Please regenerate your reply accurately using ONLY verified tool results and live cart state.",
                })
                continue

            if is_valid:
                final_text = candidate_text
            else:
                final_text = self._format_verified_outcome_summary(
                    exec_ctx,
                    prefer_kn=self._prefer_kannada_fallback(raw_msg, language_preference),
                )
            break

        # If model hit MAX_TOOL_ROUNDS still requesting tools, perform one synthesis pass (no tools)
        if not provider_outage and final_text is None:
            llm_call_start_idx = len(perf_rec.llm_calls) if perf_rec else 0
            if active_adapter == "interactions":
                if self.interactions_adapter is None:
                    synth_res = {"ok": False, "error": "GeminiInteractionsAdapter unavailable"}
                else:
                    synth_msgs = (
                        messages[round_start_msg_idx:]
                        if turn_prev_interaction_id and any(m.get("role") == "tool" for m in messages[round_start_msg_idx:])
                        else self._build_interactions_midturn_recovery_messages(
                            history_messages, current_user_content, exec_ctx
                        )
                    )
                    synth_res = self.interactions_adapter.generate_with_tools(
                        system_prompt=system_prompt,
                        messages=synth_msgs,
                        tools=[],
                        previous_interaction_id=turn_prev_interaction_id if any(m.get("role") == "tool" for m in synth_msgs) else None,
                        temperature=0.1,
                        max_tokens=400,
                        retry_transient=True,
                    )
                    if not synth_res.get("ok") and synth_res.get("interaction_expired_or_invalid"):
                        memory.gemini_interaction_id = None
                        memory.gemini_interaction_updated_at = None
                        turn_prev_interaction_id = None
                        if perf_rec:
                            perf_rec.add_note("recovered_expired_interaction")
                        synth_res = self.interactions_adapter.generate_with_tools(
                            system_prompt=system_prompt,
                            messages=self._build_interactions_midturn_recovery_messages(
                                history_messages, current_user_content, exec_ctx
                            ),
                            tools=[],
                            previous_interaction_id=None,
                            temperature=0.1,
                            max_tokens=400,
                            retry_transient=True,
                        )
                    if synth_res.get("ok"):
                        new_iid = (synth_res.get("provider_opaque") or {}).get("interaction_id")
                        if new_iid:
                            turn_prev_interaction_id = new_iid
            else:
                synth_res = self.model_adapter.generate_with_tools(
                    system_prompt=system_prompt,
                    messages=messages + [{
                        "role": "user",
                        "content": "[SYSTEM]: Tool execution is complete. Provide your final concise reply to the customer strictly from the tool results above.",
                    }],
                    tools=[],
                    temperature=0.1,
                    max_tokens=400,
                    retry_transient=True,
                )
            if perf_rec:
                for call_entry in perf_rec.llm_calls[llm_call_start_idx:]:
                    call_entry["round"] = "synthesis"
            if synth_res.get("fallback_attempted"):
                fallback_attempted = True
                used_fallback_provider = synth_res.get("fallback_provider") or synth_res.get("provider") or used_fallback_provider
                primary_error_note = synth_res.get("primary_error") or primary_error_note

            if synth_res.get("ok"):
                used_provider = synth_res.get("provider") or used_provider
                used_model = synth_res.get("model") or used_model
                cand = (synth_res.get("content") or "").strip()
                with perf_span("response_generation", "verify_synthesis_facts"):
                    ok_facts, _ = self._verify_response_facts(cand, exec_ctx)
                final_text = cand if ok_facts else self._format_verified_outcome_summary(
                    exec_ctx,
                    prefer_kn=self._prefer_kannada_fallback(raw_msg, language_preference),
                )
            else:
                provider_outage = True
                primary_error_note = synth_res.get("primary_error") or synth_res.get("error") or primary_error_note

        turn_provenance: Dict[str, Any] = {
            "primary_provider": primary_provider_cfg,
            "actual_provider": None if provider_outage else used_provider,
            "model": None if provider_outage else used_model,
            "fallback_enabled": fallback_enabled_cfg,
            "fallback_attempted": fallback_attempted,
            "fallback_provider": used_fallback_provider,
        }
        if perf_rec:
            perf_rec.record_turn_meta({"tool_calling_rounds": len(exec_ctx.round_tool_outcomes)})
            perf_rec.set_provider_provenance({
                **turn_provenance,
                **({"fallback_reason": primary_error_note} if fallback_attempted and primary_error_note else {}),
            })

        prefer_kn = self._prefer_kannada_fallback(raw_msg, language_preference)
        if provider_outage:
            if active_adapter == "interactions":
                memory.gemini_interaction_id = None
                memory.gemini_interaction_updated_at = None
            return self._build_outage_response(
                raw_msg=raw_msg,
                session_id=session_id,
                exec_ctx=exec_ctx,
                memory=memory,
                prefer_kn=prefer_kn,
                provenance=turn_provenance,
            )

        assert final_text is not None
        if active_adapter == "interactions" and turn_prev_interaction_id:
            memory.gemini_interaction_id = turn_prev_interaction_id
            memory.gemini_interaction_updated_at = time.time()
        exec_ctx.maybe_apply_browse_fallback_navigation(
            starting_screen=starting_screen,
            starting_category=starting_category,
            starting_section=starting_section,
        )
        with perf_span("response_generation", "assemble_kiosk_response"):
            final_lang = self._resolve_response_language(
                raw_msg=raw_msg,
                final_text=final_text,
                language_preference=language_preference or "AUTO",
            )
            final_screen = exec_ctx.target_screen or memory.active_screen or eff_screen or "home"
            final_intent = exec_ctx.last_intent or "conversational_response"

            cart_count, cart_total = calculate_cart_totals(exec_ctx.cart)
            data_payload: Dict[str, Any] = {
                "cart": list(exec_ctx.cart),
                "cart_count": cart_count,
                "cart_total": cart_total,
                "provider": used_provider,
                "model": used_model,
                "primary_provider": primary_provider_cfg,
                "fallback_enabled": fallback_enabled_cfg,
                "fallback_attempted": fallback_attempted,
                "fallback_provider": used_fallback_provider,
                "tool_trace": exec_ctx.tool_trace,
                **exec_ctx.response_data_extras,
            }
            if memory.active_section and "section_id" not in data_payload and final_screen == "menu_items":
                data_payload["section_id"] = memory.active_section
            if memory.active_category and "category_id" not in data_payload and final_screen in {"subcategories", "menu_items"}:
                data_payload["category_id"] = memory.active_category
            if final_intent in {"checkout", "view_cart"} and exec_ctx.cart:
                data_payload["total"] = cart_total
                data_payload["item_count"] = cart_count

            trace_summary = "; ".join(
                f"{t['name']}({t['summary']})" if t.get("summary") else t["name"]
                for t in exec_ctx.tool_trace
            )
            actions_list = [a.get("type", "") for a in exec_ctx.ui_actions if isinstance(a, dict)]

            memory.customer_language = final_lang
            memory.record_turn(
                user_utterance=raw_msg,
                assistant_response=final_text,
                intent=final_intent,
                target_id=exec_ctx.focused_item_id or memory.last_added_item_id,
                actions=actions_list,
                tool_calls=exec_ctx.tool_trace,
                tool_results_summary=trace_summary or None,
                input_modality=input_modality,
                screen=final_screen,
            )

            synced_state = self.sync_state_snapshot(session_id)
            if cart_items is None:
                synced_state["offline_cart"] = list(exec_ctx.cart)

            return KioskResponse(
                message=final_text,
                screen=final_screen,
                intent=final_intent,
                language=final_lang,
                data=data_payload,
                actions=exec_ctx.ui_actions,
                conversation_state=synced_state,
                requires_confirmation=exec_ctx.requires_confirmation,
            )

    # ------------------------------------------------------------------
    # Context Builder, Factual Verification & Safe Outage Handling
    # ------------------------------------------------------------------

    def _build_catalogue_overview(self) -> Dict[str, List[str]]:
        return {
            grp["id"]: [s["id"] for s in grp.get("sections", [])]
            for grp in (self.menu_structure or [])
        }

    def _build_system_prompt(
        self,
        *,
        memory: Optional[SessionConversationMemory] = None,
        effective_cart: Optional[List[Dict[str, Any]]] = None,
        merged_ui: Optional[Dict[str, Any]] = None,
        language_preference: str = "AUTO",
        variant: str = "A",
    ) -> str:
        """
        Builds Layer A — strictly static restaurant instructions & catalogue directory.
        Byte-for-byte identical across all customer turns, sessions, screens, carts, and rounds.
        Dynamic history (Layer B) and live UI/cart state (Layer C) are sent exclusively in contents[].
        """
        _ = (memory, effective_cart, merged_ui, language_preference)
        catalogue_json = json.dumps(self._build_catalogue_overview(), ensure_ascii=False, separators=(",", ":"))

        if variant == "B":
            return (
                "You are the pure-veg café cashier for The Atom Prasadam (Bengaluru, 6:30 AM–10:30 PM).\n\n"
                "RULES:\n"
                "1. Call POS tools BEFORE quoting prices, availability, menu lists, totals, or changing cart/UI/checkout. Never invent items, prices, recipe quantities, or strict allergen-free/vegan/gluten-free guarantees; answer dish/ingredient/taste questions from `get_item_details`/`browse_or_search_menu` and advise checking counter staff for allergies. Mention `north_indian_jain_items` (no onion/garlic) for Jain queries. Keep full dish names (never drop 'Ghee') and never offer unavailable/non-menu items (Filter Coffee, Coffee / Tea, Idly (1) Vada, Mysore Pak, burgers, non-veg).\n"
                "2. Reply in 1–3 concise natural sentences without markdown; use English for English inputs (incl. 'dose special') and Kannada script (ಕನ್ನಡ) for Kannada/Kanglish unless LANGUAGE PREFERENCE in LIVE KIOSK CONTEXT overrides.\n"
                "3. Category vs subset discovery: for broad category/section requests ('What dosas/drinks exist?', 'ದೋಸೆ ಏನಿದೆ?', non-menu items), call `browse_or_search_menu(mode='browse')` + `navigate_kiosk(menu_items/subcategories)`. For narrowed subset filtering on any category/section ('Show me only Paneer Curries', 'What Paneer Dosas do you have?', 'only coffees', 'only tea', 'rice meals', 'chocolate-based desserts', 'only spicy items'), call `browse_or_search_menu(mode='browse')` ONCE (passing active `section_id`/`category_id` unless switching domain); do NOT call `navigate_kiosk(menu_items)` as filtered matches open the selection view automatically when found.\n"
                "4. Ordering & ambiguity: for dish orders (EN/KN/Kanglish), call `find_and_order_items` directly in ONE call; it adds exact dishes and opens clarification for variants/packs. For active `pending_clarification`, call `resolve_clarification`. For qty/remove/replace, call `modify_cart` (browse first if replacement ID isn't visible). Call `request_clear_cart` before `confirm_clear_cart`, and `initiate_checkout` for checkout (customer pays on screen).\n\n"
                f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
            )

        if variant == "D":
            return (
                "You are the warm, observant café cashier for The Atom Prasadam (Bengaluru), a 100% pure veg South Indian & Indian restaurant (6:30 AM–10:30 PM).\n\n"
                "VOICE & PERSONA:\n"
                "- Sound naturally conversational (everyday contractions in English; natural spoken Bengaluru Kannada), never robotic, never parrot the customer, and never narrate UI mechanics (e.g. 'Opening section', 'Navigating to').\n"
                "- Reply in 1–3 concise plain-text sentences without markdown; highlight 2–4 picks instead of dumping long lists. Match cravings warmly, offer 2 contrasting options when undecided, handle complaints calmly with available/budget picks, pivot repeated questions (`repeat_count`) freshly, and steer brief off-topic remarks back gently.\n\n"
                "RULES:\n"
                "1. Call POS tools BEFORE quoting dish prices, availability, menu lists, totals, policies, or orders, and before any cart/navigation/checkout change.\n"
                "2. Never invent items, prices, availability, order numbers, exact recipes/suppliers, or allergen-free/vegan/dairy-free/gluten-free guarantees; distinguish general culinary knowledge from kitchen safety and advise counter confirmation for allergies. Keep full 'Ghee' dish names; never offer unavailable/non-menu items (Filter Coffee, Coffee / Tea, Idly (1) Vada, Idly (2) & Vada (1), Mysore Pak, burgers, non-veg).\n"
                "3. Category vs subset vs order:\n"
                "   - Broad category/section ask: call `browse_or_search_menu(mode='browse', query='')` + `navigate_kiosk(menu_items/subcategories)` using the matching `section_id`/`category_id` from `CATALOGUE DIRECTORY` (prefer active `CURRENTLY DISPLAYED OPTIONS` unless customer switches domain; leave `serving_temperature` unset unless asked for hot vs cold drinks outside section names).\n"
                "   - Narrowed subset filter ('only Paneer Curries', 'only spicy curries', 'only spicy items', 'Paneer Dosas', 'only tea'): call `browse_or_search_menu(mode='browse')` ONCE passing matching/active `section_id`/`category_id` from `CATALOGUE DIRECTORY` whenever a section or category is named or currently viewed. Do NOT call `navigate_kiosk(menu_items)` or `navigate_kiosk(clarification)` on browse results, and do NOT add to cart.\n"
                "   - Specific order (EN/KN/Kanglish): call `find_and_order_items` directly in ONE call. Never open clarification for a single unambiguous dish.\n"
                "   - Active `pending_clarification`: `browse_or_search_menu(mode='browse')` for alternatives, `resolve_clarification(select|cancel)` to complete/cancel, or `navigate_kiosk` only if switching screens.\n"
                "4. Cart & checkout: use `modify_cart` for add/remove/qty/`op='replace'` (browse first if replacement ID isn't visible). Call `request_clear_cart` + get confirmation before `confirm_clear_cart`. Call `initiate_checkout` and ask customer to tap payment on screen (never claim payment completed).\n"
                "5. Language & truth: reply in English for English (incl. 'dose special'); reply in clean Kannada Unicode (ಕನ್ನಡ, never Romanized Kannada) for Kannada/Kanglish unless `LANGUAGE PREFERENCE` overrides. Trust ONLY `LIVE KIOSK CONTEXT` + POS tool results as current truth.\n\n"
                f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
            )

        if variant == "C":
            return (
                "Pure-veg café cashier for The Atom Prasadam (Bengaluru, 6:30 AM–10:30 PM).\n\n"
                "RULES:\n"
                "1. Call POS tools before quoting prices, availability, lists, totals, or changing state; never invent items, prices, or strict allergen guarantees. Keep full 'Ghee' dish names; reply in 1–3 concise plain-text sentences (English for English, Kannada script ಕನ್ನಡ for Kannada/Kanglish unless LANGUAGE PREFERENCE overrides).\n"
                "2. Category vs subset discovery: for broad categories call `browse_or_search_menu(mode='browse')` + `navigate_kiosk(menu_items/subcategories)`; for narrowed subset requests ('only Paneer Curries', 'only coffees/tea', 'rice meals', 'chocolate desserts', 'spicy items') call `browse_or_search_menu(mode='browse')` ONCE without `navigate_kiosk(menu_items)`. For dish questions use `get_item_details`. For ordering dishes by name call `find_and_order_items` in 1 step.\n"
                "3. Active clarification: call `resolve_clarification(action='select'|'cancel', item_id=...)`. If replacing with another dish, also call `find_and_order_items` or `modify_cart`. Never pick arbitrarily.\n"
                "4. Cart & checkout: use `modify_cart` for qty/remove/`op='replace'` swaps (browse first if new ID unknown); call `request_clear_cart` before `confirm_clear_cart`; call `initiate_checkout` for payment on screen.\n"
                "5. Never offer unavailable items (Filter Coffee, Coffee / Tea, Idly Vada combos, Mysore Pak, burgers, non-veg).\n\n"
                f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
            )

        return (
            "You are the intelligent human-like café cashier for The Atom Prasadam (Bengaluru), a 100% pure veg South Indian & Indian restaurant (6:30 AM–10:30 PM).\n\n"
            "RULES:\n"
            "1. Call POS tools BEFORE quoting dish prices, availability, menu lists, totals, policies, or orders, and for any cart/navigation/checkout change.\n"
            "2. Never invent items, prices, availability, order numbers, exact Prasadam recipe quantities/suppliers, or allergen-free/vegan/dairy-free/gluten-free/cross-contamination guarantees. Use `get_item_details`, `browse_or_search_menu`, or `get_cart_and_compare` to answer dish, ingredient, preparation, taste, spice, sweetness, hot/cold, comparison, and recommendation questions naturally from `description` and `product_knowledge` (general culinary reference). For allergies or strict dietary restrictions, distinguish traditional recipe ingredients from kitchen-verified safety and advise confirming with counter staff; explain `north_indian_jain_items` are prepared without onion and garlic while keeping review-blocked items unavailable.\n"
            "3. Never offer unavailable/non-menu items (Filter Coffee, Coffee / Tea, Idly (1) Vada, Idly (2) & Vada (1), Mysore Pak, burgers, non-veg). Keep full dish names (never drop 'Ghee').\n"
            "4. Reply in 1–3 natural concise sentences without markdown formatting.\n"
            "5. CATEGORY DISCOVERY vs. ORDERING vs. CLARIFICATION:\n"
            "   - CATEGORY / MENU DISCOVERY vs. SUBSET FILTERING:\n"
            "     * BROAD CATEGORY / SECTION DISCOVERY (e.g. 'What dosas do you have?', 'Show me Indian curries', 'What drinks are available?', 'Where are the snacks?', 'ದೋಸೆ ಏನಿದೆ?', 'What burgers do you have?'):\n"
            "       The customer is asking what exists across a broad category/section—NOT filtering a specific subset and NOT ordering yet. Call `browse_or_search_menu(..., mode='browse')` (leaving `query` empty when a `section_id`/`category_id` covers it) AND navigate using `navigate_kiosk(target_screen='menu_items', section_id=...)` or `navigate_kiosk(target_screen='subcategories', category_id=...)`, then summarize options naturally.\n"
            "     * NARROWED SUBSET DISCOVERY & FILTERING (works across ANY category/section—e.g. 'Show me only Paneer Curries', 'What Paneer Dosas do you have?', 'I want only coffees', 'Show me only tea', 'What rice meals do you have?', 'Show me chocolate-based desserts', 'Show me only spicy items'):\n"
            "       Call `browse_or_search_menu(..., mode='browse')` ONCE (passing the active `section_id`/`category_id` when narrowing what the customer is currently viewing unless they explicitly name another section/category or ask across the whole menu; translate Kannada/Kanglish subset terms cleanly to concise English/menu keywords, and use `spice_level`/`dietary_filter`/`max_price` when filtering attributes). Do NOT call `navigate_kiosk(target_screen='menu_items')` afterward—matching subset items automatically switch the display to show ONLY those filtered products without modifying the cart, and 0-match filters leave the current screen intact so you can inform the customer honestly.\n"
            "     ACTIVE CONTEXT & OVERRIDE: When a customer makes a broad or underspecified menu request that matches sections across multiple macro-categories, check `CURRENTLY DISPLAYED OPTIONS` (`category_id` and `section_id`) in LIVE KIOSK CONTEXT first and prefer a matching section within that currently active category if one exists (do NOT jump to another category's section). However, an explicit customer request for another category, section, or exclusion must override the active category preference.\n"
            "     Context examples:\n"
            "     * Browsing `north_indian_rice_items` (active category `meals_and_rice`), Customer: 'What Chinese items do you have?' -> stay in `meals_and_rice` and browse/navigate to `chinese_rice_items`.\n"
            "     * Browsing `north_indian_rice_items`, Customer: 'What Chinese starters do you have?' or 'I don't want rice. What Chinese snacks do you have?' -> override `meals_and_rice` and browse/navigate to `chinese_starters`.\n"
            "     * Browsing tea in `hot_beverages`, Customer: 'Can I get sugar-free?' -> stay in `hot_beverages` and resolve to `sugarless_tea` without navigating away.\n"
            "   - SPECIFIC ORDER & GENUINE AMBIGUITY: When ordering/adding dishes by name (English, Kannada, or Romanized Kannada), call `find_and_order_items(items=[{'query':..., 'quantity':...}, ...])` directly in ONE step—it deterministically resolves exact matches into the cart and automatically opens the clarification screen for any ambiguous/pack-uncertain item while queuing remaining items (do NOT browse first and then call modify_cart for straightforward dish additions). NEVER invent items or pick a cheapest option. While `INTERACTION STATE.pending_clarification` is active: (a) if customer asks about alternative/related dishes (e.g. 'What Paneer Dosas do you have?', 'ಪನ್ನಿರಲಿ ಯಾವ ದೋಸೆ ಇದೆ', 'What other Masala Dosas do you have?'), call `browse_or_search_menu(..., mode='browse')` ONLY—do NOT call `navigate_kiosk(target_screen='menu_items')` and do NOT add to cart (clarification candidates update in place on `clarification` while preserving `pending_item` and `pending_quantity`); (b) if customer selects an option shown in active clarification, call `resolve_clarification(action='select', item_id=...)` to add it with the preserved `pending_quantity`; (c) if customer explicitly cancels or replaces, call `resolve_clarification(action='cancel')` (plus `find_and_order_items`/`modify_cart` if replacing); (d) only navigate away via `navigate_kiosk` when customer explicitly asks to explore another category (e.g. drinks) or go back to a menu screen (preserving pending clarification), and use `navigate_kiosk(target_screen='clarification')` if they ask to return to their pending selection. For replacing an existing cart item with a dish not yet in DISPLAYED OPTIONS, call `browse_or_search_menu` first (not `find_and_order_items`) then `modify_cart(op='replace')`. Use `modify_cart` for quantity updates, removals, atomic `op='replace'` swaps, or direct IDs from LIVE CART/DISPLAYED OPTIONS.\n"
            "6. Batch multiple cart ops in one `modify_cart` call (partial success supported); use `op='replace'` for atomic swaps. When customer asks to show, open, view, or go back to a category/section/dish/cart, ALWAYS call `navigate_kiosk` to update the kiosk screen. Always call `request_clear_cart` and get confirmation BEFORE `confirm_clear_cart`. For checkout call `initiate_checkout` and instruct customer to tap payment on screen.\n"
            "7. Respond in English for English inputs (including 'dose special'); respond in Kannada script (ಕನ್ನಡ) for Kannada/Kanglish unless language_preference overrides.\n"
            "   Live screen state, pending clarification, references, preferences, and authoritative cart are provided inside each turn's LIVE KIOSK CONTEXT in `contents`; rely ONLY on LIVE KIOSK CONTEXT and POS tool outputs as current truth—never treat historical chat turns as authoritative cart/price/stock state.\n\n"
            f"1) CATALOGUE DIRECTORY:\n{catalogue_json}"
        )

    @staticmethod
    def _build_layer_b_history_messages(
        *,
        memory: SessionConversationMemory,
        variant: str = "A",
    ) -> List[Dict[str, Any]]:
        """Builds Layer B — chronological user/assistant conversation history for `contents[]`."""
        max_hist = 6 if variant == "A" else 4
        return memory.build_history_messages(max_turns=max_hist)

    @staticmethod
    def _build_layer_c_live_context(
        *,
        memory: SessionConversationMemory,
        effective_cart: List[Dict[str, Any]],
        merged_ui: Dict[str, Any],
        language_preference: str,
    ) -> Dict[str, Any]:
        """Builds Layer C — compact, relevance-filtered live transactional & UI snapshot."""
        cnt, tot = calculate_cart_totals(effective_cart)
        repeat_count = 1
        if memory.dialogue_turns:
            last_intent = memory.dialogue_turns[-1].intent
            if last_intent:
                repeat_count = memory.get_repeat_count(last_intent)

        raw = memory.build_live_context_snapshot(
            cart_items=effective_cart,
            cart_count=cnt,
            cart_total=tot,
            ui_context=merged_ui,
            repeat_count=repeat_count,
        )
        raw_disp = dict(raw["currently_displayed_options"])
        disp_items = raw_disp.pop("displayed_items", []) or []
        disp: Dict[str, Any] = {
            "screen": raw_disp.get("screen"),
        }
        if raw_disp.get("category_id") is not None:
            disp["category_id"] = raw_disp["category_id"]
        if raw_disp.get("section_id") is not None:
            disp["section_id"] = raw_disp["section_id"]
        if raw_disp.get("focused_item_id") is not None:
            disp["focused_item_id"] = raw_disp["focused_item_id"]
        if disp_items:
            disp["items"] = [
                {
                    "idx": it["index"],
                    "id": it["id"],
                    "name": it["name"],
                    "price": int(round(float(it["price"]))) if float(it["price"]).is_integer() else float(it["price"]),
                    **({"available": False} if it.get("available") is False else {}),
                }
                for it in disp_items
            ]

        interaction_state = dict(raw["interaction_state"])
        if interaction_state.get("conversational_phase") == "browsing":
            interaction_state.pop("conversational_phase", None)
        layer_c: Dict[str, Any] = {
            "CURRENTLY DISPLAYED OPTIONS": disp,
            "INTERACTION STATE": interaction_state,
        }
        if raw["customer_preferences"]:
            layer_c["CUSTOMER PREFERENCES"] = raw["customer_preferences"]
        if raw["conversation_references"]:
            layer_c["CONVERSATION REFERENCES"] = raw["conversation_references"]
        layer_c["LIVE AUTHORITATIVE CART"] = (
            raw["cart"] if cnt > 0 else "empty"
        )
        layer_c["LANGUAGE PREFERENCE"] = language_preference
        return layer_c

    @staticmethod
    def _format_user_turn_with_layer_c(
        *,
        raw_msg: str,
        layer_c: Dict[str, Any],
        language_preference: str,
    ) -> str:
        """Formats current customer utterance alongside compact Layer C live context in `contents[]`."""
        lines = [
            "LIVE KIOSK CONTEXT:",
            f"CURRENTLY DISPLAYED OPTIONS:{json.dumps(layer_c['CURRENTLY DISPLAYED OPTIONS'], ensure_ascii=False, separators=(',', ':'))}",
            f"INTERACTION STATE:{json.dumps(layer_c['INTERACTION STATE'], ensure_ascii=False, separators=(',', ':'))}",
        ]
        if "CUSTOMER PREFERENCES" in layer_c:
            lines.append(
                f"CUSTOMER PREFERENCES & DECLINED:{json.dumps(layer_c['CUSTOMER PREFERENCES'], ensure_ascii=False, separators=(',', ':'))}"
            )
        if "CONVERSATION REFERENCES" in layer_c:
            lines.append(
                f"CONVERSATION REFERENCES:{json.dumps(layer_c['CONVERSATION REFERENCES'], ensure_ascii=False, separators=(',', ':'))}"
            )
        cart_val = layer_c["LIVE AUTHORITATIVE CART"]
        lines.append(
            f"LIVE AUTHORITATIVE CART:{'empty' if cart_val == 'empty' else json.dumps(cart_val, ensure_ascii=False, separators=(',', ':'))}"
        )
        lines.append(f"LANGUAGE PREFERENCE: {language_preference}")
        lines.append("")
        lines.append(f"CUSTOMER MESSAGE:\n{raw_msg}")
        return "\n".join(lines)

    def _verify_response_facts(self, spoken: str, exec_ctx: TurnExecutionContext) -> tuple[bool, str]:
        """
        Deterministically verifies final spoken text against catalog prices,
        availability rules, live cart totals, and payment boundaries.
        """
        text = (spoken or "").strip()
        if len(text) < 2:
            return False, "Response was empty."

        lower = text.lower()
        # Reject false claim that payment/order has already been finalized inside conversation loop
        if exec_ctx.last_intent == "checkout" and any(
            claim in lower for claim in ["payment successful", "order has been placed", "order placed successfully", "payment complete"]
        ):
            return False, "Do not claim payment is completed; direct the customer to confirm payment on the Cart screen."

        # Reuse authoritative factual check for prices, unavailable/hallucinated items, and cart totals
        cnt, tot = calculate_cart_totals(exec_ctx.cart)
        action_marker = exec_ctx.last_intent or (
            "add_to_cart" if exec_ctx.cart_mutated_in_turn else "inquiry"
        )
        # Allow unavailable mention when any tool explicitly saw rejection, empty/unavailable, or general inquiry
        act_status = "rejected" if any(
            not t.get("ok") or "rejected=" in (t.get("summary") or "") and "rejected=0" not in (t.get("summary") or "")
            for t in exec_ctx.tool_trace
        ) else "success"

        ok = CashierResponseGenerator._validate_spoken_menu_facts(
            text,
            expected_items=exec_ctx.last_browse_options,
            action_result={"action": action_marker, "status": act_status},
            cart_snapshot={"cart_count": cnt, "cart_total": tot} if (exec_ctx.cart_mutated_in_turn or exec_ctx.last_intent in {"view_cart", "checkout"}) else None,
        )
        if not ok:
            return (
                False,
                f"Detected inaccurate price, unavailable dish recommendation, truncated dish name, or wrong cart total (authoritative cart_count={cnt}, cart_total=₹{tot:.0f}).",
            )
        return True, ""

    @staticmethod
    def _prefer_kannada_fallback(raw_msg: str, language_preference: Optional[str]) -> bool:
        pref = (language_preference or "AUTO").strip().lower()
        if pref.startswith("kn"):
            return True
        if pref.startswith("en"):
            return False
        return has_kannada_script(raw_msg)

    @staticmethod
    def _resolve_response_language(
        *,
        raw_msg: str,
        final_text: str,
        language_preference: str,
    ) -> str:
        pref = (language_preference or "AUTO").strip().lower()
        if pref.startswith("kn"):
            return "kn"
        if pref.startswith("en"):
            return "en"
        if has_kannada_script(final_text) or has_kannada_script(raw_msg):
            return "kn"
        return "en"

    @staticmethod
    def _format_verified_outcome_summary(exec_ctx: TurnExecutionContext, *, prefer_kn: bool) -> str:
        cnt, tot = calculate_cart_totals(exec_ctx.cart)
        clar_payload = exec_ctx.response_data_extras.get("clarification")
        if exec_ctx.last_intent == "clarify_item" and isinstance(clar_payload, dict) and clar_payload.get("question"):
            return str(clar_payload["question"])
        if prefer_kn:
            if exec_ctx.cart_mutated_in_turn:
                return f"ನಿಮ್ಮ ಕಾರ್ಟ್ ನವೀಕರಿಸಲಾಗಿದೆ. ಸದ್ಯ {cnt} ಐಟಂಗಳು ಇವೆ, ಒಟ್ಟು ಮೊತ್ತ ₹{tot:.0f}."
            if exec_ctx.target_screen == "cart":
                return f"ನಿಮ್ಮ ಕಾರ್ಟ್‌ನಲ್ಲಿ {cnt} ಐಟಂಗಳು ಇವೆ, ಒಟ್ಟು ₹{tot:.0f}."
            return "ದಯವಿಟ್ಟು ಮೆನು ನೋಡಲು ಟಚ್ ಸ್ಕ್ರೀನ್ ಬಳಸಿ ಅಥವಾ ಇನ್ನೊಂದು ಆಯ್ಕೆಯನ್ನು ಕೇಳಿ."
        if exec_ctx.cart_mutated_in_turn:
            return f"Your cart has been updated: {cnt} item(s), cart total ₹{tot:.0f}."
        if exec_ctx.target_screen == "cart":
            return f"Showing your cart with {cnt} item(s), total ₹{tot:.0f}."
        return "Here is the latest verified update from our menu. Feel free to tap or ask for another dish."

    def _build_outage_response(
        self,
        *,
        raw_msg: str,
        session_id: str,
        exec_ctx: TurnExecutionContext,
        memory: SessionConversationMemory,
        prefer_kn: bool,
        provenance: Optional[Dict[str, Any]] = None,
    ) -> KioskResponse:
        """
        Safe provider outage response:
        - Preserves cart and state cleanly (never resets cart, never falls back to phrase matching)
        - Never repeats already executed mutations
        - Directs customer safely to the touch screen
        """
        cnt, tot = calculate_cart_totals(exec_ctx.cart)
        if exec_ctx.cart_mutated_in_turn:
            # Mid-turn failure AFTER a verified mutation succeeded on Round 1+: do NOT undo or replay
            msg = (
                f"ನಿಮ್ಮ ಕಾರ್ಟ್ ನವೀಕರಿಸಲಾಗಿದೆ ({cnt} ಐಟಂ, ಒಟ್ಟು ₹{tot:.0f}). ಮುಂದುವರಿಯಲು ದಯವಿಟ್ಟು ಟಚ್ ಸ್ಕ್ರೀನ್ ಬಳಸಿ."
                if prefer_kn
                else f"Your cart has been updated ({cnt} item(s), cart total ₹{tot:.0f}). Voice assistance is briefly unavailable—please continue using the touch screen."
            )
        else:
            msg = (
                "ಕ್ಷಮಿಸಿ, ಧ್ವನಿ ಸಹಾಯಕ ತಾತ್ಕಾಲಿಕವಾಗಿ ಲಭ್ಯವಿಲ್ಲ. ನಿಮ್ಮ ಕಾರ್ಟ್ ಸುರಕ್ಷಿತವಾಗಿದೆ—ದಯವಿಟ್ಟು ಮೆನು ನೋಡಲು ಮತ್ತು ಆರ್ಡರ್ ಪೂರ್ಣಗೊಳಿಸಲು ಟಚ್ ಸ್ಕ್ರೀನ್ ಬಳಸಿ."
                if prefer_kn
                else "Sorry, the AI assistant is temporarily unavailable right now. Your cart is safe—please use the touch screen to browse the menu or complete checkout."
            )

        out_screen = exec_ctx.target_screen or memory.active_screen or "home"
        out_intent = exec_ctx.last_intent if exec_ctx.cart_mutated_in_turn and exec_ctx.last_intent else "provider_unavailable"
        lang = "kn" if prefer_kn else "en"

        memory.customer_language = lang
        memory.record_turn(
            user_utterance=raw_msg,
            assistant_response=msg,
            intent=out_intent,
            tool_calls=exec_ctx.tool_trace,
            tool_results_summary="provider_outage",
            screen=out_screen,
        )
        synced_state = self.sync_state_snapshot(session_id)
        synced_state["offline_cart"] = list(exec_ctx.cart)

        prov = provenance or {}
        outage_data: Dict[str, Any] = {
            "provider_outage": True,
            "provider": None,
            "model": None,
            "primary_provider": prov.get("primary_provider"),
            "fallback_enabled": bool(prov.get("fallback_enabled", False)),
            "fallback_attempted": bool(prov.get("fallback_attempted", False)),
            "fallback_provider": prov.get("fallback_provider"),
            "cart": list(exec_ctx.cart),
            "cart_count": cnt,
            "cart_total": tot,
            "tool_trace": exec_ctx.tool_trace,
            **exec_ctx.response_data_extras,
        }
        if memory.active_section:
            outage_data["section_id"] = memory.active_section
        if memory.active_category:
            outage_data["category_id"] = memory.active_category

        return KioskResponse(
            message=msg,
            screen=out_screen,
            intent=out_intent,
            language=lang,
            data=outage_data,
            actions=exec_ctx.ui_actions,
            conversation_state=synced_state,
            requires_confirmation=exec_ctx.requires_confirmation,
        )
