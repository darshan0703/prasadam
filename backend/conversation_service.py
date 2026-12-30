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
import threading
from pathlib import Path
from typing import Callable, Dict, Any, List, Optional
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
from ai_prompts import (
    build_deterministic_cart_confirmation_prefix,
    build_deterministic_unfulfilled_note,
    build_fast_post_tool_reply,
    build_system_prompt,
    format_verified_outcome_summary,
)
from cart_engine import calculate_cart_totals
from conversation_memory import memory_manager, SessionConversationMemory
from cashier_tools import (
    TOOL_DECLARATIONS,
    ToolCapabilityRegistry,
    TurnExecutionContext,
)
from cashier_response_generator import CashierResponseGenerator
import copy
import uuid
from datetime import datetime, timezone
from menu_data import build_catalogue_metadata, build_section_items_index
from text_utils import has_kannada_script, split_speech_clauses
from interaction_archive import interaction_archive
from partial_transcript_gate import partial_transcript_gate


# ==============================================================================
# Typed API Contracts
# ==============================================================================

class TurnCancelledError(Exception):
    """Raised internally when a streaming turn is aborted by client barge-in or disconnect."""


class InterruptedAssistantContext(BaseModel):
    spoken_text: str = ""
    full_text: Optional[str] = None


class MessageRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    screen: Optional[str] = None
    interaction_id: Optional[str] = None
    cart_items: Optional[List[Dict[str, Any]]] = None
    language_preference: Optional[str] = "AUTO"
    detected_language: Optional[str] = None
    stt_metadata: Optional[Dict[str, Any]] = None
    input_modality: Optional[str] = None
    ui_context: Optional[Dict[str, Any]] = None
    idempotency_key: Optional[str] = None
    interrupted_assistant_context: Optional[InterruptedAssistantContext] = None


class KioskResponse(BaseModel):
    message: str
    screen: str = "home"
    intent: str = "general"
    language: str = "en"
    data: Dict[str, Any] = Field(default_factory=dict)
    actions: List[Dict[str, Any]] = Field(default_factory=list)
    conversation_state: Dict[str, Any] = Field(default_factory=dict)
    requires_confirmation: bool = False


# ==============================================================================
# Unified Intelligent Cashier Engine
# ==============================================================================

def _compact_product_knowledge_for_llm(
    pk: Dict[str, Any],
    *,
    has_ingredient_query: bool = False,
) -> Dict[str, Any]:
    """
    Produces a compact LLM-facing view of `product_knowledge` while leaving the
    authoritative tool output, backend verification, and archive intact.
    Drops duplicate `evidence_by_ingredient` and `raw_ingredients` provenance trees.
    """
    slim: Dict[str, Any] = {}
    for key in (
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
    ):
        if key in pk and pk[key] is not None:
            slim[key] = pk[key]
    si = pk.get("structured_ingredients")
    if has_ingredient_query and isinstance(si, dict):
        slim["structured_ingredients"] = {
            k: si[k]
            for k in (
                "kitchen_verified",
                "absence_guarantee",
                "allergen_safe_guarantee",
                "core_ingredients",
                "optional_or_variable_ingredients",
                "explicitly_absent_ingredients",
            )
            if k in si and si[k] is not None
        }
    return slim


def _compact_tool_result_for_llm(
    tc_name: str,
    tc_args: Optional[Dict[str, Any]],
    tool_out: Any,
) -> Any:
    """
    Shrinks oversized product-knowledge payloads strictly for the LLM message view
    without mutating authoritative `tool_out`, `exec_ctx`, or archived evidence.
    """
    if not isinstance(tool_out, dict):
        return tool_out
    if "items" in tool_out and isinstance(tool_out["items"], list):
        if tool_out.get("browse_selection") or tool_out.get("clarification"):
            return {k: v for k, v in tool_out.items() if k != "items"}
        if len(tool_out["items"]) > 6:
            out_b = dict(tool_out)
            out_b["items"] = [
                {k: it.get(k) for k in ("id", "name", "price") if it.get(k) is not None}
                for it in tool_out["items"][:6]
                if isinstance(it, dict)
            ]
            out_b["items_truncated_for_llm"] = True
            return out_b
        return tool_out

    has_ing_q = bool(isinstance(tc_args, dict) and tc_args.get("ingredient_query"))
    if tc_name == "get_item_details" and isinstance(tool_out.get("item"), dict):
        item_orig = tool_out["item"]
        pk_orig = item_orig.get("product_knowledge")
        if isinstance(pk_orig, dict) and "structured_ingredients" in pk_orig:
            slim_item = dict(item_orig)
            slim_item["product_knowledge"] = _compact_product_knowledge_for_llm(
                pk_orig, has_ingredient_query=has_ing_q
            )
            return {**tool_out, "item": slim_item}
    if tc_name == "get_cart_and_compare" and isinstance(tool_out.get("compared_items"), list):
        changed = False
        slim_compared = []
        for ci in tool_out["compared_items"]:
            if isinstance(ci, dict) and isinstance(ci.get("product_knowledge"), dict) and "structured_ingredients" in ci["product_knowledge"]:
                changed = True
                slim_ci = dict(ci)
                slim_ci["product_knowledge"] = _compact_product_knowledge_for_llm(
                    ci["product_knowledge"], has_ingredient_query=has_ing_q
                )
                slim_compared.append(slim_ci)
            else:
                slim_compared.append(ci)
        if changed:
            return {**tool_out, "compared_items": slim_compared}
    return tool_out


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
        self._ledger_lock = threading.RLock()
        self._inflight_turn_events: Dict[tuple[str, str], threading.Event] = {}

        self.section_meta, _, _ = build_catalogue_metadata(menu_structure)

    @staticmethod
    def _build_section_items_db(all_items_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """Builds section-ordered item lists preserving canonical menu_data order when available."""
        return build_section_items_index(all_items_by_id)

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
        detected_language: Optional[str] = None,
        stt_metadata: Optional[Dict[str, Any]] = None,
        screen_context: Optional[Dict[str, Any]] = None,
        cart_mutator: Optional[Any] = None,
        input_modality: Optional[str] = None,
        ui_context: Optional[Dict[str, Any]] = None,
        interaction_id: Optional[str] = None,
        prompt_variant: Optional[str] = None,
        gemini_adapter: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        interrupted_assistant_context: Optional[Dict[str, Any]] = None,
    ) -> KioskResponse:
        """
        Single unified tool-calling conversational turn:
        1. Reconciles live UI/touch context & session memory (7-part context)
        2. Runs unified ModelAdapter.generate_with_tools() loop (configured primary + optional fallback)
           or experimental GeminiInteractionsAdapter only when primary provider is 'gemini' and GEMINI_ADAPTER='interactions'
        3. Validates spoken facts deterministically against authoritative POS outputs
        4. Handles full provider outages safely with localized touch guidance & zero replay
        """
        return self.process_message_stream(
            message=message,
            session_id=session_id,
            current_screen=current_screen,
            cart_items=cart_items,
            orders_store=orders_store,
            language_preference=language_preference,
            detected_language=detected_language,
            stt_metadata=stt_metadata,
            screen_context=screen_context,
            cart_mutator=cart_mutator,
            input_modality=input_modality,
            ui_context=ui_context,
            interaction_id=interaction_id,
            prompt_variant=prompt_variant,
            gemini_adapter=gemini_adapter,
            emit_event=None,
            cancel_check=None,
            idempotency_key=idempotency_key,
            interrupted_assistant_context=interrupted_assistant_context,
        )

    def process_message_stream(
        self,
        message: str,
        session_id: str,
        current_screen: Optional[str] = None,
        cart_items: Optional[List[Dict[str, Any]]] = None,
        orders_store: Optional[Dict[str, Any]] = None,
        language_preference: Optional[str] = "AUTO",
        detected_language: Optional[str] = None,
        stt_metadata: Optional[Dict[str, Any]] = None,
        screen_context: Optional[Dict[str, Any]] = None,
        cart_mutator: Optional[Any] = None,
        input_modality: Optional[str] = None,
        ui_context: Optional[Dict[str, Any]] = None,
        interaction_id: Optional[str] = None,
        prompt_variant: Optional[str] = None,
        gemini_adapter: Optional[str] = None,
        emit_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        idempotency_key: Optional[str] = None,
        interrupted_assistant_context: Optional[Dict[str, Any]] = None,
    ) -> KioskResponse:
        """Streaming turn wrapper emitting verified POS state & safe TTS clauses incrementally."""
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
                detected_language=detected_language,
                stt_metadata=stt_metadata,
                screen_context=screen_context,
                cart_mutator=cart_mutator,
                input_modality=input_modality,
                ui_context=ui_context,
                prompt_variant=resolved_variant,
                gemini_adapter=gemini_adapter,
                emit_event=emit_event,
                cancel_check=cancel_check,
                interaction_id=interaction_id,
                idempotency_key=idempotency_key,
                interrupted_assistant_context=interrupted_assistant_context,
            )
        finally:
            end_perf_context(own_perf_tok)

    @staticmethod
    def _reconcile_interrupted_assistant_turn(
        memory: SessionConversationMemory,
        interrupted_ctx: Optional[Dict[str, Any]],
    ) -> None:
        """Trims the latest assistant dialogue turn to only what the customer actually heard before barge-in."""
        if not isinstance(interrupted_ctx, dict) or not memory.dialogue_turns:
            return
        spoken = str(interrupted_ctx.get("spoken_text") or "").strip()
        last_turn = memory.dialogue_turns[-1]
        last_turn.assistant_response = f"{spoken} [interrupted]" if spoken else "[interrupted before speaking]"
        memory.updated_at = time.time()

    def classify_barge_in_utterance(
        self,
        *,
        transcript: str,
        assistant_spoken_text: str = "",
        timeout: float = 1.5,
    ) -> Dict[str, Any]:
        """
        Uses the configured LLM (no hardcoded keyword/regex dictionaries) to distinguish
        passive mid-playback backchannels from genuine floor-taking interruptions.
        """
        clean = (transcript or "").strip()
        if not clean:
            return {"decision": "BACKCHANNEL", "reason": "empty_transcript"}
        prompt = (
            "You are judging turn-taking during an English voice café assistant reply.\n"
            f'Assistant was saying: "{(assistant_spoken_text or "")[:180]}"\n'
            f'While the assistant was speaking, the customer briefly uttered: "{clean[:120]}"\n'
            "Classify as BACKCHANNEL if the customer only gave a passive acknowledgement/filler "
            "(letting the assistant finish speaking without ordering, correcting, stopping, or changing topic), "
            "or INTERRUPT if the customer is taking the turn, asking to stop/wait/cancel, correcting, or making a request.\n"
            "Reply with ONLY ONE WORD: BACKCHANNEL or INTERRUPT."
        )
        res = self.model_adapter.generate_with_tools(
            system_prompt="Reply strictly with BACKCHANNEL or INTERRUPT.",
            messages=[{"role": "user", "content": prompt}],
            tools=[],
            timeout=timeout,
            lm_studio_timeout=timeout,
            temperature=0.0,
            max_tokens=8,
            tool_choice="none",
            retry_transient=False,
            record_backoff=False,
        )
        raw = str(res.get("content") or "").strip().upper()
        if res.get("ok") and "BACKCHANNEL" in raw and "INTERRUPT" not in raw:
            return {"decision": "BACKCHANNEL", "model": res.get("model"), "provider": res.get("provider")}
        return {"decision": "INTERRUPT", "model": res.get("model"), "provider": res.get("provider")}

    def classify_endpoint_completeness(
        self,
        *,
        transcript: str,
        timeout: float = 0.8,
    ) -> Dict[str, Any]:
        """
        Uses the configured LLM to determine whether a paused utterance looks semantically complete
        or clearly cut off mid-thought waiting for continuation.
        """
        clean = (transcript or "").strip()
        if not clean:
            return {"status": "COMPLETE", "reason": "empty"}
        prompt = (
            "A voice customer at an English café ordering kiosk paused briefly.\n"
            f'Transcript so far: "{clean[:220]}"\n'
            "Reply COMPLETE if this sounds like a finished request/question/answer/command, "
            "or INCOMPLETE if it clearly cuts off mid-clause (for example ending on a trailing conjunction, preposition, filler, or unfinished item).\n"
            "Reply with ONLY ONE WORD: COMPLETE or INCOMPLETE."
        )
        res = self.model_adapter.generate_with_tools(
            system_prompt="Reply strictly with COMPLETE or INCOMPLETE.",
            messages=[{"role": "user", "content": prompt}],
            tools=[],
            timeout=timeout,
            lm_studio_timeout=timeout,
            temperature=0.0,
            max_tokens=8,
            tool_choice="none",
            retry_transient=False,
            record_backoff=False,
        )
        raw = str(res.get("content") or "").strip().upper()
        if res.get("ok") and "INCOMPLETE" in raw:
            return {"status": "INCOMPLETE", "model": res.get("model"), "provider": res.get("provider")}
        return {"status": "COMPLETE", "model": res.get("model"), "provider": res.get("provider")}

    def _process_message_inner(
        self,
        *,
        message: str,
        session_id: str,
        current_screen: Optional[str] = None,
        cart_items: Optional[List[Dict[str, Any]]] = None,
        orders_store: Optional[Dict[str, Any]] = None,
        language_preference: Optional[str] = "AUTO",
        detected_language: Optional[str] = None,
        stt_metadata: Optional[Dict[str, Any]] = None,
        screen_context: Optional[Dict[str, Any]] = None,
        cart_mutator: Optional[Any] = None,
        input_modality: Optional[str] = None,
        ui_context: Optional[Dict[str, Any]] = None,
        prompt_variant: str = "A",
        gemini_adapter: Optional[str] = None,
        emit_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        interaction_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        interrupted_assistant_context: Optional[Dict[str, Any]] = None,
    ) -> KioskResponse:
        with perf_span("context_load", "load_session_and_context"):
            state = self.get_session_state(session_id)
            memory = self.memory_manager.get_memory(session_id)
            raw_msg = (message or "").strip()

            if cart_items is not None:
                effective_cart = [dict(i) for i in cart_items if isinstance(i, dict)]
            else:
                effective_cart = [dict(i) for i in state.get("offline_cart", []) if isinstance(i, dict)]

        turn_key = (idempotency_key or interaction_id or "").strip() or None
        norm_utterance = " ".join(raw_msg.lower().split())
        my_inflight_ev: Optional[threading.Event] = None

        def _cleanup_inflight() -> None:
            if turn_key and my_inflight_ev is not None:
                with self._ledger_lock:
                    cur = self._inflight_turn_events.get((session_id, turn_key))
                    if cur is my_inflight_ev:
                        self._inflight_turn_events.pop((session_id, turn_key), None)
                    my_inflight_ev.set()

        if raw_msg:
            existing_record: Optional[Dict[str, Any]] = None
            recovery_record: Optional[Dict[str, Any]] = None
            while True:
                wait_ev: Optional[threading.Event] = None
                with self._ledger_lock:
                    if turn_key:
                        rec = memory.completed_turn_operations.get(turn_key)
                        if isinstance(rec, dict) and rec.get("state") == "completed":
                            existing_record = rec
                            break
                        if isinstance(rec, dict) and rec.get("state") == "cancelled":
                            memory.completed_turn_operations.pop(turn_key, None)
                        wait_ev = self._inflight_turn_events.get((session_id, turn_key))
                        if wait_ev is None:
                            pending = memory.pending_undelivered_operation
                            if isinstance(pending, dict):
                                age_s = time.time() - float(pending.get("updated_at") or 0.0)
                                if age_s > 300.0:
                                    memory.pending_undelivered_operation = None
                                elif (
                                    pending.get("normalized_utterance")
                                    and pending.get("normalized_utterance") == norm_utterance
                                ):
                                    recovery_record = pending
                                    memory.pending_undelivered_operation = None
                                    break
                            my_inflight_ev = threading.Event()
                            self._inflight_turn_events[(session_id, turn_key)] = my_inflight_ev
                            break
                    else:
                        pending = memory.pending_undelivered_operation
                        if isinstance(pending, dict):
                            age_s = time.time() - float(pending.get("updated_at") or 0.0)
                            if age_s > 300.0:
                                memory.pending_undelivered_operation = None
                            elif (
                                pending.get("normalized_utterance")
                                and pending.get("normalized_utterance") == norm_utterance
                            ):
                                recovery_record = pending
                                memory.pending_undelivered_operation = None
                        break
                if wait_ev is not None:
                    if cancel_check is not None:
                        while not wait_ev.wait(timeout=0.05):
                            if cancel_check():
                                raise TurnCancelledError("Turn cancelled while awaiting in-flight idempotent operation.")
                    else:
                        wait_ev.wait(timeout=30.0)

            if existing_record is not None:
                live_cart = self._resolve_live_cart(
                    session_id=session_id,
                    state=state,
                    cart_items=cart_items,
                    cart_mutator=cart_mutator,
                )
                return self._build_response_from_operation_record(
                    session_id=session_id,
                    memory=memory,
                    state=state,
                    record=existing_record,
                    live_cart=live_cart,
                    cart_items_is_none=(cart_items is None),
                    language_preference=language_preference or "AUTO",
                    emit_event=emit_event,
                    raw_msg=raw_msg,
                    input_modality=input_modality,
                    turn_key=turn_key,
                    is_recovery=bool(existing_record.get("was_interrupted")),
                    same_turn_replay=True,
                )

            if recovery_record is not None:
                live_cart = self._resolve_live_cart(
                    session_id=session_id,
                    state=state,
                    cart_items=cart_items,
                    cart_mutator=cart_mutator,
                )
                resp = self._build_response_from_operation_record(
                    session_id=session_id,
                    memory=memory,
                    state=state,
                    record=recovery_record,
                    live_cart=live_cart,
                    cart_items_is_none=(cart_items is None),
                    language_preference=language_preference or "AUTO",
                    emit_event=emit_event,
                    raw_msg=raw_msg,
                    input_modality=input_modality,
                    turn_key=turn_key,
                    is_recovery=True,
                    same_turn_replay=False,
                )
                if turn_key:
                    self._store_completed_turn_operation(
                        memory=memory,
                        turn_key=turn_key,
                        record={
                            **recovery_record,
                            "turn_key": turn_key,
                            "state": "completed",
                            "response_delivered": (emit_event is None),
                            "delivery_confirmed": (emit_event is None),
                            "was_interrupted": False,
                            "dialogue_turn_number": memory.last_turn_index(),
                            "message": resp.message,
                            "updated_at": time.time(),
                        },
                    )
                return resp

        try:
            with perf_span("context_load", "apply_turn_screen_context"):
                self._reconcile_interrupted_assistant_turn(memory, interrupted_assistant_context)

                merged_ui: Dict[str, Any] = {}
                if isinstance(screen_context, dict):
                    merged_ui.update(screen_context)
                if isinstance(ui_context, dict):
                    merged_ui.update(ui_context)

                eff_screen = current_screen if (current_screen and not str(current_screen).startswith("/")) else (memory.active_screen or "home")
                req_ui_keys = set(ui_context.keys()) if isinstance(ui_context, dict) else set()
                if eff_screen in ("home", "categories"):
                    for k, keep_k in (("section_id", "section_id"), ("section", "section"), ("category_id", "category_id"), ("category", "category"), ("item_id", "item_id"), ("selected_item_id", "selected_item_id")):
                        if keep_k not in req_ui_keys:
                            merged_ui.pop(k, None)
                elif eff_screen == "subcategories":
                    for k, keep_k in (("section_id", "section_id"), ("section", "section"), ("item_id", "item_id"), ("selected_item_id", "selected_item_id")):
                        if keep_k not in req_ui_keys:
                            merged_ui.pop(k, None)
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

            resp = self._execute_turn_pipeline(
                session_id=session_id,
                state=state,
                memory=memory,
                exec_ctx=exec_ctx,
                raw_msg=raw_msg,
                effective_cart=effective_cart,
                cart_items=cart_items,
                merged_ui=merged_ui,
                language_preference=language_preference,
                detected_language=detected_language,
                stt_metadata=stt_metadata,
                input_modality=input_modality,
                prompt_variant=prompt_variant,
                gemini_adapter=gemini_adapter,
                emit_event=emit_event,
                cancel_check=cancel_check,
                starting_screen=starting_screen,
                starting_category=starting_category,
                starting_section=starting_section,
            )

            has_pos_ops = bool(
                exec_ctx.cart_mutated_in_turn
                or exec_ctx.ui_mutated_in_turn
                or any(op.get("state") == "completed" for op in exec_ctx.pos_operations)
            )
            pos_delivery_critical = bool(
                exec_ctx.cart_mutated_in_turn
                or resp.intent in {"checkout", "clarify", "add_item", "update_cart", "remove_item"}
                or any(
                    op.get("state") == "completed" and op.get("tool") in {
                        "find_and_order_items", "modify_cart", "resolve_clarification", "checkout_control"
                    }
                    for op in exec_ctx.pos_operations
                )
            )
            last_turn_num = memory.last_turn_index()
            decision_dict = resp.data.get("decision") if isinstance(resp.data, dict) else None
            items_summary = self._summarize_exec_operations(exec_ctx)
            op_record: Dict[str, Any] = {
                "turn_key": turn_key,
                "state": "completed",
                "response_delivered": (emit_event is None),
                "delivery_confirmed": (emit_event is None),
                "was_interrupted": False,
                "dialogue_turn_number": last_turn_num,
                "message": resp.message,
                "intent": resp.intent,
                "screen": resp.screen,
                "category_id": resp.data.get("category_id") if isinstance(resp.data, dict) else None,
                "section_id": resp.data.get("section_id") if isinstance(resp.data, dict) else None,
                "language": resp.language,
                "actions": list(resp.actions or []),
                "decision": dict(decision_dict) if isinstance(decision_dict, dict) else {},
                "clarification": resp.data.get("clarification") if isinstance(resp.data, dict) else None,
                "data_extras": dict(exec_ctx.response_data_extras),
                "requires_confirmation": bool(resp.requires_confirmation),
                "tool_trace": list(exec_ctx.tool_trace),
                "tool_results_summary": "; ".join(
                    f"{t['name']}({t['summary']})" if t.get("summary") else t["name"]
                    for t in exec_ctx.tool_trace
                ) or None,
                "items_summary": items_summary,
                "pos_operations": list(exec_ctx.pos_operations),
                "pos_mutated": has_pos_ops,
                "cart_mutated": bool(exec_ctx.cart_mutated_in_turn),
                "ui_mutated": bool(exec_ctx.ui_mutated_in_turn),
                "normalized_utterance": norm_utterance,
                "updated_at": time.time(),
            }
            if turn_key:
                self._store_completed_turn_operation(memory=memory, turn_key=turn_key, record=op_record)
            with self._ledger_lock:
                if emit_event is not None and pos_delivery_critical:
                    memory.pending_undelivered_operation = dict(op_record)
                elif emit_event is None:
                    memory.pending_undelivered_operation = None
            return resp
        except TurnCancelledError:
            interaction_archive.record_event(
                session_id=session_id,
                event_type="turn_cancelled",
                source_component="conversation_service._process_message_inner",
                channel="voice" if str(input_modality or "").strip().lower() in {"voice", "spoken", "mic"} else "touch",
                payload={"utterance": raw_msg, "reason": "disconnect_or_barge_in"},
            )
            self._persist_incomplete_committed_ops(
                memory=memory,
                exec_ctx=exec_ctx if "exec_ctx" in locals() else None,
                turn_key=turn_key,
                raw_msg=raw_msg,
                norm_utterance=norm_utterance,
                input_modality=input_modality,
                language_preference=language_preference,
                starting_screen=starting_screen if "starting_screen" in locals() else (current_screen or "home"),
                starting_category=starting_category if "starting_category" in locals() else None,
                starting_section=starting_section if "starting_section" in locals() else None,
                failure_reason="disconnect",
            )
            raise
        except Exception as exc:
            logger.exception("Unhandled error during turn processing (session=%s, turn_key=%s)", session_id, turn_key)
            interaction_archive.record_event(
                session_id=session_id,
                event_type="turn_error",
                source_component="conversation_service._process_message_inner",
                channel="voice" if str(input_modality or "").strip().lower() in {"voice", "spoken", "mic"} else "touch",
                payload={"utterance": raw_msg, "error_type": type(exc).__name__},
                recording_status="partial",
            )
            self._persist_incomplete_committed_ops(
                memory=memory,
                exec_ctx=exec_ctx if "exec_ctx" in locals() else None,
                turn_key=turn_key,
                raw_msg=raw_msg,
                norm_utterance=norm_utterance,
                input_modality=input_modality,
                language_preference=language_preference,
                starting_screen=starting_screen if "starting_screen" in locals() else (current_screen or "home"),
                starting_category=starting_category if "starting_category" in locals() else None,
                starting_section=starting_section if "starting_section" in locals() else None,
                failure_reason="post_pos_error",
            )
            raise
        finally:
            _cleanup_inflight()

    def _execute_turn_pipeline(
        self,
        *,
        session_id: str,
        state: Dict[str, Any],
        memory: SessionConversationMemory,
        exec_ctx: TurnExecutionContext,
        raw_msg: str,
        effective_cart: List[Dict[str, Any]],
        cart_items: Optional[List[Dict[str, Any]]],
        merged_ui: Dict[str, Any],
        language_preference: Optional[str],
        detected_language: Optional[str],
        stt_metadata: Optional[Dict[str, Any]],
        input_modality: Optional[str],
        prompt_variant: str,
        gemini_adapter: Optional[str],
        emit_event: Optional[Callable[[str, Dict[str, Any]], None]],
        cancel_check: Optional[Callable[[], bool]],
        starting_screen: str,
        starting_category: Optional[str],
        starting_section: Optional[str],
    ) -> KioskResponse:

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
        stable_tool_cache = self._use_stable_tool_schema_cache(primary_provider_cfg, active_adapter)

        with perf_span("response_generation", "build_system_prompt") as prompt_meta:
            system_prompt = self._build_system_prompt(variant=prompt_variant)
            history_max_turns = self._resolve_layer_b_max_turns(
                variant=prompt_variant,
                stable_cache=stable_tool_cache,
            )
            history_messages, retained_layer_c, pre_turn_last_idx = (
                memory.build_history_and_retained_layer_c(
                    max_turns=history_max_turns,
                    preserve_prompt_user_content=stable_tool_cache,
                )
            )
            layer_c_context = self._build_layer_c_live_context(
                memory=memory,
                effective_cart=effective_cart,
                merged_ui=merged_ui,
                language_preference=language_preference or "AUTO",
                detected_language=detected_language,
                stt_metadata=stt_metadata,
            )
            current_user_content, layer_c_emitted_keys = self._format_user_turn_with_layer_c_delta(
                raw_msg=raw_msg,
                layer_c=layer_c_context,
                language_preference=language_preference or "AUTO",
                previous_layer_c=retained_layer_c,
            )
            parity_info = partial_transcript_gate.compute_prompt_parity(session_id, current_user_content)
            if parity_info is not None:
                logger.info(
                    "[PREFILL PARITY] session=%s kind=%s shared_chars=%d/%d (prefill=%d)",
                    session_id,
                    parity_info.get("kind"),
                    parity_info.get("shared_chars", 0),
                    parity_info.get("final_chars", 0),
                    parity_info.get("prefill_chars", 0),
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

        perf_rec = get_current_perf_record()
        archive_turn_id = f"turn_{uuid.uuid4().hex[:12]}"
        archive_ix_id = getattr(perf_rec, "interaction_id", None) if perf_rec else None
        archive_channel = "voice" if str(input_modality or "").strip().lower() in {"voice", "spoken", "mic"} else "touch"
        archive_inv_order = 0
        archive_tool_order = 0
        archive_last_inv_id: Optional[str] = None
        archive_tool_exec_ids: List[str] = []

        start_cnt, start_tot = calculate_cart_totals(effective_cart)
        interaction_archive.record_event(
            session_id=session_id,
            turn_id=archive_turn_id,
            event_type="customer_message",
            source_component="conversation_service._execute_turn_pipeline",
            interaction_id=archive_ix_id,
            channel=archive_channel,
            payload={
                "utterance": raw_msg,
                "language_preference": language_preference,
                "detected_language": detected_language,
                "stt_metadata": stt_metadata,
                "starting_screen": starting_screen,
                "starting_category": starting_category,
                "starting_section": starting_section,
            },
        )
        interaction_archive.record_pos_snapshot(
            session_id=session_id,
            turn_id=archive_turn_id,
            boundary="turn_start",
            cart_after=list(effective_cart),
            item_count=start_cnt,
            cart_total=start_tot,
        )
        interaction_archive.record_event(
            session_id=session_id,
            turn_id=archive_turn_id,
            event_type="context_assembled",
            source_component="conversation_service._execute_turn_pipeline",
            interaction_id=archive_ix_id,
            channel=archive_channel,
            payload={
                "prompt_variant": prompt_variant,
                "history_turns": len(memory.dialogue_turns),
                "history_messages_count": len(history_messages),
                "layer_c_emitted_keys": list(layer_c_emitted_keys or []),
                "cart_items_count": len(effective_cart),
            },
        )
        history_bytes = len(json.dumps(history_messages or [], ensure_ascii=False).encode("utf-8"))
        system_prompt_bytes = len((system_prompt or "").encode("utf-8"))
        live_context_bytes = len((current_user_content or "").encode("utf-8"))
        if perf_rec:
            perf_rec.record_turn_meta({
                "prompt_variant": prompt_variant,
                "system_prompt_bytes": system_prompt_bytes,
                "history_bytes": history_bytes,
                "live_context_bytes": live_context_bytes,
            })
        messages: List[Dict[str, Any]] = history_messages + [
            {"role": "user", "content": current_user_content}
        ]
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
        require_tool_call_retry = False
        hybrid_confirmation_prefix: Optional[str] = None
        pos_state_emitted_in_turn = False
        last_emitted_pos_sig: Optional[Tuple[Any, ...]] = None
        emitted_clauses: List[str] = []
        emitted_clause_chars = 0

        def _resolve_turn_max_tokens(verbalize: bool) -> int:
            raw_mt = (os.getenv("PRASADAM_RESPONSE_MAX_TOKENS") or "").strip()
            if raw_mt:
                try:
                    return max(64, min(1024, int(raw_mt)))
                except ValueError:
                    pass
            if primary_provider_cfg == "lm_studio" and self.model_adapter._lm_studio_forces_reasoning():
                return 512 if verbalize else 640
            if primary_provider_cfg in ("lm_studio", "llama_server"):
                return 160 if verbalize else 220
            return 512

        def _emit_safe_clause(clause_text: str) -> None:
            nonlocal emitted_clause_chars
            clean_c = (clause_text or "").strip()
            if not clean_c or emit_event is None:
                return
            lang = self._resolve_response_language(
                raw_msg=raw_msg,
                final_text=clean_c,
                language_preference=language_preference or "AUTO",
            )
            idx = len(emitted_clauses)
            emitted_clauses.append(clean_c)
            emitted_clause_chars += len(clean_c)
            emit_event("tts_clause", {"text": clean_c, "language": lang, "chunk_index": idx})

        for round_idx in range(self.MAX_TOOL_ROUNDS):
            if cancel_check is not None and cancel_check():
                raise TurnCancelledError("Turn cancelled before LLM round.")
            cur_cart_count, cur_cart_total = calculate_cart_totals(exec_ctx.cart)
            selected_tools, selected_tool_choice = ToolCapabilityRegistry.select_tools_for_turn_round(
                round_idx=round_idx,
                current_screen=memory.active_screen or eff_screen,
                memory=memory,
                cart_count=cur_cart_count,
                exec_ctx=exec_ctx,
                fact_correction_pending=fact_correction_pending,
                require_tool_call=require_tool_call_retry,
            )
            unresolved_nav_now = exec_ctx.has_unresolved_browse_navigation(
                starting_screen=starting_screen,
                starting_category=starting_category,
                starting_section=starting_section,
            )
            is_verbalization_only = (
                len(selected_tools) == 0
                and round_idx >= 1
                and not fact_correction_pending
                and not require_tool_call_retry
                and not unresolved_nav_now
            )
            fact_correction_pending = False
            require_tool_call_retry = False

            call_messages = messages
            llm_call_start_idx = len(perf_rec.llm_calls) if perf_rec else 0
            inv_started_at = datetime.now(timezone.utc)
            inv_t0 = time.perf_counter()
            inv_tools_used: List[Dict[str, Any]] = selected_tools
            inv_tool_choice_used: str = str(selected_tool_choice)
            inv_max_tokens_used: int = 512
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
                tools_closed = (not selected_tools) or (str(selected_tool_choice).lower() == "none")
                call_messages = messages
                if is_verbalization_only:
                    cur_scr = exec_ctx.target_screen or memory.active_screen or eff_screen or "home"
                    active_clar_obj = exec_ctx.response_data_extras.get("clarification")
                    if (
                        hybrid_confirmation_prefix
                        and exec_ctx.last_intent == "clarify_item"
                        and isinstance(active_clar_obj, dict)
                        and active_clar_obj.get("display_mode") != "browse_selection"
                    ):
                        clar_q_label = active_clar_obj.get("original_query") or active_clar_obj.get("query") or "the item"
                        clar_qty = int(
                            active_clar_obj.get("original_requested_quantity")
                            or active_clar_obj.get("requested_quantity")
                            or 1
                        )
                        pending_reqs = [
                            p for p in (active_clar_obj.get("pending_requests") or [])
                            if isinstance(p, dict) and p.get("query")
                        ]
                        pending_note = (
                            " Queued next (do not mix options): "
                            + ", ".join(f"{p['query']} (qty={p.get('quantity', 1)})" for p in pending_reqs)
                            + "."
                            if pending_reqs
                            else ""
                        )
                        clar_only_options = []
                        for opt in (active_clar_obj.get("options") or []):
                            if not isinstance(opt, dict) or not opt.get("id") or not opt.get("name"):
                                continue
                            opt_min: Dict[str, Any] = {"id": opt["id"], "name": opt["name"]}
                            if opt.get("available") is False:
                                opt_min["available"] = False
                            if opt.get("requires_review"):
                                opt_min["requires_review"] = True
                            if opt.get("pack_size") and int(opt["pack_size"]) > 1:
                                opt_min["pack_size"] = int(opt["pack_size"])
                            clar_only_options.append(opt_min)
                        clar_only_payload: Dict[str, Any] = {
                            "item": clar_q_label,
                            "qty": clar_qty,
                            "options": clar_only_options,
                        }
                        if pending_reqs:
                            clar_only_payload["next"] = [
                                {"item": p["query"], "qty": int(p.get("quantity") or 1)}
                                for p in pending_reqs
                            ]
                        clar_only_json = json.dumps(clar_only_payload, ensure_ascii=False, separators=(",", ":"))
                        slimmed_messages = list(messages)
                        for m_idx in range(len(slimmed_messages) - 1, -1, -1):
                            msg_entry = slimmed_messages[m_idx]
                            if (
                                isinstance(msg_entry, dict)
                                and msg_entry.get("role") == "tool"
                                and msg_entry.get("name") == "find_and_order_items"
                            ):
                                slimmed_messages[m_idx] = {**msg_entry, "content": clar_only_json}
                                break
                        call_messages = slimmed_messages + [{
                            "role": "user",
                            "content": (
                                f"[SYSTEM]: Ask one short natural clarification question for '{clar_q_label}' (qty={clar_qty}) "
                                f"using only its listed options.{pending_note} Do not mention other items or call tools."
                            ),
                        }]
                    else:
                        call_messages = messages + [{
                            "role": "user",
                            "content": (
                                f"[SYSTEM]: Tool execution is complete (post-tool screen={cur_scr}, "
                                f"cart_count={cur_cart_count}, cart_total=₹{cur_cart_total:.0f}). "
                                "Provide your concise natural response to the customer now without calling any tools."
                            ),
                        }]
                elif stable_tool_cache and round_idx >= 1 and selected_tools:
                    # Avoid appending a temporary non-persisted user message right after [SYSTEM FACT CHECK]
                    # so llama-server keeps the full APC prefix cache across retry -> tool-result rounds.
                    last_msg = messages[-1] if messages else None
                    already_has_fact_check = (
                        isinstance(last_msg, dict)
                        and last_msg.get("role") == "user"
                        and str(last_msg.get("content") or "").startswith("[SYSTEM FACT CHECK]:")
                    )
                    if not already_has_fact_check:
                        allowed_csv = ", ".join(t["name"] for t in selected_tools)
                        needs_action_step = bool(
                            str(selected_tool_choice).lower() in ("required", "any")
                            or exec_ctx.has_unresolved_browse_navigation(
                                starting_screen=starting_screen,
                                starting_category=starting_category,
                                starting_section=starting_section,
                            )
                            or any(
                                o.get("name") == "browse_or_search_menu"
                                and (o.get("args") or {}).get("mode", "browse") == "order"
                                and (o.get("result") or {}).get("resolution_status") in {"ambiguous", "pack_ambiguity"}
                                for rnd in exec_ctx.round_tool_outcomes[-1:]
                                for o in rnd
                            )
                        )
                        step_instruction = (
                            f"[SYSTEM]: Allowed tools for this step: {allowed_csv}. Call the required tool to complete the screen/order step before replying."
                            if needs_action_step
                            else f"[SYSTEM]: Allowed tools for this step: {allowed_csv}. Or reply concisely now."
                        )
                        call_messages = messages + [{
                            "role": "user",
                            "content": step_instruction,
                        }]

                llm_tools = list(TOOL_DECLARATIONS) if stable_tool_cache else selected_tools
                llm_tool_choice = (
                    "required"
                    if (not tools_closed and str(selected_tool_choice).lower() in ("required", "any"))
                    else (
                        "auto"
                        if stable_tool_cache
                        else ("none" if tools_closed else selected_tool_choice)
                    )
                )
                if is_verbalization_only and emit_event is not None and exec_ctx.tool_trace:
                    # Emit any pending deterministic navigation pos_state BEFORE Round 2+ audio clauses stream
                    if exec_ctx.maybe_apply_browse_fallback_navigation(
                        starting_screen=starting_screen,
                        starting_category=starting_category,
                        starting_section=starting_section,
                    ):
                        pre_tts_dec = exec_ctx.resolve_turn_decision(starting_screen=starting_screen)
                        pre_sig = (
                            pre_tts_dec.target_screen,
                            pre_tts_dec.intent,
                            len(pre_tts_dec.actions),
                            len(exec_ctx.cart),
                            sum(int(c.get("quantity", 1)) for c in exec_ctx.cart if isinstance(c, dict)),
                        )
                        if pre_sig != last_emitted_pos_sig:
                            pos_cnt, pos_tot = calculate_cart_totals(exec_ctx.cart)
                            emit_event("pos_state", {
                                "cart": list(exec_ctx.cart),
                                "cart_count": pos_cnt,
                                "cart_total": pos_tot,
                                "actions": list(pre_tts_dec.actions),
                                "screen": pre_tts_dec.target_screen,
                                "intent": pre_tts_dec.intent,
                                "decision": pre_tts_dec.to_summary_dict(),
                                "tool_trace": list(exec_ctx.tool_trace),
                                "pos_operations": list(exec_ctx.pos_operations),
                                "pos_mutated": bool(exec_ctx.cart_mutated_in_turn),
                                "operation_id": (exec_ctx.pos_operations[-1].get("op_id") if exec_ctx.pos_operations else None),
                                "clarification_active": bool(memory.get_clarification_state()),
                                **exec_ctx.response_data_extras,
                            })
                            pos_state_emitted_in_turn = True
                            last_emitted_pos_sig = pre_sig
                stream_buf = ""
                stream_aborted_for_digits = False

                def _on_round_text_delta(chunk: str) -> None:
                    nonlocal stream_buf, stream_aborted_for_digits
                    if cancel_check is not None and cancel_check():
                        return
                    # Only stream early TTS clauses AFTER POS tools already executed (Round 2+ verbalization)
                    if emit_event is None or not is_verbalization_only or stream_aborted_for_digits or not chunk:
                        return
                    stream_buf += chunk
                    # Safety gate: never emit an unverified numeric price/total clause before _verify_response_facts
                    if re.search(r"(?:₹|\d)", stream_buf):
                        stream_aborted_for_digits = True
                        return
                    m_bound = re.search(r"(?<=[.!?।])\s+|\n", stream_buf)
                    if m_bound:
                        head = stream_buf[:m_bound.start()].strip()
                        tail = stream_buf[m_bound.end():]
                        if len(head) >= 12 and not re.search(r"(?:₹|\d)", head):
                            _emit_safe_clause(head)
                            stream_buf = tail

                inv_tools_used = llm_tools
                inv_tool_choice_used = str(llm_tool_choice)
                inv_max_tokens_used = _resolve_turn_max_tokens(is_verbalization_only)
                llm_res = self.model_adapter.generate_with_tools(
                    system_prompt=system_prompt,
                    messages=call_messages,
                    tools=llm_tools,
                    temperature=0.1,
                    max_tokens=inv_max_tokens_used,
                    tool_choice=llm_tool_choice,
                    retry_transient=True,
                    on_text_delta=_on_round_text_delta if (emit_event is not None and is_verbalization_only) else None,
                    cancel_check=cancel_check,
                )
            inv_ended_at = datetime.now(timezone.utc)
            inv_dur_ms = round((time.perf_counter() - inv_t0) * 1000.0, 3)
            archive_inv_order += 1
            inv_usage = llm_res.get("usage") if isinstance(llm_res.get("usage"), dict) else {}
            inv_parse_errors = [
                tc["argument_error"]
                for tc in (llm_res.get("tool_calls") or [])
                if isinstance(tc, dict) and tc.get("argument_error")
            ]
            archive_last_inv_id = interaction_archive.record_model_invocation(
                session_id=session_id,
                turn_id=archive_turn_id,
                interaction_id=archive_ix_id,
                round_index=round_idx,
                invocation_order=archive_inv_order,
                provider=llm_res.get("provider") or primary_provider_cfg,
                model=llm_res.get("model"),
                prompt_variant=prompt_variant,
                generation_settings={
                    "temperature": 0.1,
                    "max_tokens": inv_max_tokens_used,
                    "tool_choice": inv_tool_choice_used,
                    "adapter": active_adapter,
                },
                started_at=inv_started_at,
                ended_at=inv_ended_at,
                duration_ms=inv_dur_ms,
                input_tokens=inv_usage.get("prompt_tokens"),
                cached_tokens=inv_usage.get("cached_tokens"),
                output_tokens=inv_usage.get("output_tokens"),
                total_tokens=inv_usage.get("total_tokens"),
                finish_reason=llm_res.get("finish_reason"),
                system_prompt=system_prompt,
                request_messages=call_messages,
                available_tools=inv_tools_used,
                kiosk_context=layer_c_context,
                raw_response=llm_res.get("provider_opaque"),
                parsed_response={
                    "content": llm_res.get("content"),
                    "tool_calls": llm_res.get("tool_calls") or [],
                },
                parse_errors=inv_parse_errors,
                retry_info={
                    "fallback_attempted": bool(llm_res.get("fallback_attempted")),
                    "fallback_provider": llm_res.get("fallback_provider"),
                    "primary_error": llm_res.get("primary_error"),
                    "provider_errors": llm_res.get("provider_errors"),
                },
                ok=bool(llm_res.get("ok")),
                error_detail=llm_res.get("error"),
            )
            interaction_archive.record_event(
                session_id=session_id,
                turn_id=archive_turn_id,
                event_type="model_invocation",
                source_component="conversation_service._execute_turn_pipeline",
                interaction_id=archive_ix_id,
                channel=archive_channel,
                payload={
                    "invocation_id": archive_last_inv_id,
                    "round_index": round_idx,
                    "ok": bool(llm_res.get("ok")),
                    "finish_reason": llm_res.get("finish_reason"),
                    "tool_call_count": len(llm_res.get("tool_calls") or []),
                },
            )
            if (cancel_check is not None and cancel_check()) or llm_res.get("cancelled"):
                raise TurnCancelledError("Turn cancelled during LLM generation.")

            if perf_rec:
                exposed_names = [t["name"] for t in selected_tools]
                tool_results_bytes = sum(
                    len(str(m.get("content") or "").encode("utf-8"))
                    for m in call_messages
                    if m.get("role") == "tool"
                )
                for call_entry in perf_rec.llm_calls[llm_call_start_idx:]:
                    call_entry["round"] = round_idx + 1
                    call_entry["exposed_tools"] = exposed_names
                    call_entry["system_prompt_bytes"] = system_prompt_bytes
                    call_entry["history_bytes"] = history_bytes
                    call_entry["live_context_bytes"] = live_context_bytes
                    call_entry["tool_results_bytes"] = tool_results_bytes
                    p_tok = int(call_entry.get("prompt_tokens") or 0)
                    ts_bytes = int(call_entry.get("tool_schema_bytes") or 0)
                    total_part_bytes = max(1, system_prompt_bytes + history_bytes + live_context_bytes + ts_bytes + tool_results_bytes)
                    if p_tok > 0:
                        call_entry["system_prompt_tokens_est"] = round(p_tok * (system_prompt_bytes / total_part_bytes))
                        call_entry["history_tokens_est"] = round(p_tok * (history_bytes / total_part_bytes))
                        call_entry["tool_schema_tokens_est"] = round(p_tok * (ts_bytes / total_part_bytes))
                        call_entry["dynamic_context_tokens_est"] = round(p_tok * ((live_context_bytes + tool_results_bytes) / total_part_bytes))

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
            allowed_names = {t["name"] for t in selected_tools}

            blocked_unexposed_tools = False
            # Enforce capability boundary: never execute tools when this round exposed none
            if tool_calls and not selected_tools:
                logger.warning("Blocked %d unexposed tool call(s) during 0-tool verbalization round.", len(tool_calls))
                blocked_unexposed_tools = True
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
                round_has_find_and_order = any(
                    isinstance(t, dict) and t.get("name") == "find_and_order_items"
                    for t in tool_calls
                )
                for tc in tool_calls:
                    tc_name = tc.get("name", "")
                    tc_args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                    archive_tool_order += 1
                    te_started_at = datetime.now(timezone.utc)
                    te_t0 = time.perf_counter()
                    cart_before_tool = copy.deepcopy(exec_ctx.cart)
                    val_outcome = "valid"
                    val_error: Optional[str] = None
                    te_exc_error: Optional[str] = None

                    if (
                        round_has_find_and_order
                        and tc_name == "resolve_clarification"
                        and tc_args.get("action") == "select"
                    ):
                        logger.warning(
                            "Blocked stale resolve_clarification(select, item_id=%s) in same round as find_and_order_items.",
                            tc_args.get("item_id"),
                        )
                        val_outcome = "disallowed_tool"
                        val_error = (
                            "Cannot call resolve_clarification(action='select') alongside a new find_and_order_items order. "
                            "Only resolve a pending clarification when the customer explicitly selects one of its options."
                        )
                        tool_out = {"success": False, "error": val_error}
                        exec_ctx.record_external_tool_outcome(tc_name, tc.get("arguments"), tool_out)
                    elif stable_tool_cache and tc_name not in allowed_names:
                        logger.warning("Blocked disallowed tool call '%s' (allowed=%s)", tc_name, sorted(allowed_names))
                        val_outcome = "disallowed_tool"
                        val_error = f"Tool '{tc_name}' is not allowed right now; use {sorted(allowed_names)} or summarize verified state."
                        tool_out = {
                            "success": False,
                            "error": val_error,
                        }
                        exec_ctx.record_external_tool_outcome(tc_name, tc.get("arguments"), tool_out)
                    elif total_tool_calls >= self.MAX_CALLS_PER_TURN:
                        val_outcome = "budget_exceeded"
                        val_error = "Per-turn tool call budget reached. Summarize verified results concisely now."
                        tool_out = {
                            "success": False,
                            "error": val_error,
                        }
                        exec_ctx.record_external_tool_outcome(tc_name, tc.get("arguments"), tool_out)
                    elif tc.get("argument_error"):
                        val_outcome = "malformed_json"
                        val_error = str(tc["argument_error"])
                        tool_out = {
                            "success": False,
                            "error": f"Tool call argument error for {tc_name}: {tc['argument_error']}",
                        }
                        exec_ctx.record_external_tool_outcome(tc_name, tc.get("arguments"), tool_out)
                    else:
                        total_tool_calls += 1
                        try:
                            tool_out = exec_ctx.execute_tool(tc_name, tc.get("arguments") or {})
                        except Exception as tool_exc:
                            te_exc_error = f"{type(tool_exc).__name__}: {tool_exc}"
                            te_ended_at = datetime.now(timezone.utc)
                            te_dur_ms = round((time.perf_counter() - te_t0) * 1000.0, 3)
                            interaction_archive.record_tool_execution(
                                session_id=session_id,
                                turn_id=archive_turn_id,
                                invocation_id=archive_last_inv_id,
                                execution_order=archive_tool_order,
                                tool_call_id=tc.get("id"),
                                tool_name=tc_name,
                                raw_arguments=tc.get("raw_arguments"),
                                model_arguments=tc.get("arguments"),
                                validated_arguments=tc.get("arguments"),
                                validation_outcome="valid",
                                started_at=te_started_at,
                                ended_at=te_ended_at,
                                duration_ms=te_dur_ms,
                                status="failure",
                                result=None,
                                error_detail=te_exc_error,
                                returned_to_model=False,
                            )
                            raise
                        err_txt = str((tool_out or {}).get("error") or "")
                        if err_txt.startswith("Unknown tool "):
                            val_outcome = "unknown_tool"
                            val_error = err_txt
                        elif err_txt.startswith("Invalid arguments for "):
                            val_outcome = "schema_rejected"
                            val_error = err_txt

                    te_ended_at = datetime.now(timezone.utc)
                    te_dur_ms = round((time.perf_counter() - te_t0) * 1000.0, 3)

                    llm_tool_out = _compact_tool_result_for_llm(
                        tc_name, tc.get("arguments"), tool_out
                    )

                    if val_outcome in {"disallowed_tool", "budget_exceeded", "malformed_json", "unknown_tool", "schema_rejected"}:
                        te_status = "rejected"
                    elif isinstance(tool_out, dict) and tool_out.get("duplicate_prevented"):
                        te_status = "skipped_duplicate"
                    elif "timeout" in str((tool_out or {}).get("error") or "").lower():
                        te_status = "timeout"
                    elif isinstance(tool_out, dict) and tool_out.get("partial_success"):
                        te_status = "partial_success"
                    elif isinstance(tool_out, dict) and tool_out.get("success") is True:
                        te_status = "success"
                    else:
                        te_status = "failure"

                    te_id = interaction_archive.record_tool_execution(
                        session_id=session_id,
                        turn_id=archive_turn_id,
                        invocation_id=archive_last_inv_id,
                        execution_order=archive_tool_order,
                        tool_call_id=tc.get("id"),
                        tool_name=tc_name,
                        raw_arguments=tc.get("raw_arguments"),
                        model_arguments=tc.get("arguments"),
                        validated_arguments=(tc.get("arguments") if val_outcome == "valid" else None),
                        validation_outcome=val_outcome,
                        validation_error=val_error,
                        started_at=te_started_at,
                        ended_at=te_ended_at,
                        duration_ms=te_dur_ms,
                        status=te_status,
                        result=tool_out,
                        error_detail=(tool_out.get("error") if isinstance(tool_out, dict) else None),
                        returned_to_model=True,
                        returned_payload=llm_tool_out if isinstance(llm_tool_out, dict) else {"value": llm_tool_out},
                    )
                    if te_id:
                        archive_tool_exec_ids.append(te_id)

                    if cart_before_tool != exec_ctx.cart or tc_name in {
                        "find_and_order_items", "modify_cart", "resolve_clarification", "checkout_control"
                    }:
                        post_cnt, post_tot = calculate_cart_totals(exec_ctx.cart)
                        interaction_archive.record_pos_snapshot(
                            session_id=session_id,
                            turn_id=archive_turn_id,
                            tool_execution_id=te_id,
                            boundary="post_mutation",
                            cart_before=cart_before_tool,
                            mutation_requested={"tool": tc_name, "arguments": tc.get("arguments")},
                            mutation_committed=(
                                tool_out.get("cart_actions") if isinstance(tool_out, dict) and tool_out.get("cart_actions") is not None else tool_out
                            ),
                            cart_after=list(exec_ctx.cart),
                            item_count=post_cnt,
                            cart_total=post_tot,
                            success=bool(isinstance(tool_out, dict) and tool_out.get("success")),
                            partial_success=bool(isinstance(tool_out, dict) and tool_out.get("partial_success")),
                            error_detail=(tool_out.get("error") if isinstance(tool_out, dict) else None),
                        )

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc_name,
                        "content": json.dumps(llm_tool_out, ensure_ascii=False),
                    })
                fast_reply = self._try_build_fast_post_tool_reply(
                    exec_ctx=exec_ctx,
                    memory=memory,
                    raw_msg=raw_msg,
                    language_preference=language_preference or "AUTO",
                    starting_screen=starting_screen,
                    starting_category=starting_category,
                    starting_section=starting_section,
                )
                if emit_event is not None and (
                    fast_reply
                    or exec_ctx.cart_mutated_in_turn
                    or exec_ctx.ui_mutated_in_turn
                ):
                    round_decision = exec_ctx.resolve_turn_decision(starting_screen=starting_screen)
                    pos_sig = (
                        round_decision.target_screen,
                        round_decision.intent,
                        len(round_decision.actions),
                        len(exec_ctx.cart),
                        sum(int(c.get("quantity", 1)) for c in exec_ctx.cart if isinstance(c, dict)),
                    )
                    if pos_sig != last_emitted_pos_sig:
                        pos_cnt, pos_tot = calculate_cart_totals(exec_ctx.cart)
                        emit_event("pos_state", {
                            "cart": list(exec_ctx.cart),
                            "cart_count": pos_cnt,
                            "cart_total": pos_tot,
                            "actions": list(round_decision.actions),
                            "screen": round_decision.target_screen,
                            "intent": round_decision.intent,
                            "decision": round_decision.to_summary_dict(),
                            "tool_trace": list(exec_ctx.tool_trace),
                            "pos_operations": list(exec_ctx.pos_operations),
                            "pos_mutated": bool(exec_ctx.cart_mutated_in_turn),
                            "operation_id": (exec_ctx.pos_operations[-1].get("op_id") if exec_ctx.pos_operations else None),
                            "clarification_active": bool(memory.get_clarification_state()),
                            **exec_ctx.response_data_extras,
                        })
                        pos_state_emitted_in_turn = True
                        last_emitted_pos_sig = pos_sig
                if fast_reply:
                    if perf_rec:
                        perf_rec.add_note("fast_post_tool_reply")
                    final_text = fast_reply
                    break
                # Hybrid Phase 2: when committed additions coexist with an active order clarification
                # (non-browse_selection), compute deterministic confirmation prefix once so Round 2 LLM
                # handles ONLY the unresolved clarification without regenerating confirmed adds.
                active_clar_now = exec_ctx.response_data_extras.get("clarification")
                if (
                    hybrid_confirmation_prefix is None
                    and exec_ctx.last_intent == "clarify_item"
                    and isinstance(active_clar_now, dict)
                    and active_clar_now.get("display_mode") != "browse_selection"
                ):
                    prefer_kn_now = self._prefer_kannada_fallback(raw_msg, language_preference)
                    det_add = build_deterministic_cart_confirmation_prefix(exec_ctx, prefer_kn=prefer_kn_now)
                    det_unful = build_deterministic_unfulfilled_note(exec_ctx, prefer_kn=prefer_kn_now)
                    prefix_parts = [p for p in (det_add, det_unful) if p]
                    if prefix_parts:
                        hybrid_confirmation_prefix = " ".join(prefix_parts)
                        if perf_rec:
                            perf_rec.add_note("hybrid_deterministic_confirm_llm_clarify")
                continue

            # No tool calls -> apply deterministic browse fallback if applicable, then validate facts & provenance
            if exec_ctx.tool_trace:
                if exec_ctx.maybe_apply_browse_fallback_navigation(
                    starting_screen=starting_screen,
                    starting_category=starting_category,
                    starting_section=starting_section,
                ):
                    if emit_event is not None:
                        fb_decision = exec_ctx.resolve_turn_decision(starting_screen=starting_screen)
                        pos_cnt, pos_tot = calculate_cart_totals(exec_ctx.cart)
                        emit_event("pos_state", {
                            "cart": list(exec_ctx.cart),
                            "cart_count": pos_cnt,
                            "cart_total": pos_tot,
                            "actions": list(fb_decision.actions),
                            "screen": fb_decision.target_screen,
                            "intent": fb_decision.intent,
                            "decision": fb_decision.to_summary_dict(),
                            "tool_trace": list(exec_ctx.tool_trace),
                            "pos_operations": list(exec_ctx.pos_operations),
                            "pos_mutated": bool(exec_ctx.cart_mutated_in_turn),
                            "operation_id": (exec_ctx.pos_operations[-1].get("op_id") if exec_ctx.pos_operations else None),
                            "clarification_active": bool(memory.get_clarification_state()),
                            **exec_ctx.response_data_extras,
                        })
                        pos_state_emitted_in_turn = True

            if blocked_unexposed_tools and not candidate_text:
                if perf_rec:
                    perf_rec.add_note("blocked_tool_empty_text_fallback")
                final_text = self._format_verified_outcome_summary(
                    exec_ctx,
                    prefer_kn=self._prefer_kannada_fallback(raw_msg, language_preference),
                )
                break

            composed_candidate = candidate_text
            if hybrid_confirmation_prefix and candidate_text:
                if hybrid_confirmation_prefix.lower() not in candidate_text.lower():
                    composed_candidate = f"{hybrid_confirmation_prefix} {candidate_text}".strip()
            elif hybrid_confirmation_prefix and not candidate_text:
                active_clar_fb = exec_ctx.response_data_extras.get("clarification")
                fb_q = str(active_clar_fb.get("question") or "").strip() if isinstance(active_clar_fb, dict) else ""
                composed_candidate = f"{hybrid_confirmation_prefix} {fb_q}".strip()

            with perf_span("response_generation", "verify_response_facts"):
                is_valid, correction_hint = self._verify_response_facts(composed_candidate, exec_ctx)
            if not is_valid and not fact_correction_attempted and round_idx + 1 < self.MAX_TOOL_ROUNDS:
                fact_correction_attempted = True
                has_tool_results = bool(exec_ctx.tool_trace)
                needs_tool_action = bool(
                    not has_tool_results
                    or exec_ctx.has_unresolved_browse_navigation(
                        starting_screen=starting_screen,
                        starting_category=starting_category,
                        starting_section=starting_section,
                    )
                    or (
                        any(
                            o.get("name") == "browse_or_search_menu"
                            and (o.get("args") or {}).get("mode", "browse") == "order"
                            and (o.get("result") or {}).get("resolution_status") in {"ambiguous", "pack_ambiguity"}
                            for rnd in exec_ctx.round_tool_outcomes
                            for o in rnd
                        )
                        and exec_ctx.target_screen is None
                        and not exec_ctx.cart_mutated_in_turn
                    )
                )
                fact_correction_pending = not needs_tool_action
                require_tool_call_retry = bool(needs_tool_action)
                # When Round 1 returned plain text with ZERO tool calls, do NOT feed that rejected
                # unverified text back into Round 2 where it biases tool selection toward one guessed item.
                if has_tool_results or not needs_tool_action:
                    messages.append({"role": "assistant", "content": candidate_text})
                round_start_msg_idx = len(messages)
                if not needs_tool_action:
                    correction_msg = (
                        f"[SYSTEM FACT CHECK]: {correction_hint} Please regenerate your reply accurately "
                        "in plain text without calling any tools, using ONLY verified tool results and live cart state."
                    )
                else:
                    correction_msg = (
                        f"[SYSTEM FACT CHECK]: {correction_hint} "
                        "Choose the right POS tool for the customer's LATEST message independently: "
                        "use `browse_or_search_menu` (mode='browse') for broad/ingredient/attribute/category availability questions across the full menu even if a clarification is paused; "
                        "use `get_item_details` only for a single specific named dish or price. "
                        "Do NOT re-add items already in the cart. Only call `find_and_order_items` if the customer's current message explicitly asks to order a dish. "
                        "If the customer is finished ordering or asking to checkout, call `checkout_control` with `action='initiate_checkout'`."
                    )
                messages.append({
                    "role": "user",
                    "content": correction_msg,
                })
                continue

            if is_valid:
                final_text = composed_candidate
            else:
                fb_summary = self._format_verified_outcome_summary(
                    exec_ctx,
                    prefer_kn=self._prefer_kannada_fallback(raw_msg, language_preference),
                )
                if hybrid_confirmation_prefix and hybrid_confirmation_prefix.lower() not in fb_summary.lower():
                    final_text = f"{hybrid_confirmation_prefix} {fb_summary}".strip()
                else:
                    final_text = fb_summary
            break

        # If model hit MAX_TOOL_ROUNDS still requesting tools, perform one synthesis pass (no tools)
        if not provider_outage and final_text is None:
            call_messages = messages
            llm_call_start_idx = len(perf_rec.llm_calls) if perf_rec else 0
            synth_started_at = datetime.now(timezone.utc)
            synth_t0 = time.perf_counter()
            synth_req_msgs = messages
            synth_tools_used: List[Dict[str, Any]] = []
            synth_tool_choice_used = "none"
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
                synth_tools = list(TOOL_DECLARATIONS) if stable_tool_cache else []
                synth_tool_choice = "auto" if stable_tool_cache else "none"
                synth_req_msgs = messages + [{
                    "role": "user",
                    "content": "[SYSTEM]: Tool execution is complete. Provide your final concise reply to the customer strictly from the tool results above without calling any tools.",
                }]
                synth_tools_used = synth_tools
                synth_tool_choice_used = synth_tool_choice
                synth_res = self.model_adapter.generate_with_tools(
                    system_prompt=system_prompt,
                    messages=synth_req_msgs,
                    tools=synth_tools,
                    temperature=0.1,
                    max_tokens=400,
                    tool_choice=synth_tool_choice,
                    retry_transient=True,
                )
            synth_ended_at = datetime.now(timezone.utc)
            synth_dur_ms = round((time.perf_counter() - synth_t0) * 1000.0, 3)
            archive_inv_order += 1
            synth_usage = synth_res.get("usage") if isinstance(synth_res.get("usage"), dict) else {}
            archive_last_inv_id = interaction_archive.record_model_invocation(
                session_id=session_id,
                turn_id=archive_turn_id,
                interaction_id=archive_ix_id,
                round_index=self.MAX_TOOL_ROUNDS,
                invocation_order=archive_inv_order,
                provider=synth_res.get("provider") or primary_provider_cfg,
                model=synth_res.get("model"),
                prompt_variant=prompt_variant,
                generation_settings={
                    "temperature": 0.1,
                    "max_tokens": 400,
                    "tool_choice": synth_tool_choice_used,
                    "adapter": active_adapter,
                    "synthesis": True,
                },
                started_at=synth_started_at,
                ended_at=synth_ended_at,
                duration_ms=synth_dur_ms,
                input_tokens=synth_usage.get("prompt_tokens"),
                cached_tokens=synth_usage.get("cached_tokens"),
                output_tokens=synth_usage.get("output_tokens"),
                total_tokens=synth_usage.get("total_tokens"),
                finish_reason=synth_res.get("finish_reason"),
                system_prompt=system_prompt,
                request_messages=synth_req_msgs,
                available_tools=synth_tools_used,
                kiosk_context=layer_c_context,
                raw_response=synth_res.get("provider_opaque"),
                parsed_response={
                    "content": synth_res.get("content"),
                    "tool_calls": synth_res.get("tool_calls") or [],
                },
                ok=bool(synth_res.get("ok")),
                error_detail=synth_res.get("error"),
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
                if not cand:
                    if synth_res.get("tool_calls") and perf_rec:
                        perf_rec.add_note("synthesis_blocked_tool_empty_text_fallback")
                    final_text = self._format_verified_outcome_summary(
                        exec_ctx,
                        prefer_kn=self._prefer_kannada_fallback(raw_msg, language_preference),
                    )
                else:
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
            outage_resp = self._build_outage_response(
                raw_msg=raw_msg,
                session_id=session_id,
                exec_ctx=exec_ctx,
                memory=memory,
                prefer_kn=prefer_kn,
                provenance=turn_provenance,
            )
            out_cnt, out_tot = calculate_cart_totals(exec_ctx.cart)
            interaction_archive.record_pos_snapshot(
                session_id=session_id,
                turn_id=archive_turn_id,
                boundary="turn_end",
                cart_after=list(exec_ctx.cart),
                item_count=out_cnt,
                cart_total=out_tot,
                success=False,
                error_detail=primary_error_note or "provider_outage",
            )
            interaction_archive.record_assistant_response(
                session_id=session_id,
                turn_id=archive_turn_id,
                text=outage_resp.message,
                language=outage_resp.language,
                invocation_id=archive_last_inv_id,
                tool_execution_ids=archive_tool_exec_ids,
                delivered_to_frontend=(emit_event is None),
            )
            return outage_resp

        if cancel_check is not None and cancel_check():
            raise TurnCancelledError("Turn cancelled before response finalization.")

        if active_adapter == "interactions" and turn_prev_interaction_id:
            memory.gemini_interaction_id = turn_prev_interaction_id
            memory.gemini_interaction_updated_at = time.time()
        fallback_nav_applied = exec_ctx.maybe_apply_browse_fallback_navigation(
            starting_screen=starting_screen,
            starting_category=starting_category,
            starting_section=starting_section,
        )
        decision = exec_ctx.resolve_turn_decision(starting_screen=starting_screen)
        final_pos_sig = (
            decision.target_screen,
            decision.intent,
            len(decision.actions),
            len(exec_ctx.cart),
            sum(int(c.get("quantity", 1)) for c in exec_ctx.cart if isinstance(c, dict)),
        )
        if emit_event is not None and (
            fallback_nav_applied
            or (decision.actions and final_pos_sig != last_emitted_pos_sig)
        ):
            pos_cnt, pos_tot = calculate_cart_totals(exec_ctx.cart)
            emit_event("pos_state", {
                "cart": list(exec_ctx.cart),
                "cart_count": pos_cnt,
                "cart_total": pos_tot,
                "actions": list(decision.actions),
                "screen": decision.target_screen,
                "intent": decision.intent,
                "decision": decision.to_summary_dict(),
                "tool_trace": list(exec_ctx.tool_trace),
                "pos_operations": list(exec_ctx.pos_operations),
                "pos_mutated": bool(exec_ctx.cart_mutated_in_turn),
                "operation_id": (exec_ctx.pos_operations[-1].get("op_id") if exec_ctx.pos_operations else None),
                "clarification_active": bool(memory.get_clarification_state()),
                **exec_ctx.response_data_extras,
            })
            last_emitted_pos_sig = final_pos_sig

        assert final_text is not None
        if emit_event is not None:
            joined_emitted = " ".join(emitted_clauses).strip()
            remaining_text = final_text.strip()
            if joined_emitted and remaining_text.startswith(joined_emitted):
                remaining_text = remaining_text[len(joined_emitted):].strip()
            elif joined_emitted:
                # Fact-correction rewrote response; reset audio queue with full verified text
                emit_event("tts_reset", {})
            if remaining_text:
                # Split into natural clauses only AFTER pos_state navigation was emitted
                for cl in split_speech_clauses(remaining_text, min_clause_chars=18):
                    _emit_safe_clause(cl)
        with perf_span("response_generation", "assemble_kiosk_response"):
            final_lang = self._resolve_response_language(
                raw_msg=raw_msg,
                final_text=final_text,
                language_preference=language_preference or "AUTO",
            )
            final_screen = decision.target_screen
            final_intent = decision.intent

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
                "pos_operations": list(exec_ctx.pos_operations),
                "pos_mutated": bool(exec_ctx.cart_mutated_in_turn),
                "operation_id": (exec_ctx.pos_operations[-1].get("op_id") if exec_ctx.pos_operations else None),
                "dialogue_turn_persisted": True,
                "decision": decision.to_summary_dict(),
                **exec_ctx.response_data_extras,
            }
            if decision.decision_type == "conversational_response":
                data_payload.pop("section_id", None)
                data_payload.pop("section_name", None)
                data_payload.pop("category_id", None)
                data_payload.pop("category_name", None)
            if decision.clarification is not None:
                data_payload["clarification"] = decision.clarification
            if decision.section_id and final_screen == "menu_items":
                data_payload["section_id"] = decision.section_id
                sec_name_val = ((exec_ctx.section_meta or {}).get(decision.section_id) or {}).get("canonical_name")
                if sec_name_val:
                    data_payload["section_name"] = sec_name_val
            if decision.category_id and final_screen in {"subcategories", "menu_items"}:
                data_payload["category_id"] = decision.category_id
                cat_name_val = ((exec_ctx.category_meta or {}).get(decision.category_id) or {}).get("title_english")
                if cat_name_val:
                    data_payload["category_name"] = cat_name_val
            if final_intent in {"checkout", "view_cart"} and exec_ctx.cart:
                data_payload["total"] = cart_total
                data_payload["item_count"] = cart_count

            trace_summary = "; ".join(
                f"{t['name']}({t['summary']})" if t.get("summary") else t["name"]
                for t in exec_ctx.tool_trace
            )
            actions_list = [a.get("type", "") for a in decision.actions if isinstance(a, dict)]

            memory.customer_language = final_lang
            has_pos_ops = bool(
                exec_ctx.cart_mutated_in_turn
                or exec_ctx.ui_mutated_in_turn
                or any(op.get("state") == "completed" for op in exec_ctx.pos_operations)
            )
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
                operation_state=("completed" if has_pos_ops else None),
                response_delivered=(emit_event is None),
                prompt_user_content=current_user_content,
                prompt_layer_c_snapshot=layer_c_context,
                prompt_layer_c_emitted_keys=layer_c_emitted_keys,
                expected_prev_turn_index=pre_turn_last_idx,
                enforce_prev_turn_index=True,
            )
            exec_ctx._turn_recorded = True

            synced_state = self.sync_state_snapshot(session_id)
            if cart_items is None:
                synced_state["offline_cart"] = list(exec_ctx.cart)

            interaction_archive.record_pos_snapshot(
                session_id=session_id,
                turn_id=archive_turn_id,
                boundary="turn_end",
                cart_after=list(exec_ctx.cart),
                item_count=cart_count,
                cart_total=cart_total,
                success=True,
            )
            interaction_archive.record_assistant_response(
                session_id=session_id,
                turn_id=archive_turn_id,
                text=final_text,
                language=final_lang,
                invocation_id=archive_last_inv_id,
                tool_execution_ids=archive_tool_exec_ids,
                delivered_to_frontend=(emit_event is None),
            )
            interaction_archive.record_event(
                session_id=session_id,
                turn_id=archive_turn_id,
                event_type="assistant_response",
                source_component="conversation_service._execute_turn_pipeline",
                interaction_id=archive_ix_id,
                channel=archive_channel,
                payload={
                    "text": final_text,
                    "language": final_lang,
                    "screen": final_screen,
                    "intent": final_intent,
                    "cart_count": cart_count,
                    "cart_total": cart_total,
                    "tool_count": len(exec_ctx.tool_trace),
                },
            )

            return KioskResponse(
                message=final_text,
                screen=final_screen,
                intent=final_intent,
                language=final_lang,
                data=data_payload,
                actions=decision.actions,
                conversation_state=synced_state,
                requires_confirmation=exec_ctx.requires_confirmation,
            )

    # ------------------------------------------------------------------
    # Operation Lifecycle, Idempotency Replay & Stream Recovery
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_live_cart(
        *,
        session_id: str,
        state: Dict[str, Any],
        cart_items: Optional[List[Dict[str, Any]]],
        cart_mutator: Optional[Any],
    ) -> List[Dict[str, Any]]:
        """Reads the authoritative cart snapshot (avoiding stale pre-turn cart_items)."""
        _ = session_id
        if callable(cart_mutator):
            try:
                snap = cart_mutator([])
                if isinstance(snap, dict) and isinstance(snap.get("cart"), list):
                    return [dict(i) for i in snap["cart"] if isinstance(i, dict)]
            except Exception as exc:
                logger.warning("Failed reading live cart via cart_mutator([]): %s", exc)
        if cart_items is not None:
            return [dict(i) for i in cart_items if isinstance(i, dict)]
        return [dict(i) for i in state.get("offline_cart", []) if isinstance(i, dict)]

    @staticmethod
    def _summarize_exec_operations(exec_ctx: TurnExecutionContext) -> str:
        """Summarizes completed POS/navigation tool outcomes from exec_ctx."""
        parts: List[str] = []
        mutating_tools = {
            "find_and_order_items",
            "modify_cart",
            "resolve_clarification",
            "checkout_control",
            "navigate_kiosk",
        }
        for entry in exec_ctx.tool_trace:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "")
            summary = str(entry.get("summary") or "").strip()
            if name in mutating_tools and summary:
                parts.append(summary)
        if parts:
            return "; ".join(parts)
        for op in exec_ctx.pos_operations:
            if isinstance(op, dict) and op.get("state") == "completed":
                s = str(op.get("summary") or op.get("tool") or "").strip()
                if s:
                    parts.append(s)
        return "; ".join(parts)

    def _persist_incomplete_committed_ops(
        self,
        *,
        memory: SessionConversationMemory,
        exec_ctx: Optional[TurnExecutionContext],
        turn_key: Optional[str],
        raw_msg: str,
        norm_utterance: str,
        input_modality: Optional[str],
        language_preference: Optional[str],
        starting_screen: str,
        starting_category: Optional[str],
        starting_section: Optional[str],
        failure_reason: str,
    ) -> None:
        """Persists already-committed POS operations & dialogue memory when turn delivery fails or cancels."""
        has_committed_ops = bool(
            exec_ctx.cart_mutated_in_turn
            or exec_ctx.ui_mutated_in_turn
            or any(op.get("state") == "completed" for op in exec_ctx.pos_operations)
        ) if exec_ctx is not None else False

        if has_committed_ops and exec_ctx is not None:
            exec_ctx.maybe_apply_browse_fallback_navigation(
                starting_screen=starting_screen,
                starting_category=starting_category,
                starting_section=starting_section,
            )
            decision = exec_ctx.resolve_turn_decision(starting_screen=starting_screen)
            memory.update_screen_context(
                screen=decision.target_screen,
                category=decision.category_id,
                section=decision.section_id,
            )
            trace_summary = "; ".join(
                f"{t['name']}({t['summary']})" if t.get("summary") else t["name"]
                for t in exec_ctx.tool_trace
            )
            items_summary = self._summarize_exec_operations(exec_ctx)
            actions_list = [a.get("type", "") for a in decision.actions if isinstance(a, dict)]
            if not getattr(exec_ctx, "_turn_recorded", False):
                interrupted_msg = f"[POS operation completed before {failure_reason}: {items_summary or trace_summary or decision.intent}]"
                memory.record_turn(
                    user_utterance=raw_msg,
                    assistant_response=interrupted_msg,
                    intent=decision.intent,
                    target_id=exec_ctx.focused_item_id or memory.last_added_item_id,
                    actions=actions_list,
                    tool_calls=exec_ctx.tool_trace,
                    tool_results_summary=trace_summary or None,
                    input_modality=input_modality,
                    screen=decision.target_screen,
                    operation_state="completed",
                    response_delivered=False,
                )
                exec_ctx._turn_recorded = True
            last_turn_num = memory.last_turn_index()
            pos_delivery_critical = bool(
                exec_ctx.cart_mutated_in_turn
                or decision.decision_type in {"add_item", "update_cart", "checkout", "clarify"}
                or any(
                    op.get("state") == "completed" and op.get("tool") in {
                        "find_and_order_items", "modify_cart", "resolve_clarification", "checkout_control"
                    }
                    for op in exec_ctx.pos_operations
                )
            )
            op_record = {
                "turn_key": turn_key,
                "state": "completed",
                "response_delivered": False,
                "was_interrupted": True,
                "dialogue_turn_number": last_turn_num,
                "message": None,
                "intent": decision.intent,
                "screen": decision.target_screen,
                "category_id": decision.category_id,
                "section_id": decision.section_id,
                "language": memory.customer_language or (
                    "kn" if (language_preference or "").lower().startswith("kn") else "en"
                ),
                "actions": list(decision.actions or []),
                "decision": decision.to_summary_dict(),
                "clarification": decision.clarification,
                "data_extras": dict(exec_ctx.response_data_extras),
                "requires_confirmation": exec_ctx.requires_confirmation,
                "tool_trace": list(exec_ctx.tool_trace),
                "tool_results_summary": trace_summary or None,
                "items_summary": items_summary,
                "pos_operations": list(exec_ctx.pos_operations),
                "pos_mutated": True,
                "cart_mutated": bool(exec_ctx.cart_mutated_in_turn),
                "ui_mutated": bool(exec_ctx.ui_mutated_in_turn),
                "normalized_utterance": norm_utterance,
                "updated_at": time.time(),
            }
            if turn_key:
                self._store_completed_turn_operation(memory=memory, turn_key=turn_key, record=op_record)
            if pos_delivery_critical:
                with self._ledger_lock:
                    memory.pending_undelivered_operation = dict(op_record)
        elif turn_key:
            self._store_completed_turn_operation(
                memory=memory,
                turn_key=turn_key,
                record={
                    "turn_key": turn_key,
                    "state": "cancelled" if failure_reason == "disconnect" else "failed",
                    "updated_at": time.time(),
                },
            )

    def _store_completed_turn_operation(
        self,
        *,
        memory: SessionConversationMemory,
        turn_key: str,
        record: Dict[str, Any],
    ) -> None:
        with self._ledger_lock:
            memory.completed_turn_operations[turn_key] = dict(record)
            while len(memory.completed_turn_operations) > 25:
                oldest_key = next(iter(memory.completed_turn_operations), None)
                if oldest_key is None:
                    break
                memory.completed_turn_operations.pop(oldest_key, None)

    @staticmethod
    def _build_recovery_message(
        *,
        items_summary: str,
        cart_count: int,
        cart_total: float,
        intent: str,
        clarification: Optional[Dict[str, Any]],
        prefer_kn: bool,
    ) -> str:
        """Builds an honest confirmation message for a completed POS operation whose response was lost."""
        if isinstance(clarification, dict) and clarification.get("question"):
            q = str(clarification["question"]).strip()
            if prefer_kn:
                prefix = (
                    f"ನಿಮ್ಮ ಹಿಂದಿನ ಬದಲಾವಣೆ ಈಗಾಗಲೇ ದಾಖಲಾಗಿದೆ ({items_summary}; ಕಾರ್ಟ್: {cart_count} ಐಟಂ, ₹{cart_total:.0f})."
                    if items_summary
                    else f"ನಿಮ್ಮ ಹಿಂದಿನ ಆಯ್ಕೆ ದಾಖಲಾಗಿದೆ ({cart_count} ಐಟಂ, ₹{cart_total:.0f})."
                )
            else:
                prefix = (
                    f"Your previous update already went through ({items_summary}; cart: {cart_count} item(s), ₹{cart_total:.0f})."
                    if items_summary
                    else f"Before we got disconnected, we saved your progress ({cart_count} item(s), ₹{cart_total:.0f})."
                )
            return f"{prefix} {q}"

        if intent == "checkout":
            return (
                f"ನಿಮ್ಮ ಹಿಂದಿನ ಚೆಕ್‌ಔಟ್ ವಿನಂತಿ ಈಗಾಗಲೇ ಪ್ರಕ್ರಿಯೆಗೊಂಡಿದೆ ({cart_count} ಐಟಂ, ₹{cart_total:.0f})."
                if prefer_kn
                else f"Your previous checkout request was already processed ({cart_count} item(s), ₹{cart_total:.0f})."
            )

        if items_summary:
            return (
                f"ನಿಮ್ಮ ಹಿಂದಿನ ಬದಲಾವಣೆ ({items_summary}) ಈಗಾಗಲೇ ಸೇರಿಸಲಾಗಿದೆ — ಕಾರ್ಟ್‌ನಲ್ಲಿ {cart_count} ಐಟಂ ಇವೆ, ಒಟ್ಟು ₹{cart_total:.0f}."
                if prefer_kn
                else f"Your previous update ({items_summary}) already went through — cart now has {cart_count} item(s), total ₹{cart_total:.0f}."
            )

        return (
            f"ನಿಮ್ಮ ಹಿಂದಿನ ಬದಲಾವಣೆ ಈಗಾಗಲೇ ದಾಖಲಾಗಿದೆ — ಕಾರ್ಟ್‌ನಲ್ಲಿ {cart_count} ಐಟಂ ಇವೆ, ಒಟ್ಟು ₹{cart_total:.0f}."
            if prefer_kn
            else f"Your previous update already went through — cart has {cart_count} item(s), total ₹{cart_total:.0f}."
        )

    def _build_response_from_operation_record(
        self,
        *,
        session_id: str,
        memory: SessionConversationMemory,
        state: Dict[str, Any],
        record: Dict[str, Any],
        live_cart: List[Dict[str, Any]],
        cart_items_is_none: bool,
        language_preference: str,
        emit_event: Optional[Callable[[str, Dict[str, Any]], None]],
        raw_msg: str,
        input_modality: Optional[str],
        turn_key: Optional[str],
        is_recovery: bool,
        same_turn_replay: bool,
    ) -> KioskResponse:
        """Builds a live KioskResponse for an idempotent replay or interrupted-operation recovery."""
        cnt, tot = calculate_cart_totals(live_cart)
        target_screen = str(record.get("screen") or memory.active_screen or "home")
        category_id = record.get("category_id")
        section_id = record.get("section_id")
        intent = str(record.get("intent") or "conversational_response")
        stored_actions = [dict(a) for a in (record.get("actions") or []) if isinstance(a, dict)]
        decision_dict = dict(record.get("decision") or {}) if isinstance(record.get("decision"), dict) else {}
        clarification = memory.get_clarification_state() or record.get("clarification")
        data_extras = dict(record.get("data_extras") or {}) if isinstance(record.get("data_extras"), dict) else {}

        memory.update_screen_context(
            screen=target_screen,
            category=category_id,
            section=section_id,
        )

        prefer_kn = (language_preference or "").lower().startswith("kn") or str(record.get("language") or "") == "kn"
        if is_recovery or not record.get("message"):
            msg = self._build_recovery_message(
                items_summary=str(record.get("items_summary") or ""),
                cart_count=cnt,
                cart_total=tot,
                intent=intent,
                clarification=clarification if isinstance(clarification, dict) else None,
                prefer_kn=prefer_kn,
            )
        else:
            msg = str(record["message"])

        final_lang = self._resolve_response_language(
            raw_msg=raw_msg,
            final_text=msg,
            language_preference=language_preference or "AUTO",
        )
        memory.customer_language = final_lang
        delivered_now = emit_event is None

        dialogue_turn_num = record.get("dialogue_turn_number")
        with self._ledger_lock:
            matched_dt = memory.find_turn_by_index(dialogue_turn_num)
            if same_turn_replay and matched_dt is not None:
                if is_recovery:
                    matched_dt.assistant_response = msg
                matched_dt.response_delivered = delivered_now
                record["response_delivered"] = delivered_now
                if delivered_now:
                    record["delivery_confirmed"] = True
                record["was_interrupted"] = False
                record["message"] = msg
            elif not same_turn_replay:
                actions_list = [a.get("type", "") for a in stored_actions]
                memory.record_turn(
                    user_utterance=raw_msg,
                    assistant_response=msg,
                    intent=intent,
                    actions=actions_list,
                    tool_calls=list(record.get("tool_trace") or []),
                    tool_results_summary=record.get("tool_results_summary"),
                    input_modality=input_modality,
                    screen=target_screen,
                    operation_state="completed",
                    response_delivered=delivered_now,
                )
            if delivered_now and memory.pending_undelivered_operation is not None:
                pending_tk = memory.pending_undelivered_operation.get("turn_key")
                if not turn_key or not pending_tk or pending_tk == turn_key or not same_turn_replay:
                    memory.pending_undelivered_operation = None

        data_payload: Dict[str, Any] = {
            "cart": list(live_cart),
            "cart_count": cnt,
            "cart_total": tot,
            "tool_trace": list(record.get("tool_trace") or []),
            "pos_operations": list(record.get("pos_operations") or []),
            "pos_mutated": bool(record.get("pos_mutated")),
            "operation_id": (
                record["pos_operations"][-1].get("op_id")
                if record.get("pos_operations")
                else record.get("turn_key")
            ),
            "dialogue_turn_persisted": bool(matched_dt is not None or not same_turn_replay),
            "decision": decision_dict,
            "idempotent_replay": same_turn_replay,
            "recovered_operation": is_recovery,
            **data_extras,
        }
        if clarification is not None:
            data_payload["clarification"] = clarification
        if section_id and target_screen == "menu_items":
            data_payload["section_id"] = section_id
        if category_id and target_screen in {"subcategories", "menu_items"}:
            data_payload["category_id"] = category_id
        if intent in {"checkout", "view_cart"} and live_cart:
            data_payload["total"] = tot
            data_payload["item_count"] = cnt

        if emit_event is not None:
            emit_event("pos_state", {
                "cart": list(live_cart),
                "cart_count": cnt,
                "cart_total": tot,
                "actions": stored_actions,
                "screen": target_screen,
                "intent": intent,
                "decision": decision_dict,
                "clarification_active": bool(clarification),
                **data_extras,
            })
            for idx, cl in enumerate(split_speech_clauses(msg, min_clause_chars=18)):
                clean_c = (cl or "").strip()
                if clean_c:
                    emit_event("tts_clause", {"text": clean_c, "language": final_lang, "chunk_index": idx})

        synced_state = self.sync_state_snapshot(session_id)
        if cart_items_is_none:
            synced_state["offline_cart"] = list(live_cart)

        return KioskResponse(
            message=msg,
            screen=target_screen,
            intent=intent,
            language=final_lang,
            data=data_payload,
            actions=stored_actions,
            conversation_state=synced_state,
            requires_confirmation=bool(record.get("requires_confirmation", False)),
        )

    def mark_turn_response_delivered(self, session_id: str, turn_key: Optional[str]) -> None:
        """Marks a turn's HTTP/stream response as delivered and clears stale undelivered flags."""
        memory = self.memory_manager.get_memory(session_id)
        with self._ledger_lock:
            memory.pending_undelivered_operation = None
            interaction_archive.update_assistant_response_delivery(
                session_id=session_id,
                delivered_to_frontend=True,
            )
            if not turn_key:
                return
            rec = memory.completed_turn_operations.get(turn_key)
            if isinstance(rec, dict) and rec.get("state") == "completed":
                rec["response_delivered"] = True
                rec["delivery_confirmed"] = True
                rec["was_interrupted"] = False
                dnum = rec.get("dialogue_turn_number")
                dt = memory.find_turn_by_index(dnum)
                if dt is not None:
                    dt.response_delivered = True

    def mark_turn_response_interrupted(
        self,
        session_id: str,
        turn_key: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Marks a completed turn whose stream dropped before final delivery as interrupted."""
        memory = self.memory_manager.get_memory(session_id)
        with self._ledger_lock:
            interaction_archive.update_assistant_response_delivery(
                session_id=session_id,
                interrupted=True,
            )
            if not turn_key:
                pending = memory.pending_undelivered_operation
                if isinstance(pending, dict):
                    return {
                        "screen": pending.get("screen"),
                        "category_id": pending.get("category_id"),
                        "section_id": pending.get("section_id"),
                        "intent": pending.get("intent"),
                        "cart_mutated": bool(pending.get("cart_mutated")),
                        "ui_mutated": bool(pending.get("ui_mutated")),
                        "data_extras": dict(pending.get("data_extras") or {}),
                    }
                return None

            rec = memory.completed_turn_operations.get(turn_key)
            if not isinstance(rec, dict) or rec.get("state") != "completed":
                return None
            # Do not regress a turn already confirmed delivered (e.g. concurrent fallback /message)
            if rec.get("response_delivered") or rec.get("delivery_confirmed"):
                return {
                    "screen": rec.get("screen"),
                    "category_id": rec.get("category_id"),
                    "section_id": rec.get("section_id"),
                    "intent": rec.get("intent"),
                    "cart_mutated": bool(rec.get("cart_mutated")),
                    "ui_mutated": bool(rec.get("ui_mutated")),
                    "data_extras": dict(rec.get("data_extras") or {}),
                }
            rec["response_delivered"] = False
            if rec.get("pos_mutated"):
                rec["was_interrupted"] = True
                rec["updated_at"] = time.time()
                decision_t = (rec.get("decision") or {}).get("decision_type")
                pos_delivery_critical = bool(
                    rec.get("cart_mutated")
                    or decision_t in {"add_item", "update_cart", "checkout", "clarify"}
                    or any(
                        op.get("state") == "completed" and op.get("tool") in {
                            "find_and_order_items", "modify_cart", "resolve_clarification", "checkout_control"
                        }
                        for op in (rec.get("pos_operations") or [])
                        if isinstance(op, dict)
                    )
                )
                if pos_delivery_critical:
                    memory.pending_undelivered_operation = dict(rec)
            dnum = rec.get("dialogue_turn_number")
            dt = memory.find_turn_by_index(dnum)
            if dt is not None:
                dt.response_delivered = False
            return {
                "screen": rec.get("screen"),
                "category_id": rec.get("category_id"),
                "section_id": rec.get("section_id"),
                "intent": rec.get("intent"),
                "cart_mutated": bool(rec.get("cart_mutated")),
                "ui_mutated": bool(rec.get("ui_mutated")),
                "data_extras": dict(rec.get("data_extras") or {}),
            }

    def get_turn_failure_state(
        self,
        session_id: str,
        turn_key: Optional[str],
        *,
        perf_rec: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Returns factual persistence/delivery state for a failed turn without modifying POS state."""
        memory = self.memory_manager.get_memory(session_id)
        last_stage: Optional[str] = None
        if perf_rec is not None and getattr(perf_rec, "spans", None):
            last_span = perf_rec.spans[-1]
            last_stage = f"{last_span.get('stage')}:{last_span.get('operation')}"
        with self._ledger_lock:
            rec = memory.completed_turn_operations.get(turn_key) if turn_key else None
            if not isinstance(rec, dict) and isinstance(memory.pending_undelivered_operation, dict):
                pending = memory.pending_undelivered_operation
                if not turn_key or pending.get("turn_key") == turn_key:
                    rec = pending
            pos_committed = bool(isinstance(rec, dict) and rec.get("state") == "completed" and rec.get("pos_mutated"))
            dialogue_persisted = bool(isinstance(rec, dict) and rec.get("dialogue_turn_number") is not None)
            response_delivered = bool(isinstance(rec, dict) and rec.get("response_delivered"))
            return {
                "last_stage": last_stage,
                "pos_committed": pos_committed,
                "dialogue_memory_persisted": dialogue_persisted,
                "response_delivered": response_delivered,
                "decision": (dict(rec.get("decision") or {}) if isinstance(rec, dict) else None),
                "tool_trace": (list(rec.get("tool_trace") or []) if isinstance(rec, dict) else []),
                "operation_id": (
                    rec["pos_operations"][-1].get("op_id")
                    if isinstance(rec, dict) and rec.get("pos_operations")
                    else turn_key
                ),
            }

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
        return build_system_prompt(
            catalogue_overview=self._build_catalogue_overview(),
            variant=variant,
        )

    @staticmethod
    def _use_stable_tool_schema_cache(provider_name: str, active_adapter: str) -> bool:
        """Keeps canonical tool declarations constant across rounds for local KV-cached runtimes."""
        if active_adapter != "generate_content" or provider_name not in ("lm_studio", "llama_server"):
            return False
        raw = os.getenv("PRASADAM_STABLE_TOOL_SCHEMA_CACHE", "true").strip().lower()
        return raw not in {"0", "false", "no", "off", "disabled"}

    @staticmethod
    def _resolve_layer_b_max_turns(*, variant: str = "A", stable_cache: bool = False) -> int:
        if stable_cache:
            try:
                return max(4, int(os.getenv("PRASADAM_MAX_HISTORY_TURNS", "12") or 12))
            except ValueError:
                return 12
        return 6 if variant == "A" else 4

    @staticmethod
    def _build_layer_b_history_messages(
        *,
        memory: SessionConversationMemory,
        variant: str = "A",
        stable_cache: bool = False,
    ) -> List[Dict[str, Any]]:
        """Builds Layer B — chronological user/assistant conversation history for `contents[]`."""
        max_hist = PrasadamConversationEngine._resolve_layer_b_max_turns(
            variant=variant,
            stable_cache=stable_cache,
        )
        return memory.build_history_messages(
            max_turns=max_hist,
            preserve_prompt_user_content=stable_cache,
        )

    @staticmethod
    def _build_layer_c_live_context(
        *,
        memory: SessionConversationMemory,
        effective_cart: List[Dict[str, Any]],
        merged_ui: Dict[str, Any],
        language_preference: str,
        detected_language: Optional[str] = None,
        stt_metadata: Optional[Dict[str, Any]] = None,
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
        stt_info: Dict[str, Any] = {}
        eff_detected_lang = detected_language or (stt_metadata or {}).get("detected_language")
        if eff_detected_lang:
            stt_info["detected_language"] = eff_detected_lang
        if isinstance(stt_metadata, dict):
            for key in ("language_probability", "language_detection_method", "uncertain", "model"):
                if stt_metadata.get(key) is not None:
                    stt_info[key] = stt_metadata[key]
        if stt_info:
            layer_c["STT METADATA"] = stt_info
        return layer_c

    @classmethod
    def _format_user_turn_with_layer_c(
        cls,
        *,
        raw_msg: str,
        layer_c: Dict[str, Any],
        language_preference: str,
        previous_layer_c: Optional[Dict[str, Any]] = None,
    ) -> str:
        text, _ = cls._format_user_turn_with_layer_c_delta(
            raw_msg=raw_msg,
            layer_c=layer_c,
            language_preference=language_preference,
            previous_layer_c=previous_layer_c,
        )
        return text

    @staticmethod
    def _format_user_turn_with_layer_c_delta(
        *,
        raw_msg: str,
        layer_c: Dict[str, Any],
        language_preference: str,
        previous_layer_c: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, List[str]]:
        """
        Formats current customer utterance alongside compact Layer C live context in `contents[]`.
        Orders fields strictly from least-volatile to most-volatile (`LANGUAGE PREFERENCE` ->
        `INTERACTION STATE` -> `CURRENTLY DISPLAYED OPTIONS` -> `CUSTOMER PREFERENCES` ->
        `CONVERSATION REFERENCES` -> `LIVE AUTHORITATIVE CART` -> `STT METADATA` -> `CUSTOMER MESSAGE`).
        When `previous_layer_c` is supplied from a retained verbatim history prefix, unchanged
        fields emit compact `UNCHANGED` markers instead of repeating full JSON payloads.
        """
        prev = previous_layer_c if isinstance(previous_layer_c, dict) else {}
        emitted_keys: List[str] = ["LANGUAGE PREFERENCE"]
        lines = [
            "LIVE KIOSK CONTEXT:",
            f"LANGUAGE PREFERENCE: {language_preference}",
        ]

        if "INTERACTION STATE" in prev and prev["INTERACTION STATE"] == layer_c["INTERACTION STATE"]:
            lines.append("INTERACTION STATE:UNCHANGED")
        else:
            lines.append(
                f"INTERACTION STATE:{json.dumps(layer_c['INTERACTION STATE'], ensure_ascii=False, separators=(',', ':'))}"
            )
            emitted_keys.append("INTERACTION STATE")

        disp = layer_c["CURRENTLY DISPLAYED OPTIONS"]
        if "CURRENTLY DISPLAYED OPTIONS" in prev and prev["CURRENTLY DISPLAYED OPTIONS"] == disp:
            disp_bits = [f"screen={disp.get('screen') or 'unknown'}"]
            if disp.get("section_id"):
                disp_bits.append(f"section={disp['section_id']}")
            elif disp.get("category_id"):
                disp_bits.append(f"category={disp['category_id']}")
            disp_bits.append(f"items={len(disp.get('items') or [])}")
            lines.append(f"CURRENTLY DISPLAYED OPTIONS:UNCHANGED({','.join(disp_bits)})")
        else:
            lines.append(
                f"CURRENTLY DISPLAYED OPTIONS:{json.dumps(disp, ensure_ascii=False, separators=(',', ':'))}"
            )
            emitted_keys.append("CURRENTLY DISPLAYED OPTIONS")

        if "CUSTOMER PREFERENCES" in layer_c:
            if "CUSTOMER PREFERENCES" in prev and prev["CUSTOMER PREFERENCES"] == layer_c["CUSTOMER PREFERENCES"]:
                lines.append("CUSTOMER PREFERENCES & DECLINED:UNCHANGED")
            else:
                lines.append(
                    f"CUSTOMER PREFERENCES & DECLINED:{json.dumps(layer_c['CUSTOMER PREFERENCES'], ensure_ascii=False, separators=(',', ':'))}"
                )
                emitted_keys.append("CUSTOMER PREFERENCES")
        elif "CUSTOMER PREFERENCES" in prev:
            lines.append("CUSTOMER PREFERENCES & DECLINED:none")

        if "CONVERSATION REFERENCES" in layer_c:
            if "CONVERSATION REFERENCES" in prev and prev["CONVERSATION REFERENCES"] == layer_c["CONVERSATION REFERENCES"]:
                lines.append("CONVERSATION REFERENCES:UNCHANGED")
            else:
                lines.append(
                    f"CONVERSATION REFERENCES:{json.dumps(layer_c['CONVERSATION REFERENCES'], ensure_ascii=False, separators=(',', ':'))}"
                )
                emitted_keys.append("CONVERSATION REFERENCES")
        elif "CONVERSATION REFERENCES" in prev:
            lines.append("CONVERSATION REFERENCES:none")

        cart_val = layer_c["LIVE AUTHORITATIVE CART"]
        if "LIVE AUTHORITATIVE CART" in prev and prev["LIVE AUTHORITATIVE CART"] == cart_val:
            if cart_val == "empty":
                lines.append("LIVE AUTHORITATIVE CART:UNCHANGED(empty)")
            else:
                unchanged_cnt = cart_val.get("cart_count", len(cart_val.get("items") or []))
                lines.append(
                    f"LIVE AUTHORITATIVE CART:UNCHANGED({unchanged_cnt} items)"
                )
        else:
            lines.append(
                f"LIVE AUTHORITATIVE CART:{'empty' if cart_val == 'empty' else json.dumps(cart_val, ensure_ascii=False, separators=(',', ':'))}"
            )
            emitted_keys.append("LIVE AUTHORITATIVE CART")

        if "STT METADATA" in layer_c:
            lines.append(
                f"STT METADATA:{json.dumps(layer_c['STT METADATA'], ensure_ascii=False, separators=(',', ':'))}"
            )
        lines.append("")
        lines.append(f"CUSTOMER MESSAGE:\n{raw_msg}")
        return "\n".join(lines), emitted_keys

    def prefill_partial_turn(
        self,
        *,
        session_id: str,
        utterance_id: str,
        partial_transcript: str,
        transcript_version: Optional[int] = None,
        language_preference: Optional[str] = None,
        detected_language: Optional[str] = None,
        stt_metadata: Optional[Dict[str, Any]] = None,
        avg_logprob: Optional[float] = None,
        no_speech_prob: Optional[float] = None,
        effective_cart: Optional[List[Dict[str, Any]]] = None,
        merged_ui: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates PartialTranscriptGate and, when a stable prefix is ready, runs a
        strictly read-only prefill (max_tokens=0, cache_prompt=True) on llama-server
        without mutating memory, cart, or POS state.
        """
        raw_flag = (os.getenv("PRASADAM_INCREMENTAL_PREFILL_ENABLED", "false") or "false").strip().lower()
        if raw_flag in {"0", "false", "no", "off", "disabled"}:
            return {"prefilled": False, "reason": "disabled"}

        decision = partial_transcript_gate.evaluate(
            session_id=session_id,
            utterance_id=utterance_id,
            transcript=partial_transcript,
            transcript_version=transcript_version,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
        )
        if not decision.should_prefill:
            return {
                "prefilled": False,
                "reason": decision.reason,
                "transcript_version": decision.transcript_version,
                "stable_prefix": decision.stable_prefix,
                "revision_detected": decision.revision_detected,
            }

        primary_provider_cfg = self.model_adapter._get_primary_provider()
        if primary_provider_cfg not in ("llama_server", "lm_studio"):
            return {"prefilled": False, "reason": f"unsupported_provider:{primary_provider_cfg}"}

        prompt_variant = (os.getenv("PRASADAM_PROMPT_VARIANT", "D") or "D").strip().upper()
        memory = self.memory_manager.get_memory(session_id)
        stable_tool_cache = self._use_stable_tool_schema_cache(primary_provider_cfg, "generate_content")
        system_prompt = self._build_system_prompt(variant=prompt_variant)
        history_max_turns = self._resolve_layer_b_max_turns(
            variant=prompt_variant,
            stable_cache=stable_tool_cache,
        )
        history_messages, retained_layer_c, _ = memory.build_history_and_retained_layer_c(
            max_turns=history_max_turns,
            preserve_prompt_user_content=stable_tool_cache,
        )
        layer_c_context = self._build_layer_c_live_context(
            memory=memory,
            effective_cart=list(effective_cart or []),
            merged_ui=dict(merged_ui or {"screen": memory.active_screen or "home"}),
            language_preference=language_preference or "AUTO",
            detected_language=detected_language,
            stt_metadata=stt_metadata,
        )
        prefill_user_content, _ = self._format_user_turn_with_layer_c_delta(
            raw_msg=decision.stable_prefix,
            layer_c=layer_c_context,
            language_preference=language_preference or "AUTO",
            previous_layer_c=retained_layer_c,
        )
        messages = history_messages + [{"role": "user", "content": prefill_user_content}]
        tools = list(TOOL_DECLARATIONS)

        partial_transcript_gate.record_prefilled_prompt(session_id, utterance_id, prefill_user_content)
        res = self.model_adapter.prefill_with_tools(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            timeout=5.0,
            cancel_check=lambda: partial_transcript_gate.is_superseded(
                session_id, utterance_id, decision.transcript_version
            ),
        )
        return {
            "prefilled": bool(res.get("ok")),
            "reason": decision.reason,
            "transcript_version": decision.transcript_version,
            "stable_prefix": decision.stable_prefix,
            "revision_detected": decision.revision_detected,
            "prefill_metrics": res,
        }

    def warm_prefix_cache(
        self,
        prompt_variant: Optional[str] = None,
        *,
        force: bool = False,
    ) -> Dict[str, Any]:
        """
        Primes the static System + Tool schema prefix boundary in local APC-enabled
        runtimes (such as mlx_vlm with hybrid checkpoint APC) by issuing minimal
        1-token probes that diverge right at `<|turn>user` and at `LIVE AUTHORITATIVE CART:`.
        """
        if not force:
            if os.getenv("PYTEST_CURRENT_TEST"):
                return {"skipped": "pytest"}
            raw_flag = os.getenv("PRASADAM_WARM_PREFIX_CACHE", "true").strip().lower()
            if raw_flag in {"0", "false", "no", "off", "disabled"}:
                return {"skipped": "disabled"}

        primary = self.model_adapter._get_primary_provider()
        if primary not in ("lm_studio", "llama_server"):
            return {"skipped": f"provider:{primary}"}

        resolved_variant = (prompt_variant or os.getenv("PRASADAM_PROMPT_VARIANT", "A") or "A").strip().upper()
        system_prompt = self._build_system_prompt(variant=resolved_variant)
        tools = list(TOOL_DECLARATIONS) if self._use_stable_tool_schema_cache(primary, "generate_content") else []

        probes = [
            "WARMUP_PREFIX_A. Reply with only the word OK.",
            "LIVE KIOSK CONTEXT:\nWARMUP_PREFIX_B\n\nCUSTOMER MESSAGE:\nReply with only the word Hello.",
            (
                "LIVE KIOSK CONTEXT:\n"
                "LANGUAGE PREFERENCE: AUTO\n"
                'INTERACTION STATE:{"customer_language":"en","language_preference":"AUTO"}\n'
                'CURRENTLY DISPLAYED OPTIONS:{"screen":"home"}\n'
                "LIVE AUTHORITATIVE CART:__apc_warm_1__\n\nCUSTOMER MESSAGE:\nReply with only the word OK."
            ),
            (
                "LIVE KIOSK CONTEXT:\n"
                "LANGUAGE PREFERENCE: AUTO\n"
                'INTERACTION STATE:{"customer_language":"en","language_preference":"AUTO"}\n'
                'CURRENTLY DISPLAYED OPTIONS:{"screen":"home"}\n'
                "LIVE AUTHORITATIVE CART:empty\n\nCUSTOMER MESSAGE:\nReply with only the word Hello."
            ),
            "WARMUP_PREFIX_C. Reply with only the word OK.",
        ]
        probe_stats: List[Dict[str, Any]] = []
        for idx, msg_txt in enumerate(probes):
            res = self.model_adapter.generate_with_tools(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": msg_txt}],
                tools=tools,
                temperature=0.0,
                max_tokens=1,
                tool_choice="auto",
                retry_transient=False,
                record_backoff=False,
            )
            usage = res.get("usage") or {}
            prefilled_for_warmup = bool(
                res.get("ok")
                or res.get("finish_reason") == "REASONING_ONLY"
                or res.get("primary_finish_reason") == "REASONING_ONLY"
            )
            probe_stats.append({
                "probe": idx + 1,
                "ok": bool(res.get("ok")),
                "warmed": prefilled_for_warmup,
                "prompt_tokens": usage.get("prompt_tokens"),
                "cached_tokens": usage.get("cached_tokens"),
                "error": None if prefilled_for_warmup else res.get("error"),
            })
            if not prefilled_for_warmup:
                break
        return {"variant": resolved_variant, "probes": probe_stats}

    def _verify_response_facts(self, spoken: str, exec_ctx: TurnExecutionContext) -> tuple[bool, str]:
        """
        Deterministically verifies final spoken text against catalog prices,
        availability rules, live cart totals, payment boundaries, and tool provenance.
        Separates factual validity from operation provenance so tool-less plain-text
        answers cannot silently pose as completed browse, clarification, or cart actions.
        """
        text = (spoken or "").strip()
        if len(text) < 2:
            return False, "Response was empty."

        lower = text.lower()
        # Reject false claim that payment/order has already been finalized inside conversation loop
        if exec_ctx.last_intent in {"checkout", "checkout_confirmed", "select_payment"} and any(
            claim in lower for claim in ["payment successful", "order has been placed", "order placed successfully", "payment complete"]
        ):
            return False, "Do not claim payment is completed; payment is not finalized until the order is confirmed."

        # Reuse authoritative factual check for prices, unavailable/hallucinated items, and cart totals
        cnt, tot = calculate_cart_totals(exec_ctx.cart)
        action_marker = exec_ctx.last_intent or (
            "add_to_cart" if exec_ctx.cart_mutated_in_turn else "inquiry"
        )
        # Allow unavailable mention when any tool explicitly saw rejection, unavailability, or not-found items
        act_status = "rejected" if any(
            not t.get("ok")
            or any(
                marker in (t.get("summary") or "") and f"{marker}0" not in (t.get("summary") or "")
                for marker in ("rejected=", "unavail=", "not_found=")
            )
            for t in exec_ctx.tool_trace
        ) else "success"

        decision = exec_ctx.resolve_turn_decision()
        ok, detailed_reason = CashierResponseGenerator._validate_spoken_menu_facts_detailed(
            text,
            expected_items=exec_ctx.last_browse_options,
            action_result={"action": action_marker, "status": act_status},
            cart_snapshot={"cart_count": cnt, "cart_total": tot} if (exec_ctx.cart_mutated_in_turn or exec_ctx.last_intent in {"view_cart", "checkout"}) else None,
            evidence_context=decision.allowed_facts,
        )
        if not ok:
            if detailed_reason != "price_name_availability_or_cart_mismatch":
                ev_recs = (decision.allowed_facts or {}).get("evidence_records") or []
                unk_sample = []
                for rec in ev_recs:
                    if isinstance(rec, dict) and rec.get("unknown_candidate_names"):
                        unk_sample.extend(rec["unknown_candidate_names"][:5])
                extra_unk = f" Unconfirmed/variable items: {', '.join(unk_sample)}." if unk_sample else ""
                return False, f"{detailed_reason}{extra_unk}"
            return (
                False,
                f"Detected inaccurate price, unavailable dish recommendation, truncated dish name, or wrong cart total (authoritative cart_count={cnt}, cart_total=₹{tot:.0f}).",
            )

        has_tools = bool(exec_ctx.tool_trace)
        has_committed_pos_mutation = bool(
            exec_ctx.cart_mutated_in_turn
            and any(
                isinstance(op, dict)
                and op.get("state") == "completed"
                and int(op.get("applied_count") or 0) > 0
                for op in (getattr(exec_ctx, "pos_operations", None) or [])
            )
        )
        has_committed_add_action = bool(
            has_committed_pos_mutation
            and any(
                isinstance(a, dict) and a.get("type") == "add_to_cart"
                for a in (exec_ctx.ui_actions or [])
            )
        )
        # Distinguish POS cart add/mutation claims from culinary ingredient phrases
        # (e.g., "prepared without added sugar", "no added oil").
        has_culinary_added_only = bool(
            re.search(r"\b(?:without|no|with)\s+added\b", lower)
            or re.search(
                r"\badded\s+(?:sugar|salt|ghee|oil|butter|cheese|paneer|spices|ingredients|preservatives|flavou?rs?)\b",
                lower,
            )
        )
        claims_cart_add = bool(
            (
                (
                    re.search(r"(?<!without\s)(?<!no\s)(?<!with\s)\badded\b", lower)
                    and not has_culinary_added_only
                )
                or re.search(r"\b(?:placed|put)\s+(?:in|into)\s+your\s+(?:cart|order|tray)\b", lower)
                or "ಸೇರಿಸಲಾಗಿದೆ" in text
            )
        )
        claims_cart_mutation = bool(
            claims_cart_add
            or re.search(r"\b(?:removed\s+from|cleared\s+your\s+cart|updated\s+your\s+cart|cart\s+has\s+been\s+updated)\b", lower)
            or any(m in lower for m in ("removed ", "cleared your cart"))
            or any(kn_m in text for kn_m in ("ತೆಗೆದುಹಾಕಲಾಗಿದೆ", "ಬದಲಿಸಲಾಗಿದೆ", "ಖಾಲಿ ಮಾಡಲಾಗಿದೆ"))
        )
        claims_ui_display = any(
            m in lower
            for m in (
                "here are our ",
                "here are the ",
                "here is our ",
                "here is the ",
                "here's our ",
                "scroll through",
                "choose what you'd like",
                "take a look at",
                "feel free to explore",
                "on your screen",
                "on the screen",
                "i've opened",
                "opened the ",
                "showing the ",
                "showing our ",
                "ಇಲ್ಲಿ ನಮ್ಮ",
                "ತೋರಿಸುತ್ತಿದ್ದೇನೆ",
                "ನೋಡಿ ನಿಮಗೆ",
            )
        )
        has_display_or_nav_action = bool(
            (decision.actions and any(isinstance(a, dict) and a.get("type") in {"navigate", "open_product", "go_back"} for a in decision.actions))
            or decision.decision_type == "clarify"
            or getattr(exec_ctx, "_browse_selection_in_turn", False)
        )

        if not has_tools:
            if claims_cart_mutation:
                return (
                    False,
                    "No POS tool executed this turn. You MUST NEVER announce an item was added or that the cart changed without calling and committing a POS tool (`find_and_order_items`, `modify_cart`, `resolve_clarification`, or `checkout_control`).",
                )
            mentions_currency = bool(re.search(r"(?:₹\s*\d+|\b\d+\s*(?:rupees|rs\.?|inr)\b)", lower))
            mentions_catalog_dish = any(
                len((it.get("name") or "").strip()) >= 4
                and (
                    re.search(
                        r"(?<![a-z0-9])" + re.escape((it.get("name") or "").strip().lower()) + r"(?:e?s)?(?![a-z0-9])",
                        lower,
                    )
                    or (
                        it.get("kannadaName")
                        and str(it.get("kannadaName")).strip() in text
                    )
                )
                for it in self.all_items.values()
                if isinstance(it, dict)
            )
            offers_or_asks_choice = any(
                m in lower
                for m in (
                    "which would you like",
                    "which one",
                    "would you like to add",
                    "we have ",
                    "here are ",
                    "here is ",
                    "showing ",
                    "scroll through",
                    "choose what you",
                    "take a look",
                    "feel free to explore",
                    "added to your",
                    "removed from your",
                    "cart total",
                    "cleared your cart",
                    "ಯಾವುದು ಬೇಕು",
                    "ನಮ್ಮಲ್ಲಿ",
                    "ಲಭ್ಯವಿದೆ",
                    "ಸೇರಿಸಲಾಗಿದೆ",
                )
            )
            section_or_cat_titles = [
                str(meta.get("canonical_name") or meta.get("title_english") or "").strip().lower()
                for meta in list((exec_ctx.section_meta or {}).values()) + list((exec_ctx.category_meta or {}).values())
                if isinstance(meta, dict)
            ]
            # Dynamically derive individual catalogue section/category tokens (incl. plural forms) without hardcoded phrase lists
            catalogue_domain_tokens = set()
            for title_val in section_or_cat_titles:
                for raw_tok in re.findall(r"[a-z]+", title_val):
                    if len(raw_tok) >= 4 and raw_tok not in {"south", "north", "indian", "items", "special", "main", "course", "sides", "fried"}:
                        catalogue_domain_tokens.add(raw_tok)
                        catalogue_domain_tokens.add(f"{raw_tok}s")
                        if raw_tok.endswith("s") and len(raw_tok) > 4:
                            catalogue_domain_tokens.add(raw_tok[:-1])
            mentions_menu_group = any(
                len(t) >= 4 and re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", lower)
                for t in (section_or_cat_titles + sorted(catalogue_domain_tokens))
            )
            claims_section_or_availability = any(
                m in lower
                for m in ("available", "section", "menu", "options", "items", "dishes", "showing", "opened", "check out", "scroll", "choose")
            )
            is_unavail_refusal = any(
                m in lower
                for m in ("don't serve", "do not serve", "don't carry", "do not carry", "don't have", "do not have", "not on our menu", "not available")
            )
            has_pending_clar = bool(
                exec_ctx.memory.get_clarification_state() or exec_ctx.memory.get_browse_selection()
            )
            has_unproven_attr_claim = CashierResponseGenerator._has_unproven_toolless_attribute_claim(text)
            if (
                mentions_currency
                or mentions_catalog_dish
                or has_unproven_attr_claim
                or claims_ui_display
                or (mentions_menu_group and claims_section_or_availability and not is_unavail_refusal)
                or (offers_or_asks_choice and (mentions_menu_group or has_pending_clar or "menu" in lower or "options" in lower or "tea" in lower or "coffee" in lower or "dosa" in lower))
            ):
                return (
                    False,
                    "No POS tool executed this turn. You MUST call a POS tool (`browse_or_search_menu`, `find_and_order_items`, `resolve_clarification`, `modify_cart`, `navigate_kiosk`, `get_item_details`, or `get_cart_and_compare`) rather than answering about dishes, prices, categories, cart state, or clarifications in plain text.",
                )
        else:
            if claims_ui_display and not has_display_or_nav_action:
                return (
                    False,
                    "Cannot announce a menu or category as displayed without a successful navigation or display action (`navigate_kiosk` / `browse_or_search_menu`). Complete navigation first or inform the customer honestly.",
                )
            if claims_cart_add and not has_committed_add_action:
                return (
                    False,
                    "Spoken response claimed an item was added to the cart, but no POS `add_to_cart` mutation was committed.",
                )
            if claims_cart_mutation and not has_committed_pos_mutation:
                return (
                    False,
                    "Spoken response claimed a cart mutation, but no POS cart operation was committed this turn.",
                )
            # Partial-success / tool-failure guard: uncommitted/unavailable/not-found items
            # from executed tools must never be announced as added.
            if claims_cart_add:
                failed_queries: List[str] = []
                for rnd in (getattr(exec_ctx, "round_tool_outcomes", None) or []):
                    for o in rnd:
                        res_obj = o.get("result")
                        if not isinstance(res_obj, dict):
                            continue
                        for nf in (res_obj.get("not_found") or []):
                            if isinstance(nf, str) and nf.strip():
                                failed_queries.append(nf.strip().lower())
                        for uv in (res_obj.get("unavailable") or []):
                            if isinstance(uv, dict) and uv.get("query"):
                                failed_queries.append(str(uv["query"]).strip().lower())
                        for rj in (res_obj.get("rejected") or []):
                            if isinstance(rj, dict) and (rj.get("name") or rj.get("query")):
                                failed_queries.append(str(rj.get("name") or rj.get("query")).strip().lower())
                committed_names = {
                    str((a.get("payload") or {}).get("name") or "").strip().lower()
                    for a in (exec_ctx.ui_actions or [])
                    if isinstance(a, dict) and a.get("type") == "add_to_cart"
                }
                for fq in failed_queries:
                    if not fq or fq in committed_names:
                        continue
                    if re.search(r"(?<![a-z0-9])" + re.escape(fq) + r"(?:e?s)?(?![a-z0-9])", lower):
                        # Only allow mentioning the failed query if paired with clear refusal/unavailability context
                        has_unavail_marker = any(
                            neg in lower
                            for neg in (
                                "not available",
                                "unavailable",
                                "couldn't add",
                                "could not add",
                                "cannot add",
                                "not on our menu",
                                "don't carry",
                                "don't serve",
                                "don't have",
                                "was not added",
                                "were not added",
                                "isn't available",
                                "aren't available",
                            )
                        )
                        if not has_unavail_marker:
                            return (
                                False,
                                f"Partial/failed POS outcome: '{fq}' was NOT committed to the cart and cannot be included in the add confirmation.",
                            )
            unresolved_order_ambig = (
                any(
                    o.get("name") == "browse_or_search_menu"
                    and (o.get("args") or {}).get("mode", "browse") == "order"
                    and (o.get("result") or {}).get("resolution_status") in {"ambiguous", "pack_ambiguity"}
                    for rnd in exec_ctx.round_tool_outcomes
                    for o in rnd
                )
                and exec_ctx.target_screen is None
                and not exec_ctx.cart_mutated_in_turn
            )
            if unresolved_order_ambig or exec_ctx.has_unresolved_browse_navigation(
                starting_screen=exec_ctx._starting_screen,
                starting_category=exec_ctx.memory.active_category,
                starting_section=exec_ctx.memory.active_section,
            ):
                if decision.decision_type == "conversational_response":
                    return (
                        False,
                        "Menu discovery or ambiguity requires committing the screen transition via `navigate_kiosk` before replying.",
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

    def _try_build_fast_post_tool_reply(
        self,
        *,
        exec_ctx: TurnExecutionContext,
        memory: SessionConversationMemory,
        raw_msg: str,
        language_preference: str,
        starting_screen: Optional[str],
        starting_category: Optional[str],
        starting_section: Optional[str],
    ) -> Optional[str]:
        """
        Deterministically formats a concise, verified cashier reply after Round 1+
        when PRASADAM_FAST_POST_TOOL_REPLY=true and backend tools already produced
        complete authoritative state without partial failures or knowledge queries.
        """
        return build_fast_post_tool_reply(
            exec_ctx=exec_ctx,
            memory=memory,
            prefer_kn=self._prefer_kannada_fallback(raw_msg, language_preference),
            starting_screen=starting_screen,
            starting_category=starting_category,
            starting_section=starting_section,
            verify_fn=self._verify_response_facts,
        )

    @staticmethod
    def _format_verified_outcome_summary(exec_ctx: TurnExecutionContext, *, prefer_kn: bool) -> str:
        return format_verified_outcome_summary(exec_ctx, prefer_kn=prefer_kn)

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
