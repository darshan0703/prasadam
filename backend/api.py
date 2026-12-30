import os
import re
import hashlib
import json
import uuid
import time
import queue
import base64
import asyncio
import threading
import contextvars
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

# Authoritatively load environment variables before initializing adapters
load_dotenv(Path(__file__).parent / ".env", override=False)

_raw_log_level = os.getenv("PRASADAM_LOG_LEVEL", "").strip().upper()
_debug_logs_enabled = os.getenv("PRASADAM_DEBUG_LOGS", "false").strip().lower() in {"1", "true", "yes", "on", "debug"}
_configured_log_level = getattr(logging, _raw_log_level, logging.DEBUG if _debug_logs_enabled else logging.INFO)

logging.basicConfig(
    level=_configured_log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("prasadam.api")

from fastapi import FastAPI, HTTPException, Header, Query, Request, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cart_engine import apply_cart_actions, calculate_cart_totals
from conversation_service import (
    PrasadamConversationEngine,
    MessageRequest,
    KioskResponse,
    TurnCancelledError,
)
from tts_service import kokoro_tts, KokoroTTSAPIError, GoogleCloudTTSAPIError
from multilingual_stt_service import multilingual_stt_service
from behavior_learning import behavior_learning_engine, canonical_page_key
from behavior_events_store import (
    behavior_event_store,
    is_behavior_auto_learning_active,
    is_behavior_auto_learning_configured,
    is_behavior_tracking_enabled,
)
from interaction_archive import interaction_archive
from partial_transcript_gate import partial_transcript_gate
from menu_postgres_store import menu_postgres_store
from stt_vocabulary_builder import dynamic_stt_vocab_builder
from perf_instrumentation import (
    is_perf_enabled,
    is_perf_verbose,
    perf_logger,
    perf_store,
    perf_span,
    start_perf_context,
    end_perf_context,
    get_current_perf_record,
    sanitize_interaction_id,
    build_compact_header_payload,
    log_sla_breach_if_needed,
)


def _should_enforce_lm_studio_startup_readiness() -> bool:
    adapter = conversation_engine.model_adapter
    if adapter._get_primary_provider() != "lm_studio":
        return False
    if os.getenv("PYTEST_CURRENT_TEST") and not adapter._parse_bool(
        os.getenv("PRASADAM_TEST_LM_STUDIO_READINESS"), default=False
    ):
        return False
    return True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup/shutdown lifecycle: verifies LM Studio readiness (when not pre-verified by launcher) and pre-warms TTS/STT/LLM caches."""
    if _should_enforce_lm_studio_startup_readiness():
        adapter = conversation_engine.model_adapter
        if adapter._parse_bool(os.getenv("PRASADAM_LM_STUDIO_PREVERIFIED"), default=False):
            adapter.last_lm_studio_readiness_ok = True
            adapter.last_lm_studio_readiness_error = None
            logger.info("LM Studio readiness pre-verified by start_prasadam.sh; skipping duplicate startup check.")
        else:
            readiness = adapter.ensure_lm_studio_model_ready(allow_recovery=False)
            if not readiness.get("ok"):
                err = readiness.get("error") or (
                    f"LM Studio is not ready for configured model '{adapter._get_lm_studio_model()}' "
                    f"at {adapter._get_lm_studio_context_length()} context length"
                )
                logger.critical("Backend startup aborted: %s", err)
                raise RuntimeError(err)

    def _warm():
        kokoro_tts.warm_up()
        logger.info("Pre-warmed Kokoro English TTS (%s) and greeting audio caches.", kokoro_tts.default_voice)
        multilingual_stt_service.warm_up_english_model()
        try:
            conversation_engine.warm_prefix_cache()
        except Exception as e:
            logger.warning("LLM prefix cache warmup notice: %s", e)

    threading.Thread(target=_warm, daemon=True).start()
    threading.Thread(target=menu_postgres_store.ensure_synced_best_effort, daemon=True).start()
    yield
    behavior_event_store.close(timeout=2.0)
    interaction_archive.close(timeout=2.0)


app = FastAPI(
    title="TheAtom Prasadam API",
    description="Backend service for Prasadam Hotel Restaurant Kiosk",
    version="1.0.0",
    lifespan=lifespan,
)

# Concurrency lock ensuring atomic operations across session carts and orders
cart_lock = threading.RLock()

# Enable CORS for local Vite dev server and kiosk instances
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_http_activity(request: Request, call_next):
    path = request.url.path
    if not is_perf_enabled() or path.startswith(("/menu-items/", "/sections/", "/perf/")):
        start_time = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        if not path.startswith(("/menu-items/", "/sections/")):
            logger.debug("HTTP %s %s -> %s (%.1fms)", request.method, path, response.status_code, duration_ms)
        return response

    raw_iid = request.headers.get("x-interaction-id") or request.query_params.get("interaction_id")
    session_hdr = request.headers.get("x-session-id") or request.query_params.get("session_id")
    interaction_id = sanitize_interaction_id(raw_iid) if raw_iid else None

    token = None
    rec = None
    if interaction_id is not None:
        started = start_perf_context(interaction_id=interaction_id, session_id=session_hdr)
        if started is not None:
            rec, token = started
    elif path in {"/message", "/message/stream", "/tts", "/stt", "/clarification/resolve"}:
        started = start_perf_context(interaction_id=None, session_id=session_hdr)
        if started is not None:
            rec, token = started

    t0 = time.perf_counter()
    if rec is not None:
        request.state.interaction_id = rec.interaction_id
        request.state.t_http_received = t0
    try:
        response = await call_next(request)
        duration_ms = (time.perf_counter() - t0) * 1000.0
        if rec is not None:
            if path != "/message/stream":
                rec.record_endpoint(path=path, method=request.method, status_code=response.status_code, duration_ms=duration_ms)
                rec.add_span(
                    stage="api_endpoint",
                    operation=f"{request.method} {path}",
                    duration_ms=duration_ms,
                    meta={"status_code": response.status_code},
                )
            response.headers["X-Interaction-ID"] = rec.interaction_id
            if path in {"/message", "/tts", "/stt", "/clarification/resolve"}:
                try:
                    response.headers["X-Perf-Backend"] = build_compact_header_payload(rec, path)
                    if path in {"/message", "/clarification/resolve"} and not getattr(request.state, "perf_summary_logged", False):
                        perf_logger.info("\n%s", rec.format_performance_summary())
                        if is_perf_verbose():
                            perf_logger.info("[PERF_REPORT]\n%s", rec.format_table())
                    elif path == "/tts" and is_perf_verbose():
                        perf_logger.info("[PERF_REPORT]\n%s", rec.format_table())
                except Exception as perf_exc:
                    logger.warning("Perf middleware serialization notice: %s", perf_exc)
        logger.debug("HTTP %s %s -> %s (%.1fms)", request.method, path, response.status_code, duration_ms)
        return response
    finally:
        end_perf_context(token)


@app.get("/perf/trace/{interaction_id}")
def get_perf_trace(interaction_id: str):
    """Diagnostic-only endpoint returning structured timing spans for one interaction_id."""
    if not is_perf_enabled():
        raise HTTPException(status_code=404, detail="Performance instrumentation is disabled")
    rec = perf_store.get(interaction_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"No perf trace found for interaction '{interaction_id}'")
    return {"success": True, "trace": rec.summarize()}


@app.get("/perf/recent")
def get_recent_perf_traces(limit: int = Query(15, ge=1, le=50)):
    """Diagnostic-only endpoint returning recent interaction perf summaries."""
    if not is_perf_enabled():
        raise HTTPException(status_code=404, detail="Performance instrumentation is disabled")
    return {"success": True, "count": limit, "traces": perf_store.recent(limit=limit)}

# Mount frontend public assets for direct static resolution
_public_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../frontend/public"))
if os.path.exists(_public_dir):
    _menu_items_dir = os.path.join(_public_dir, "menu-items")
    if os.path.exists(_menu_items_dir):
        app.mount("/menu-items", StaticFiles(directory=_menu_items_dir), name="menu-items")
    _sections_dir = os.path.join(_public_dir, "sections")
    if os.path.exists(_sections_dir):
        app.mount("/sections", StaticFiles(directory=_sections_dir), name="sections")

# Active session tracking
active_sessions: Dict[str, Dict[str, Any]] = {}

# Session carts tracking: session_id -> list of cart items
session_carts: Dict[str, List[Dict[str, Any]]] = {}

# Session screens tracking: session_id -> current screen, sequence, extra data
session_screens: Dict[str, Dict[str, Any]] = {}

# Completed order records tracking: order_id/order_number -> order dict
order_records: Dict[str, Dict[str, Any]] = {}

# Idempotency stores for cart and order operations
processed_cart_idempotency: Dict[str, Dict[str, Any]] = {}
processed_order_idempotency: Dict[str, Dict[str, Any]] = {}

# Canonical Menu Catalogue, Groups, and 19 Original Sections (imported from menu_data)
from menu_data import (
    MENU_STRUCTURE,
    VALID_SECTION_IDS,
    SECTION_ITEMS_DB,
    REVIEW_ITEMS_DB,
    ALL_ITEMS_BY_ID,
)

# Authoritative conversational AI engine grounded with canonical menu catalogue
conversation_engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
logger.info(
    "LLM provider configuration: primary=%s, lm_studio_model=%s, lm_studio_base_url=%s, fallback_enabled=%s, fallback_provider=%s",
    conversation_engine.model_adapter._get_primary_provider(),
    conversation_engine.model_adapter._get_lm_studio_model(),
    conversation_engine.model_adapter._get_lm_studio_base_url(),
    conversation_engine.model_adapter._is_fallback_enabled(),
    conversation_engine.model_adapter._get_fallback_provider(),
)


def _resolve_session_id(
    body_session_id: Optional[str] = None,
    header_session_id: Optional[str] = None,
    query_session_id: Optional[str] = None
) -> str:
    """Helper to resolve session ownership consistently across body, header, and query."""
    sid = body_session_id or header_session_id or query_session_id or "default"
    return sid.strip() if sid else "default"


def _calculate_cart_totals(cart: List[Dict[str, Any]]) -> tuple[int, float]:
    """Computes authoritative item count and sum total from line items."""
    return calculate_cart_totals(cart)


class AddToCartItemRequest(BaseModel):
    item_id: str
    name: Optional[str] = None
    price: Optional[float] = None
    quantity: int = 1
    session_id: Optional[str] = None
    idempotency_key: Optional[str] = None


class UpdateCartItemRequest(BaseModel):
    item_id: Optional[str] = None
    item_index: Optional[int] = None
    action: str = "increase"  # "increase", "decrease", "remove", "set_quantity"
    quantity: Optional[int] = None
    session_id: Optional[str] = None
    idempotency_key: Optional[str] = None


class CompleteOrderRequest(BaseModel):
    session_id: Optional[str] = None
    payment_method: str = "demo_upi"
    customer_name: Optional[str] = None
    idempotency_key: Optional[str] = None


class ClarificationResolveRequest(BaseModel):
    item_id: str
    order_quantity: Optional[int] = None
    session_id: Optional[str] = None
    idempotency_key: Optional[str] = None


class ClarificationCancelRequest(BaseModel):
    session_id: Optional[str] = None


@app.get("/health")
def health():
    if _should_enforce_lm_studio_startup_readiness():
        adapter = conversation_engine.model_adapter
        if adapter.last_lm_studio_readiness_ok is None:
            adapter.ensure_lm_studio_model_ready(allow_recovery=False)
        if adapter.last_lm_studio_readiness_ok is False:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "service": "TheAtom Prasadam Kiosk API",
                    "version": "1.0.0",
                    "lm_studio_ready": False,
                    "error": adapter.last_lm_studio_readiness_error or "LM Studio model is misconfigured or unloaded",
                },
            )
    return {
        "status": "running",
        "service": "TheAtom Prasadam Kiosk API",
        "version": "1.0.0"
    }


@app.post("/session/start")
def start_session(raw_req: Request = None):
    """Initializes an authoritative isolated session for the kiosk customer."""
    session_id = str(uuid.uuid4())
    session_data = {
        "session_id": session_id,
        "created_at": time.time(),
        "status": "active"
    }
    with cart_lock:
        active_sessions[session_id] = session_data
        session_carts[session_id] = []
        session_screens[session_id] = {
            "screen": "home",
            "seq": 0,
            "extra": {},
            "updated_at": session_data["created_at"],
        }

    # Initialize fresh conversation memory and state isolated to this session
    conversation_engine.memory_manager.get_memory(session_id).reset_session()
    conversation_engine.sync_state_snapshot(session_id)

    req_hdr = (raw_req.headers.get("x-kiosk-mode", "") if raw_req else "").strip().lower()
    prev_sid_hdr = (raw_req.headers.get("x-previous-session-id", "") if raw_req else "").strip() or None
    learning_mode = behavior_learning_engine.register_session(
        session_id,
        client_requested_test=(req_hdr == "test"),
        client_claimed_mode=req_hdr or None,
    )
    session_data["learning_mode"] = learning_mode
    behavior_event_store.record_session_started(
        session_id=session_id,
        previous_session_id=prev_sid_hdr,
        channel="touch",
    )
    kiosk_id_hdr = (raw_req.headers.get("x-kiosk-id", "") if raw_req else "").strip() or None
    consent_hdr = raw_req.headers.get("x-recording-consent") if raw_req else None
    interaction_archive.record_session_start(
        session_id=session_id,
        kiosk_id=kiosk_id_hdr,
        channel="touch",
        app_version=app.version,
        provider=conversation_engine.model_adapter._get_primary_provider(),
        consent_header=consent_hdr,
        is_test_mode=(learning_mode == "test"),
        metadata={"previous_session_id": prev_sid_hdr} if prev_sid_hdr else None,
    )

    # Silently verify/preload the configured LM Studio model in the background without blocking kiosk startup
    conversation_engine.model_adapter.preload_lm_studio_model_async()

    return {
        "success": True,
        "session_id": session_id,
        "message": "Welcome to Prasadam",
        "greeting": "ನಮಸ್ಕಾರ! ಪ್ರಸಾದಂಗೆ ಸ್ವಾಗತ. ನಿಮಗೆ ಏನು ಬೇಕು?",
        "created_at": session_data["created_at"],
        "learning_mode": learning_mode,
    }


def _record_behavior_navigation(
    *,
    session_id: str,
    prev_entry: Optional[Dict[str, Any]],
    curr_screen: Optional[str],
    curr_extra: Optional[Dict[str, Any]],
    source: str,
) -> None:
    """Records a deduplicated anonymous navigation transition using existing page/menu IDs."""
    prev_map = prev_entry or {}
    prev_extra = prev_map.get("extra") or {}
    prev_page = canonical_page_key(
        prev_map.get("screen"),
        category_id=prev_extra.get("category_id") or prev_extra.get("category"),
        section_id=prev_extra.get("section_id") or prev_extra.get("section"),
        item_id=prev_extra.get("item_id") or prev_extra.get("selected_item_id"),
    )
    ex = curr_extra or {}
    curr_cat = ex.get("category_id") or ex.get("category")
    curr_sec = ex.get("section_id") or ex.get("section")
    curr_item = ex.get("item_id") or ex.get("selected_item_id")
    curr_page = canonical_page_key(
        curr_screen,
        category_id=curr_cat,
        section_id=curr_sec,
        item_id=curr_item,
    )
    if prev_page and curr_page and prev_page != curr_page:
        behavior_learning_engine.record_navigation(
            session_id=session_id,
            prev_page=prev_page,
            curr_page=curr_page,
            category_id=curr_cat,
            section_id=curr_sec,
            item_id=curr_item,
            source=source,
        )
    if curr_page and prev_page != curr_page:
        behavior_event_store.record_view_or_navigation(
            session_id=session_id,
            prev_page=prev_page,
            curr_page=curr_page,
            category_id=curr_cat,
            subcategory_id=curr_sec,
            item_id=curr_item,
            channel="touch" if source == "touch" else "voice",
            manual_navigation=(source == "touch"),
        )


@app.post("/screen")
def update_screen(request: Dict[str, Any], raw_req: Request = None):
    """
    Synchronizes the customer's current screen context with the backend
    so the conversational engine can contextualize natural spoken requests.
    """
    screen = request.get("screen")
    if not screen:
        return {"success": False, "message": "screen is required"}

    session_id = _resolve_session_id(
        body_session_id=request.get("session_id"),
        header_session_id=raw_req.headers.get("x-session-id") if raw_req else None,
    )

    prev_entry_snapshot: Optional[Dict[str, Any]] = None
    curr_extra_snapshot: Dict[str, Any] = {}
    with cart_lock:
        if session_id not in session_screens:
            session_screens[session_id] = {"screen": "home", "seq": 0, "extra": {}}

        prev_entry_snapshot = dict(session_screens[session_id])
        last_seq = session_screens[session_id].get("seq", 0)
        seq = int(request.get("seq")) if request.get("seq") is not None else (last_seq + 1)
        if seq >= last_seq:
            curr_extra_snapshot = {k: v for k, v in request.items() if k not in {"screen", "seq", "session_id"}}
            session_screens[session_id] = {
                "screen": screen,
                "seq": seq,
                "extra": curr_extra_snapshot,
                "updated_at": time.time(),
            }
            is_valid = True
        else:
            is_valid = False

    if not is_valid:
        return {
            "success": True,
            "screen": session_screens[session_id].get("screen"),
            "stale_ignored": True,
            "seq": session_screens[session_id].get("seq"),
        }

    conversation_engine.sync_ui_screen(
        session_id,
        screen,
        session_screens[session_id].get("extra", {}),
    )
    _record_behavior_navigation(
        session_id=session_id,
        prev_entry=prev_entry_snapshot,
        curr_screen=screen,
        curr_extra=curr_extra_snapshot,
        source="touch",
    )

    return {
        "success": True,
        "screen": screen,
        "seq": seq,
        **session_screens[session_id].get("extra", {}),
    }


@app.get("/menu/sections")
def get_menu_sections():
    """Returns the 6 macro groups and 19 canonical original sections."""
    total_sections = sum(len(g["sections"]) for g in MENU_STRUCTURE)
    return {
        "success": True,
        "total_groups": len(MENU_STRUCTURE),
        "total_sections": total_sections,
        "groups": MENU_STRUCTURE
    }


@app.get("/menu/sections/{section_id}/items")
def get_section_items(section_id: str):
    """
    Returns items for a canonical section.
    Respects menu data integrity: returns empty list with status if items are pending restaurant digitization.
    Raises 404 if section_id is not a canonical or digitized section.
    """
    if section_id not in VALID_SECTION_IDS and section_id not in SECTION_ITEMS_DB:
        raise HTTPException(status_code=404, detail=f"Menu section '{section_id}' not found")

    items = SECTION_ITEMS_DB.get(section_id, [])
    return {
        "success": True,
        "section_id": section_id,
        "item_count": len(items),
        "items": items,
        "status": "active" if items else "pending_restaurant_digitization"
    }


@app.get("/menu/review-queue")
def get_review_queue():
    """Returns dishes flagged for human review/confirmation separate from production catalogue."""
    total_review_items = sum(len(items) for items in REVIEW_ITEMS_DB.values())
    return {
        "success": True,
        "total_review_items": total_review_items,
        "sections_requiring_review": len(REVIEW_ITEMS_DB),
        "review_queue": REVIEW_ITEMS_DB
    }


@app.get("/menu/items/{item_id}")
def get_menu_item(item_id: str, source: Optional[str] = None):
    """Returns a single menu item by stable ID from the authentic catalogue."""
    item = menu_postgres_store.get_item(item_id) if source == "postgres" else ALL_ITEMS_BY_ID.get(item_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Menu item '{item_id}' not found")
    return {
        "success": True,
        "item": item,
        "source": "postgres" if source == "postgres" else "catalogue",
    }


@app.get("/menu/postgres-status")
def get_menu_postgres_status(sync: bool = False):
    """Returns the PostgreSQL menu catalogue & structured ingredient sync status."""
    if sync:
        menu_postgres_store.ensure_synced_best_effort()
    return {
        "success": True,
        "menu_postgres": menu_postgres_store.get_status_summary(),
    }


@app.get("/clarification/current")
def get_current_clarification(
    session_id: Optional[str] = Query(None),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
):
    """Returns active pending product clarification or filtered browse selection state for the current session."""
    sid = _resolve_session_id(session_id, x_session_id)
    mem = conversation_engine.memory_manager.get_memory(sid)
    return {
        "success": True,
        "clarification": mem.get_active_display_selection(),
    }


@app.post("/clarification/resolve")
def resolve_clarification_endpoint(
    request: ClarificationResolveRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
):
    """
    Applies touchscreen product selection for the active clarification, preserves
    requested quantity and pack-size safety, mutates cart deterministically via
    apply_cart_actions, and advances any remaining queued ambiguous items.
    """
    from cashier_tools import resolve_session_clarification

    sid = _resolve_session_id(request.session_id, x_session_id)
    with cart_lock:
        if request.idempotency_key:
            idem_key = f"clar:{sid}:{request.idempotency_key}"
            if idem_key in processed_cart_idempotency:
                return processed_cart_idempotency[idem_key]

        if sid not in session_carts:
            session_carts[sid] = []

        mem = conversation_engine.memory_manager.get_memory(sid)
        before_qty_by_id = {
            str(line.get("id")): int(line.get("quantity", 1))
            for line in (session_carts[sid] or [])
            if isinstance(line, dict) and line.get("id")
        }

        def _apply_for_session(actions: List[Dict[str, Any]]) -> Dict[str, Any]:
            snapshot = apply_cart_actions(session_carts[sid], actions, ALL_ITEMS_BY_ID)
            session_carts[sid] = list(snapshot["cart"])
            return snapshot

        res = resolve_session_clarification(
            item_id=request.item_id,
            order_quantity=request.order_quantity,
            all_items=ALL_ITEMS_BY_ID,
            menu_structure=MENU_STRUCTURE,
            section_items_db=SECTION_ITEMS_DB,
            memory=mem,
            apply_actions_fn=_apply_for_session,
        )
        if not res.get("success"):
            raise HTTPException(status_code=400, detail=res.get("error") or "Could not apply clarification selection.")

        conversation_engine.sync_touch_cart(sid, session_carts[sid])
        added_list = [
            it for it in (res.get("added_items") or [])
            if isinstance(it, dict) and it.get("id")
        ]
        if not added_list:
            added_list = [{"id": request.item_id, "quantity": int(request.order_quantity or 1)}]
        for idx, added_entry in enumerate(added_list):
            behavior_learning_engine.record_product_added(
                session_id=sid,
                item_id=added_entry["id"],
                quantity=int(added_entry.get("quantity") or 1),
                page_key="clarification",
                source="touch_clarification",
                idempotency_key=(
                    f"{request.idempotency_key}:{idx}" if request.idempotency_key else None
                ),
            )
        dest_page = canonical_page_key(
            res.get("screen"),
            category_id=res.get("category_id"),
            section_id=res.get("section_id"),
        )
        behavior_event_store.record_cart_mutation_batch(
            session_id=sid,
            applied_ops=[
                {
                    "type": "add_to_cart",
                    "id": added_entry["id"],
                    "quantity": int(added_entry.get("quantity") or 1),
                }
                for added_entry in added_list
            ],
            cart_after=session_carts[sid],
            before_qty_by_id=before_qty_by_id,
            current_page="clarification",
            destination_page=dest_page or "clarification",
            channel="touch",
            subchannel="touch_clarification",
            base_idempotency_key=(
                f"touch_clar:{sid}:{request.idempotency_key}"
                if request.idempotency_key
                else None
            ),
        )
        prev_seq = session_screens.get(sid, {}).get("seq", 0)
        session_screens[sid] = {
            "screen": res["screen"],
            "seq": prev_seq,
            "extra": {
                **({"category_id": res["category_id"]} if res.get("category_id") else {}),
                **({"section_id": res["section_id"]} if res.get("section_id") else {}),
            },
            "updated_at": time.time(),
        }
        mem.record_turn(
            user_utterance=f"[Selected {request.item_id}]",
            assistant_response=res["message"],
            intent="clarify_item" if res.get("clarification") else "add_to_cart",
            target_id=request.item_id,
            screen=res["screen"],
        )

        response_payload = {
            **res,
            "conversation_state": conversation_engine.sync_state_snapshot(sid),
        }
        if request.idempotency_key:
            processed_cart_idempotency[f"clar:{sid}:{request.idempotency_key}"] = response_payload
        return response_payload


@app.post("/clarification/cancel")
def cancel_clarification_endpoint(
    request: Optional[ClarificationCancelRequest] = None,
    session_id: Optional[str] = Query(None),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
):
    """Cancels active clarification cleanly without mutating the cart."""
    from cashier_tools import cancel_session_clarification

    sid = _resolve_session_id(
        (request.session_id if request else None) or session_id,
        x_session_id,
    )
    with cart_lock:
        if sid not in session_carts:
            session_carts[sid] = []
        mem = conversation_engine.memory_manager.get_memory(sid)
        res = cancel_session_clarification(memory=mem, cart=session_carts[sid])
        prev_seq = session_screens.get(sid, {}).get("seq", 0)
        session_screens[sid] = {
            "screen": res["screen"],
            "seq": prev_seq,
            "extra": {
                **({"category_id": res["category_id"]} if res.get("category_id") else {}),
                **({"section_id": res["section_id"]} if res.get("section_id") else {}),
            },
            "updated_at": time.time(),
        }
        return {
            **res,
            "conversation_state": conversation_engine.sync_state_snapshot(sid),
        }


@app.post("/cart/add")
def add_to_cart(
    request: AddToCartItemRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Adds an item to the transactional session cart.
    Validates quantity, stable item ID, and live item availability.
    Prices are strictly derived from trusted menu data; client prices are rejected/ignored.
    Thread-safe and supports idempotency.
    """
    session_id = _resolve_session_id(request.session_id, x_session_id)

    with cart_lock:
        # Idempotency check
        if request.idempotency_key:
            idem_key = f"{session_id}:{request.idempotency_key}"
            if idem_key in processed_cart_idempotency:
                return processed_cart_idempotency[idem_key]

        # Validate requested quantity
        if not isinstance(request.quantity, int) or request.quantity <= 0:
            raise HTTPException(status_code=400, detail="Quantity must be at least 1")
        if request.quantity > 99:
            raise HTTPException(status_code=400, detail="Quantity cannot exceed 99 units")

        # Resolve product strictly by stable ID
        matched_item = ALL_ITEMS_BY_ID.get(request.item_id)
        if not matched_item:
            raise HTTPException(status_code=404, detail=f"Menu item '{request.item_id}' not found")

        # Validate availability according to authentic menu model
        if matched_item.get("available") is False or matched_item.get("requires_review") is True:
            raise HTTPException(status_code=400, detail=f"'{matched_item['name']}' is currently unavailable for order")

        if session_id not in session_carts:
            session_carts[session_id] = []

        cart = session_carts[session_id]
        existing_index = next((idx for idx, i in enumerate(cart) if i.get("id") == request.item_id), -1)
        prev_qty = int(cart[existing_index].get("quantity", 1)) if existing_index > -1 else 0

        authoritative_price = float(matched_item["price"])

        if existing_index > -1:
            new_qty = cart[existing_index].get("quantity", 1) + request.quantity
            if new_qty > 99:
                raise HTTPException(status_code=400, detail=f"Cannot add {request.quantity} more. Maximum limit of 99 reached for '{matched_item['name']}'")
            cart[existing_index]["quantity"] = new_qty
            cart[existing_index]["price"] = authoritative_price
            cart[existing_index]["subtotal"] = round(authoritative_price * new_qty, 2)
        else:
            cart.append({
                "id": matched_item["id"],
                "name": matched_item["name"],
                "kannadaName": matched_item.get("kannadaName"),
                "kannada_name": matched_item.get("kannada_name"),
                "price": authoritative_price,
                "quantity": request.quantity,
                "subtotal": round(authoritative_price * request.quantity, 2),
                "category": matched_item.get("category"),
                "image": matched_item.get("image"),
                "is_veg": matched_item.get("is_veg", True),
                "dietary_type": matched_item.get("dietary_type", "pure_veg"),
                "_uniqueKey": f"{request.item_id}_{int(time.time() * 1000)}"
            })

        item_count, total = _calculate_cart_totals(cart)
        conversation_engine.sync_touch_cart(
            session_id,
            cart,
            action="add",
            item_id=request.item_id,
        )
        scr_entry = session_screens.get(session_id, {})
        scr_extra = scr_entry.get("extra") or {}
        cur_page = canonical_page_key(
            scr_entry.get("screen"),
            category_id=scr_extra.get("category_id") or scr_extra.get("category"),
            section_id=scr_extra.get("section_id") or scr_extra.get("section"),
            item_id=scr_extra.get("item_id") or scr_extra.get("selected_item_id"),
        )
        behavior_learning_engine.record_product_added(
            session_id=session_id,
            item_id=request.item_id,
            quantity=request.quantity,
            page_key=cur_page,
            source="touch",
            idempotency_key=request.idempotency_key,
        )
        behavior_event_store.record_cart_mutation_batch(
            session_id=session_id,
            applied_ops=[
                {
                    "type": "add_to_cart",
                    "id": request.item_id,
                    "quantity": request.quantity,
                }
            ],
            cart_after=cart,
            before_qty_by_id={request.item_id: prev_qty},
            current_page=cur_page or "categories",
            destination_page=cur_page or "categories",
            channel="touch",
            subchannel="touch_direct",
            base_idempotency_key=(
                f"touch_add:{session_id}:{request.idempotency_key}"
                if request.idempotency_key
                else None
            ),
        )
        interaction_archive.record_pos_snapshot(
            session_id=session_id,
            boundary="touch_cart",
            mutation_requested={"action": "add_to_cart", "item_id": request.item_id, "quantity": request.quantity},
            mutation_committed={"action": "add_to_cart", "item_id": request.item_id, "quantity": request.quantity},
            cart_after=list(cart),
            item_count=item_count,
            cart_total=total,
            success=True,
        )
        response_data = {
            "success": True,
            "cart": list(cart),
            "itemCount": item_count,
            "total": total
        }

        if request.idempotency_key:
            idem_key = f"{session_id}:{request.idempotency_key}"
            processed_cart_idempotency[idem_key] = response_data

        return response_data


@app.get("/cart")
def get_cart(
    session_id: Optional[str] = Query(None),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """Returns authoritative cart state for the requested session."""
    sid = _resolve_session_id(session_id, x_session_id)
    with cart_lock:
        cart_items = list(session_carts.get(sid, []))
        item_count, total = _calculate_cart_totals(cart_items)
        return {
            "cart": cart_items,
            "itemCount": item_count,
            "total": total
        }


@app.post("/cart/clear")
def clear_cart(
    session_id: Optional[str] = Query(None),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """Authoritatively clears the cart for the specified session."""
    sid = _resolve_session_id(session_id, x_session_id)
    with cart_lock:
        prior_cart = [dict(c) for c in session_carts.get(sid, []) if isinstance(c, dict)]
        scr_entry = dict(session_screens.get(sid, {}))
        scr_extra = scr_entry.get("extra") or {}
        before_qty_by_id = {
            str(line.get("id")): int(line.get("quantity", 1))
            for line in prior_cart
            if line.get("id")
        }
        session_carts[sid] = []
        conversation_engine.sync_touch_cart(sid, [], action="clear")
        if prior_cart:
            if scr_entry.get("screen") == "home":
                behavior_event_store.finalize_abandoned_session(
                    session_id=sid,
                    reason="home_cart_reset",
                )
                interaction_archive.record_session_outcome(
                    session_id=sid,
                    outcome="abandoned",
                    abandonment_reason="home_cart_reset",
                )
            else:
                cur_page = canonical_page_key(
                    scr_entry.get("screen"),
                    category_id=scr_extra.get("category_id") or scr_extra.get("category"),
                    section_id=scr_extra.get("section_id") or scr_extra.get("section"),
                    item_id=scr_extra.get("item_id") or scr_extra.get("selected_item_id"),
                )
                behavior_event_store.record_cart_mutation_batch(
                    session_id=sid,
                    applied_ops=[{"type": "clear_cart"}],
                    cart_after=[],
                    before_qty_by_id=before_qty_by_id,
                    prior_cart=prior_cart,
                    current_page=cur_page or "cart",
                    destination_page=cur_page or "cart",
                    channel="touch",
                    subchannel="touch_clear_cart",
                )
                interaction_archive.record_pos_snapshot(
                    session_id=sid,
                    boundary="touch_cart",
                    cart_before=list(prior_cart),
                    mutation_requested={"action": "clear_cart"},
                    mutation_committed={"action": "clear_cart"},
                    cart_after=[],
                    item_count=0,
                    cart_total=0.0,
                    success=True,
                )
        return {
            "success": True,
            "message": "Cart cleared",
            "cart": [],
            "itemCount": 0,
            "total": 0.0
        }


@app.patch("/cart/item")
def update_cart_item(
    request: UpdateCartItemRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Updates quantity or removes an item in the session cart.
    Supports targeting by item_id, _uniqueKey, or item_index.
    Thread-safe and validates live item availability for increases.
    """
    session_id = _resolve_session_id(request.session_id, x_session_id)

    with cart_lock:
        if request.idempotency_key:
            idem_key = f"patch:{session_id}:{request.idempotency_key}"
            if idem_key in processed_cart_idempotency:
                return processed_cart_idempotency[idem_key]

        if session_id not in session_carts:
            session_carts[session_id] = []

        cart = session_carts[session_id]
        target_idx = -1

        if request.item_id:
            target_idx = next(
                (idx for idx, i in enumerate(cart) if i.get("id") == request.item_id or i.get("_uniqueKey") == request.item_id),
                -1
            )
        elif request.item_index is not None and 0 <= request.item_index < len(cart):
            target_idx = request.item_index

        if target_idx == -1:
            raise HTTPException(status_code=404, detail="Cart item not found")

        action = (request.action or "increase").lower()
        target_item = cart[target_idx]
        target_item_id = target_item["id"]
        old_qty = int(target_item.get("quantity", 1))
        matched_db_item = ALL_ITEMS_BY_ID.get(target_item_id)
        applied_op: Optional[Dict[str, Any]] = None

        if action == "increase":
            if matched_db_item and (matched_db_item.get("available") is False or matched_db_item.get("requires_review") is True):
                raise HTTPException(status_code=400, detail=f"'{target_item['name']}' is currently unavailable for order")
            if old_qty >= 99:
                raise HTTPException(status_code=400, detail="Maximum limit of 99 reached for this item")
            target_item["quantity"] = old_qty + 1
            target_item["subtotal"] = round(target_item["price"] * target_item["quantity"], 2)
            applied_op = {"type": "add_to_cart", "id": target_item_id, "quantity": 1}

        elif action == "decrease":
            new_qty = old_qty - 1
            if new_qty <= 0:
                cart.pop(target_idx)
            else:
                target_item["quantity"] = new_qty
                target_item["subtotal"] = round(target_item["price"] * new_qty, 2)
            applied_op = {"type": "remove_from_cart", "id": target_item_id, "removed_quantity": 1, "cart_action": "decrease"}

        elif action == "remove":
            cart.pop(target_idx)
            applied_op = {"type": "remove_from_cart", "id": target_item_id, "removed_quantity": old_qty}

        elif action == "set_quantity":
            if request.quantity is None or request.quantity < 0:
                raise HTTPException(status_code=400, detail="Quantity must be a non-negative integer")
            if request.quantity > 99:
                raise HTTPException(status_code=400, detail="Quantity cannot exceed 99 units")
            if request.quantity == 0:
                cart.pop(target_idx)
            else:
                if request.quantity > old_qty:
                    if matched_db_item and (matched_db_item.get("available") is False or matched_db_item.get("requires_review") is True):
                        raise HTTPException(status_code=400, detail=f"'{target_item['name']}' is currently unavailable for order")
                target_item["quantity"] = request.quantity
                target_item["subtotal"] = round(target_item["price"] * request.quantity, 2)
            applied_op = {"type": "set_quantity", "id": target_item_id, "quantity": int(request.quantity)}

        else:
            raise HTTPException(status_code=400, detail=f"Unsupported action '{action}'")

        item_count, total = _calculate_cart_totals(cart)
        conversation_engine.sync_touch_cart(
            session_id,
            cart,
            action=action,
            item_id=target_item_id,
        )
        scr_entry = session_screens.get(session_id, {})
        scr_extra = scr_entry.get("extra") or {}
        cur_page = canonical_page_key(
            scr_entry.get("screen"),
            category_id=scr_extra.get("category_id") or scr_extra.get("category"),
            section_id=scr_extra.get("section_id") or scr_extra.get("section"),
            item_id=scr_extra.get("item_id") or scr_extra.get("selected_item_id"),
        )
        if action == "increase" or (action == "set_quantity" and int(request.quantity or 0) > old_qty):
            inc_qty = 1 if action == "increase" else (int(request.quantity or 0) - old_qty)
            behavior_learning_engine.record_product_added(
                session_id=session_id,
                item_id=target_item_id,
                quantity=inc_qty,
                page_key=cur_page,
                source="touch_increment",
                idempotency_key=request.idempotency_key,
            )
        if applied_op is not None:
            behavior_event_store.record_cart_mutation_batch(
                session_id=session_id,
                applied_ops=[applied_op],
                cart_after=cart,
                before_qty_by_id={target_item_id: old_qty},
                current_page=cur_page or "categories",
                destination_page=cur_page or "categories",
                channel="touch",
                subchannel="touch_remove" if action == "remove" else "touch_stepper",
                base_idempotency_key=(
                    f"touch_patch:{session_id}:{request.idempotency_key}"
                    if request.idempotency_key
                    else None
                ),
            )
            interaction_archive.record_pos_snapshot(
                session_id=session_id,
                boundary="touch_cart",
                mutation_requested=applied_op,
                mutation_committed=applied_op,
                cart_after=list(cart),
                item_count=item_count,
                cart_total=total,
                success=True,
            )
        response_data = {
            "success": True,
            "cart": list(cart),
            "itemCount": item_count,
            "total": total
        }
        if request.idempotency_key:
            processed_cart_idempotency[f"patch:{session_id}:{request.idempotency_key}"] = response_data
        return response_data


@app.post("/order/complete")
def complete_order(
    request: CompleteOrderRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID")
):
    """
    Completes order transaction.
    Validates non-empty cart, re-checks availability of all dishes against menu catalogue,
    calculates authoritative totals, creates persistent order record, records honest payment status,
    and clears the cart only upon successful transaction.
    Thread-safe and idempotent.
    """
    session_id = _resolve_session_id(request.session_id, x_session_id)

    with cart_lock:
        # Idempotency check: prevent duplicate orders
        if request.idempotency_key:
            idem_key = f"{session_id}:{request.idempotency_key}"
            if idem_key in processed_order_idempotency:
                return {
                    "success": True,
                    "message": "Order already completed (idempotent)",
                    "order": processed_order_idempotency[idem_key]
                }

        cart = session_carts.get(session_id, [])
        if not cart:
            raise HTTPException(status_code=400, detail="Cannot complete order with an empty cart")

        # Re-validate all dishes against authentic menu catalogue before checkout
        validated_items = []
        for line in cart:
            matched = ALL_ITEMS_BY_ID.get(line["id"])
            if not matched:
                raise HTTPException(
                    status_code=400,
                    detail=f"Item '{line.get('name', line['id'])}' is no longer in the menu catalogue. Please remove it from your tray."
                )
            if matched.get("available") is False or matched.get("requires_review") is True:
                raise HTTPException(
                    status_code=400,
                    detail=f"'{matched['name']}' is currently unavailable for order. Please remove it from your tray before completing order."
                )

            qty = int(line.get("quantity", 1))
            if qty <= 0:
                raise HTTPException(status_code=400, detail=f"Invalid quantity for item '{matched['name']}'")

            unit_price = float(matched["price"])
            validated_items.append({
                "id": matched["id"],
                "name": matched["name"],
                "kannadaName": matched.get("kannadaName"),
                "kannada_name": matched.get("kannada_name"),
                "price": unit_price,
                "quantity": qty,
                "subtotal": round(unit_price * qty, 2),
                "category": matched.get("category"),
                "image": matched.get("image"),
                "is_veg": matched.get("is_veg", True),
                "dietary_type": matched.get("dietary_type", "pure_veg"),
            })

        # Transactional calculations from authoritative data
        item_count = sum(i["quantity"] for i in validated_items)
        total = round(sum(i["subtotal"] for i in validated_items), 2)

        # Generate stable identifiers
        order_id = str(uuid.uuid4())
        random_num = int(time.time() * 1000) % 9000 + 1000
        order_number = f"P-{random_num}"

        # Honest payment status representation
        method = request.payment_method or "demo_upi"
        if method in ["demo_upi", "demo_card"]:
            payment_status = "demo_completed"
        elif method == "demo_cash":
            payment_status = "payment_pending_at_counter"
        else:
            payment_status = "pending"

        order_data = {
            "order_id": order_id,
            "order_number": order_number,
            "items": validated_items,
            "itemCount": item_count,
            "total": total,
            "payment_method": method,
            "payment_status": payment_status,
            "customer_name": request.customer_name or "Kiosk Guest",
            "status": "confirmed",
            "created_at": time.time(),
            "session_id": session_id,
        }

        # Persist to order store
        order_records[order_id] = order_data
        order_records[order_number] = order_data
        order_records[f"#{order_number}"] = order_data

        if request.idempotency_key:
            idem_key = f"{session_id}:{request.idempotency_key}"
            processed_order_idempotency[idem_key] = order_data

        # Clear the session cart authoritatively only AFTER successful order creation
        session_carts[session_id] = []
        conversation_engine.sync_touch_cart(
            session_id,
            [],
            action="order_complete",
            order_number=order_number,
        )
        behavior_learning_engine.record_order_completed(
            session_id=session_id,
            validated_items=validated_items,
            total_amount=total,
            source="checkout",
            idempotency_key=request.idempotency_key or order_id,
        )
        behavior_event_store.record_order_completed(
            session_id=session_id,
            order_id=order_id,
            order_number=order_number,
            validated_items=validated_items,
            total_amount=total,
            payment_method=method,
            channel="touch",
            idempotency_key=request.idempotency_key or order_id,
        )
        interaction_archive.record_pos_snapshot(
            session_id=session_id,
            boundary="checkout",
            mutation_requested={"action": "complete_order", "payment_method": method},
            mutation_committed={"order_id": order_id, "order_number": order_number, "items": validated_items},
            cart_after=[],
            item_count=sum(int(it.get("quantity", 1)) for it in validated_items),
            cart_total=total,
            order_id=order_id,
            checkout_outcome="completed",
            success=True,
        )
        interaction_archive.record_session_outcome(
            session_id=session_id,
            outcome="completed",
            order_id=order_id,
            order_completed=True,
        )

        return {
            "success": True,
            "message": "Order placed successfully",
            "order": order_data
        }


@app.get("/order/{order_id}")
def get_order(order_id: str):
    """Retrieves a persisted order record by UUID or user-friendly order number."""
    with cart_lock:
        order = order_records.get(order_id)
        if not order and order_id.startswith("#"):
            order = order_records.get(order_id[1:])
        elif not order and not order_id.startswith("#"):
            order = order_records.get(f"#{order_id}")

        if not order:
            raise HTTPException(status_code=404, detail="Order not found")

        return {
            "success": True,
            "order": order
        }


# ==============================================================================
# Conversational AI Assistant & Shared Dialogue Processing
# ==============================================================================

def _check_voice_llm_submission_gate(request: MessageRequest) -> Optional[str]:
    """
    Backend defense-in-depth gate for voice modality requests only.
    Blocks empty/non-speech noise or explicitly rejected STT metadata before LLM execution
    without altering typed requests or rejecting short valid commands ('Coffee', '2').
    """
    if (request.input_modality or "").strip().lower() != "voice":
        return None
    msg = (request.message or "").strip()
    if not msg:
        return "empty_voice_message"
    if (msg.startswith("[") and msg.endswith("]")) or (msg.startswith("(") and msg.endswith(")")):
        return "bracketed_non_speech_artifact"
    meta = request.stt_metadata if isinstance(request.stt_metadata, dict) else None
    if meta is not None:
        if meta.get("utterance_qualified") is False:
            return "utterance_not_qualified"
        if meta.get("transcript_validated") is False:
            return "transcript_not_validated"
        nsp = meta.get("no_speech_prob")
        lp = meta.get("avg_logprob")
        if (
            isinstance(nsp, (int, float))
            and isinstance(lp, (int, float))
            and nsp > 0.85
            and lp < -1.5
        ):
            return "extreme_low_confidence_noise"
    return None


@app.post("/message", response_model=KioskResponse)
def handle_conversation_message(request: MessageRequest, raw_req: Request = None):
    """
    Central conversational processing endpoint shared by voice transcripts,
    typed messages, and quick suggestion chips. Grounded in canonical menu data.
    """
    perf_rec = get_current_perf_record()
    rebound_tok = None
    if request.interaction_id and is_perf_enabled():
        clean_req_iid = sanitize_interaction_id(request.interaction_id)
        if perf_rec is None or perf_rec.interaction_id != clean_req_iid:
            started = start_perf_context(interaction_id=clean_req_iid, session_id=request.session_id)
            if started is not None:
                perf_rec, rebound_tok = started
    t_entry = time.perf_counter()
    if perf_rec is not None and raw_req is not None and hasattr(raw_req.state, "t_http_received"):
        val_ms = (t_entry - float(raw_req.state.t_http_received)) * 1000.0
        perf_rec.add_span(stage="request_validation", operation="pydantic_validate_message_request", duration_ms=val_ms)

    try:
        session_id = _resolve_session_id(
            body_session_id=request.session_id,
            header_session_id=raw_req.headers.get("x-session-id") if raw_req else None,
        )
        if perf_rec is not None:
            perf_rec.session_id = session_id

        with perf_span("database", "load_session_screen_and_cart"):
            t_db0 = time.perf_counter()
            current_screen, screen_context, merged_ui_ctx, cart_items, _mutate_session_cart = (
                _prepare_message_turn_state(request, session_id)
            )
            logger.debug("INCOMING /message request: interaction=%s, session=%s, screen=%s, modality=%s, message='%s'", (perf_rec.interaction_id if perf_rec else "-"), session_id, current_screen, request.input_modality, request.message)
            if perf_rec is not None:
                perf_rec.record_db_query("load_session_screen_and_cart", (time.perf_counter() - t_db0) * 1000.0, count=len(cart_items))

        voice_gate_block = _check_voice_llm_submission_gate(request)
        if voice_gate_block is not None:
            logger.debug(
                "VOICE_LLM_GATE blocked /message before LLM: session=%s reason=%s",
                session_id,
                voice_gate_block,
            )
            return KioskResponse(
                message="",
                screen=current_screen or "home",
                intent="ignored_noise",
                language=(request.detected_language or "en"),
                data={"blocked_reason": voice_gate_block},
                actions=[],
            )

        msg_turn_iid = (
            request.interaction_id
            or (raw_req.headers.get("x-interaction-id") if raw_req else None)
        )
        msg_idem_key = (
            request.idempotency_key
            or (raw_req.headers.get("x-idempotency-key") if raw_req else None)
        )
        msg_turn_key = (msg_idem_key or msg_turn_iid or "").strip() or None

        # Process unified tool-calling cashier loop -> validated POS execution
        try:
            response = conversation_engine.process_message(
                message=request.message,
                session_id=session_id,
                current_screen=current_screen,
                cart_items=cart_items,
                orders_store=order_records,
                language_preference=request.language_preference,
                detected_language=request.detected_language,
                stt_metadata=request.stt_metadata,
                screen_context=screen_context,
                cart_mutator=_mutate_session_cart,
                input_modality=request.input_modality,
                ui_context=merged_ui_ctx,
                interaction_id=msg_turn_iid,
                idempotency_key=msg_idem_key,
                interrupted_assistant_context=(
                    request.interrupted_assistant_context.model_dump()
                    if request.interrupted_assistant_context is not None
                    else None
                ),
            )
        except Exception as exc:
            logger.exception(
                "Unhandled error during /message processing (session=%s, interaction=%s)",
                session_id,
                perf_rec.interaction_id if perf_rec else "-",
            )
            failure_details = conversation_engine.get_turn_failure_state(
                session_id,
                msg_turn_key,
                perf_rec=perf_rec,
            )
            return Response(
                content=json.dumps({"detail": str(exc), "error_details": failure_details}, ensure_ascii=False),
                media_type="application/json",
                status_code=500,
            )

        # Keep tracked screen snapshot aligned if tool-driven navigation occurred
        _persist_session_screen_for_response(
            session_id=session_id,
            response=response,
            screen_context=screen_context,
            perf_rec=perf_rec,
            recorded_event_ids=getattr(_mutate_session_cart, "turn_event_ids", None),
        )
        conversation_engine.mark_turn_response_delivered(session_id, msg_turn_key)

        with perf_span("response_serialization", "serialize_kiosk_response") as ser_meta:
            serialized_json = response.model_dump_json()
            if ser_meta is not None:
                ser_meta["response_bytes"] = len(serialized_json.encode("utf-8"))

        section_id = response.data.get("section_id")
        options = response.data.get("options") or []
        items_summary = [f"{it.get('name')} (₹{it.get('price', 0):.0f})" for it in options[:4] if isinstance(it, dict) and "name" in it]
        items_str = f", menu_items={items_summary}" if items_summary else ""
        logger.debug(
            "OUTGOING /message response: interaction=%s, provider=%s, model=%s, fallback_attempted=%s, intent=%s, screen=%s, section_id=%s, cart_count=%s, cart_total=%.0f, actions=%s%s, message='%s'",
            (perf_rec.interaction_id if perf_rec else "-"),
            response.data.get("provider"),
            response.data.get("model"),
            response.data.get("fallback_attempted", False),
            response.intent,
            response.screen,
            section_id,
            response.data.get("cart_count", 0),
            float(response.data.get("cart_total", 0.0)),
            response.actions,
            items_str,
            response.message,
        )

        if rebound_tok is not None and perf_rec is not None:
            if raw_req is not None:
                raw_req.state.perf_summary_logged = True
            try:
                perf_logger.info("\n%s", perf_rec.format_performance_summary())
                if is_perf_verbose():
                    perf_logger.info("[PERF_REPORT]\n%s", perf_rec.format_table())
            except Exception as perf_exc:
                logger.warning("Perf /message summary notice: %s", perf_exc)
        return Response(content=serialized_json, media_type="application/json")
    finally:
        end_perf_context(rebound_tok)


def _prepare_message_turn_state(
    request: MessageRequest,
    session_id: str,
) -> tuple[str, Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], Any]:
    """Loads tracked screen context, session cart, and bound cart mutator for /message routes."""
    tracked_entry = session_screens.get(session_id, {})
    tracked_screen = tracked_entry.get("screen") or "home"
    screen_context = tracked_entry.get("extra") or {}
    req_screen = request.screen if (request.screen and not str(request.screen).startswith("/")) else None
    current_screen = req_screen or tracked_screen
    req_ui = request.ui_context or {}
    merged_ui_ctx = {**screen_context, **req_ui}
    if req_screen in ("home", "categories"):
        for k, ui_k in (("section_id", "section_id"), ("section", "section_id"), ("category_id", "category_id"), ("category", "category_id"), ("item_id", "item_id")):
            if ui_k not in req_ui and k not in req_ui:
                merged_ui_ctx.pop(k, None)
    elif req_screen == "subcategories":
        for k, ui_k in (("section_id", "section_id"), ("section", "section_id"), ("item_id", "item_id")):
            if ui_k not in req_ui and k not in req_ui:
                merged_ui_ctx.pop(k, None)

    with cart_lock:
        if request.cart_items is not None and not session_carts.get(session_id):
            session_carts[session_id] = list(request.cart_items)
        if session_id not in session_carts:
            session_carts[session_id] = []
        cart_items = list(request.cart_items) if request.cart_items is not None else list(session_carts[session_id])

    modality_norm = (request.input_modality or "voice").strip().lower()
    event_channel = "touch" if modality_norm in ("touch", "text") else "voice"
    turn_idem_base = (request.idempotency_key or request.interaction_id or "").strip() or None
    mut_state = {"call_idx": 0}
    turn_event_ids: List[str] = []

    def _mutate_session_cart(actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        with cart_lock:
            if request.cart_items is not None and not session_carts.get(session_id):
                session_carts[session_id] = list(request.cart_items)
            if session_id not in session_carts:
                session_carts[session_id] = []
            prior_cart = [dict(line) for line in session_carts[session_id] if isinstance(line, dict)]
            before_qty_by_id = {
                str(line.get("id")): int(line.get("quantity", 1))
                for line in prior_cart
                if line.get("id")
            }
            snapshot = apply_cart_actions(session_carts[session_id], actions, ALL_ITEMS_BY_ID)
            session_carts[session_id] = list(snapshot["cart"])

            applied_ops = list(snapshot.get("applied") or [])
            if applied_ops:
                scr_entry = session_screens.get(session_id, {})
                scr_extra = scr_entry.get("extra") or {}
                eff_scr = req_screen or scr_entry.get("screen")
                eff_cat = merged_ui_ctx.get("category_id") or merged_ui_ctx.get("category") or scr_extra.get("category_id") or scr_extra.get("category")
                eff_sec = merged_ui_ctx.get("section_id") or merged_ui_ctx.get("section") or scr_extra.get("section_id") or scr_extra.get("section")
                eff_item = merged_ui_ctx.get("item_id") or scr_extra.get("item_id") or scr_extra.get("selected_item_id")
                cur_page = canonical_page_key(
                    eff_scr,
                    category_id=eff_cat,
                    section_id=eff_sec,
                    item_id=eff_item,
                )

                for ap in applied_ops:
                    if not isinstance(ap, dict):
                        continue
                    ap_type = ap.get("type")
                    if ap_type == "add_to_cart" and ap.get("id"):
                        behavior_learning_engine.record_product_added(
                            session_id=session_id,
                            item_id=ap["id"],
                            quantity=int(ap.get("quantity") or 1),
                            page_key=cur_page,
                            source=event_channel,
                        )
                    elif ap_type == "replace_cart_item" and ap.get("add_id"):
                        behavior_learning_engine.record_product_added(
                            session_id=session_id,
                            item_id=ap["add_id"],
                            quantity=int(ap.get("add_quantity") or 1),
                            page_key=cur_page,
                            source=event_channel,
                        )

                mut_state["call_idx"] += 1
                pg_events = behavior_event_store.record_cart_mutation_batch(
                    session_id=session_id,
                    applied_ops=applied_ops,
                    cart_after=session_carts[session_id],
                    before_qty_by_id=before_qty_by_id,
                    prior_cart=prior_cart,
                    current_page=cur_page or "categories",
                    destination_page=cur_page or "categories",
                    channel=event_channel,
                    subchannel=f"{event_channel}_tool",
                    interaction_id=request.interaction_id,
                    base_idempotency_key=(
                        f"msg:{session_id}:{turn_idem_base}:m{mut_state['call_idx']}"
                        if turn_idem_base
                        else None
                    ),
                )
                for ev in pg_events:
                    if ev.get("event_id"):
                        turn_event_ids.append(ev["event_id"])
            return snapshot

    _mutate_session_cart.turn_event_ids = turn_event_ids
    _mutate_session_cart.starting_page = canonical_page_key(
        current_screen,
        category_id=merged_ui_ctx.get("category_id") or merged_ui_ctx.get("category"),
        section_id=merged_ui_ctx.get("section_id") or merged_ui_ctx.get("section"),
        item_id=merged_ui_ctx.get("item_id") or merged_ui_ctx.get("selected_item_id"),
    )
    return current_screen, screen_context, merged_ui_ctx, cart_items, _mutate_session_cart


def _persist_session_screen_fields(
    *,
    session_id: str,
    screen: Optional[str],
    data: Optional[Dict[str, Any]],
    screen_context: Dict[str, Any],
    perf_rec: Optional[Any] = None,
    recorded_event_ids: Optional[List[str]] = None,
    intent: Optional[str] = None,
) -> None:
    if not screen or screen == "previous":
        return
    data_map = data or {}
    with perf_span("database", "persist_session_screen"):
        t_sc0 = time.perf_counter()
        prev_entry_snapshot: Optional[Dict[str, Any]] = None
        nav_extra: Dict[str, Any] = {}
        with cart_lock:
            prev_entry_snapshot = dict(session_screens.get(session_id, {}))
            prev_seq = prev_entry_snapshot.get("seq", 0)
            nav_extra = dict(screen_context)
            if screen in ("home", "categories"):
                for k in ("section_id", "section", "category_id", "category", "item_id"):
                    nav_extra.pop(k, None)
            elif screen == "subcategories":
                for k in ("section_id", "section", "item_id"):
                    nav_extra.pop(k, None)
            for key in ("section_id", "category_id", "item_id"):
                if data_map.get(key) is not None:
                    nav_extra[key] = data_map[key]
            session_screens[session_id] = {
                "screen": screen,
                "seq": prev_seq,
                "extra": nav_extra,
                "updated_at": time.time(),
            }
        prev_page = canonical_page_key(
            prev_entry_snapshot.get("screen"),
            category_id=(prev_entry_snapshot.get("extra") or {}).get("category_id") or (prev_entry_snapshot.get("extra") or {}).get("category"),
            section_id=(prev_entry_snapshot.get("extra") or {}).get("section_id") or (prev_entry_snapshot.get("extra") or {}).get("section"),
            item_id=(prev_entry_snapshot.get("extra") or {}).get("item_id") or (prev_entry_snapshot.get("extra") or {}).get("selected_item_id"),
        )
        dest_page = canonical_page_key(
            screen,
            category_id=nav_extra.get("category_id") or nav_extra.get("category"),
            section_id=nav_extra.get("section_id") or nav_extra.get("section"),
            item_id=nav_extra.get("item_id") or nav_extra.get("selected_item_id"),
        )
        if recorded_event_ids and dest_page:
            behavior_event_store.update_events_destination(
                session_id=session_id,
                event_ids=recorded_event_ids,
                current_page=prev_page,
                destination_page=dest_page,
                intent=intent,
            )
        _record_behavior_navigation(
            session_id=session_id,
            prev_entry=prev_entry_snapshot,
            curr_screen=screen,
            curr_extra=nav_extra,
            source="voice_or_engine",
        )
        if perf_rec is not None:
            perf_rec.record_db_query("persist_session_screen", (time.perf_counter() - t_sc0) * 1000.0, count=1)


def _persist_session_screen_for_response(
    *,
    session_id: str,
    response: KioskResponse,
    screen_context: Dict[str, Any],
    perf_rec: Optional[Any] = None,
    recorded_event_ids: Optional[List[str]] = None,
) -> None:
    _persist_session_screen_fields(
        session_id=session_id,
        screen=response.screen,
        data=response.data if isinstance(response.data, dict) else {},
        screen_context=screen_context,
        perf_rec=perf_rec,
        recorded_event_ids=recorded_event_ids,
        intent=response.intent,
    )


@app.post("/message/stream")
def handle_conversation_message_stream(request: MessageRequest, raw_req: Request = None):
    """
    Streaming NDJSON conversational endpoint for sub-3s customer-perceived response.
    Emits:
      - {"type": "pos_state", ...} immediately when deterministic POS tools complete
      - {"type": "waiting_ack", ...} optional neutral filler if slow > threshold before first audio
      - {"type": "audio_chunk", ...} base64 WAV audio per verified speech clause as ready
      - {"type": "tts_reset"} if factual repair rewrote text after an earlier non-numeric clause
      - {"type": "complete", "response": ..., "perf": ...}
    """
    t_stream_start = time.perf_counter()
    t_http_entry = (
        float(raw_req.state.t_http_received)
        if raw_req is not None and hasattr(raw_req.state, "t_http_received")
        else t_stream_start
    )
    raw_iid = (
        request.interaction_id
        or (raw_req.headers.get("x-interaction-id") if raw_req else None)
    )
    session_id = _resolve_session_id(
        body_session_id=request.session_id,
        header_session_id=raw_req.headers.get("x-session-id") if raw_req else None,
    )
    started = start_perf_context(
        interaction_id=sanitize_interaction_id(raw_iid) if raw_iid else None,
        session_id=session_id,
    )
    perf_rec = started[0] if started is not None else get_current_perf_record()
    stream_tok = started[1] if started is not None else None
    if perf_rec is not None:
        perf_rec.session_id = session_id

    current_screen, screen_context, merged_ui_ctx, cart_items, _mutate_session_cart = (
        _prepare_message_turn_state(request, session_id)
    )

    voice_gate_block = _check_voice_llm_submission_gate(request)
    if voice_gate_block is not None:
        logger.debug(
            "VOICE_LLM_GATE blocked /message/stream before LLM: session=%s reason=%s",
            session_id,
            voice_gate_block,
        )
        end_perf_context(stream_tok)
        blocked_resp = KioskResponse(
            message="",
            screen=current_screen or "home",
            intent="ignored_noise",
            language=(request.detected_language or "en"),
            data={"blocked_reason": voice_gate_block},
            actions=[],
        )

        async def _blocked_stream():
            yield json.dumps({"type": "complete", "response": blocked_resp.model_dump()}) + "\n"

        return StreamingResponse(_blocked_stream(), media_type="application/x-ndjson")

    ev_q: "queue.Queue[Optional[tuple[str, Dict[str, Any]]]]" = queue.Queue()
    abort_event = threading.Event()

    def _emit_event(ev_type: str, payload: Dict[str, Any]) -> None:
        if not abort_event.is_set():
            ev_q.put((ev_type, payload))

    stream_idem_key = (
        request.idempotency_key
        or (raw_req.headers.get("x-idempotency-key") if raw_req else None)
    )
    stream_turn_key = (stream_idem_key or raw_iid or "").strip() or None

    result_box: Dict[str, Any] = {}

    def _run_engine() -> None:
        re_tok = None
        if perf_rec is not None and get_current_perf_record() is not perf_rec:
            re_started = start_perf_context(interaction_id=perf_rec.interaction_id, session_id=session_id)
            if re_started is not None:
                re_tok = re_started[1]
        try:
            resp = conversation_engine.process_message_stream(
                message=request.message,
                session_id=session_id,
                current_screen=current_screen,
                cart_items=cart_items,
                orders_store=order_records,
                language_preference=request.language_preference,
                detected_language=request.detected_language,
                stt_metadata=request.stt_metadata,
                screen_context=screen_context,
                cart_mutator=_mutate_session_cart,
                input_modality=request.input_modality,
                ui_context=merged_ui_ctx,
                interaction_id=raw_iid,
                idempotency_key=stream_idem_key,
                emit_event=_emit_event,
                cancel_check=abort_event.is_set,
                interrupted_assistant_context=(
                    request.interrupted_assistant_context.model_dump()
                    if request.interrupted_assistant_context is not None
                    else None
                ),
            )
            result_box["response"] = resp
        except TurnCancelledError:
            result_box["cancelled"] = True
        except Exception as exc:
            logger.exception(
                "Unhandled error during /message/stream processing (session=%s, interaction=%s)",
                session_id,
                perf_rec.interaction_id if perf_rec else "-",
            )
            result_box["error"] = exc
        finally:
            end_perf_context(re_tok)
            ev_q.put(None)

    async def _ndjson_iter():
        t_iter_start = time.perf_counter()
        first_audio_ms: Optional[float] = None
        slow_ack_sent = False
        complete_yielded = False
        perf_logged = False
        worker: Optional[threading.Thread] = None
        iter_tok = None
        if perf_rec is not None and get_current_perf_record() is not perf_rec:
            re_iter = start_perf_context(interaction_id=perf_rec.interaction_id, session_id=session_id)
            if re_iter is not None:
                iter_tok = re_iter[1]
        try:
            raw_ack_ms = (os.getenv("PRASADAM_SLOW_ACK_MS") or "3200").strip()
            try:
                slow_ack_ms = float(raw_ack_ms)
            except ValueError:
                slow_ack_ms = 3200.0

            worker = threading.Thread(target=_run_engine, daemon=True)
            worker.start()

            tts_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts_clause")
            pending_tts: "deque[tuple[Any, str, Dict[str, Any]]]" = deque()
            non_tts_events: "deque[tuple[str, Dict[str, Any]]]" = deque()
            stream_done = False

            def _submit_clause(clause_text: str):
                ctx = contextvars.copy_context()
                return tts_pool.submit(ctx.run, kokoro_tts.synthesize_with_metadata, clause_text)

            try:
                while not stream_done or pending_tts or non_tts_events:
                    if raw_req is not None and await raw_req.is_disconnected():
                        abort_event.set()
                        break

                    # 1. Drain all currently queued events so multiple TTS clauses start synthesizing concurrently
                    while True:
                        try:
                            item = ev_q.get_nowait()
                        except queue.Empty:
                            break
                        if item is None:
                            stream_done = True
                            break
                        ev_type, payload = item
                        if ev_type == "tts_clause":
                            clause_text = (payload.get("text") or "").strip()
                            if clause_text and not abort_event.is_set():
                                pending_tts.append((_submit_clause(clause_text), clause_text, payload))
                        elif ev_type == "tts_reset":
                            for fut, _, _ in pending_tts:
                                fut.cancel()
                            pending_tts.clear()
                            non_tts_events.append((ev_type, payload))
                        else:
                            non_tts_events.append((ev_type, payload))

                    # 2. Emit non-TTS control events (pos_state, tts_reset) immediately
                    while non_tts_events:
                        ev_type, payload = non_tts_events.popleft()
                        yield (json.dumps({"type": ev_type, **payload}, ensure_ascii=False) + "\n").encode("utf-8")

                    # 3. Yield oldest pending TTS chunk once ready without blocking client disconnect detection
                    if pending_tts:
                        head_fut, clause_text, payload = pending_tts[0]
                        if not head_fut.done():
                            await asyncio.sleep(0.025)
                            continue
                        pending_tts.popleft()
                        try:
                            tts_meta = head_fut.result()
                            if first_audio_ms is None:
                                first_audio_ms = (time.perf_counter() - t_stream_start) * 1000.0
                            chunk_ev = {
                                "type": "audio_chunk",
                                "chunk_index": payload.get("chunk_index", 0),
                                "text": clause_text,
                                "audio_b64": base64.b64encode(tts_meta["audio_bytes"]).decode("ascii"),
                                "content_type": tts_meta.get("content_type", "audio/wav"),
                                "engine": tts_meta.get("engine"),
                                "voice": tts_meta.get("voice"),
                                "lang": tts_meta.get("lang", payload.get("language", "en")),
                                "tts_first_audio_ms": round(first_audio_ms, 1) if first_audio_ms is not None else None,
                            }
                            yield (json.dumps(chunk_ev, ensure_ascii=False) + "\n").encode("utf-8")
                        except (KokoroTTSAPIError, GoogleCloudTTSAPIError, Exception) as tts_exc:
                            logger.warning("Streamed clause TTS error (falling back cleanly to client /tts): %s", tts_exc)
                        continue

                    if stream_done:
                        break

                    await asyncio.sleep(0.03)
                    elapsed_ms = (time.perf_counter() - t_stream_start) * 1000.0
                    if slow_ack_ms > 0 and not slow_ack_sent and first_audio_ms is None and elapsed_ms >= slow_ack_ms:
                        slow_ack_sent = True
                        is_kn_req = bool(
                            re.search(r"[\u0C80-\u0CFF]", request.message or "")
                            or (request.detected_language or "").lower().startswith("kn")
                            or (request.language_preference or "").lower().startswith("kn")
                        )
                        ack_text = "ದಯವಿಟ್ಟು ಒಂದು ಕ್ಷಣ ನಿರೀಕ್ಷಿಸಿ." if is_kn_req else "One moment please."
                        ack_payload: Dict[str, Any] = {"type": "waiting_ack", "text": ack_text, "elapsed_ms": round(elapsed_ms, 1)}
                        try:
                            ack_meta = await asyncio.to_thread(kokoro_tts.synthesize_with_metadata, ack_text)
                            ack_payload["audio_b64"] = base64.b64encode(ack_meta["audio_bytes"]).decode("ascii")
                            ack_payload["content_type"] = ack_meta.get("content_type", "audio/wav")
                        except Exception:
                            pass
                        if not abort_event.is_set():
                            yield (json.dumps(ack_payload, ensure_ascii=False) + "\n").encode("utf-8")
            finally:
                abort_event.set()
                for fut, _, _ in pending_tts:
                    fut.cancel()
                tts_pool.shutdown(wait=False, cancel_futures=True)

            if result_box.get("cancelled") or (raw_req is not None and await raw_req.is_disconnected()):
                return
            worker.join(timeout=1.0)
            if "error" in result_box:
                failure_details = conversation_engine.get_turn_failure_state(
                    session_id,
                    stream_turn_key,
                    perf_rec=perf_rec,
                )
                err_ev = {
                    "type": "error",
                    "message": str(result_box["error"]),
                    "error_details": failure_details,
                }
                yield (json.dumps(err_ev, ensure_ascii=False) + "\n").encode("utf-8")
                return
            if "response" not in result_box:
                return

            resp: KioskResponse = result_box["response"]
            _persist_session_screen_for_response(
                session_id=session_id,
                response=resp,
                screen_context=screen_context,
                perf_rec=perf_rec,
                recorded_event_ids=getattr(_mutate_session_cart, "turn_event_ids", None),
            )
            total_stream_ms = (time.perf_counter() - t_http_entry) * 1000.0
            stream_iter_ms = (time.perf_counter() - t_iter_start) * 1000.0
            perf_summary = None
            if perf_rec is not None:
                try:
                    perf_rec.record_turn_meta({
                        "pre_stream_setup_ms": round(pre_stream_setup_ms, 3),
                        "stream_iter_ms": round(stream_iter_ms, 3),
                    })
                    perf_rec.record_endpoint(path="/message/stream", method="POST", status_code=200, duration_ms=total_stream_ms)
                    perf_summary = json.loads(build_compact_header_payload(perf_rec, "/message/stream"))
                    check_ms = first_audio_ms if first_audio_ms is not None else total_stream_ms
                    log_sla_breach_if_needed(
                        interaction_id=perf_rec.interaction_id,
                        first_audio_ms=check_ms,
                        threshold_ms=3000.0,
                        stages_ms=perf_summary.get("stages_ms"),
                    )
                    perf_logger.info("\n%s", perf_rec.format_performance_summary())
                    perf_logged = True
                    if is_perf_verbose():
                        perf_logger.info("[PERF_REPORT]\n%s", perf_rec.format_table())
                except Exception as perf_exc:
                    logger.warning("Perf /message/stream summary notice: %s", perf_exc)
            complete_ev = {
                "type": "complete",
                "response": resp.model_dump(),
                "perf": perf_summary,
                "first_audio_ms": round(first_audio_ms, 1) if first_audio_ms is not None else None,
                "total_ms": round(total_stream_ms, 1),
            }
            if raw_req is not None and await raw_req.is_disconnected():
                return
            yield (json.dumps(complete_ev, ensure_ascii=False) + "\n").encode("utf-8")
            complete_yielded = True
            conversation_engine.mark_turn_response_delivered(session_id, stream_turn_key)
        finally:
            if not complete_yielded:
                abort_event.set()
                if worker is not None and worker.is_alive():
                    worker.join(timeout=1.5)
                interrupted_meta = conversation_engine.mark_turn_response_interrupted(
                    session_id=session_id,
                    turn_key=stream_turn_key,
                )
                if perf_rec is not None and not perf_logged and (perf_rec.llm_calls or perf_rec.tool_calls or perf_rec.tts_syntheses):
                    try:
                        abort_total_ms = (time.perf_counter() - t_http_entry) * 1000.0
                        abort_iter_ms = (time.perf_counter() - t_iter_start) * 1000.0
                        perf_rec.record_turn_meta({
                            "pre_stream_setup_ms": round(pre_stream_setup_ms, 3),
                            "stream_iter_ms": round(abort_iter_ms, 3),
                        })
                        perf_rec.record_endpoint(path="/message/stream", method="POST", status_code=499, duration_ms=abort_total_ms)
                        perf_logger.info("\n%s", perf_rec.format_performance_summary())
                        perf_logged = True
                    except Exception as perf_exc:
                        logger.warning("Perf /message/stream abort summary notice: %s", perf_exc)
                if "response" in result_box:
                    _persist_session_screen_for_response(
                        session_id=session_id,
                        response=result_box["response"],
                        screen_context=screen_context,
                        perf_rec=perf_rec,
                        recorded_event_ids=getattr(_mutate_session_cart, "turn_event_ids", None),
                    )
                elif isinstance(interrupted_meta, dict) and (
                    interrupted_meta.get("cart_mutated") or interrupted_meta.get("ui_mutated")
                ):
                    meta_data: Dict[str, Any] = dict(interrupted_meta.get("data_extras") or {})
                    if interrupted_meta.get("category_id") is not None:
                        meta_data["category_id"] = interrupted_meta["category_id"]
                    if interrupted_meta.get("section_id") is not None:
                        meta_data["section_id"] = interrupted_meta["section_id"]
                    _persist_session_screen_fields(
                        session_id=session_id,
                        screen=interrupted_meta.get("screen"),
                        data=meta_data,
                        screen_context=screen_context,
                        perf_rec=perf_rec,
                        recorded_event_ids=getattr(_mutate_session_cart, "turn_event_ids", None),
                    )
            end_perf_context(iter_tok)
            end_perf_context(stream_tok)

    headers = {"Cache-Control": "no-cache"}
    if perf_rec is not None:
        headers["X-Interaction-ID"] = perf_rec.interaction_id
    pre_stream_setup_ms = (time.perf_counter() - t_http_entry) * 1000.0
    return StreamingResponse(_ndjson_iter(), media_type="application/x-ndjson", headers=headers)


# ==============================================================================
# Text to Speech (TTS) Endpoint
# ==============================================================================

@app.post("/tts")
def text_to_speech(request: Dict[str, Any], raw_req: Request = None):
    """
    Synthesizes customer-facing response text into clean 24 kHz WAV audio.
    Automatically routes Kannada script to native Soumya (kn_IN) neural voice
    and English to Kokoro-82M.
    """
    text = (request.get("text") or "").strip()
    if not text:
        return Response(content=b"", media_type="audio/wav", status_code=400)

    voice = request.get("voice")
    speed = float(request.get("speed", 1.0))
    logger.debug("INCOMING /tts request: voice=%s, text='%s'", voice or "default", text[:80])


    try:
        t_tts0 = time.perf_counter()
        with perf_span("tts", "tts_synthesize_endpoint", meta={"voice": voice or "default", "text_chars": len(text)}):
            meta = kokoro_tts.synthesize_with_metadata(text, voice=voice, speed=speed)
        tts_lat_ms = round((time.perf_counter() - t_tts0) * 1000.0, 3)
        tts_sid = (request.get("session_id") or (raw_req.headers.get("x-session-id") if raw_req else "") or "").strip() or None
        if tts_sid:
            interaction_archive.update_assistant_response_delivery(
                session_id=tts_sid,
                turn_id=request.get("turn_id"),
                tts_status="synthesized",
                tts_provider=meta.get("engine"),
                tts_voice=meta.get("voice"),
                tts_latency_ms=tts_lat_ms,
            )
        with perf_span("audio_delivery", "build_tts_http_response", meta={"audio_bytes": len(meta["audio_bytes"])}):
            audio_bytes = meta["audio_bytes"]
            media_type = meta.get("content_type", "audio/wav")
            headers = {
                "Content-Length": str(len(audio_bytes)),
                "X-TTS-Engine": meta["engine"],
                "X-TTS-Language": meta.get("lang", "en"),
                "X-Sample-Rate": str(meta.get("sample_rate", 24000)),
                "X-TTS-Fallback": "true" if meta.get("fallback_used") else "false",
                "Cache-Control": "no-cache",
            }
            if "voice" in meta:
                headers["X-TTS-Voice"] = str(meta["voice"])
            logger.debug(
                "COMPLETED /tts synthesis: provider=%s, lang=%s, voice=%s, fallback=%s, audio_size=%d bytes",
                meta.get("engine"), meta.get("lang"), meta.get("voice"),
                meta.get("fallback_used", False), len(audio_bytes)
            )
            return Response(
                content=audio_bytes,
                media_type=media_type,
                headers=headers,
            )
    except KokoroTTSAPIError as e:
        logger.error("Kokoro TTS error (HTTP %s): %s", e.status_code, e.message)
        status_code = e.status_code if e.status_code in (400, 404, 500, 502, 503) else 500
        return Response(
            content=json.dumps({"error": f"Kokoro TTS error ({e.status_code}): {e.message}"}).encode(),
            media_type="application/json",
            status_code=status_code,
        )
    except GoogleCloudTTSAPIError as e:
        logger.error("Google Cloud TTS API error (HTTP %s): %s", e.status_code, e.message)
        status_code = e.status_code if e.status_code in (400, 401, 403, 404, 429, 500, 502, 503) else 502
        return Response(
            content=json.dumps({"error": f"Google Cloud TTS API error ({e.status_code}): {e.message}"}).encode(),
            media_type="application/json",
            status_code=status_code,
        )
    except Exception as e:
        logger.error("TTS GENERATION ERROR: %s", repr(e), exc_info=True)
        return Response(
            content=json.dumps({"error": f"TTS generation failed: {e}"}).encode(),
            media_type="application/json",
            status_code=500,
        )


@app.get("/tts/status")
def tts_status():
    """Returns TTS engine status and diagnostic information."""
    status = kokoro_tts.get_status()
    logger.debug(
        "INCOMING /tts/status -> active_engine=%s, primary=%s, kokoro_enabled=%s, voice=%s, google_tts_ready=%s",
        status.get("active_engine"), status.get("primary_provider"),
        status.get("kokoro_enabled"), status.get("default_voice"),
        status.get("google_tts", {}).get("available")
    )
    return status


# ==============================================================================
# Speech to Text (STT) Endpoint
# ==============================================================================

# Track hashed session IDs that already emitted first-/stt prompt diagnostics (bounded, no PII).
_first_stt_diag_seen: set[str] = set()
_first_stt_diag_lock = threading.Lock()


def _hash_session_id_for_diag(session_id: Optional[str]) -> str:
    if not session_id:
        return "none"
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]


def _should_log_first_stt_diag(session_hash: str) -> bool:
    with _first_stt_diag_lock:
        if session_hash in _first_stt_diag_seen:
            return False
        if len(_first_stt_diag_seen) >= 1024:
            _first_stt_diag_seen.clear()
        _first_stt_diag_seen.add(session_hash)
        return True


def _build_dynamic_stt_prompt_bundle_for_request(
    *,
    session_id: Optional[str],
    language: Optional[str],
) -> Optional[Dict[str, Any]]:
    """Builds a page-aware English Whisper prompt bundle (text + pre-tokenized IDs + metadata)."""
    raw_lang = (language or "").strip().lower()
    if raw_lang and raw_lang != "auto" and not raw_lang.startswith("en"):
        return None
    if not session_id:
        bundle = dynamic_stt_vocab_builder.build_prompt_with_metadata(
            screen=None,
            data_scope="production",
        )
        bundle["diagnostic_inputs"] = {
            "session_start_screen": None,
            "current_screen": None,
            "previous_screen": None,
            "cart_item_count": 0,
            "cart_item_names": [],
            "clarification_option_count": 0,
            "clarification_option_names": [],
            "prompt_source": "fallback" if bundle.get("is_fallback") else "dynamic",
        }
        return bundle

    with cart_lock:
        scr_entry = dict(session_screens.get(session_id) or {})
        cart_snapshot = list(session_carts.get(session_id) or [])
        sess_meta = dict(active_sessions.get(session_id) or {})
    mem = conversation_engine.memory_manager.get_memory(session_id) if session_id else None
    extra = scr_entry.get("extra") or {}
    active_clar = mem.get_active_display_selection() if mem else None
    clar_opts = active_clar.get("options") if isinstance(active_clar, dict) else None

    screen = scr_entry.get("screen") or (mem.active_screen if mem and session_id in active_sessions else None)
    cat_id = extra.get("category_id") or extra.get("category") or (mem.active_category if mem else None)
    sec_id = extra.get("section_id") or extra.get("section") or (mem.active_section if mem else None)
    item_id = extra.get("item_id") or extra.get("selected_item_id") or (mem.selected_item_id if mem else None)
    updated_at = scr_entry.get("updated_at") or (mem.updated_at if mem and scr_entry else None)

    bundle = dynamic_stt_vocab_builder.build_prompt_with_metadata(
        screen=screen,
        category_id=cat_id,
        section_id=sec_id,
        item_id=item_id,
        previous_screen=mem.previous_screen if mem else None,
        previous_category_id=mem.previous_category if mem else None,
        previous_section_id=mem.previous_section if mem else None,
        screen_updated_at=updated_at,
        cart_items=cart_snapshot,
        clarification_options=clar_opts,
        data_scope="production",
    )
    bundle["diagnostic_inputs"] = {
        "session_start_screen": "home" if sess_meta else None,
        "current_screen": screen,
        "previous_screen": mem.previous_screen if mem else None,
        "cart_item_count": len(cart_snapshot),
        "cart_item_names": [str(c.get("name", "")) for c in cart_snapshot if isinstance(c, dict) and c.get("name")],
        "clarification_option_count": len(clar_opts) if isinstance(clar_opts, list) else 0,
        "clarification_option_names": [
            str(o.get("name", ""))
            for o in (clar_opts or [])
            if isinstance(o, dict) and o.get("name")
        ],
        "prompt_source": "fallback" if bundle.get("is_fallback") else "dynamic",
    }
    return bundle


def _build_dynamic_stt_prompt_for_request(
    *,
    session_id: Optional[str],
    language: Optional[str],
) -> Optional[str]:
    """Builds a page-aware English Whisper prompt string from backend-verified screen state."""
    bundle = _build_dynamic_stt_prompt_bundle_for_request(
        session_id=session_id,
        language=language,
    )
    return bundle["prompt"] if bundle else None


@app.post("/stt")
async def speech_to_text(
    file: UploadFile = File(...),
    language: Optional[str] = None,
    session_id: Optional[str] = Query(None),
    utterance_id: Optional[str] = Query(None),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
    raw_req: Request = None,
):
    """
    Accepts uploaded audio blob from frontend microphone, normalizes to 16 kHz mono PCM,
    and transcribes via the unified multilingual Whisper STT pipeline.
    When `language` is omitted or 'auto', runs native per-utterance language detection.
    """
    audio_bytes = await file.read()
    if raw_req is not None and await raw_req.is_disconnected():
        return {"success": False, "cancelled": True, "message": "Request cancelled."}
    if not audio_bytes:
        return {"success": False, "message": "Uploaded audio file is empty."}
    if len(audio_bytes) > 10 * 1024 * 1024:
        return {"success": False, "message": "Uploaded audio exceeds maximum allowed size (10 MB)."}

    orig_ext = "webm"
    if file.filename and "." in file.filename:
        orig_ext = file.filename.rsplit(".", 1)[-1].lower()
    elif file.content_type:
        if "mp4" in file.content_type:
            orig_ext = "mp4"
        elif "ogg" in file.content_type:
            orig_ext = "ogg"
        elif "wav" in file.content_type:
            orig_ext = "wav"

    eff_sid = (session_id or x_session_id or "").strip() or None
    if eff_sid and utterance_id:
        partial_transcript_gate.mark_final(eff_sid, utterance_id)
    prompt_bundle = _build_dynamic_stt_prompt_bundle_for_request(
        session_id=eff_sid,
        language=language,
    )
    dynamic_prompt = prompt_bundle["prompt"] if prompt_bundle else None
    dynamic_tokens = prompt_bundle.get("token_ids") if prompt_bundle else None
    session_hash = _hash_session_id_for_diag(eff_sid)
    capture_first_stt_diag = _should_log_first_stt_diag(session_hash)
    decoder_diag: Optional[Dict[str, Any]] = {} if capture_first_stt_diag else None

    t_stt0 = time.perf_counter()
    stt_ctx = contextvars.copy_context()

    def _run_stt():
        with perf_span("stt", "whisper_transcribe", meta={"input_bytes": len(audio_bytes), "ext": orig_ext, "language": language or "auto"}):
            return multilingual_stt_service.transcribe_audio(
                audio_bytes=audio_bytes,
                filename=f"raw_audio.{orig_ext}",
                language=language,
                prompt_override=dynamic_prompt,
                prompt_tokens_override=dynamic_tokens,
                diag_out=decoder_diag,
            )

    result = await asyncio.to_thread(stt_ctx.run, _run_stt)

    if capture_first_stt_diag:
        diag_inputs = (prompt_bundle or {}).get("diagnostic_inputs") or {}
        tiers_map = (prompt_bundle or {}).get("tiers") or {}
        logger.info(
            "[STT_FIRST_PREFILL_DIAG] %s",
            json.dumps(
                {
                    "session_id_hash": session_hash,
                    "session_start_screen": diag_inputs.get("session_start_screen"),
                    "current_screen": diag_inputs.get("current_screen"),
                    "current_page": (prompt_bundle or {}).get("current_page"),
                    "previous_screen": diag_inputs.get("previous_screen"),
                    "previous_page": (prompt_bundle or {}).get("previous_page"),
                    "predicted_pages": (prompt_bundle or {}).get("predicted_pages") or [],
                    "cart_vocab_inputs": {
                        "count": diag_inputs.get("cart_item_count", 0),
                        "names": diag_inputs.get("cart_item_names", []),
                    },
                    "clarification_inputs": {
                        "count": diag_inputs.get("clarification_option_count", 0),
                        "option_names": diag_inputs.get("clarification_option_names", []),
                    },
                    "tier_accepted_terms": tiers_map,
                    "tier_accepted_counts": {k: len(v) for k, v in tiers_map.items()},
                    "excluded_by_tier": (prompt_bundle or {}).get("excluded_by_tier") or {},
                    "exclusion_reasons": (prompt_bundle or {}).get("exclusion_reasons") or {},
                    "final_prompt": dynamic_prompt,
                    "whisper_token_count": (prompt_bundle or {}).get("token_count", 0),
                    "prompt_source": diag_inputs.get("prompt_source", "static" if not prompt_bundle else "dynamic"),
                    "prompt_tokens_cached": bool((prompt_bundle or {}).get("cache_hit")),
                    "prediction_cache_hit": bool((prompt_bundle or {}).get("prediction_cache_hit")),
                    "decoder": decoder_diag or {},
                },
                ensure_ascii=False,
            ),
        )

    if result.get("success"):
        transcript = result.get("text", "")
        stt_dur_ms = round((time.perf_counter() - t_stt0) * 1000.0, 3)
        perf_rec = get_current_perf_record()
        if perf_rec:
            perf_rec.record_stt({
                "duration_ms": stt_dur_ms,
                "audio_bytes": len(audio_bytes),
                "transcript_chars": len(transcript),
                "detected_language": result.get("detected_language"),
                "stt_model": result.get("model"),
            })
        if eff_sid:
            interaction_archive.record_event(
                session_id=eff_sid,
                event_type="stt_completed",
                source_component="api.speech_to_text",
                interaction_id=getattr(perf_rec, "interaction_id", None) if perf_rec else None,
                channel="voice",
                payload={
                    "transcript": transcript,
                    "detected_language": result.get("detected_language"),
                    "stt_model": result.get("model"),
                    "duration_ms": stt_dur_ms,
                    "audio_bytes": len(audio_bytes),
                },
            )

    return result


@app.post("/stt/partial")
async def partial_speech_to_text(
    file: UploadFile = File(...),
    language: Optional[str] = None,
    session_id: Optional[str] = Query(None),
    utterance_id: Optional[str] = Query(None),
    transcript_version: Optional[int] = Query(None),
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
    raw_req: Request = None,
):
    """
    Incremental partial transcription + read-only LLM prefill (max_tokens=0, cache_prompt=True).
    Never mutates cart, order, or conversation state.
    """
    audio_bytes = await file.read()
    if raw_req is not None and await raw_req.is_disconnected():
        return {"success": False, "cancelled": True, "message": "Request cancelled."}
    if not audio_bytes or len(audio_bytes) > 10 * 1024 * 1024:
        return {"success": False, "message": "Invalid partial audio payload."}

    eff_sid = (session_id or x_session_id or "").strip() or None
    eff_utt = (utterance_id or "").strip() or None
    if eff_sid and eff_utt and transcript_version is not None:
        if partial_transcript_gate.is_superseded(eff_sid, eff_utt, transcript_version):
            return {"success": False, "cancelled": True, "reason": "superseded"}

    prompt_bundle = _build_dynamic_stt_prompt_bundle_for_request(
        session_id=eff_sid,
        language=language,
    )
    dynamic_prompt = prompt_bundle["prompt"] if prompt_bundle else None
    dynamic_tokens = prompt_bundle.get("token_ids") if prompt_bundle else None

    def _run_partial_stt():
        return multilingual_stt_service.transcribe_partial_audio(
            audio_bytes=audio_bytes,
            filename="partial_audio.wav",
            language=language,
            prompt_override=dynamic_prompt,
            prompt_tokens_override=dynamic_tokens,
        )

    result = await asyncio.to_thread(_run_partial_stt)
    if not result.get("success") or not (result.get("text") or "").strip():
        return result

    prefill_res: Dict[str, Any] = {"prefilled": False, "reason": "missing_session_or_utterance"}
    if eff_sid and eff_utt:
        with cart_lock:
            cur_cart = list(session_carts.get(eff_sid) or [])
            cur_scr_entry = dict(session_screens.get(eff_sid) or {})
        merged_ui = {"screen": cur_scr_entry.get("screen") or "home", **(cur_scr_entry.get("extra") or {})}
        prefill_res = await asyncio.to_thread(
            conversation_engine.prefill_partial_turn,
            session_id=eff_sid,
            utterance_id=eff_utt,
            partial_transcript=result["text"],
            transcript_version=transcript_version,
            language_preference=language or "AUTO",
            detected_language=result.get("detected_language"),
            stt_metadata={
                "detected_language": result.get("detected_language"),
                "language_probability": result.get("language_probability"),
                "language_detection_method": result.get("language_detection_method"),
                "uncertain": result.get("uncertain"),
                "model": result.get("model"),
            },
            avg_logprob=result.get("avg_logprob"),
            no_speech_prob=result.get("no_speech_prob"),
            effective_cart=cur_cart,
            merged_ui=merged_ui,
        )

    return {
        **result,
        "utterance_id": eff_utt,
        "prefill": prefill_res,
    }


class BargeInCheckRequest(BaseModel):
    transcript: str
    assistant_spoken_text: str = ""


class EndpointCheckRequest(BaseModel):
    transcript: str


@app.post("/voice/barge-in-check")
async def voice_barge_in_check(request: BargeInCheckRequest):
    """Classifies a short mid-playback utterance as BACKCHANNEL vs INTERRUPT via the configured LLM."""
    return await asyncio.to_thread(
        conversation_engine.classify_barge_in_utterance,
        transcript=request.transcript,
        assistant_spoken_text=request.assistant_spoken_text,
    )


@app.post("/voice/endpoint-check")
async def voice_endpoint_check(request: EndpointCheckRequest):
    """Classifies whether a paused customer transcript appears COMPLETE vs INCOMPLETE via the configured LLM."""
    return await asyncio.to_thread(
        conversation_engine.classify_endpoint_completeness,
        transcript=request.transcript,
    )


@app.get("/behavior/status")
def get_behavior_learning_status():
    """Returns separated TEST vs PRODUCTION behaviour dataset counts, collection controls, and PostgreSQL status."""
    return {
        "success": True,
        **behavior_learning_engine.get_stats_summary(),
        "behavior_tracking_enabled": is_behavior_tracking_enabled(),
        "behavior_auto_learning_enabled": is_behavior_auto_learning_configured(),
        "behavior_auto_learning_active": is_behavior_auto_learning_active(),
        "postgres_store": behavior_event_store.get_status_summary(),
        "menu_postgres_store": menu_postgres_store.get_status_summary(),
        "interaction_archive": interaction_archive.get_status_summary(),
    }


class SessionOutcomeRequest(BaseModel):
    session_id: Optional[str] = None
    outcome: str = "abandoned"
    reason: Optional[str] = None


@app.post("/session/end")
def end_session_outcome(
    request: SessionOutcomeRequest,
    x_session_id: Optional[str] = Header(None, alias="X-Session-ID"),
):
    """Records session completion, timeout, cancellation, or abandonment."""
    sid = (request.session_id or x_session_id or "").strip()
    if not sid:
        raise HTTPException(status_code=400, detail="session_id is required")
    interaction_archive.record_session_outcome(
        session_id=sid,
        outcome=request.outcome,
        abandonment_reason=request.reason,
    )
    return {"success": True, "session_id": sid, "outcome": request.outcome}


@app.get("/archive/status")
def get_archive_status():
    """Returns aggregate interaction archive health and counts without exposing raw transcripts."""
    return {
        "success": True,
        **interaction_archive.get_status_summary(),
    }


@app.get("/archive/session/{session_id}")
def inspect_archived_session(
    session_id: str,
    raw_req: Request = None,
    x_admin_token: Optional[str] = Header(None, alias="X-Admin-Token"),
    authorization: Optional[str] = Header(None, alias="Authorization"),
):
    """
    Developer inspection endpoint for a single session's event trace.
    Requires PRASADAM_ADMIN_TOKEN if configured, or localhost/testclient access in dev.
    """
    configured_token = (os.getenv("PRASADAM_ADMIN_TOKEN") or "").strip()
    if configured_token:
        bearer = ""
        if authorization and authorization.lower().startswith("bearer "):
            bearer = authorization[7:].strip()
        if (x_admin_token or "").strip() != configured_token and bearer != configured_token:
            raise HTTPException(status_code=403, detail="Unauthorized archive inspection")
    else:
        client_host = raw_req.client.host if (raw_req and raw_req.client) else ""
        if client_host not in {"127.0.0.1", "::1", "localhost", "testclient", ""}:
            raise HTTPException(status_code=403, detail="Archive inspection restricted to localhost")

    trace = interaction_archive.get_session_trace(session_id, actor="api_developer")
    if trace is None:
        raise HTTPException(status_code=404, detail="Session not found in archive")
    return {"success": True, **trace}


@app.get("/behavior/predictions")
def get_behavior_predictions(
    screen: str = Query("categories"),
    category_id: Optional[str] = Query(None),
    section_id: Optional[str] = Query(None),
    item_id: Optional[str] = Query(None),
    data_scope: str = Query("production"),
):
    """
    Inspects transition predictions for a canonical page.
    Defaults strictly to `data_scope='production'`; pass `data_scope='test_simulation'`
    explicitly to simulate predictions on test data without polluting production stats.
    """
    if data_scope not in ("production", "test_simulation"):
        raise HTTPException(status_code=400, detail="data_scope must be 'production' or 'test_simulation'")
    page_key = canonical_page_key(
        screen,
        category_id=category_id,
        section_id=section_id,
        item_id=item_id,
    )
    if not page_key:
        raise HTTPException(status_code=400, detail="Invalid or missing screen/menu identifiers")
    return {
        "success": True,
        **behavior_learning_engine.predict_next_pages(page_key, data_scope=data_scope),
    }


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8002"))
    uvicorn.run("api:app", host=host, port=port, reload=True)
