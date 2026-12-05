import os
import re
import json
import uuid
import time
import queue
import base64
import shutil
import asyncio
import tempfile
import subprocess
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("prasadam.api")

from fastapi import FastAPI, HTTPException, Header, Query, Request, Response, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from conversation_service import (
    PrasadamConversationEngine,
    MessageRequest,
    KioskResponse,
    TurnCancelledError,
    calculate_cart_totals,
    apply_cart_actions,
)
from tts_service import kokoro_tts, KokoroTTSAPIError, GoogleCloudTTSAPIError
from multilingual_stt_service import multilingual_stt_service
from perf_instrumentation import (
    is_perf_enabled,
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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup/shutdown lifecycle: pre-warms Kokoro English TTS, Google Cloud TTS, Whisper, and LLM prefix cache."""
    def _warm():
        kokoro_tts.warm_up()
        logger.info("Pre-warmed Kokoro English TTS (%s) and greeting audio caches.", kokoro_tts.default_voice)
        multilingual_stt_service.warm_up_english_model()
        try:
            conversation_engine.warm_prefix_cache()
        except Exception as e:
            logger.warning("LLM prefix cache warmup notice: %s", e)

    threading.Thread(target=_warm, daemon=True).start()
    yield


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
            logger.info("HTTP %s %s -> %s (%.1fms)", request.method, path, response.status_code, duration_ms)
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
    elif path in {"/message", "/tts", "/stt", "/clarification/resolve"}:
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
            rec.record_endpoint(path=path, method=request.method, status_code=response.status_code, duration_ms=duration_ms)
            rec.add_span(
                stage="api_endpoint",
                operation=f"{request.method} {path}",
                duration_ms=duration_ms,
                meta={"status_code": response.status_code},
            )
            response.headers["X-Interaction-ID"] = rec.interaction_id
            if path in {"/message", "/tts", "/stt", "/clarification/resolve"}:
                response.headers["X-Perf-Backend"] = build_compact_header_payload(rec, path)
                if path in {"/message", "/tts", "/clarification/resolve"}:
                    perf_logger.info("[PERF_REPORT]\n%s", rec.format_table())
        logger.info("HTTP %s %s -> %s (%.1fms)", request.method, path, response.status_code, duration_ms)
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

# Canonical Menu Groups and 19 Original Sections (Source of Truth)
MENU_STRUCTURE = [
    {
        "id": "south_indian_favourites",
        "group_letter": "A",
        "title_english": "South Indian Favourites",
        "title_kannada": "ದಕ್ಷಿಣ ಭಾರತೀಯ ವಿಶೇಷಗಳು",
        "sections": [
            {"id": "south_indian_breakfast", "canonical_name": "South Indian Breakfast", "kannada_name": "ದಕ್ಷಿಣ ಭಾರತೀಯ ಉಪಾಹಾರ"},
            {"id": "dose_special", "canonical_name": "Dose Special", "kannada_name": "ದೋಸೆ ವಿಶೇಷ"},
            {"id": "bajji_pakoda_snacks", "canonical_name": "Bajji / Pakoda / Snacks", "kannada_name": "ಬಜ್ಜಿ / ಪಕೋಡ / ತಿಂಡಿಗಳು"}
        ]
    },
    {
        "id": "meals_and_rice",
        "group_letter": "B",
        "title_english": "Meals & Rice",
        "title_kannada": "ಊಟ ಮತ್ತು ಅನ್ನದ ವಿಧಗಳು",
        "sections": [
            {"id": "meals", "canonical_name": "Meals", "kannada_name": "ಊಟ"},
            {"id": "chinese_rice_items", "canonical_name": "Chinese Rice Items", "kannada_name": "ಚೈನೀಸ್ ರೈಸ್ ಐಟಮ್ಸ್"},
            {"id": "north_indian_rice_items", "canonical_name": "North Indian Rice Items", "kannada_name": "ಉತ್ತರ ಭಾರತೀಯ ರೈಸ್ ಐಟಮ್ಸ್"}
        ]
    },
    {
        "id": "curries_and_main_course",
        "group_letter": "C",
        "title_english": "Curries & Main Course",
        "title_kannada": "ಗ್ರೇವಿ ಮತ್ತು ಮುಖ್ಯ ಆಹಾರ",
        "sections": [
            {"id": "chinese_main_course", "canonical_name": "Chinese Main Course", "kannada_name": "ಚೈನೀಸ್ ಮೇನ್ ಕೋರ್ಸ್"},
            {"id": "dal_items", "canonical_name": "Dal Items", "kannada_name": "ದಾಲ್ ಐಟಮ್ಸ್"},
            {"id": "kadai", "canonical_name": "Kadai", "kannada_name": "ಕಡಾಯಿ"},
            {"id": "kofta", "canonical_name": "Kofta", "kannada_name": "ಕೊಫ್ತಾ"},
            {"id": "north_indian_jain_items", "canonical_name": "North Indian Jain Items", "kannada_name": "ಉತ್ತರ ಭಾರತೀಯ ಜೈನ್ ಐಟಮ್ಸ್"},
            {"id": "indian_curries", "canonical_name": "Indian Curries", "kannada_name": "ಭಾರತೀಯ ಮೇಲೋಗರಗಳು (ಕರಿಗಳು)"}
        ]
    },
    {
        "id": "starters_and_sides",
        "group_letter": "D",
        "title_english": "Starters & Sides",
        "title_kannada": "ಸ್ಟಾರ್ಟರ್ಸ್ ಮತ್ತು ಸೈಡ್ ಡಿಶ್ಗಳು",
        "sections": [
            {"id": "soups", "canonical_name": "Soups", "kannada_name": "ಸೂಪ್ಸ್"},
            {"id": "salads_raita_papad", "canonical_name": "Salads / Raita / Papad", "kannada_name": "ಸಲಾಡ್ಸ್ / ರಾಯ್ತ / ಹಪ್ಪಳ"},
            {"id": "chinese_starters", "canonical_name": "Chinese Starters", "kannada_name": "ಚೈನೀಸ್ ಸ್ಟಾರ್ಟರ್ಸ್"},
            {"id": "indian_starters", "canonical_name": "Indian Starters", "kannada_name": "ಭಾರತೀಯ ಸ್ಟಾರ್ಟರ್ಸ್"}
        ]
    },
    {
        "id": "indian_breads",
        "group_letter": "E",
        "title_english": "Indian Breads",
        "title_kannada": "ಭಾರತೀಯ ರೊಟ್ಟಿ ಮತ್ತು ಬ್ರೆಡ್",
        "sections": [
            {"id": "indian_breads_roti", "canonical_name": "Indian Breads / Roti", "kannada_name": "ಭಾರತೀಯ ರೊಟ್ಟಿ ಮತ್ತು ಬ್ರೆಡ್"}
        ]
    },
    {
        "id": "beverages_and_sweets",
        "group_letter": "F",
        "title_english": "Beverages & Sweets",
        "title_kannada": "ಪಾನೀಯಗಳು ಮತ್ತು ಸಿಹಿತಿಂಡಿಗಳು",
        "sections": [
            {"id": "hot_beverages", "canonical_name": "Hot Beverages", "kannada_name": "ಬಿಸಿ ಪಾನೀಯಗಳು"},
            {"id": "sweet_items", "canonical_name": "Sweet Items", "kannada_name": "ಸಿಹಿ ಪದಾರ್ಥಗಳು"}
        ]
    }
]

VALID_SECTION_IDS = {
    s["id"] for g in MENU_STRUCTURE for s in g["sections"]
}

# Production Section items store populated strictly with confirmed records
# Complete digitized menu catalogue containing 262 authentic items across 19 canonical sections
from menu_data import SECTION_ITEMS_DB, REVIEW_ITEMS_DB

# Indexed map of all authentic menu items by their stable ID
ALL_ITEMS_BY_ID: Dict[str, Dict[str, Any]] = {}
for sec_id, items in SECTION_ITEMS_DB.items():
    for item in items:
        ALL_ITEMS_BY_ID[item["id"]] = {
            "id": item["id"],
            "name": item["name"],
            "kannadaName": item.get("kannadaName"),
            "kannada_name": item.get("kannadaName"),
            "price": float(item["price"]),
            "category": item.get("category"),
            "section_id": sec_id,
            "description": item.get("description"),
            "product_knowledge": item.get("product_knowledge"),
            "image": item.get("image"),
            "is_veg": item.get("is_veg", True),
            "dietary_type": "pure_veg" if item.get("is_veg", True) else "non_veg",
            "available": bool(item.get("available", True)),
            "requires_review": bool(item.get("requires_review", False)),
            **({"review_reason": item["review_reason"]} if item.get("review_reason") else {}),
        }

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
    return {
        "status": "running",
        "service": "TheAtom Prasadam Kiosk API",
        "version": "1.0.0"
    }


@app.post("/session/start")
def start_session():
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
        session_screens[session_id] = {"screen": "home"}

    # Initialize fresh conversation memory and state isolated to this session
    conversation_engine.memory_manager.get_memory(session_id).reset_session()
    conversation_engine.sync_state_snapshot(session_id)

    return {
        "success": True,
        "session_id": session_id,
        "message": "Welcome to Prasadam",
        "greeting": "ನಮಸ್ಕಾರ! ಪ್ರಸಾದಂಗೆ ಸ್ವಾಗತ. ನಿಮಗೆ ಏನು ಬೇಕು?",
        "created_at": session_data["created_at"]
    }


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

    with cart_lock:
        if session_id not in session_screens:
            session_screens[session_id] = {"screen": "home", "seq": 0, "extra": {}}

        last_seq = session_screens[session_id].get("seq", 0)
        seq = int(request.get("seq")) if request.get("seq") is not None else (last_seq + 1)
        if seq >= last_seq:
            session_screens[session_id] = {
                "screen": screen,
                "seq": seq,
                "extra": {k: v for k, v in request.items() if k not in {"screen", "seq", "session_id"}},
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
def get_menu_item(item_id: str):
    """Returns a single menu item by stable ID from the authentic catalogue."""
    item = ALL_ITEMS_BY_ID.get(item_id)
    if not item:
        raise HTTPException(status_code=404, detail=f"Menu item '{item_id}' not found")
    return {
        "success": True,
        "item": item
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
        session_carts[sid] = []
        conversation_engine.sync_touch_cart(sid, [], action="clear")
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
        matched_db_item = ALL_ITEMS_BY_ID.get(target_item["id"])

        if action == "increase":
            if matched_db_item and (matched_db_item.get("available") is False or matched_db_item.get("requires_review") is True):
                raise HTTPException(status_code=400, detail=f"'{target_item['name']}' is currently unavailable for order")
            if target_item.get("quantity", 1) >= 99:
                raise HTTPException(status_code=400, detail="Maximum limit of 99 reached for this item")
            target_item["quantity"] = target_item.get("quantity", 1) + 1
            target_item["subtotal"] = round(target_item["price"] * target_item["quantity"], 2)

        elif action == "decrease":
            new_qty = target_item.get("quantity", 1) - 1
            if new_qty <= 0:
                cart.pop(target_idx)
            else:
                target_item["quantity"] = new_qty
                target_item["subtotal"] = round(target_item["price"] * new_qty, 2)

        elif action == "remove":
            cart.pop(target_idx)

        elif action == "set_quantity":
            if request.quantity is None or request.quantity < 0:
                raise HTTPException(status_code=400, detail="Quantity must be a non-negative integer")
            if request.quantity > 99:
                raise HTTPException(status_code=400, detail="Quantity cannot exceed 99 units")
            if request.quantity == 0:
                cart.pop(target_idx)
            else:
                if request.quantity > target_item.get("quantity", 1):
                    if matched_db_item and (matched_db_item.get("available") is False or matched_db_item.get("requires_review") is True):
                        raise HTTPException(status_code=400, detail=f"'{target_item['name']}' is currently unavailable for order")
                target_item["quantity"] = request.quantity
                target_item["subtotal"] = round(target_item["price"] * request.quantity, 2)

        else:
            raise HTTPException(status_code=400, detail=f"Unsupported action '{action}'")

        item_count, total = _calculate_cart_totals(cart)
        conversation_engine.sync_touch_cart(
            session_id,
            cart,
            action=action,
            item_id=target_item["id"],
        )
        return {
            "success": True,
            "cart": list(cart),
            "itemCount": item_count,
            "total": total
        }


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
            tracked_entry = session_screens.get(session_id, {})
            tracked_screen = tracked_entry.get("screen") or "home"
            screen_context = tracked_entry.get("extra") or {}
            req_screen = request.screen if (request.screen and not str(request.screen).startswith("/")) else None
            current_screen = req_screen or tracked_screen
            merged_ui_ctx = {**screen_context, **(request.ui_context or {})}
            logger.info("INCOMING /message request: interaction=%s, session=%s, screen=%s, modality=%s, message='%s'", (perf_rec.interaction_id if perf_rec else "-"), session_id, current_screen, request.input_modality, request.message)

            with cart_lock:
                if request.cart_items is not None and not session_carts.get(session_id):
                    session_carts[session_id] = list(request.cart_items)
                if session_id not in session_carts:
                    session_carts[session_id] = []
                cart_items = list(request.cart_items) if request.cart_items is not None else list(session_carts[session_id])
            if perf_rec is not None:
                perf_rec.record_db_query("load_session_screen_and_cart", (time.perf_counter() - t_db0) * 1000.0, count=len(cart_items))

        def _mutate_session_cart(actions: List[Dict[str, Any]]) -> Dict[str, Any]:
            with cart_lock:
                if request.cart_items is not None and not session_carts.get(session_id):
                    session_carts[session_id] = list(request.cart_items)
                if session_id not in session_carts:
                    session_carts[session_id] = []
                snapshot = apply_cart_actions(session_carts[session_id], actions, ALL_ITEMS_BY_ID)
                session_carts[session_id] = list(snapshot["cart"])
                return snapshot

        # Process unified tool-calling cashier loop -> validated POS execution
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
            interaction_id=perf_rec.interaction_id if perf_rec else request.interaction_id,
            interrupted_assistant_context=(
                request.interrupted_assistant_context.model_dump()
                if request.interrupted_assistant_context is not None
                else None
            ),
        )

        # Keep tracked screen snapshot aligned if tool-driven navigation occurred
        if response.screen and response.screen != "previous":
            with perf_span("database", "persist_session_screen"):
                t_sc0 = time.perf_counter()
                with cart_lock:
                    prev_seq = session_screens.get(session_id, {}).get("seq", 0)
                    nav_extra = dict(screen_context)
                    if response.screen in ("home", "categories"):
                        for k in ("section_id", "section", "category_id", "category", "item_id"):
                            nav_extra.pop(k, None)
                    elif response.screen == "subcategories":
                        for k in ("section_id", "section", "item_id"):
                            nav_extra.pop(k, None)
                    for key in ("section_id", "category_id", "item_id"):
                        if response.data.get(key) is not None:
                            nav_extra[key] = response.data[key]
                    session_screens[session_id] = {
                        "screen": response.screen,
                        "seq": prev_seq,
                        "extra": nav_extra,
                        "updated_at": time.time(),
                    }
                if perf_rec is not None:
                    perf_rec.record_db_query("persist_session_screen", (time.perf_counter() - t_sc0) * 1000.0, count=1)

        with perf_span("response_serialization", "serialize_kiosk_response") as ser_meta:
            serialized_json = response.model_dump_json()
            if ser_meta is not None:
                ser_meta["response_bytes"] = len(serialized_json.encode("utf-8"))

        section_id = response.data.get("section_id")
        options = response.data.get("options") or []
        items_summary = [f"{it.get('name')} (₹{it.get('price', 0):.0f})" for it in options[:4] if isinstance(it, dict) and "name" in it]
        items_str = f", menu_items={items_summary}" if items_summary else ""
        logger.info(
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
            perf_logger.info("[PERF_REPORT]\n%s", perf_rec.format_table())
        return Response(content=serialized_json, media_type="application/json")
    finally:
        end_perf_context(rebound_tok)


def _persist_session_screen_for_response(
    *,
    session_id: str,
    response: KioskResponse,
    screen_context: Dict[str, Any],
    perf_rec: Optional[Any] = None,
) -> None:
    if response.screen and response.screen != "previous":
        with perf_span("database", "persist_session_screen"):
            t_sc0 = time.perf_counter()
            with cart_lock:
                prev_seq = session_screens.get(session_id, {}).get("seq", 0)
                nav_extra = dict(screen_context)
                if response.screen in ("home", "categories"):
                    for k in ("section_id", "section", "category_id", "category", "item_id"):
                        nav_extra.pop(k, None)
                elif response.screen == "subcategories":
                    for k in ("section_id", "section", "item_id"):
                        nav_extra.pop(k, None)
                for key in ("section_id", "category_id", "item_id"):
                    if response.data.get(key) is not None:
                        nav_extra[key] = response.data[key]
                session_screens[session_id] = {
                    "screen": response.screen,
                    "seq": prev_seq,
                    "extra": nav_extra,
                    "updated_at": time.time(),
                }
            if perf_rec is not None:
                perf_rec.record_db_query("persist_session_screen", (time.perf_counter() - t_sc0) * 1000.0, count=1)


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

    tracked_entry = session_screens.get(session_id, {})
    tracked_screen = tracked_entry.get("screen") or "home"
    screen_context = tracked_entry.get("extra") or {}
    req_screen = request.screen if (request.screen and not str(request.screen).startswith("/")) else None
    current_screen = req_screen or tracked_screen
    merged_ui_ctx = {**screen_context, **(request.ui_context or {})}

    with cart_lock:
        if request.cart_items is not None and not session_carts.get(session_id):
            session_carts[session_id] = list(request.cart_items)
        if session_id not in session_carts:
            session_carts[session_id] = []
        cart_items = list(request.cart_items) if request.cart_items is not None else list(session_carts[session_id])

    def _mutate_session_cart(actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        with cart_lock:
            if request.cart_items is not None and not session_carts.get(session_id):
                session_carts[session_id] = list(request.cart_items)
            if session_id not in session_carts:
                session_carts[session_id] = []
            snapshot = apply_cart_actions(session_carts[session_id], actions, ALL_ITEMS_BY_ID)
            session_carts[session_id] = list(snapshot["cart"])
            return snapshot

    ev_q: "queue.Queue[Optional[tuple[str, Dict[str, Any]]]]" = queue.Queue()
    abort_event = threading.Event()

    def _emit_event(ev_type: str, payload: Dict[str, Any]) -> None:
        if not abort_event.is_set():
            ev_q.put((ev_type, payload))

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
                interaction_id=perf_rec.interaction_id if perf_rec else request.interaction_id,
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
            result_box["error"] = exc
        finally:
            end_perf_context(re_tok)
            ev_q.put(None)

    async def _ndjson_iter():
        first_audio_ms: Optional[float] = None
        slow_ack_sent = False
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
                err_ev = {"type": "error", "message": str(result_box["error"])}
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
            )
            total_stream_ms = (time.perf_counter() - t_stream_start) * 1000.0
            perf_summary = None
            if perf_rec is not None:
                perf_rec.record_endpoint(path="/message/stream", method="POST", status_code=200, duration_ms=total_stream_ms)
                perf_summary = json.loads(build_compact_header_payload(perf_rec, "/message/stream"))
                check_ms = first_audio_ms if first_audio_ms is not None else total_stream_ms
                log_sla_breach_if_needed(
                    interaction_id=perf_rec.interaction_id,
                    first_audio_ms=check_ms,
                    threshold_ms=3000.0,
                    stages_ms=perf_summary.get("stages_ms"),
                )
            complete_ev = {
                "type": "complete",
                "response": resp.model_dump(),
                "perf": perf_summary,
                "first_audio_ms": round(first_audio_ms, 1) if first_audio_ms is not None else None,
                "total_ms": round(total_stream_ms, 1),
            }
            yield (json.dumps(complete_ev, ensure_ascii=False) + "\n").encode("utf-8")
        finally:
            end_perf_context(iter_tok)
            end_perf_context(stream_tok)

    headers = {"Cache-Control": "no-cache"}
    if perf_rec is not None:
        headers["X-Interaction-ID"] = perf_rec.interaction_id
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
    logger.info("INCOMING /tts request: voice=%s, text='%s'", voice or "default", text[:80])


    try:
        with perf_span("tts", "tts_synthesize_endpoint", meta={"voice": voice or "default", "text_chars": len(text)}):
            meta = kokoro_tts.synthesize_with_metadata(text, voice=voice, speed=speed)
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
            logger.info(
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
    logger.info(
        "INCOMING /tts/status -> active_engine=%s, primary=%s, kokoro_enabled=%s, voice=%s, google_tts_ready=%s",
        status.get("active_engine"), status.get("primary_provider"),
        status.get("kokoro_enabled"), status.get("default_voice"),
        status.get("google_tts", {}).get("available")
    )
    return status


# ==============================================================================
# Speech to Text (STT) Endpoint
# ==============================================================================

@app.post("/stt")
async def speech_to_text(file: UploadFile = File(...), language: Optional[str] = None, raw_req: Request = None):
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

    t_stt0 = time.perf_counter()
    stt_ctx = contextvars.copy_context()

    def _run_stt():
        with perf_span("stt", "whisper_transcribe", meta={"input_bytes": len(audio_bytes), "ext": orig_ext, "language": language or "auto"}):
            return multilingual_stt_service.transcribe_audio(
                audio_bytes=audio_bytes,
                filename=f"raw_audio.{orig_ext}",
                language=language,
            )

    result = await asyncio.to_thread(stt_ctx.run, _run_stt)

    if result.get("success"):
        transcript = result.get("text", "")
        perf_rec = get_current_perf_record()
        if perf_rec:
            perf_rec.record_stt({
                "duration_ms": round((time.perf_counter() - t_stt0) * 1000.0, 3),
                "audio_bytes": len(audio_bytes),
                "transcript_chars": len(transcript),
                "detected_language": result.get("detected_language"),
                "stt_model": result.get("model"),
            })

    return result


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


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8002"))
    uvicorn.run("api:app", host=host, port=port, reload=True)
