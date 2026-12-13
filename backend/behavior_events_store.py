"""
Anonymous Customer Ordering-Sequence Event Store (PostgreSQL).

Phase: Cold-Start Data Collection ONLY.
- Records touch and voice customer ordering journeys in strict per-session order.
- Never stores personal information (names, phone numbers, emails, transcripts).
- Respects `BEHAVIOR_TRACKING_ENABLED` (default true) and locks auto-learning OFF
  (`BEHAVIOR_AUTO_LEARNING_ENABLED=false`, always inactive in this phase).
- Executes PostgreSQL writes via a non-blocking single-writer daemon queue so cart
  confirmations and animations are never slowed down or broken by DB latency/errors.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict, deque
from datetime import datetime, timezone
import getpass
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, Iterable, List, Optional
import uuid

try:
    import psycopg
except Exception:  # pragma: no cover
    psycopg = None  # type: ignore[assignment]

from behavior_learning import canonical_page_key, compute_time_context, parse_page_key
from menu_data import ALL_ITEMS_BY_ID, MENU_STRUCTURE, SECTION_ITEMS_DB, build_catalogue_metadata

logger = logging.getLogger("prasadam.behavior.postgres")

_MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_SECTION_META, _CATEGORY_META, _ = build_catalogue_metadata(MENU_STRUCTURE, SECTION_ITEMS_DB)
_VALID_CHANNELS = {"touch", "voice", "system"}
_AUTO_LEARNING_LOCK_WARNED = False


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_behavior_tracking_enabled() -> bool:
    """Returns whether anonymous customer behaviour collection is enabled."""
    return _parse_bool_env("BEHAVIOR_TRACKING_ENABLED", True)


def is_behavior_auto_learning_configured() -> bool:
    """Reads the `BEHAVIOR_AUTO_LEARNING_ENABLED` config flag without activating it."""
    return _parse_bool_env("BEHAVIOR_AUTO_LEARNING_ENABLED", False)


def is_behavior_auto_learning_active() -> bool:
    """
    Safety lock for Cold-Start Data Collection phase.
    Auto-learning and behaviour-driven navigation overrides MUST remain disabled
    even if `BEHAVIOR_AUTO_LEARNING_ENABLED` is accidentally set to `true`.
    """
    global _AUTO_LEARNING_LOCK_WARNED
    if is_behavior_auto_learning_configured() and not _AUTO_LEARNING_LOCK_WARNED:
        _AUTO_LEARNING_LOCK_WARNED = True
        logger.warning(
            "BEHAVIOR_AUTO_LEARNING_ENABLED=true detected, but automatic learning is locked OFF "
            "during the cold-start data-collection phase."
        )
    return False


def resolve_postgres_dsn(explicit_dsn: Optional[str] = None) -> str:
    """Resolves PostgreSQL DSN, isolating pytest runs from live runtime storage by default."""
    if explicit_dsn and explicit_dsn.strip():
        return explicit_dsn.strip()
    user = os.getenv("PGUSER") or getpass.getuser() or "darshan"
    if os.getenv("PYTEST_CURRENT_TEST"):
        test_dsn = os.getenv("PRASADAM_TEST_POSTGRES_DSN", "").strip()
        if test_dsn:
            return test_dsn
        return f"postgresql://{user}@127.0.0.1:5432/prasadam_kiosk_test"
    env_dsn = (os.getenv("PRASADAM_POSTGRES_DSN") or os.getenv("DATABASE_URL") or "").strip()
    if env_dsn:
        return env_dsn
    return f"postgresql://{user}@127.0.0.1:5432/prasadam_kiosk"


def normalize_channel(channel: Optional[str]) -> str:
    norm = (channel or "").strip().lower()
    if norm in ("voice", "spoken", "mic"):
        return "voice"
    if norm in ("system",):
        return "system"
    return "touch"


def compute_daypart(ts: Optional[float] = None) -> str:
    """Derives restaurant local daypart (`morning`, `lunch`, `evening`, `dinner`, `late`)."""
    bucket, _, _ = compute_time_context(ts)
    return bucket


def resolve_catalogue_names(
    *,
    item_id: Optional[str] = None,
    category_id: Optional[str] = None,
    subcategory_id: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Resolves authoritative item, category, and subcategory IDs + names from menu data."""
    resolved_item_id: Optional[str] = None
    resolved_item_name: Optional[str] = None
    resolved_sub_id: Optional[str] = None
    resolved_sub_name: Optional[str] = None
    resolved_cat_id: Optional[str] = None
    resolved_cat_name: Optional[str] = None

    if item_id and item_id in ALL_ITEMS_BY_ID:
        it = ALL_ITEMS_BY_ID[item_id]
        resolved_item_id = it["id"]
        resolved_item_name = it.get("name")
        resolved_sub_id = it.get("section_id") or subcategory_id

    if not resolved_sub_id and subcategory_id and subcategory_id in _SECTION_META:
        resolved_sub_id = subcategory_id

    if resolved_sub_id and resolved_sub_id in _SECTION_META:
        sec_meta = _SECTION_META[resolved_sub_id]
        resolved_sub_name = sec_meta.get("canonical_name")
        resolved_cat_id = sec_meta.get("parent_category") or category_id

    if not resolved_cat_id and category_id and category_id in _CATEGORY_META:
        resolved_cat_id = category_id

    if resolved_cat_id and resolved_cat_id in _CATEGORY_META:
        resolved_cat_name = _CATEGORY_META[resolved_cat_id].get("title_english")

    return {
        "item_id": resolved_item_id,
        "item_name": resolved_item_name,
        "category_id": resolved_cat_id,
        "category_name": resolved_cat_name,
        "subcategory_id": resolved_sub_id,
        "subcategory_name": resolved_sub_name,
    }


def build_cart_snapshot(cart: Optional[Iterable[Dict[str, Any]]]) -> Dict[str, Any]:
    """Creates a compact, non-personal cart snapshot for metadata."""
    items: List[Dict[str, Any]] = []
    item_count = 0
    cart_total = 0.0
    for entry in cart or []:
        if not isinstance(entry, dict):
            continue
        iid = entry.get("id") or entry.get("item_id")
        if not iid:
            continue
        names = resolve_catalogue_names(item_id=iid)
        cat_item = ALL_ITEMS_BY_ID.get(iid) or {}
        qty = max(1, int(entry.get("quantity") or 1))
        unit_price = float(cat_item.get("price", entry.get("price") or 0.0))
        item_count += qty
        cart_total += unit_price * qty
        items.append({
            "item_id": iid,
            "item_name": names["item_name"] or entry.get("name") or iid,
            "category_id": names["category_id"],
            "subcategory_id": names["subcategory_id"],
            "quantity": qty,
            "unit_price": round(unit_price, 2),
        })
    return {
        "item_count": item_count,
        "cart_total": round(cart_total, 2),
        "items": items,
    }


class BehaviorEventStore:
    """
    PostgreSQL-backed anonymous customer ordering-sequence store.

    - Non-blocking writes via dedicated background worker queue.
    - Bounded retry buffer on transient DB errors (never crashes or blocks cart).
    - Strict monotonic `sequence_index` per session + DB unique `idempotency_key`.
    """

    def __init__(
        self,
        *,
        dsn: Optional[str] = None,
        migrations_dir: Optional[Path] = None,
        connect_timeout: float = 2.0,
    ) -> None:
        self._explicit_dsn = dsn
        self._migrations_dir = migrations_dir or _MIGRATIONS_DIR
        self._connect_timeout = max(0.5, float(connect_timeout))

        self._lock = threading.RLock()
        self._session_states: Dict[str, Dict[str, Any]] = {}
        self._seen_idem_keys: "OrderedDict[str, None]" = OrderedDict()
        self._db_hydrated_sessions: set[str] = set()

        self._queue: "queue.Queue[Optional[tuple[str, Any]]]" = queue.Queue()
        self._retry_buffer: "deque[tuple[str, Any]]" = deque(maxlen=1000)
        self._conn: Optional[Any] = None
        self._migrated_dsn: Optional[str] = None
        self._last_error: Optional[str] = None
        self._failed_write_count: int = 0
        self._closed = False

        self._worker = threading.Thread(
            target=self._writer_loop,
            name="prasadam-pg-behavior-writer",
            daemon=True,
        )
        self._worker.start()

    @property
    def dsn(self) -> str:
        return resolve_postgres_dsn(self._explicit_dsn)

    def _get_session_state(self, session_id: str) -> Dict[str, Any]:
        st = self._session_states.get(session_id)
        if st is None:
            st = {
                "seq": 0,
                "last_page": None,
                "last_add": None,
                "completed": False,
                "abandoned": False,
                "has_events": False,
                "order_id": None,
            }
            self._session_states[session_id] = st
            if len(self._session_states) > 2000:
                oldest = next(iter(self._session_states))
                if oldest != session_id:
                    self._session_states.pop(oldest, None)
        return st

    def _register_idem_key_locked(self, idem_key: Optional[str]) -> bool:
        """Returns True if new (or None), False if already seen in-process."""
        if not idem_key:
            return True
        if idem_key in self._seen_idem_keys:
            return False
        self._seen_idem_keys[idem_key] = None
        while len(self._seen_idem_keys) > 5000:
            self._seen_idem_keys.popitem(last=False)
        return True

    def _enqueue_event(
        self,
        *,
        session_id: str,
        event_type: str,
        channel: str,
        item_id: Optional[str] = None,
        category_id: Optional[str] = None,
        subcategory_id: Optional[str] = None,
        order_id: Optional[str] = None,
        quantity: Optional[int] = None,
        current_page: Optional[str] = None,
        destination_page: Optional[str] = None,
        success: bool = True,
        idempotency_key: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if not is_behavior_tracking_enabled() or not session_id or self._closed:
            return None

        ts_epoch = float(timestamp if timestamp is not None else time.time())
        ts_dt = datetime.fromtimestamp(ts_epoch, tz=timezone.utc)
        daypart = compute_daypart(ts_epoch)
        ch = normalize_channel(channel)
        if ch not in _VALID_CHANNELS:
            ch = "touch"

        names = resolve_catalogue_names(
            item_id=item_id,
            category_id=category_id,
            subcategory_id=subcategory_id,
        )
        clean_meta = dict(metadata or {})

        with self._lock:
            if not self._register_idem_key_locked(idempotency_key):
                return None

            st = self._get_session_state(session_id)
            st["seq"] += 1
            seq_idx = st["seq"]
            st["has_events"] = True
            if destination_page:
                st["last_page"] = destination_page
            elif current_page and not st["last_page"]:
                st["last_page"] = current_page

            event_id = str(uuid.uuid4())
            effective_order_id = order_id if order_id is not None else st.get("order_id")

            # Link previous product_added event in this session to what happened next
            prev_add = st.get("last_add")
            if prev_add is not None and event_type != "session_started":
                followup_patch: Dict[str, Any] = {}
                if event_type == "product_added":
                    followup_patch = {
                        "next_added_item_id": names["item_id"],
                        "next_added_item_name": names["item_name"],
                        "next_added_category_id": names["category_id"],
                        "next_added_subcategory_id": names["subcategory_id"],
                        "ended_without_another_addition": False,
                    }
                    if not prev_add.get("followup_next_event_type"):
                        followup_patch.update({
                            "next_event_type": event_type,
                            "next_page": destination_page or current_page,
                            "next_category_id": names["category_id"],
                            "next_subcategory_id": names["subcategory_id"],
                            "stayed_on_same_page": (destination_page or current_page) == prev_add.get("page"),
                            "manual_navigation": bool(clean_meta.get("manual_navigation", False)),
                            "proceeded_to_checkout": False,
                        })
                        prev_add["followup_next_event_type"] = event_type
                    prev_add["has_followup_add"] = True
                elif event_type in ("category_viewed", "product_viewed", "checkout_started"):
                    if not prev_add.get("followup_next_event_type"):
                        nav_dest = destination_page or current_page
                        followup_patch = {
                            "next_event_type": event_type,
                            "next_page": nav_dest,
                            "next_category_id": names["category_id"],
                            "next_subcategory_id": names["subcategory_id"],
                            "stayed_on_same_page": nav_dest == prev_add.get("page"),
                            "manual_navigation": bool(clean_meta.get("manual_navigation", False)),
                            "proceeded_to_checkout": event_type == "checkout_started" or nav_dest == "cart",
                        }
                        prev_add["followup_next_event_type"] = event_type
                elif event_type == "order_completed":
                    followup_patch = {
                        "proceeded_to_checkout": True,
                        "order_completed": True,
                        "ended_without_another_addition": not bool(prev_add.get("has_followup_add")),
                    }
                    if not prev_add.get("followup_next_event_type"):
                        followup_patch["next_event_type"] = "order_completed"
                        followup_patch["next_page"] = "order_complete"
                        prev_add["followup_next_event_type"] = "order_completed"
                elif event_type == "session_abandoned":
                    followup_patch = {
                        "session_abandoned": True,
                        "ended_without_another_addition": not bool(prev_add.get("has_followup_add")),
                    }
                    if not prev_add.get("followup_next_event_type"):
                        followup_patch["next_event_type"] = "session_abandoned"
                        prev_add["followup_next_event_type"] = "session_abandoned"

                if followup_patch:
                    self._queue.put((
                        "merge_metadata",
                        {
                            "event_id": prev_add["event_id"],
                            "patch": {"followup": followup_patch},
                        },
                    ))

            if event_type == "product_added":
                clean_meta.setdefault(
                    "stayed_on_same_page",
                    destination_page is None or destination_page == current_page,
                )
                st["last_add"] = {
                    "event_id": event_id,
                    "item_id": names["item_id"],
                    "category_id": names["category_id"],
                    "subcategory_id": names["subcategory_id"],
                    "page": destination_page or current_page,
                    "has_followup_add": False,
                    "followup_next_event_type": None,
                }

            row = {
                "event_id": event_id,
                "session_id": session_id,
                "order_id": effective_order_id,
                "event_type": event_type,
                "item_id": names["item_id"],
                "item_name": names["item_name"],
                "category_id": names["category_id"],
                "category_name": names["category_name"],
                "subcategory_id": names["subcategory_id"],
                "subcategory_name": names["subcategory_name"],
                "quantity": int(quantity) if quantity is not None else None,
                "sequence_index": seq_idx,
                "channel": ch,
                "timestamp": ts_dt,
                "daypart": daypart,
                "success": bool(success),
                "current_page": current_page,
                "destination_page": destination_page,
                "idempotency_key": idempotency_key,
                "metadata": clean_meta,
            }
            self._queue.put(("insert", row))
            return {
                "event_id": event_id,
                "session_id": session_id,
                "sequence_index": seq_idx,
                "event_type": event_type,
                "channel": ch,
            }

    def record_session_started(
        self,
        *,
        session_id: str,
        previous_session_id: Optional[str] = None,
        channel: str = "touch",
    ) -> Optional[Dict[str, Any]]:
        if previous_session_id and previous_session_id != session_id:
            self.finalize_abandoned_session(
                session_id=previous_session_id,
                reason="new_session_started",
            )
        return self._enqueue_event(
            session_id=session_id,
            event_type="session_started",
            channel=channel,
            current_page="home",
            destination_page="home",
            idempotency_key=f"session_started:{session_id}",
            metadata={"auto_learning_active": is_behavior_auto_learning_active()},
        )

    def finalize_abandoned_session(
        self,
        *,
        session_id: Optional[str],
        reason: str = "session_ended",
    ) -> Optional[Dict[str, Any]]:
        if not session_id or session_id == "default":
            return None
        with self._lock:
            st = self._session_states.get(session_id)
            if not st or not st.get("has_events") or st.get("completed") or st.get("abandoned"):
                return None
            st["abandoned"] = True
            last_page = st.get("last_page") or "home"
        return self._enqueue_event(
            session_id=session_id,
            event_type="session_abandoned",
            channel="system",
            current_page=last_page,
            destination_page="home",
            idempotency_key=f"session_abandoned:{session_id}",
            metadata={"reason": reason},
        )

    def record_view_or_navigation(
        self,
        *,
        session_id: str,
        prev_page: Optional[str],
        curr_page: Optional[str],
        category_id: Optional[str] = None,
        subcategory_id: Optional[str] = None,
        item_id: Optional[str] = None,
        channel: str = "touch",
        manual_navigation: bool = True,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not session_id or not curr_page or prev_page == curr_page:
            return None
        if curr_page == "home" and (not prev_page or prev_page == "home"):
            return None

        parsed = parse_page_key(curr_page)
        eff_cat = category_id or parsed.get("category_id")
        eff_sub = subcategory_id or parsed.get("section_id")
        eff_item = item_id or parsed.get("item_id")

        if curr_page == "product" or curr_page.startswith("product:"):
            ev_type = "product_viewed"
        elif curr_page == "cart":
            ev_type = "checkout_started"
        elif curr_page in ("categories",) or curr_page.startswith(("subcategories:", "menu_items:")):
            ev_type = "category_viewed"
        else:
            # Skip emitting a category_viewed event for order_complete or internal clarification mount echoes
            return None

        meta = {
            "manual_navigation": bool(manual_navigation),
            **(extra_metadata or {}),
        }
        return self._enqueue_event(
            session_id=session_id,
            event_type=ev_type,
            channel=channel,
            item_id=eff_item,
            category_id=eff_cat,
            subcategory_id=eff_sub,
            current_page=prev_page,
            destination_page=curr_page,
            metadata=meta,
        )

    def record_cart_mutation_batch(
        self,
        *,
        session_id: str,
        applied_ops: Optional[List[Dict[str, Any]]],
        cart_after: Optional[List[Dict[str, Any]]],
        before_qty_by_id: Optional[Dict[str, int]] = None,
        prior_cart: Optional[List[Dict[str, Any]]] = None,
        current_page: Optional[str] = None,
        destination_page: Optional[str] = None,
        channel: str = "touch",
        subchannel: Optional[str] = None,
        interaction_id: Optional[str] = None,
        base_idempotency_key: Optional[str] = None,
        intent: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Records authoritative cart additions, quantity changes, and removals from `applied_ops`.
        Only mutations that succeeded (`applied_ops`) are recorded. Failed/rejected ops never reach here.
        """
        if not session_id or not applied_ops:
            return []

        snap = build_cart_snapshot(cart_after)
        after_qty_by_id: Dict[str, int] = {
            str(it["item_id"]): int(it["quantity"])
            for it in snap["items"]
            if it.get("item_id")
        }
        before_map = dict(before_qty_by_id or {})
        eff_curr_page = current_page or "categories"
        eff_dest_page = destination_page or eff_curr_page
        events: List[Dict[str, Any]] = []

        def _make_idem(idx: int, ev_t: str, iid: Optional[str]) -> Optional[str]:
            if not base_idempotency_key:
                return None
            return f"{base_idempotency_key}:{idx}:{ev_t}:{iid or 'none'}"

        def _base_meta(cart_action: str, prev_q: int, res_q: int, delta_q: int) -> Dict[str, Any]:
            meta: Dict[str, Any] = {
                "cart_action": cart_action,
                "previous_quantity": prev_q,
                "resulting_quantity": res_q,
                "delta_quantity": delta_q,
                "cart_snapshot": snap,
                "stayed_on_same_page": eff_dest_page == eff_curr_page,
                "auto_learning_active": is_behavior_auto_learning_active(),
            }
            if subchannel:
                meta["subchannel"] = subchannel
            if interaction_id:
                meta["interaction_id"] = interaction_id
            if intent:
                meta["intent"] = intent
            return meta

        for idx, op in enumerate(applied_ops):
            if not isinstance(op, dict):
                continue
            atype = op.get("type")

            if atype == "add_to_cart":
                iid = op.get("id")
                qty = int(op.get("quantity") or 1)
                if not iid or qty <= 0:
                    continue
                prev_q = int(before_map.get(iid, 0))
                res_q = int(after_qty_by_id.get(iid, prev_q + qty))
                before_map[iid] = prev_q + qty
                ev = self._enqueue_event(
                    session_id=session_id,
                    event_type="product_added",
                    channel=channel,
                    item_id=iid,
                    quantity=qty,
                    current_page=eff_curr_page,
                    destination_page=eff_dest_page,
                    success=True,
                    idempotency_key=_make_idem(idx, "product_added", iid),
                    metadata=_base_meta("add_to_cart", prev_q, res_q, qty),
                )
                if ev:
                    events.append(ev)

            elif atype == "remove_from_cart":
                iid = op.get("id")
                rem_qty = int(op.get("removed_quantity") or before_map.get(iid or "", 1) or 1)
                if not iid or rem_qty <= 0:
                    continue
                prev_q = int(before_map.get(iid, rem_qty))
                res_q = int(after_qty_by_id.get(iid, max(0, prev_q - rem_qty)))
                before_map[iid] = res_q
                ev = self._enqueue_event(
                    session_id=session_id,
                    event_type="product_removed",
                    channel=channel,
                    item_id=iid,
                    quantity=rem_qty,
                    current_page=eff_curr_page,
                    destination_page=eff_dest_page,
                    success=True,
                    idempotency_key=_make_idem(idx, "product_removed", iid),
                    metadata=_base_meta(str(op.get("cart_action") or "remove_from_cart"), prev_q, res_q, -rem_qty),
                )
                if ev:
                    events.append(ev)

            elif atype == "set_quantity":
                iid = op.get("id")
                if not iid:
                    continue
                new_q = int(op.get("quantity") or 0)
                prev_q = int(before_map.get(iid, new_q))
                delta = new_q - prev_q
                before_map[iid] = new_q
                if delta > 0:
                    ev = self._enqueue_event(
                        session_id=session_id,
                        event_type="product_added",
                        channel=channel,
                        item_id=iid,
                        quantity=delta,
                        current_page=eff_curr_page,
                        destination_page=eff_dest_page,
                        success=True,
                        idempotency_key=_make_idem(idx, "product_added", iid),
                        metadata=_base_meta("set_quantity", prev_q, new_q, delta),
                    )
                    if ev:
                        events.append(ev)
                elif delta < 0:
                    ev = self._enqueue_event(
                        session_id=session_id,
                        event_type="product_removed",
                        channel=channel,
                        item_id=iid,
                        quantity=abs(delta),
                        current_page=eff_curr_page,
                        destination_page=eff_dest_page,
                        success=True,
                        idempotency_key=_make_idem(idx, "product_removed", iid),
                        metadata=_base_meta("set_quantity", prev_q, new_q, delta),
                    )
                    if ev:
                        events.append(ev)

            elif atype == "replace_cart_item":
                rem_id = op.get("remove_id")
                add_id = op.get("add_id")
                add_qty = int(op.get("add_quantity") or 1)
                if rem_id:
                    prev_rem_q = int(before_map.get(rem_id, 1))
                    before_map[rem_id] = 0
                    ev_r = self._enqueue_event(
                        session_id=session_id,
                        event_type="product_removed",
                        channel=channel,
                        item_id=rem_id,
                        quantity=prev_rem_q,
                        current_page=eff_curr_page,
                        destination_page=eff_dest_page,
                        success=True,
                        idempotency_key=_make_idem(idx, "product_removed", rem_id),
                        metadata=_base_meta("replace_cart_item", prev_rem_q, 0, -prev_rem_q),
                    )
                    if ev_r:
                        events.append(ev_r)
                if add_id and add_qty > 0:
                    prev_add_q = int(before_map.get(add_id, 0))
                    res_add_q = int(after_qty_by_id.get(add_id, prev_add_q + add_qty))
                    before_map[add_id] = prev_add_q + add_qty
                    ev_a = self._enqueue_event(
                        session_id=session_id,
                        event_type="product_added",
                        channel=channel,
                        item_id=add_id,
                        quantity=add_qty,
                        current_page=eff_curr_page,
                        destination_page=eff_dest_page,
                        success=True,
                        idempotency_key=_make_idem(idx, "product_added", add_id),
                        metadata=_base_meta("replace_cart_item", prev_add_q, res_add_q, add_qty),
                    )
                    if ev_a:
                        events.append(ev_a)

            elif atype == "clear_cart":
                for c_idx, old_line in enumerate(prior_cart or []):
                    if not isinstance(old_line, dict):
                        continue
                    old_id = old_line.get("id") or old_line.get("item_id")
                    old_q = int(old_line.get("quantity") or 1)
                    if not old_id or old_q <= 0:
                        continue
                    ev_c = self._enqueue_event(
                        session_id=session_id,
                        event_type="product_removed",
                        channel=channel,
                        item_id=old_id,
                        quantity=old_q,
                        current_page=eff_curr_page,
                        destination_page=eff_dest_page,
                        success=True,
                        idempotency_key=_make_idem(idx * 100 + c_idx, "product_removed", old_id),
                        metadata=_base_meta("clear_cart", old_q, 0, -old_q),
                    )
                    if ev_c:
                        events.append(ev_c)

        return events

    def update_events_destination(
        self,
        *,
        session_id: str,
        event_ids: List[str],
        current_page: Optional[str],
        destination_page: Optional[str],
        intent: Optional[str] = None,
    ) -> None:
        if not is_behavior_tracking_enabled() or not event_ids or not destination_page or self._closed:
            return
        with self._lock:
            st = self._session_states.get(session_id)
            if st is not None:
                st["last_page"] = destination_page
                if st.get("last_add") and st["last_add"].get("event_id") in event_ids:
                    st["last_add"]["page"] = destination_page
        self._queue.put((
            "update_destination",
            {
                "event_ids": list(event_ids),
                "destination_page": destination_page,
                "stayed_on_same_page": destination_page == current_page,
                "intent": intent,
            },
        ))

    def record_order_completed(
        self,
        *,
        session_id: str,
        order_id: str,
        order_number: Optional[str],
        validated_items: List[Dict[str, Any]],
        total_amount: float,
        payment_method: str,
        channel: str = "touch",
        idempotency_key: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if not is_behavior_tracking_enabled() or not session_id or not order_id:
            return None
        with self._lock:
            st = self._get_session_state(session_id)
            st["completed"] = True
            st["order_id"] = order_id

        snap = build_cart_snapshot(validated_items)
        ev = self._enqueue_event(
            session_id=session_id,
            order_id=order_id,
            event_type="order_completed",
            channel=channel,
            quantity=snap["item_count"],
            current_page="cart",
            destination_page="order_complete",
            success=True,
            idempotency_key=f"order_completed:{session_id}:{idempotency_key or order_id}",
            metadata={
                "order_number": order_number,
                "payment_method": payment_method,
                "total_amount": round(float(total_amount or 0.0), 2),
                "cart_snapshot": snap,
            },
        )
        self._queue.put(("link_order", {"session_id": session_id, "order_id": order_id}))
        return ev

    # ------------------------------------------------------------------
    # Background PostgreSQL Connection, Migrations & Non-Blocking Writer
    # ------------------------------------------------------------------

    def _ensure_connection(self) -> Any:
        if psycopg is None:
            raise RuntimeError("psycopg is not installed")
        target_dsn = self.dsn
        if self._conn is not None and not getattr(self._conn, "closed", False):
            return self._conn

        conn = psycopg.connect(target_dsn, connect_timeout=self._connect_timeout, autocommit=False)
        if self._migrated_dsn != target_dsn:
            self._apply_migrations(conn)
            self._migrated_dsn = target_dsn
        self._conn = conn
        self._last_error = None
        return conn

    def _apply_migrations(self, conn: Any) -> None:
        sql_files = sorted(self._migrations_dir.glob("*.sql"))
        with conn.cursor() as cur:
            for sql_path in sql_files:
                cur.execute(sql_path.read_text(encoding="utf-8"))
        conn.commit()

    def _hydrate_session_seq_if_needed(self, conn: Any, session_id: str, payload: Dict[str, Any]) -> None:
        if session_id in self._db_hydrated_sessions:
            return
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(MAX(sequence_index), 0) FROM customer_behavior_events WHERE session_id = %s",
                (session_id,),
            )
            row = cur.fetchone()
            db_max = int(row[0]) if row and row[0] is not None else 0
        self._db_hydrated_sessions.add(session_id)
        if len(self._db_hydrated_sessions) > 2000:
            self._db_hydrated_sessions.clear()
        if db_max > 0:
            with self._lock:
                st = self._get_session_state(session_id)
                st["seq"] += db_max
            payload["sequence_index"] = int(payload["sequence_index"]) + db_max

    def _execute_op(self, op: str, payload: Any) -> None:
        conn = self._ensure_connection()
        if op == "insert":
            sid = payload["session_id"]
            self._hydrate_session_seq_if_needed(conn, sid, payload)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO customer_behavior_events (
                        event_id, session_id, order_id, event_type,
                        item_id, item_name, category_id, category_name,
                        subcategory_id, subcategory_name, quantity,
                        sequence_index, channel, "timestamp", daypart,
                        success, current_page, destination_page,
                        idempotency_key, metadata
                    ) VALUES (
                        %(event_id)s, %(session_id)s, %(order_id)s, %(event_type)s,
                        %(item_id)s, %(item_name)s, %(category_id)s, %(category_name)s,
                        %(subcategory_id)s, %(subcategory_name)s, %(quantity)s,
                        %(sequence_index)s, %(channel)s, %(timestamp)s, %(daypart)s,
                        %(success)s, %(current_page)s, %(destination_page)s,
                        %(idempotency_key)s, %(metadata_json)s::jsonb
                    )
                    ON CONFLICT (idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
                    """,
                    {
                        **payload,
                        "metadata_json": json.dumps(payload.get("metadata") or {}),
                    },
                )
            conn.commit()

        elif op == "merge_metadata":
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT metadata
                    FROM customer_behavior_events
                    WHERE event_id = %s::uuid
                    FOR UPDATE
                    """,
                    (payload["event_id"],),
                )
                row = cur.fetchone()
                if row is not None:
                    existing = row[0] if isinstance(row[0], dict) else {}
                    patch = payload.get("patch") or {}
                    merged = dict(existing)
                    for k, v in patch.items():
                        if isinstance(v, dict) and isinstance(merged.get(k), dict):
                            sub = dict(merged[k])
                            sub.update(v)
                            merged[k] = sub
                        else:
                            merged[k] = v
                    cur.execute(
                        "UPDATE customer_behavior_events SET metadata = %s::jsonb WHERE event_id = %s::uuid",
                        (json.dumps(merged), payload["event_id"]),
                    )
            conn.commit()

        elif op == "update_destination":
            dest = payload.get("destination_page")
            stayed = bool(payload.get("stayed_on_same_page", False))
            intent = payload.get("intent")
            with conn.cursor() as cur:
                for eid in payload.get("event_ids") or []:
                    cur.execute(
                        """
                        UPDATE customer_behavior_events
                        SET destination_page = %s,
                            metadata = COALESCE(metadata, '{}'::jsonb) || %s::jsonb
                        WHERE event_id = %s::uuid
                        """,
                        (
                            dest,
                            json.dumps({
                                "stayed_on_same_page": stayed,
                                **({"intent": intent} if intent else {}),
                            }),
                            eid,
                        ),
                    )
            conn.commit()

        elif op == "link_order":
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE customer_behavior_events
                    SET order_id = %s
                    WHERE session_id = %s AND order_id IS NULL
                    """,
                    (payload["order_id"], payload["session_id"]),
                )
            conn.commit()

    def _drain_retries(self) -> None:
        while self._retry_buffer:
            op, payload = self._retry_buffer[0]
            self._execute_op(op, payload)
            self._retry_buffer.popleft()

    def _writer_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            op, payload = item
            if op == "flush":
                try:
                    self._drain_retries()
                except Exception as exc:
                    self._handle_db_error(exc)
                finally:
                    payload.set()
                    self._queue.task_done()
                continue

            try:
                self._drain_retries()
                self._execute_op(op, payload)
            except Exception as exc:
                self._handle_db_error(exc, failed_item=(op, payload))
            finally:
                self._queue.task_done()

    def _handle_db_error(self, exc: Exception, failed_item: Optional[tuple[str, Any]] = None) -> None:
        self._failed_write_count += 1
        err_name = type(exc).__name__
        self._last_error = err_name
        logger.warning(
            "PostgreSQL behaviour event write failed (%s); preserving order flow safely (buffer=%d).",
            err_name,
            len(self._retry_buffer),
        )
        if failed_item is not None:
            self._retry_buffer.append(failed_item)
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def flush(self, timeout: float = 2.0) -> bool:
        """Waits up to `timeout` seconds for queued writes to settle."""
        if self._closed:
            return True
        done = threading.Event()
        self._queue.put(("flush", done))
        return done.wait(timeout=timeout)

    def get_status_summary(self) -> Dict[str, Any]:
        """Returns safe health & count metrics without any customer information."""
        summary: Dict[str, Any] = {
            "tracking_enabled": is_behavior_tracking_enabled(),
            "auto_learning_configured": is_behavior_auto_learning_configured(),
            "auto_learning_active": is_behavior_auto_learning_active(),
            "pending_queue": self._queue.qsize(),
            "retry_buffer": len(self._retry_buffer),
            "failed_writes": self._failed_write_count,
            "last_error": self._last_error,
            "connected": False,
            "total_events": None,
        }
        if psycopg is None:
            summary["last_error"] = "psycopg_not_installed"
            return summary
        try:
            with psycopg.connect(self.dsn, connect_timeout=self._connect_timeout) as conn:
                if self._migrated_dsn != self.dsn:
                    self._apply_migrations(conn)
                    self._migrated_dsn = self.dsn
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM customer_behavior_events")
                    cnt = int(cur.fetchone()[0])
                summary["connected"] = True
                summary["total_events"] = cnt
        except Exception as exc:
            summary["last_error"] = type(exc).__name__
        return summary

    def close(self, timeout: float = 2.0) -> None:
        if self._closed:
            return
        self.flush(timeout=timeout)
        self._closed = True
        self._queue.put(None)
        self._worker.join(timeout=timeout)
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None


behavior_event_store = BehaviorEventStore()
atexit.register(behavior_event_store.close)
