"""
Prasadam Anonymous Customer Behaviour Collection & Statistical Learning Engine.

Strict Data Separation:
- Operating modes:
  * "test" (SAFE DEFAULT): All sessions & events write ONLY to `test_*` SQLite tables.
    Production tables (`prod_*`) are NEVER written to or modified in TEST mode.
  * "production": ONLY explicitly validated production sessions write to `prod_*` tables.
    Frontend flags or headers alone NEVER elevate an unvalidated/test session to production.
    Historical `test_*` rows are NEVER converted into `prod_*` rows or mixed in queries.

Configuration (without modifying developer `.env` or secrets):
- Set `PRASADAM_BEHAVIOR_LEARNING_MODE=production` in the process environment, OR
- Create/edit `backend/behavior_learning_config.json` (path overridable via
  `PRASADAM_BEHAVIOR_CONFIG_PATH`) with `{"mode": "production"}`.
- Missing, unreadable, or invalid config always falls back safely to `"test"`.

Privacy & Integrity:
- Stores ONLY anonymous session IDs, canonical screen/menu IDs, quantities, totals, and timestamps.
- NEVER stores customer names, phone numbers, transcripts, raw voice audio, or user profiles.
- Deduplicates page refreshes, self-transitions (`A -> A`), and back-to-back sync echoes.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from menu_data import ALL_ITEMS_BY_ID, MENU_STRUCTURE, VALID_SECTION_IDS

logger = logging.getLogger("prasadam.behavior")

SCHEMA_VERSION = 1
DEFAULT_HALF_LIFE_SECONDS = 14.0 * 24.0 * 3600.0  # 14-day exponential recency half-life
DEFAULT_NAV_DEBOUNCE_SECONDS = 2.0
VALID_MODES = ("test", "production")

_DEFAULT_DB_PATH = Path(__file__).parent / "data" / "behavior_learning.sqlite3"
_DEFAULT_CONFIG_PATH = Path(__file__).parent / "behavior_learning_config.json"

_VALID_CATEGORY_IDS = {g["id"] for g in MENU_STRUCTURE}
_SECTION_TO_CATEGORY = {
    s["id"]: g["id"] for g in MENU_STRUCTURE for s in g.get("sections", [])
}

# Prefixes/markers that denote non-production or automated test sessions even if backend is in production mode
_TEST_SESSION_PREFIXES = (
    "test-",
    "test_",
    "stream-",
    "probe-",
    "sim-",
    "bench-",
    "verify-",
    "e2e-",
    "default",
)


def resolve_configured_mode(
    *,
    config_path: Optional[Path] = None,
    explicit_mode: Optional[str] = None,
) -> str:
    """
    Resolves the authoritative backend learning mode (`"test"` default or `"production"`).
    Never trusts frontend request parameters or developer `.env` defaults.
    """
    if explicit_mode is not None:
        norm = str(explicit_mode).strip().lower()
        return norm if norm in VALID_MODES else "test"

    env_mode = os.getenv("PRASADAM_BEHAVIOR_LEARNING_MODE", "").strip().lower()
    if env_mode:
        return env_mode if env_mode in VALID_MODES else "test"

    cfg_file = Path(
        os.getenv("PRASADAM_BEHAVIOR_CONFIG_PATH") or config_path or _DEFAULT_CONFIG_PATH
    )
    if cfg_file.exists():
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                file_mode = str(raw.get("mode", "")).strip().lower()
                if file_mode in VALID_MODES:
                    return file_mode
        except Exception as exc:
            logger.warning("Failed reading behavior config (%s); falling back to test mode: %s", cfg_file, exc)

    return "test"


def compute_time_context(ts: Optional[float] = None) -> Tuple[str, int, int]:
    """Returns `(hour_bucket, day_of_week, iso_month)` for seasonal and time-of-day modeling."""
    dt = datetime.fromtimestamp(ts if ts is not None else time.time())
    hr = dt.hour
    if 6 <= hr < 11:
        bucket = "morning"
    elif 11 <= hr < 16:
        bucket = "lunch"
    elif 16 <= hr < 19:
        bucket = "evening"
    elif 19 <= hr < 23:
        bucket = "dinner"
    else:
        bucket = "late"
    return bucket, dt.weekday(), dt.month


def canonical_page_key(
    screen: Optional[str],
    *,
    category_id: Optional[str] = None,
    section_id: Optional[str] = None,
    item_id: Optional[str] = None,
) -> Optional[str]:
    """
    Maps a kiosk screen + existing menu identifiers into a canonical page key.
    Uses existing Prasadam menu/screen identifiers without creating a parallel taxonomy.
    """
    scr = (screen or "").strip().lower()
    if not scr:
        return None
    if scr in ("home", "welcome"):
        return "home"
    if scr in ("categories", "category_selection"):
        return "categories"
    if scr == "subcategories":
        if category_id and category_id in _VALID_CATEGORY_IDS:
            return f"subcategories:{category_id}"
        return "categories"
    if scr == "menu_items":
        if section_id and section_id in VALID_SECTION_IDS:
            return f"menu_items:{section_id}"
        return None
    if scr in ("product", "product_details"):
        if item_id and item_id in ALL_ITEMS_BY_ID:
            return f"product:{item_id}"
        return "product"
    if scr in ("clarification", "cart", "checkout", "payment", "order_complete"):
        if scr in ("checkout", "payment"):
            return "cart"
        return scr
    return None


def parse_page_key(page_key: str) -> Dict[str, Optional[str]]:
    """Splits a canonical page key back into `(screen, category_id, section_id, item_id)`."""
    if not page_key:
        return {"screen": None, "category_id": None, "section_id": None, "item_id": None}
    if ":" not in page_key:
        return {"screen": page_key, "category_id": None, "section_id": None, "item_id": None}
    scr, ident = page_key.split(":", 1)
    if scr == "subcategories":
        return {"screen": "subcategories", "category_id": ident, "section_id": None, "item_id": None}
    if scr == "menu_items":
        return {
            "screen": "menu_items",
            "category_id": _SECTION_TO_CATEGORY.get(ident),
            "section_id": ident,
            "item_id": None,
        }
    if scr == "product":
        item = ALL_ITEMS_BY_ID.get(ident) or {}
        sec_id = item.get("section_id")
        return {
            "screen": "product",
            "category_id": _SECTION_TO_CATEGORY.get(sec_id or ""),
            "section_id": sec_id,
            "item_id": ident,
        }
    return {"screen": scr, "category_id": None, "section_id": None, "item_id": None}


class BehaviorLearningEngine:
    """
    Thread-safe SQLite-backed behaviour event store & explainable statistical transition engine.
    Physically separates `test_*` and `prod_*` tables so test activity can never pollute production.
    """

    def __init__(
        self,
        *,
        db_path: Optional[Path | str] = None,
        mode: Optional[str] = None,
        config_path: Optional[Path] = None,
        half_life_seconds: float = DEFAULT_HALF_LIFE_SECONDS,
        min_total_observations: int = 5,
        min_unique_sessions: int = 3,
        min_candidate_observations: int = 2,
        min_probability: float = 0.15,
        min_bucket_observations: int = 5,
        nav_debounce_seconds: float = DEFAULT_NAV_DEBOUNCE_SECONDS,
    ) -> None:
        raw_db = db_path or os.getenv("PRASADAM_BEHAVIOR_DB_PATH") or _DEFAULT_DB_PATH
        self._db_path_str = str(raw_db)
        if self._db_path_str != ":memory:":
            Path(self._db_path_str).parent.mkdir(parents=True, exist_ok=True)

        self._explicit_mode = mode
        self._config_path = config_path
        self._half_life_seconds = max(60.0, float(half_life_seconds))
        self._min_total_observations = max(1, int(min_total_observations))
        self._min_unique_sessions = max(1, int(min_unique_sessions))
        self._min_candidate_observations = max(1, int(min_candidate_observations))
        self._min_probability = max(0.0, min(1.0, float(min_probability)))
        self._min_bucket_observations = max(1, int(min_bucket_observations))
        self._nav_debounce_seconds = max(0.0, float(nav_debounce_seconds))

        self._lock = threading.RLock()
        self._session_modes: Dict[str, str] = {}
        self._session_last_nav: Dict[str, Tuple[str, float]] = {}
        self._seen_commerce_idem: set[str] = set()
        self._scope_revisions: Dict[str, int] = {"test": 0, "production": 0}

        self._conn = sqlite3.connect(self._db_path_str, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._migrate_schema()

    @property
    def db_path(self) -> str:
        return self._db_path_str

    def get_operating_mode(self) -> str:
        """Returns current authoritative backend mode (`'test'` or `'production'`)."""
        return resolve_configured_mode(
            config_path=self._config_path,
            explicit_mode=self._explicit_mode,
        )

    def get_scope_revision(self, data_scope: str = "production") -> int:
        """Returns a monotonic revision counter for the requested learning scope."""
        key = "production" if data_scope == "production" else "test"
        with self._lock:
            return self._scope_revisions[key]

    def _migrate_schema(self) -> None:
        """Applies forward-only idempotent SQLite schema migrations keyed on `PRAGMA user_version`."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA user_version")
            version = int(cur.fetchone()[0])

            if version < 1:
                for prefix in ("test", "prod"):
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {prefix}_sessions (
                            session_id TEXT PRIMARY KEY,
                            created_at REAL NOT NULL,
                            validation_source TEXT NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {prefix}_nav_events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            session_id TEXT NOT NULL,
                            prev_page TEXT NOT NULL,
                            curr_page TEXT NOT NULL,
                            category_id TEXT,
                            section_id TEXT,
                            item_id TEXT,
                            source TEXT NOT NULL,
                            hour_bucket TEXT NOT NULL,
                            day_of_week INTEGER NOT NULL,
                            iso_month INTEGER NOT NULL,
                            created_at REAL NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS idx_{prefix}_nav_prev
                        ON {prefix}_nav_events(prev_page, created_at)
                        """
                    )
                    cur.execute(
                        f"""
                        CREATE TABLE IF NOT EXISTS {prefix}_commerce_events (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            session_id TEXT NOT NULL,
                            event_type TEXT NOT NULL CHECK(event_type IN ('product_added', 'order_completed')),
                            item_id TEXT,
                            category_id TEXT,
                            section_id TEXT,
                            quantity INTEGER NOT NULL DEFAULT 1,
                            page_key TEXT,
                            item_ids_json TEXT,
                            section_ids_json TEXT,
                            category_ids_json TEXT,
                            item_count INTEGER NOT NULL DEFAULT 1,
                            total_amount REAL NOT NULL DEFAULT 0.0,
                            source TEXT NOT NULL,
                            hour_bucket TEXT NOT NULL,
                            day_of_week INTEGER NOT NULL,
                            iso_month INTEGER NOT NULL,
                            created_at REAL NOT NULL
                        )
                        """
                    )
                    cur.execute(
                        f"""
                        CREATE INDEX IF NOT EXISTS idx_{prefix}_commerce_type
                        ON {prefix}_commerce_events(event_type, section_id, created_at)
                        """
                    )
                cur.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self._conn.commit()

    def _is_test_tagged_session(self, session_id: str) -> bool:
        sid = (session_id or "").strip().lower()
        if not sid:
            return True
        return sid.startswith(_TEST_SESSION_PREFIXES)

    def register_session(
        self,
        session_id: str,
        *,
        client_requested_test: bool = False,
        client_claimed_mode: Optional[str] = None,
        allow_during_pytest: bool = False,
        validation_source: str = "backend_session_start",
    ) -> str:
        """
        Authoritatively assigns `'test'` or `'production'` to a kiosk session.
        Rules:
        - If backend operating mode is `'test'`, session is ALWAYS `'test'` (client claims ignored).
        - Even if backend mode is `'production'`, any test-tagged session ID, client `test` flag,
          or pytest run (without explicit unit-test harness opt-in) is forced into `'test'`.
        - Frontend claims of `'production'` alone NEVER mark a session as production.
        """
        backend_mode = self.get_operating_mode()
        in_pytest = bool(os.getenv("PYTEST_CURRENT_TEST")) and not allow_during_pytest

        if (
            backend_mode != "production"
            or client_requested_test
            or self._is_test_tagged_session(session_id)
            or in_pytest
        ):
            assigned = "test"
        else:
            assigned = "production"

        if client_claimed_mode and client_claimed_mode.strip().lower() == "production" and assigned != "production":
            logger.info(
                "Ignored unvalidated client production claim for session=%s (authoritative mode=%s)",
                session_id,
                assigned,
            )

        prefix = "prod" if assigned == "production" else "test"
        now = time.time()
        with self._lock:
            self._session_modes[session_id] = assigned
            self._conn.execute(
                f"INSERT OR IGNORE INTO {prefix}_sessions (session_id, created_at, validation_source) VALUES (?, ?, ?)",
                (session_id, now, validation_source),
            )
            self._conn.commit()
        return assigned

    def resolve_session_mode(
        self,
        session_id: Optional[str],
        *,
        client_requested_test: bool = False,
    ) -> str:
        """
        Resolves the authoritative mode for an existing session.
        Unregistered/ad-hoc sessions default safely to `'test'` so stray requests cannot
        contaminate production tables even when the server runs in production mode.
        """
        if not session_id or client_requested_test or self._is_test_tagged_session(session_id):
            return "test"
        if self.get_operating_mode() != "production":
            return "test"

        with self._lock:
            cached = self._session_modes.get(session_id)
            if cached:
                return cached
            row = self._conn.execute(
                "SELECT session_id FROM prod_sessions WHERE session_id = ? LIMIT 1",
                (session_id,),
            ).fetchone()
            if row is not None:
                self._session_modes[session_id] = "production"
                return "production"
        return "test"

    def _table_prefix_for_session(
        self,
        session_id: Optional[str],
        *,
        client_requested_test: bool = False,
    ) -> Tuple[str, str]:
        mode = self.resolve_session_mode(session_id, client_requested_test=client_requested_test)
        return ("prod", mode) if mode == "production" else ("test", "test")

    def record_navigation(
        self,
        *,
        session_id: str,
        prev_page: Optional[str],
        curr_page: Optional[str],
        category_id: Optional[str] = None,
        section_id: Optional[str] = None,
        item_id: Optional[str] = None,
        source: str = "touch",
        timestamp: Optional[float] = None,
        client_requested_test: bool = False,
    ) -> Dict[str, Any]:
        """
        Records a deduplicated anonymous navigation transition (`prev_page -> curr_page`).
        Self-transitions, page refreshes, and sub-debounce echoes are ignored cleanly.
        """
        if not session_id or not prev_page or not curr_page or prev_page == curr_page:
            return {"recorded": False, "reason": "self_or_incomplete_transition", "mode": "test"}

        now = float(timestamp if timestamp is not None else time.time())
        prefix, mode = self._table_prefix_for_session(
            session_id, client_requested_test=client_requested_test
        )

        with self._lock:
            last_entry = self._session_last_nav.get(session_id)
            if last_entry is not None:
                last_page, last_ts = last_entry
                if last_page == curr_page:
                    return {"recorded": False, "reason": "duplicate_current_page", "mode": mode}
                if (now - last_ts) < self._nav_debounce_seconds and last_page == prev_page and curr_page == last_page:
                    return {"recorded": False, "reason": "debounced_echo", "mode": mode}

            # Ensure prev_page matches last confirmed page when rapid sequential syncs overlap
            effective_prev = prev_page
            if last_entry is not None and last_entry[0] and last_entry[0] != curr_page:
                effective_prev = last_entry[0]

            if effective_prev == curr_page:
                return {"recorded": False, "reason": "self_transition_after_sync", "mode": mode}

            hour_bucket, dow, month = compute_time_context(now)
            self._conn.execute(
                f"""
                INSERT INTO {prefix}_nav_events
                (session_id, prev_page, curr_page, category_id, section_id, item_id, source, hour_bucket, day_of_week, iso_month, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    effective_prev,
                    curr_page,
                    category_id if category_id in _VALID_CATEGORY_IDS else None,
                    section_id if section_id in VALID_SECTION_IDS else None,
                    item_id if item_id in ALL_ITEMS_BY_ID else None,
                    source,
                    hour_bucket,
                    dow,
                    month,
                    now,
                ),
            )
            self._conn.commit()
            self._scope_revisions["production" if mode == "production" else "test"] += 1
            self._session_last_nav[session_id] = (curr_page, now)
            return {
                "recorded": True,
                "mode": mode,
                "prev_page": effective_prev,
                "curr_page": curr_page,
            }

    def record_product_added(
        self,
        *,
        session_id: str,
        item_id: str,
        quantity: int = 1,
        page_key: Optional[str] = None,
        source: str = "touch",
        idempotency_key: Optional[str] = None,
        timestamp: Optional[float] = None,
        client_requested_test: bool = False,
    ) -> Dict[str, Any]:
        """Records an anonymous cart addition event separated from navigation events."""
        item = ALL_ITEMS_BY_ID.get(item_id)
        if not session_id or not item:
            return {"recorded": False, "reason": "unknown_item_or_session", "mode": "test"}

        qty = max(1, min(99, int(quantity or 1)))
        sec_id = item.get("section_id")
        cat_id = _SECTION_TO_CATEGORY.get(sec_id or "")
        now = float(timestamp if timestamp is not None else time.time())
        prefix, mode = self._table_prefix_for_session(
            session_id, client_requested_test=client_requested_test
        )

        with self._lock:
            if idempotency_key:
                dedup = f"add:{prefix}:{session_id}:{idempotency_key}"
                if dedup in self._seen_commerce_idem:
                    return {"recorded": False, "reason": "idempotent_duplicate", "mode": mode}
                self._seen_commerce_idem.add(dedup)
                if len(self._seen_commerce_idem) > 2000:
                    self._seen_commerce_idem.clear()

            hour_bucket, dow, month = compute_time_context(now)
            self._conn.execute(
                f"""
                INSERT INTO {prefix}_commerce_events
                (session_id, event_type, item_id, category_id, section_id, quantity, page_key, item_count, total_amount, source, hour_bucket, day_of_week, iso_month, created_at)
                VALUES (?, 'product_added', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    item_id,
                    cat_id,
                    sec_id,
                    qty,
                    page_key,
                    qty,
                    round(float(item.get("price", 0.0)) * qty, 2),
                    source,
                    hour_bucket,
                    dow,
                    month,
                    now,
                ),
            )
            self._conn.commit()
            self._scope_revisions["production" if mode == "production" else "test"] += 1
            return {"recorded": True, "mode": mode, "event_type": "product_added", "item_id": item_id}

    def record_order_completed(
        self,
        *,
        session_id: str,
        validated_items: Iterable[Dict[str, Any]],
        total_amount: float = 0.0,
        source: str = "checkout",
        idempotency_key: Optional[str] = None,
        timestamp: Optional[float] = None,
        client_requested_test: bool = False,
    ) -> Dict[str, Any]:
        """Records an anonymous completed purchase without any personal customer data."""
        items_list = [it for it in (validated_items or []) if isinstance(it, dict) and it.get("id") in ALL_ITEMS_BY_ID]
        if not session_id or not items_list:
            return {"recorded": False, "reason": "empty_or_invalid_order", "mode": "test"}

        now = float(timestamp if timestamp is not None else time.time())
        prefix, mode = self._table_prefix_for_session(
            session_id, client_requested_test=client_requested_test
        )

        item_ids: List[str] = []
        section_ids: List[str] = []
        category_ids: List[str] = []
        total_qty = 0
        for it in items_list:
            iid = it["id"]
            qty = max(1, int(it.get("quantity") or 1))
            total_qty += qty
            item_ids.append(iid)
            sec_id = ALL_ITEMS_BY_ID[iid].get("section_id")
            if sec_id and sec_id not in section_ids:
                section_ids.append(sec_id)
            cat_id = _SECTION_TO_CATEGORY.get(sec_id or "")
            if cat_id and cat_id not in category_ids:
                category_ids.append(cat_id)

        with self._lock:
            if idempotency_key:
                dedup = f"order:{prefix}:{session_id}:{idempotency_key}"
                if dedup in self._seen_commerce_idem:
                    return {"recorded": False, "reason": "idempotent_duplicate", "mode": mode}
                self._seen_commerce_idem.add(dedup)

            hour_bucket, dow, month = compute_time_context(now)
            self._conn.execute(
                f"""
                INSERT INTO {prefix}_commerce_events
                (session_id, event_type, category_id, section_id, quantity, page_key, item_ids_json, section_ids_json, category_ids_json, item_count, total_amount, source, hour_bucket, day_of_week, iso_month, created_at)
                VALUES (?, 'order_completed', ?, ?, ?, 'order_complete', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    category_ids[0] if len(category_ids) == 1 else None,
                    section_ids[0] if len(section_ids) == 1 else None,
                    total_qty,
                    json.dumps(item_ids),
                    json.dumps(section_ids),
                    json.dumps(category_ids),
                    total_qty,
                    round(float(total_amount or 0.0), 2),
                    source,
                    hour_bucket,
                    dow,
                    month,
                    now,
                ),
            )
            self._conn.commit()
            self._scope_revisions["production" if mode == "production" else "test"] += 1
            return {
                "recorded": True,
                "mode": mode,
                "event_type": "order_completed",
                "item_count": total_qty,
                "section_ids": section_ids,
            }

    @staticmethod
    def _prefix_for_scope(data_scope: str) -> str:
        if data_scope == "production":
            return "prod"
        if data_scope == "test_simulation":
            return "test"
        raise ValueError(f"Unsupported data_scope '{data_scope}'. Must be 'production' or 'test_simulation'.")

    def _recency_weight(self, event_ts: float, now: float) -> float:
        age = max(0.0, now - float(event_ts))
        return math.exp(-math.log(2.0) * (age / self._half_life_seconds))

    def predict_next_pages(
        self,
        current_page: Optional[str],
        *,
        data_scope: str = "production",
        now: Optional[float] = None,
        limit: int = 3,
    ) -> Dict[str, Any]:
        """
        Predicts ranked next pages from `current_page` using recency-weighted and
        time-of-day blended transition counts.
        Always returns `sufficient_evidence=False, predictions=[]` when observations
        fall below reliability thresholds.
        """
        if not current_page:
            return {
                "data_scope": data_scope,
                "simulation_only": data_scope != "production",
                "current_page": None,
                "sufficient_evidence": False,
                "reason": "missing_current_page",
                "total_observations": 0,
                "unique_sessions": 0,
                "predictions": [],
            }

        prefix = self._prefix_for_scope(data_scope)
        ref_now = float(now if now is not None else time.time())
        cur_bucket, _, _ = compute_time_context(ref_now)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT session_id, curr_page, hour_bucket, created_at
                FROM {prefix}_nav_events
                WHERE prev_page = ?
                """,
                (current_page,),
            ).fetchall()

        total_raw = len(rows)
        unique_sessions = len({r["session_id"] for r in rows})
        if total_raw < self._min_total_observations or unique_sessions < self._min_unique_sessions:
            return {
                "data_scope": data_scope,
                "simulation_only": data_scope != "production",
                "current_page": current_page,
                "time_bucket": cur_bucket,
                "sufficient_evidence": False,
                "reason": "insufficient_observations",
                "total_observations": total_raw,
                "unique_sessions": unique_sessions,
                "predictions": [],
            }

        global_weights: Dict[str, float] = {}
        global_counts: Dict[str, int] = {}
        global_sessions: Dict[str, set[str]] = {}
        bucket_weights: Dict[str, float] = {}
        bucket_raw_total = 0

        for r in rows:
            nxt = r["curr_page"]
            w = self._recency_weight(r["created_at"], ref_now)
            global_weights[nxt] = global_weights.get(nxt, 0.0) + w
            global_counts[nxt] = global_counts.get(nxt, 0) + 1
            global_sessions.setdefault(nxt, set()).add(r["session_id"])
            if r["hour_bucket"] == cur_bucket:
                bucket_raw_total += 1
                bucket_weights[nxt] = bucket_weights.get(nxt, 0.0) + w

        total_global_w = sum(global_weights.values()) or 1e-9
        use_bucket = bucket_raw_total >= self._min_bucket_observations and sum(bucket_weights.values()) > 0
        total_bucket_w = sum(bucket_weights.values()) or 1e-9

        ranked: List[Dict[str, Any]] = []
        for page_key, raw_cnt in global_counts.items():
            if raw_cnt < self._min_candidate_observations:
                continue
            p_global = global_weights[page_key] / total_global_w
            if use_bucket:
                p_bucket = bucket_weights.get(page_key, 0.0) / total_bucket_w
                prob = 0.6 * p_bucket + 0.4 * p_global
            else:
                prob = p_global
            if prob < self._min_probability:
                continue
            parsed = parse_page_key(page_key)
            ranked.append({
                "page_key": page_key,
                "screen": parsed["screen"],
                "category_id": parsed["category_id"],
                "section_id": parsed["section_id"],
                "item_id": parsed["item_id"],
                "probability": round(prob, 4),
                "raw_count": raw_cnt,
                "weighted_count": round(global_weights[page_key], 3),
                "unique_sessions": len(global_sessions.get(page_key, set())),
                "time_bucket_used": use_bucket,
            })

        ranked.sort(key=lambda x: (-x["probability"], -x["raw_count"], x["page_key"]))
        top_preds = ranked[: max(1, int(limit))]
        return {
            "data_scope": data_scope,
            "simulation_only": data_scope != "production",
            "current_page": current_page,
            "time_bucket": cur_bucket,
            "sufficient_evidence": bool(top_preds),
            "reason": "ok" if top_preds else "no_candidate_met_threshold",
            "total_observations": total_raw,
            "unique_sessions": unique_sessions,
            "predictions": top_preds,
        }

    def get_popular_items_for_section(
        self,
        section_id: str,
        *,
        data_scope: str = "production",
        now: Optional[float] = None,
        min_observations: int = 3,
    ) -> List[str]:
        """
        Separate purchase signal: returns item IDs in `section_id` ordered by recency-weighted
        cart/order activity in `data_scope` ONLY when sufficient observations exist.
        """
        if not section_id or section_id not in VALID_SECTION_IDS:
            return []
        prefix = self._prefix_for_scope(data_scope)
        ref_now = float(now if now is not None else time.time())

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT event_type, item_id, item_ids_json, quantity, created_at
                FROM {prefix}_commerce_events
                WHERE section_id = ? OR section_ids_json LIKE ?
                """,
                (section_id, f'%"{section_id}"%'),
            ).fetchall()

        if len(rows) < min_observations:
            return []

        scores: Dict[str, float] = {}
        for r in rows:
            w = self._recency_weight(r["created_at"], ref_now)
            if r["event_type"] == "order_completed":
                try:
                    ids = json.loads(r["item_ids_json"] or "[]")
                except Exception:
                    ids = []
                for iid in ids:
                    it = ALL_ITEMS_BY_ID.get(iid)
                    if it and it.get("section_id") == section_id:
                        scores[iid] = scores.get(iid, 0.0) + 2.0 * w
            elif r["event_type"] == "product_added":
                iid = r["item_id"]
                it = ALL_ITEMS_BY_ID.get(iid or "")
                if it and it.get("section_id") == section_id:
                    scores[iid] = scores.get(iid, 0.0) + 1.0 * w

        return [iid for iid, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]

    def get_stats_summary(self) -> Dict[str, Any]:
        """Returns separate counts for TEST and PRODUCTION datasets without mixing them."""
        with self._lock:
            out: Dict[str, Any] = {
                "operating_mode": self.get_operating_mode(),
                "schema_version": SCHEMA_VERSION,
                "db_path": self._db_path_str,
            }
            for scope_name, prefix in (("test", "test"), ("production", "prod")):
                sessions = self._conn.execute(f"SELECT COUNT(*) FROM {prefix}_sessions").fetchone()[0]
                nav_cnt = self._conn.execute(f"SELECT COUNT(*) FROM {prefix}_nav_events").fetchone()[0]
                add_cnt = self._conn.execute(
                    f"SELECT COUNT(*) FROM {prefix}_commerce_events WHERE event_type = 'product_added'"
                ).fetchone()[0]
                order_cnt = self._conn.execute(
                    f"SELECT COUNT(*) FROM {prefix}_commerce_events WHERE event_type = 'order_completed'"
                ).fetchone()[0]
                out[scope_name] = {
                    "sessions": int(sessions),
                    "navigation_events": int(nav_cnt),
                    "product_added_events": int(add_cnt),
                    "order_completed_events": int(order_cnt),
                }
        return out

    def close(self) -> None:
        with self._lock:
            self._conn.close()


behavior_learning_engine = BehaviorLearningEngine()
