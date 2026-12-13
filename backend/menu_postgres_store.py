"""
PostgreSQL Persistence & Query Store for Prasadam's Menu Catalogue & Structured Ingredients.

Maintains a single authoritative mirror of `menu_data.py` + `ingredient_knowledge.py` in
PostgreSQL (`menu_sections`, `menu_items`, `menu_item_ingredients`), guaranteeing:
  - Idempotent migrations and repeated syncs (zero duplicates, stale row cleanup).
  - Exact parity between SQL-filtered queries and `ingredient_conditions.py`.
  - Best-effort startup sync so offline tests and fallback environments never crash.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import psycopg
except Exception:  # pragma: no cover - optional runtime fallback
    psycopg = None  # type: ignore[assignment]

from behavior_events_store import resolve_postgres_dsn
from ingredient_conditions import (
    IngredientFilterConditions,
    evaluate_pool_with_ingredient_conditions,
)
from ingredient_knowledge import (
    CANONICAL_INGREDIENT_LABELS,
    KNOWLEDGE_BASIS,
    get_item_structured_ingredients,
)
from menu_data import MENU_STRUCTURE, SECTION_ITEMS_DB

logger = logging.getLogger("prasadam.menu_postgres")

_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _apply_sql_migrations(conn: Any, migrations_dir: Path) -> List[str]:
    """Executes SQL migration files in filename order inside the caller transaction."""
    applied: List[str] = []
    if not migrations_dir.exists():
        return applied
    with conn.cursor() as cur:
        for sql_file in sorted(migrations_dir.glob("*.sql")):
            sql_text = sql_file.read_text(encoding="utf-8").strip()
            if sql_text:
                cur.execute(sql_text)
                applied.append(sql_file.name)
    return applied


def _build_section_rows(
    menu_structure: Sequence[Dict[str, Any]],
) -> Tuple[List[Tuple[Any, ...]], Dict[str, Dict[str, str]]]:
    """Flattens `MENU_STRUCTURE` into DB tuples plus `section_id -> metadata` lookup."""
    rows: List[Tuple[Any, ...]] = []
    section_meta: Dict[str, Dict[str, str]] = {}
    order_idx = 0
    for group in menu_structure:
        cat_id = str(group.get("id") or "")
        grp_letter = group.get("group_letter")
        title_en = str(group.get("title_english") or cat_id)
        title_kn = group.get("title_kannada")
        for sec in group.get("sections") or ():
            sec_id = str(sec.get("id") or "")
            if not sec_id:
                continue
            rows.append((
                sec_id,
                cat_id,
                grp_letter,
                title_en,
                title_kn,
                str(sec.get("canonical_name") or sec_id),
                sec.get("kannada_name"),
                order_idx,
            ))
            section_meta[sec_id] = {
                "category_id": cat_id,
                "canonical_name": str(sec.get("canonical_name") or sec_id),
                "kannada_name": str(sec.get("kannada_name") or ""),
            }
            order_idx += 1
    return rows, section_meta


def _extract_item_ingredient_rows(
    item_id: str,
    structured: Dict[str, Any],
) -> List[Tuple[Any, ...]]:
    """Builds relational `menu_item_ingredients` rows from structured evidence."""
    rows: List[Tuple[Any, ...]] = []
    ev_map = structured.get("evidence_by_ingredient") or {}
    seen_cids = set()

    for cid, ev in ev_map.items():
        status = str(ev.get("status") or "unknown")
        if status not in {"core", "optional_or_variable", "description_mention", "explicitly_absent"}:
            continue
        seen_cids.add(cid)
        rows.append((
            item_id,
            cid,
            CANONICAL_INGREDIENT_LABELS.get(cid, cid.replace("_", " ")),
            status,
            bool(ev.get("hedged")),
            bool(ev.get("in_name")),
            json.dumps(list(ev.get("sources") or ()), ensure_ascii=False),
            json.dumps(list(ev.get("raw_mentions") or ()), ensure_ascii=False),
        ))

    for abs_cid in structured.get("explicitly_absent_ingredients") or ():
        if abs_cid in seen_cids:
            continue
        abs_sources = list((structured.get("absence_evidence") or {}).get(abs_cid) or ())
        rows.append((
            item_id,
            abs_cid,
            CANONICAL_INGREDIENT_LABELS.get(abs_cid, abs_cid.replace("_", " ")),
            "explicitly_absent",
            False,
            False,
            json.dumps(abs_sources, ensure_ascii=False),
            json.dumps([], ensure_ascii=False),
        ))
    return rows


def _build_item_sync_payload(
    section_id: str,
    item: Dict[str, Any],
    menu_order: int,
) -> Tuple[Tuple[Any, ...], List[Tuple[Any, ...]]]:
    """Serializes one menu item and its canonical ingredient records for PostgreSQL."""
    item_copy = copy.deepcopy(item)
    item_copy.setdefault("section_id", section_id)
    pk = copy.deepcopy(item_copy.get("product_knowledge") or {})
    structured = get_item_structured_ingredients(item_copy)
    pk["structured_ingredients"] = structured
    item_copy["product_knowledge"] = pk

    item_id = str(item_copy["id"])
    common_ing = list(pk.get("common_ingredients") or ())
    item_tuple = (
        item_id,
        section_id,
        str(item_copy.get("category") or section_id),
        str(item_copy.get("name") or item_id),
        item_copy.get("kannadaName") or item_copy.get("kannada_name"),
        float(item_copy.get("price") or 0.0),
        str(item_copy.get("description") or ""),
        str(item_copy.get("image") or ""),
        item_copy.get("is_veg") is not False,
        item_copy.get("available") is not False,
        bool(item_copy.get("requires_review", False)),
        item_copy.get("review_reason"),
        menu_order,
        str(structured.get("knowledge_basis") or KNOWLEDGE_BASIS),
        bool(structured.get("kitchen_verified", False)),
        bool(structured.get("absence_guarantee", False)),
        json.dumps(common_ing, ensure_ascii=False),
        json.dumps(pk, ensure_ascii=False),
        json.dumps(structured, ensure_ascii=False),
        json.dumps(item_copy, ensure_ascii=False),
    )
    return item_tuple, _extract_item_ingredient_rows(item_id, structured)


def _rehydrate_db_item(
    raw_item: Any,
    section_id: str,
    structured_ingredients: Any,
    available: bool,
    requires_review: bool,
) -> Dict[str, Any]:
    """Reconstructs a catalogue item dict from PostgreSQL columns without mutation."""
    item = copy.deepcopy(raw_item) if isinstance(raw_item, dict) else {}
    item["section_id"] = section_id
    item["available"] = bool(available)
    item["requires_review"] = bool(requires_review)
    pk = copy.deepcopy(item.get("product_knowledge") or {})
    if isinstance(structured_ingredients, dict) and structured_ingredients:
        pk["structured_ingredients"] = copy.deepcopy(structured_ingredients)
    item["product_knowledge"] = pk
    return item


def _upsert_sections_and_items(
    cur: Any,
    section_rows: Sequence[Tuple[Any, ...]],
    item_rows: Sequence[Tuple[Any, ...]],
    ingredient_rows: Sequence[Tuple[Any, ...]],
    prune_stale: bool,
) -> None:
    """Executes transactional idempotent upserts across sections, items, and ingredients."""
    cur.executemany(
        """
        INSERT INTO menu_sections (
            section_id, category_id, group_letter, title_english, title_kannada,
            canonical_name, kannada_name, menu_order, updated_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW())
        ON CONFLICT (section_id) DO UPDATE SET
            category_id = EXCLUDED.category_id,
            group_letter = EXCLUDED.group_letter,
            title_english = EXCLUDED.title_english,
            title_kannada = EXCLUDED.title_kannada,
            canonical_name = EXCLUDED.canonical_name,
            kannada_name = EXCLUDED.kannada_name,
            menu_order = EXCLUDED.menu_order,
            updated_at = NOW()
        """,
        section_rows,
    )
    cur.executemany(
        """
        INSERT INTO menu_items (
            item_id, section_id, category, name, kannada_name, price,
            description, image, is_veg, available, requires_review, review_reason,
            menu_order, knowledge_basis, kitchen_verified, absence_guarantee,
            common_ingredients, product_knowledge, structured_ingredients, raw_item,
            updated_at
        ) VALUES (
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb,
            NOW()
        )
        ON CONFLICT (item_id) DO UPDATE SET
            section_id = EXCLUDED.section_id,
            category = EXCLUDED.category,
            name = EXCLUDED.name,
            kannada_name = EXCLUDED.kannada_name,
            price = EXCLUDED.price,
            description = EXCLUDED.description,
            image = EXCLUDED.image,
            is_veg = EXCLUDED.is_veg,
            available = EXCLUDED.available,
            requires_review = EXCLUDED.requires_review,
            review_reason = EXCLUDED.review_reason,
            menu_order = EXCLUDED.menu_order,
            knowledge_basis = EXCLUDED.knowledge_basis,
            kitchen_verified = EXCLUDED.kitchen_verified,
            absence_guarantee = EXCLUDED.absence_guarantee,
            common_ingredients = EXCLUDED.common_ingredients,
            product_knowledge = EXCLUDED.product_knowledge,
            structured_ingredients = EXCLUDED.structured_ingredients,
            raw_item = EXCLUDED.raw_item,
            updated_at = NOW()
        """,
        item_rows,
    )

    synced_item_ids = [r[0] for r in item_rows]
    if synced_item_ids:
        cur.execute("DELETE FROM menu_item_ingredients WHERE item_id = ANY(%s)", (synced_item_ids,))
    if ingredient_rows:
        cur.executemany(
            """
            INSERT INTO menu_item_ingredients (
                item_id, canonical_ingredient_id, canonical_label,
                presence_status, hedged, in_name, sources, raw_mentions, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, NOW())
            ON CONFLICT (item_id, canonical_ingredient_id) DO UPDATE SET
                canonical_label = EXCLUDED.canonical_label,
                presence_status = EXCLUDED.presence_status,
                hedged = EXCLUDED.hedged,
                in_name = EXCLUDED.in_name,
                sources = EXCLUDED.sources,
                raw_mentions = EXCLUDED.raw_mentions,
                updated_at = NOW()
            """,
            ingredient_rows,
        )

    if prune_stale:
        if synced_item_ids:
            cur.execute("DELETE FROM menu_items WHERE NOT (item_id = ANY(%s))", (synced_item_ids,))
        synced_sec_ids = [r[0] for r in section_rows]
        if synced_sec_ids:
            cur.execute("DELETE FROM menu_sections WHERE NOT (section_id = ANY(%s))", (synced_sec_ids,))


def _build_sql_candidate_query(
    conditions: IngredientFilterConditions,
    *,
    section_id: Optional[str],
    include_unavailable: bool,
) -> Tuple[str, List[Any]]:
    """Builds the SQL candidate query against `menu_items`, `menu_sections`, and `menu_item_ingredients`."""
    where_clauses: List[str] = ["1=1"]
    params: List[Any] = []

    effective_sec = section_id or conditions.section_id
    if effective_sec:
        where_clauses.append("m.section_id = %s")
        params.append(effective_sec)
    elif conditions.category_id:
        where_clauses.append("s.category_id = %s")
        params.append(conditions.category_id)

    if not include_unavailable:
        where_clauses.append("m.available = TRUE AND m.requires_review = FALSE")

    req_set = set(conditions.required_ingredients)
    excl_set = set(conditions.excluded_ingredients)
    if conditions.required_ingredients and not (req_set & excl_set) and not conditions.unknown_required_terms:
        if conditions.optional_only:
            statuses = ["optional_or_variable"]
        elif conditions.require_definite or not conditions.allow_optional:
            statuses = ["core", "description_mention"]
        else:
            statuses = ["core", "description_mention", "optional_or_variable"]
        for req_cid in conditions.required_ingredients:
            where_clauses.append(
                "EXISTS ("
                "SELECT 1 FROM menu_item_ingredients mi "
                "WHERE mi.item_id = m.item_id "
                "AND mi.canonical_ingredient_id = %s "
                "AND mi.presence_status = ANY(%s)"
                ")"
            )
            params.extend([req_cid, statuses])

    sql = (
        "SELECT m.section_id, m.menu_order, m.raw_item, m.structured_ingredients, "
        "m.available, m.requires_review, s.category_id, s.canonical_name, s.kannada_name "
        "FROM menu_items m "
        "JOIN menu_sections s ON s.section_id = m.section_id "
        f"WHERE {' AND '.join(where_clauses)} "
        "ORDER BY s.menu_order ASC, m.menu_order ASC, m.item_id ASC"
    )
    return sql, params


class MenuPostgresStore:
    """PostgreSQL store persisting and querying the authoritative catalogue and structured ingredients."""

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
        self._synced = False
        self._last_sync_at: Optional[float] = None
        self._last_counts: Dict[str, int] = {}
        self._last_error: Optional[str] = None

    @property
    def dsn(self) -> str:
        return resolve_postgres_dsn(self._explicit_dsn)

    def _connect(self, dsn: Optional[str] = None) -> Any:
        if psycopg is None:
            raise RuntimeError("psycopg is not installed")
        target = dsn or self.dsn
        return psycopg.connect(target, connect_timeout=self._connect_timeout, autocommit=False)

    def ensure_schema(self, *, dsn: Optional[str] = None) -> Dict[str, Any]:
        conn = self._connect(dsn)
        try:
            applied = _apply_sql_migrations(conn, self._migrations_dir)
            conn.commit()
            return {"ok": True, "applied_migrations": applied}
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def sync_catalogue(
        self,
        *,
        section_items_db: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        menu_structure: Optional[Sequence[Dict[str, Any]]] = None,
        dsn: Optional[str] = None,
        prune_stale: bool = True,
    ) -> Dict[str, Any]:
        """Idempotently syncs sections, items, and normalized canonical ingredient rows to PostgreSQL."""
        structure = MENU_STRUCTURE if menu_structure is None else menu_structure
        catalogue = SECTION_ITEMS_DB if section_items_db is None else section_items_db

        section_rows, _ = _build_section_rows(structure)
        known_section_ids = {r[0] for r in section_rows}
        next_sec_order = len(section_rows)
        for sec_id in catalogue:
            if sec_id not in known_section_ids:
                section_rows.append((sec_id, sec_id, None, sec_id, None, sec_id, None, next_sec_order))
                known_section_ids.add(sec_id)
                next_sec_order += 1

        item_rows: List[Tuple[Any, ...]] = []
        ingredient_rows: List[Tuple[Any, ...]] = []
        order_idx = 0
        for sec_id, items in catalogue.items():
            for item in items:
                item_tuple, ing_rows = _build_item_sync_payload(sec_id, item, order_idx)
                item_rows.append(item_tuple)
                ingredient_rows.extend(ing_rows)
                order_idx += 1

        conn = self._connect(dsn)
        try:
            _apply_sql_migrations(conn, self._migrations_dir)
            with conn.cursor() as cur:
                _upsert_sections_and_items(cur, section_rows, item_rows, ingredient_rows, prune_stale)
                cur.execute("SELECT COUNT(*) FROM menu_sections")
                sec_count = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM menu_items")
                item_count = int(cur.fetchone()[0])
                cur.execute("SELECT COUNT(*) FROM menu_item_ingredients")
                ing_count = int(cur.fetchone()[0])
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        counts = {"sections": sec_count, "items": item_count, "ingredient_links": ing_count}
        with self._lock:
            self._synced = True
            self._last_sync_at = time.time()
            self._last_counts = counts
            self._last_error = None
        return {"ok": True, **counts}

    def ensure_synced_best_effort(self) -> Dict[str, Any]:
        """Startup helper: syncs PostgreSQL catalogue without crashing offline environments."""
        if os.environ.get("PRASADAM_MENU_PG_SYNC", "1").strip().lower() in {"0", "false", "no", "off"}:
            return {"ok": False, "skipped": True, "reason": "disabled_by_env"}
        try:
            return self.sync_catalogue()
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            logger.warning("Best-effort menu PostgreSQL sync skipped: %s", err)
            with self._lock:
                self._synced = False
                self._last_error = err
            return {"ok": False, "error": err}

    def load_catalogue(self, *, dsn: Optional[str] = None) -> Dict[str, Any]:
        """Loads persisted sections and items from PostgreSQL."""
        conn = self._connect(dsn)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT section_id, category_id, group_letter, title_english, title_kannada, "
                    "canonical_name, kannada_name, menu_order "
                    "FROM menu_sections ORDER BY menu_order ASC, section_id ASC"
                )
                sec_rows = cur.fetchall()
                cur.execute(
                    "SELECT section_id, menu_order, raw_item, structured_ingredients, available, requires_review "
                    "FROM menu_items ORDER BY menu_order ASC, item_id ASC"
                )
                item_rows = cur.fetchall()
        finally:
            conn.close()

        sections = [
            {
                "section_id": r[0],
                "category_id": r[1],
                "group_letter": r[2],
                "title_english": r[3],
                "title_kannada": r[4],
                "canonical_name": r[5],
                "kannada_name": r[6],
                "menu_order": int(r[7]),
            }
            for r in sec_rows
        ]
        section_items_db: Dict[str, List[Dict[str, Any]]] = {s["section_id"]: [] for s in sections}
        items_by_id: Dict[str, Dict[str, Any]] = {}
        for sec_id, _, raw_item, structured, avail, req_rev in item_rows:
            item = _rehydrate_db_item(raw_item, sec_id, structured, avail, req_rev)
            section_items_db.setdefault(sec_id, []).append(item)
            items_by_id[str(item["id"])] = item
        return {"sections": sections, "section_items_db": section_items_db, "items_by_id": items_by_id}

    def get_item(self, item_id: str, *, dsn: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Loads a single menu item with its structured ingredients from PostgreSQL."""
        conn = self._connect(dsn)
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT section_id, raw_item, structured_ingredients, available, requires_review "
                    "FROM menu_items WHERE item_id = %s",
                    (item_id,),
                )
                row = cur.fetchone()
        finally:
            conn.close()
        if not row:
            return None
        return _rehydrate_db_item(row[1], row[0], row[2], row[3], row[4])

    def query_items_by_ingredient_conditions(
        self,
        conditions: IngredientFilterConditions,
        *,
        section_id: Optional[str] = None,
        sort_by: str = "relevance",
        include_unavailable: bool = False,
        offset: int = 0,
        limit: Optional[int] = None,
        apply_extra_tokens: bool = True,
        dsn: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Queries PostgreSQL using relational `menu_item_ingredients` SQL pre-filtering + shared evaluator."""
        sql, params = _build_sql_candidate_query(
            conditions,
            section_id=section_id,
            include_unavailable=include_unavailable,
        )
        conn = self._connect(dsn)
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall()
        finally:
            conn.close()

        pool: List[Dict[str, Any]] = []
        section_meta: Dict[str, Dict[str, str]] = {}
        menu_order_map: Dict[str, int] = {}
        for sec_id, m_order, raw_item, structured, avail, req_rev, cat_id, canon_name, kn_name in rows:
            item = _rehydrate_db_item(raw_item, sec_id, structured, avail, req_rev)
            pool.append(item)
            menu_order_map[str(item["id"])] = int(m_order)
            section_meta.setdefault(sec_id, {
                "category_id": str(cat_id or ""),
                "canonical_name": str(canon_name or sec_id),
                "kannada_name": str(kn_name or ""),
            })

        evaluated = evaluate_pool_with_ingredient_conditions(
            pool,
            conditions,
            section_meta=section_meta,
            menu_order_map=menu_order_map,
            include_unavailable=include_unavailable,
            sort_by=sort_by,
            apply_extra_tokens=apply_extra_tokens,
        )
        matched = evaluated["confirmed_matches"]
        safe_offset = max(0, int(offset or 0))
        if limit is not None and int(limit) > 0:
            safe_limit = int(limit)
            paged = matched[safe_offset : safe_offset + safe_limit]
            has_more = (safe_offset + safe_limit) < len(matched)
            next_offset = (safe_offset + len(paged)) if has_more else None
        else:
            paged = matched[safe_offset:]
            has_more = False
            next_offset = None

        return {
            **evaluated,
            "items": paged,
            "total_matches": len(matched),
            "offset": safe_offset,
            "limit": limit,
            "has_more": has_more,
            "next_offset": next_offset,
            "sql_candidate_count": len(pool),
        }

    def get_status_summary(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "synced": self._synced,
                "last_sync_at": self._last_sync_at,
                "counts": dict(self._last_counts),
                "last_error": self._last_error,
                "psycopg_available": psycopg is not None,
            }


menu_postgres_store = MenuPostgresStore()
