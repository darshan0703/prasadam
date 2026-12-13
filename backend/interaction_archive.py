"""
Canonical Customer Interaction Archive Store (PostgreSQL).

Persists complete, multi-turn customer interaction trajectories for:
- Exact session reconstruction
- Cashier accuracy & reliability evaluation
- LLM, tool-calling, POS, voice & navigation diagnostics
- Multi-turn SFT, evaluation & preference dataset generation

Reliability & isolation guarantees:
- Non-blocking single-writer daemon thread with bounded queue (maxsize=2048)
  and bounded retry buffer (maxlen=512).
- Never throws exceptions into customer conversation or POS pipelines.
- Never silently swallows errors: tracks failed_writes, dropped_events,
  retry_count, capture_failures, last_error, and last_success_at.
- Idempotent writes via idempotency_key + ON CONFLICT DO NOTHING/UPDATE.
- Respects recording/consent gates in archive_privacy.py.
"""

from __future__ import annotations

import atexit
from collections import deque
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

try:
    import psycopg
except Exception:  # pragma: no cover
    psycopg = None  # type: ignore[assignment]

from archive_privacy import (
    get_archive_retention_days,
    is_interaction_recording_enabled,
    resolve_consent_status,
    sanitize_for_storage,
    sanitize_secrets_text,
)
from behavior_events_store import resolve_postgres_dsn

logger = logging.getLogger("prasadam.interaction_archive")

_MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_VALID_CHANNELS = {"touch", "voice", "mixed"}
_VALID_EVENT_CHANNELS = {"touch", "voice", "mixed", "system"}
_VALID_OUTCOMES = {
    "completed",
    "abandoned",
    "cancelled",
    "timed_out",
    "interrupted",
    "error",
    "incomplete",
}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_channel(channel: Optional[str]) -> str:
    norm = (channel or "").strip().lower()
    if norm in ("voice", "spoken", "mic"):
        return "voice"
    if norm == "mixed":
        return "mixed"
    return "touch"


def _normalize_event_channel(channel: Optional[str]) -> str:
    norm = (channel or "").strip().lower()
    if norm in _VALID_EVENT_CHANNELS:
        return norm
    if norm in ("spoken", "mic"):
        return "voice"
    return "touch"


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


class InteractionArchiveStore:
    """Bounded, failure-isolated PostgreSQL archive for PRASADAM customer interactions."""

    def __init__(
        self,
        dsn: Optional[str] = None,
        *,
        connect_timeout: float = 2.0,
        queue_maxsize: int = 2048,
        retry_maxlen: int = 512,
    ) -> None:
        self._explicit_dsn = dsn
        self._connect_timeout = connect_timeout
        self._queue: queue.Queue[Optional[tuple[str, Any]]] = queue.Queue(maxsize=queue_maxsize)
        self._retry_buffer: deque[tuple[str, Any]] = deque(maxlen=retry_maxlen)
        self._lock = threading.Lock()
        self._session_seq: Dict[str, int] = {}
        self._session_eligibility: Dict[str, bool] = {}
        self._db_hydrated_sessions: set[str] = set()
        self._conn: Any = None
        self._migrated_dsn: Optional[str] = None

        self._failed_write_count = 0
        self._dropped_events_count = 0
        self._retry_count = 0
        self._capture_failures_count = 0
        self._last_error: Optional[str] = None
        self._last_success_at: Optional[str] = None
        self._closed = False

        self._worker = threading.Thread(
            target=self._writer_loop,
            name="prasadam-interaction-archive-writer",
            daemon=True,
        )
        self._worker.start()

    @property
    def dsn(self) -> str:
        return resolve_postgres_dsn(self._explicit_dsn)

    def _enqueue(self, op: str, payload: Dict[str, Any]) -> bool:
        if self._closed:
            return False
        try:
            self._queue.put_nowait((op, payload))
            return True
        except queue.Full:
            self._dropped_events_count += 1
            self._last_error = "archive_queue_full"
            logger.warning(
                "Interaction archive queue full (%d); dropping %s event to protect POS latency.",
                self._queue.maxsize,
                op,
            )
            return False
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("Interaction archive enqueue failed (%s).", type(exc).__name__)
            return False

    def _next_seq(self, session_id: str) -> int:
        with self._lock:
            seq = self._session_seq.get(session_id, 0) + 1
            self._session_seq[session_id] = seq
            if len(self._session_seq) > 4000:
                # Evict oldest insertion-ordered entries to keep memory bounded
                oldest = next(iter(self._session_seq))
                if oldest != session_id:
                    self._session_seq.pop(oldest, None)
            return seq

    def is_session_recording_eligible(self, session_id: str) -> bool:
        if not is_interaction_recording_enabled():
            return False
        with self._lock:
            return self._session_eligibility.get(session_id, True)

    # ------------------------------------------------------------------
    # Public Recording API (Failure-Isolated, Non-Blocking)
    # ------------------------------------------------------------------

    def record_session_start(
        self,
        *,
        session_id: str,
        kiosk_id: Optional[str] = None,
        channel: str = "touch",
        primary_language: Optional[str] = None,
        app_version: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        adapter_id: Optional[str] = None,
        consent_header: Optional[str] = None,
        explicit_consent: Optional[bool] = None,
        is_test_mode: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Records session creation with consent/eligibility gating."""
        try:
            if not session_id:
                return None
            eligible, consent_status = resolve_consent_status(
                explicit_consent=explicit_consent,
                header_value=consent_header,
                is_test_mode=is_test_mode,
            )
            with self._lock:
                self._session_eligibility[session_id] = eligible
                if len(self._session_eligibility) > 4000:
                    oldest = next(iter(self._session_eligibility))
                    if oldest != session_id:
                        self._session_eligibility.pop(oldest, None)

            now = _now_utc()
            clean_meta = sanitize_for_storage(metadata or {})
            self._enqueue("upsert_session", {
                "session_id": session_id,
                "kiosk_id": kiosk_id,
                "started_at": now,
                "status": "active",
                "channel": _normalize_channel(channel),
                "primary_language": primary_language,
                "app_version": app_version,
                "provider": provider,
                "model": model,
                "adapter_id": adapter_id,
                "recording_eligible": eligible,
                "consent_status": consent_status,
                "metadata": clean_meta,
            })
            if eligible:
                return self.record_event(
                    session_id=session_id,
                    event_type="session_start",
                    source_component="api.start_session",
                    channel=channel,
                    payload={
                        "kiosk_id": kiosk_id,
                        "consent_status": consent_status,
                        "app_version": app_version,
                    },
                    idempotency_key=f"session_start:{session_id}",
                )
            return None
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("record_session_start failed safely (%s).", type(exc).__name__)
            return None

    def record_session_outcome(
        self,
        *,
        session_id: str,
        outcome: str,
        status: Optional[str] = None,
        abandonment_reason: Optional[str] = None,
        order_id: Optional[str] = None,
        order_completed: Optional[bool] = None,
        completeness_status: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Records final or updated session outcome."""
        try:
            if not session_id or not is_interaction_recording_enabled():
                return
            norm_outcome = outcome if outcome in _VALID_OUTCOMES else "incomplete"
            norm_status = status if status in _VALID_OUTCOMES else norm_outcome
            self._enqueue("update_session_outcome", {
                "session_id": session_id,
                "ended_at": _now_utc(),
                "status": norm_status,
                "outcome": norm_outcome,
                "abandonment_reason": sanitize_secrets_text(abandonment_reason) if abandonment_reason else None,
                "order_id": order_id,
                "order_completed": order_completed,
                "completeness_status": completeness_status,
                "metrics": sanitize_for_storage(metrics) if metrics else None,
            })
            if self.is_session_recording_eligible(session_id):
                self.record_event(
                    session_id=session_id,
                    event_type="session_outcome",
                    source_component="session_lifecycle",
                    channel="system",
                    payload={
                        "outcome": norm_outcome,
                        "status": norm_status,
                        "order_id": order_id,
                        "order_completed": order_completed,
                        "abandonment_reason": abandonment_reason,
                    },
                    idempotency_key=f"session_outcome:{session_id}:{norm_outcome}:{order_id or 'none'}",
                )
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("record_session_outcome failed safely (%s).", type(exc).__name__)

    def record_event(
        self,
        *,
        session_id: str,
        event_type: str,
        source_component: str,
        turn_id: Optional[str] = None,
        interaction_id: Optional[str] = None,
        parent_event_id: Optional[str] = None,
        channel: str = "touch",
        payload: Optional[Dict[str, Any]] = None,
        recording_status: str = "recorded",
        idempotency_key: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> Optional[str]:
        """Records an ordered event in `interaction_events`."""
        try:
            if not session_id or not self.is_session_recording_eligible(session_id):
                return None
            eid = event_id or str(uuid.uuid4())
            seq = self._next_seq(session_id)
            clean_payload = sanitize_for_storage(payload or {})
            ok = self._enqueue("insert_event", {
                "event_id": eid,
                "session_id": session_id,
                "turn_id": turn_id,
                "sequence_number": seq,
                "event_type": event_type,
                "timestamp": _now_utc(),
                "source_component": source_component,
                "interaction_id": interaction_id,
                "parent_event_id": parent_event_id,
                "channel": _normalize_event_channel(channel),
                "payload": clean_payload,
                "recording_status": recording_status,
                "idempotency_key": idempotency_key,
            })
            return eid if ok else None
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("record_event failed safely (%s).", type(exc).__name__)
            return None

    def record_model_invocation(
        self,
        *,
        session_id: str,
        turn_id: Optional[str],
        interaction_id: Optional[str] = None,
        round_index: int = 0,
        invocation_order: int = 0,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        adapter_id: Optional[str] = None,
        adapter_version: Optional[str] = None,
        prompt_variant: Optional[str] = None,
        prompt_version: Optional[str] = None,
        generation_settings: Optional[Dict[str, Any]] = None,
        started_at: Optional[datetime] = None,
        ended_at: Optional[datetime] = None,
        duration_ms: Optional[float] = None,
        ttft_ms: Optional[float] = None,
        input_tokens: Optional[int] = None,
        cached_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        total_tokens: Optional[int] = None,
        finish_reason: Optional[str] = None,
        system_prompt: Optional[str] = None,
        request_messages: Optional[List[Dict[str, Any]]] = None,
        available_tools: Optional[List[Dict[str, Any]]] = None,
        kiosk_context: Optional[Dict[str, Any]] = None,
        raw_response: Optional[Dict[str, Any]] = None,
        parsed_response: Optional[Dict[str, Any]] = None,
        parse_errors: Optional[List[str]] = None,
        retry_info: Optional[Dict[str, Any]] = None,
        ok: bool = True,
        error_detail: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        invocation_id: Optional[str] = None,
    ) -> Optional[str]:
        """Records a complete model invocation with exact prompt/messages/tools & sanitized response."""
        try:
            if not session_id or not self.is_session_recording_eligible(session_id):
                return None
            inv_id = invocation_id or str(uuid.uuid4())
            self._enqueue("insert_invocation", {
                "invocation_id": inv_id,
                "session_id": session_id,
                "turn_id": turn_id,
                "interaction_id": interaction_id,
                "round_index": int(round_index),
                "invocation_order": int(invocation_order),
                "provider": provider,
                "model": model,
                "adapter_id": adapter_id,
                "adapter_version": adapter_version,
                "prompt_variant": prompt_variant,
                "prompt_version": prompt_version,
                "generation_settings": sanitize_for_storage(generation_settings or {}),
                "started_at": started_at or _now_utc(),
                "ended_at": ended_at or _now_utc(),
                "duration_ms": duration_ms,
                "ttft_ms": ttft_ms,
                "input_tokens": input_tokens,
                "cached_tokens": cached_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "finish_reason": finish_reason,
                "system_prompt": sanitize_secrets_text(system_prompt) if system_prompt else None,
                "request_messages": sanitize_for_storage(request_messages or []),
                "available_tools": sanitize_for_storage(available_tools or []),
                "kiosk_context": sanitize_for_storage(kiosk_context or {}),
                "raw_response": sanitize_for_storage(raw_response) if raw_response is not None else None,
                "parsed_response": sanitize_for_storage(parsed_response or {}),
                "parse_errors": sanitize_for_storage(parse_errors or []),
                "retry_info": sanitize_for_storage(retry_info or {}),
                "ok": bool(ok),
                "error_detail": sanitize_secrets_text(error_detail) if error_detail else None,
                "idempotency_key": idempotency_key,
            })
            return inv_id
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("record_model_invocation failed safely (%s).", type(exc).__name__)
            return None

    def record_tool_execution(
        self,
        *,
        session_id: str,
        turn_id: Optional[str],
        invocation_id: Optional[str],
        execution_order: int,
        tool_call_id: Optional[str],
        tool_name: str,
        raw_arguments: Optional[str] = None,
        model_arguments: Optional[Dict[str, Any]] = None,
        validated_arguments: Optional[Dict[str, Any]] = None,
        validation_outcome: str = "valid",
        validation_error: Optional[str] = None,
        started_at: Optional[datetime] = None,
        ended_at: Optional[datetime] = None,
        duration_ms: Optional[float] = None,
        status: str = "success",
        result: Optional[Dict[str, Any]] = None,
        error_detail: Optional[str] = None,
        retry_info: Optional[Dict[str, Any]] = None,
        returned_to_model: bool = True,
        returned_payload: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
        tool_execution_id: Optional[str] = None,
    ) -> Optional[str]:
        """Records a tool call, its validation outcome, execution result, and model return payload."""
        try:
            if not session_id or not self.is_session_recording_eligible(session_id):
                return None
            te_id = tool_execution_id or str(uuid.uuid4())
            self._enqueue("insert_tool_execution", {
                "tool_execution_id": te_id,
                "session_id": session_id,
                "turn_id": turn_id,
                "invocation_id": invocation_id,
                "execution_order": int(execution_order),
                "tool_call_id": tool_call_id,
                "tool_name": str(tool_name or ""),
                "raw_arguments": sanitize_secrets_text(raw_arguments) if raw_arguments is not None else None,
                "model_arguments": sanitize_for_storage(model_arguments) if model_arguments is not None else None,
                "validated_arguments": sanitize_for_storage(validated_arguments) if validated_arguments is not None else None,
                "validation_outcome": validation_outcome,
                "validation_error": sanitize_secrets_text(validation_error) if validation_error else None,
                "started_at": started_at or _now_utc(),
                "ended_at": ended_at or _now_utc(),
                "duration_ms": duration_ms,
                "status": status,
                "result": sanitize_for_storage(result) if result is not None else None,
                "error_detail": sanitize_secrets_text(error_detail) if error_detail else None,
                "retry_info": sanitize_for_storage(retry_info or {}),
                "returned_to_model": bool(returned_to_model),
                "returned_payload": sanitize_for_storage(returned_payload) if returned_payload is not None else None,
                "idempotency_key": idempotency_key,
            })
            return te_id
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("record_tool_execution failed safely (%s).", type(exc).__name__)
            return None

    def record_pos_snapshot(
        self,
        *,
        session_id: str,
        boundary: str,
        cart_after: List[Dict[str, Any]],
        item_count: int,
        cart_total: float,
        turn_id: Optional[str] = None,
        event_id: Optional[str] = None,
        tool_execution_id: Optional[str] = None,
        cart_before: Optional[List[Dict[str, Any]]] = None,
        mutation_requested: Optional[Dict[str, Any]] = None,
        mutation_committed: Optional[Dict[str, Any]] = None,
        order_id: Optional[str] = None,
        checkout_outcome: Optional[str] = None,
        success: bool = True,
        partial_success: bool = False,
        error_detail: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        snapshot_id: Optional[str] = None,
    ) -> Optional[str]:
        """Records authoritative POS/cart/checkout state at a decision boundary."""
        try:
            if not session_id or not self.is_session_recording_eligible(session_id):
                return None
            sid = snapshot_id or str(uuid.uuid4())
            self._enqueue("insert_pos_snapshot", {
                "snapshot_id": sid,
                "session_id": session_id,
                "turn_id": turn_id,
                "event_id": event_id,
                "tool_execution_id": tool_execution_id,
                "boundary": boundary,
                "cart_before": sanitize_for_storage(cart_before) if cart_before is not None else None,
                "mutation_requested": sanitize_for_storage(mutation_requested) if mutation_requested is not None else None,
                "mutation_committed": sanitize_for_storage(mutation_committed) if mutation_committed is not None else None,
                "cart_after": sanitize_for_storage(cart_after or []),
                "item_count": int(item_count),
                "cart_total": round(float(cart_total or 0.0), 2),
                "order_id": order_id,
                "checkout_outcome": checkout_outcome,
                "success": bool(success),
                "partial_success": bool(partial_success),
                "error_detail": sanitize_secrets_text(error_detail) if error_detail else None,
                "created_at": _now_utc(),
                "idempotency_key": idempotency_key,
            })
            return sid
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("record_pos_snapshot failed safely (%s).", type(exc).__name__)
            return None

    def record_assistant_response(
        self,
        *,
        session_id: str,
        turn_id: Optional[str],
        text: str,
        language: Optional[str] = None,
        invocation_id: Optional[str] = None,
        tool_execution_ids: Optional[List[str]] = None,
        delivered_to_frontend: bool = False,
        tts_status: Optional[str] = "not_requested",
        tts_provider: Optional[str] = None,
        tts_voice: Optional[str] = None,
        tts_latency_ms: Optional[float] = None,
        interrupted: bool = False,
        cancelled: bool = False,
        idempotency_key: Optional[str] = None,
        response_id: Optional[str] = None,
    ) -> Optional[str]:
        """Records an assistant response (separating generated text from delivery/TTS state)."""
        try:
            if not session_id or not self.is_session_recording_eligible(session_id):
                return None
            rid = response_id or str(uuid.uuid4())
            now = _now_utc()
            self._enqueue("insert_assistant_response", {
                "response_id": rid,
                "session_id": session_id,
                "turn_id": turn_id,
                "invocation_id": invocation_id,
                "text": sanitize_secrets_text(text),
                "language": language,
                "tool_execution_ids": list(tool_execution_ids or []),
                "generated_at": now,
                "delivered_to_frontend": bool(delivered_to_frontend),
                "delivered_at": now if delivered_to_frontend else None,
                "tts_status": tts_status,
                "tts_provider": tts_provider,
                "tts_voice": tts_voice,
                "tts_latency_ms": tts_latency_ms,
                "interrupted": bool(interrupted),
                "cancelled": bool(cancelled),
                "idempotency_key": idempotency_key,
            })
            return rid
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("record_assistant_response failed safely (%s).", type(exc).__name__)
            return None

    def update_assistant_response_delivery(
        self,
        *,
        session_id: str,
        turn_id: Optional[str] = None,
        delivered_to_frontend: Optional[bool] = None,
        tts_status: Optional[str] = None,
        tts_provider: Optional[str] = None,
        tts_voice: Optional[str] = None,
        tts_latency_ms: Optional[float] = None,
        interrupted: Optional[bool] = None,
        cancelled: Optional[bool] = None,
    ) -> None:
        """Updates delivery/TTS/interruption status on the latest assistant response for a turn/session."""
        try:
            if not session_id or not self.is_session_recording_eligible(session_id):
                return
            self._enqueue("update_assistant_response", {
                "session_id": session_id,
                "turn_id": turn_id,
                "delivered_to_frontend": delivered_to_frontend,
                "delivered_at": _now_utc() if delivered_to_frontend else None,
                "tts_status": tts_status,
                "tts_provider": tts_provider,
                "tts_voice": tts_voice,
                "tts_latency_ms": tts_latency_ms,
                "interrupted": interrupted,
                "cancelled": cancelled,
            })
        except Exception as exc:
            self._capture_failures_count += 1
            self._last_error = type(exc).__name__
            logger.warning("update_assistant_response_delivery failed safely (%s).", type(exc).__name__)

    def record_audit_log(
        self,
        *,
        action: str,
        actor: str = "system",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        try:
            self._enqueue("insert_audit_log", {
                "audit_id": str(uuid.uuid4()),
                "action": action,
                "actor": actor,
                "details": sanitize_for_storage(details or {}),
                "created_at": _now_utc(),
            })
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Background Writer, Migrations, Retries & Recovery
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
        sql_files = sorted(_MIGRATIONS_DIR.glob("*.sql"))
        with conn.cursor() as cur:
            for sql_path in sql_files:
                cur.execute(sql_path.read_text(encoding="utf-8"))
        conn.commit()

    def _ensure_session_row_sync(self, cur: Any, session_id: str, channel: str = "touch") -> None:
        """Ensures parent interaction_sessions row exists before child inserts."""
        cur.execute(
            """
            INSERT INTO interaction_sessions (
                session_id, status, channel, recording_eligible, consent_status
            ) VALUES (%s, 'active', %s, TRUE, 'eligible')
            ON CONFLICT (session_id) DO NOTHING
            """,
            (session_id, _normalize_channel(channel)),
        )

    def _hydrate_session_seq_if_needed(self, conn: Any, session_id: str, payload: Dict[str, Any]) -> None:
        if session_id in self._db_hydrated_sessions:
            return
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COALESCE(MAX(sequence_number), 0) FROM interaction_events WHERE session_id = %s",
                (session_id,),
            )
            row = cur.fetchone()
            db_max = int(row[0]) if row and row[0] is not None else 0
        self._db_hydrated_sessions.add(session_id)
        if len(self._db_hydrated_sessions) > 4000:
            self._db_hydrated_sessions.clear()
        if db_max > 0:
            with self._lock:
                self._session_seq[session_id] = self._session_seq.get(session_id, 0) + db_max
            payload["sequence_number"] = int(payload["sequence_number"]) + db_max

    def _execute_op(self, op: str, payload: Any) -> None:
        conn = self._ensure_connection()
        if op == "upsert_session":
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO interaction_sessions (
                        session_id, kiosk_id, started_at, status, channel,
                        primary_language, app_version, provider, model, adapter_id,
                        recording_eligible, consent_status, metadata, updated_at
                    ) VALUES (
                        %(session_id)s, %(kiosk_id)s, %(started_at)s, %(status)s, %(channel)s,
                        %(primary_language)s, %(app_version)s, %(provider)s, %(model)s, %(adapter_id)s,
                        %(recording_eligible)s, %(consent_status)s, %(metadata_json)s::jsonb, NOW()
                    )
                    ON CONFLICT (session_id) DO UPDATE SET
                        kiosk_id = COALESCE(EXCLUDED.kiosk_id, interaction_sessions.kiosk_id),
                        app_version = COALESCE(EXCLUDED.app_version, interaction_sessions.app_version),
                        provider = COALESCE(EXCLUDED.provider, interaction_sessions.provider),
                        model = COALESCE(EXCLUDED.model, interaction_sessions.model),
                        adapter_id = COALESCE(EXCLUDED.adapter_id, interaction_sessions.adapter_id),
                        updated_at = NOW()
                    """,
                    {**payload, "metadata_json": _safe_json(payload.get("metadata") or {})},
                )
            conn.commit()

        elif op == "update_session_outcome":
            with conn.cursor() as cur:
                self._ensure_session_row_sync(cur, payload["session_id"])
                cur.execute(
                    """
                    UPDATE interaction_sessions
                    SET ended_at = COALESCE(ended_at, %(ended_at)s),
                        status = %(status)s,
                        outcome = %(outcome)s,
                        abandonment_reason = COALESCE(%(abandonment_reason)s, abandonment_reason),
                        order_id = COALESCE(%(order_id)s, order_id),
                        order_completed = COALESCE(%(order_completed)s, order_completed),
                        completeness_status = COALESCE(
                            %(completeness_status)s,
                            CASE
                                WHEN capture_failures_count > 0 THEN 'partial'
                                ELSE 'complete'
                            END
                        ),
                        metrics = CASE
                            WHEN %(metrics_json)s::jsonb IS NOT NULL THEN COALESCE(metrics, '{}'::jsonb) || %(metrics_json)s::jsonb
                            ELSE metrics
                        END,
                        updated_at = NOW()
                    WHERE session_id = %(session_id)s
                    """,
                    {
                        **payload,
                        "metrics_json": _safe_json(payload["metrics"]) if payload.get("metrics") is not None else None,
                    },
                )
            conn.commit()

        elif op == "insert_event":
            sid = payload["session_id"]
            self._hydrate_session_seq_if_needed(conn, sid, payload)
            with conn.cursor() as cur:
                self._ensure_session_row_sync(cur, sid, payload.get("channel") or "touch")
                cur.execute(
                    """
                    INSERT INTO interaction_events (
                        event_id, session_id, turn_id, sequence_number, event_type,
                        "timestamp", source_component, interaction_id, parent_event_id,
                        channel, payload, recording_status, idempotency_key
                    ) VALUES (
                        %(event_id)s::uuid, %(session_id)s, %(turn_id)s, %(sequence_number)s, %(event_type)s,
                        %(timestamp)s, %(source_component)s, %(interaction_id)s, %(parent_event_id)s::uuid,
                        %(channel)s, %(payload_json)s::jsonb, %(recording_status)s, %(idempotency_key)s
                    )
                    ON CONFLICT (idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
                    """,
                    {**payload, "payload_json": _safe_json(payload.get("payload") or {})},
                )
                # Update channel to 'mixed' if both touch and voice events occur
                ch = payload.get("channel")
                if ch in ("touch", "voice"):
                    cur.execute(
                        """
                        UPDATE interaction_sessions
                        SET channel = CASE
                                WHEN channel != %(channel)s AND channel IN ('touch', 'voice') THEN 'mixed'
                                ELSE channel
                            END,
                            last_successful_event_id = %(event_id)s::uuid,
                            last_successful_event_at = %(timestamp)s,
                            updated_at = NOW()
                        WHERE session_id = %(session_id)s
                        """,
                        payload,
                    )
            conn.commit()

        elif op == "insert_invocation":
            sid = payload["session_id"]
            with conn.cursor() as cur:
                self._ensure_session_row_sync(cur, sid)
                cur.execute(
                    """
                    INSERT INTO model_invocations (
                        invocation_id, session_id, turn_id, interaction_id, round_index, invocation_order,
                        provider, model, adapter_id, adapter_version, prompt_variant, prompt_version,
                        generation_settings, started_at, ended_at, duration_ms, ttft_ms,
                        input_tokens, cached_tokens, output_tokens, total_tokens, finish_reason,
                        system_prompt, request_messages, available_tools, kiosk_context,
                        raw_response, parsed_response, parse_errors, retry_info, ok, error_detail, idempotency_key
                    ) VALUES (
                        %(invocation_id)s::uuid, %(session_id)s, %(turn_id)s, %(interaction_id)s, %(round_index)s, %(invocation_order)s,
                        %(provider)s, %(model)s, %(adapter_id)s, %(adapter_version)s, %(prompt_variant)s, %(prompt_version)s,
                        %(gen_json)s::jsonb, %(started_at)s, %(ended_at)s, %(duration_ms)s, %(ttft_ms)s,
                        %(input_tokens)s, %(cached_tokens)s, %(output_tokens)s, %(total_tokens)s, %(finish_reason)s,
                        %(system_prompt)s, %(req_msgs_json)s::jsonb, %(tools_json)s::jsonb, %(ctx_json)s::jsonb,
                        %(raw_resp_json)s::jsonb, %(parsed_resp_json)s::jsonb, %(parse_err_json)s::jsonb, %(retry_json)s::jsonb,
                        %(ok)s, %(error_detail)s, %(idempotency_key)s
                    )
                    ON CONFLICT (idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
                    """,
                    {
                        **payload,
                        "gen_json": _safe_json(payload.get("generation_settings") or {}),
                        "req_msgs_json": _safe_json(payload.get("request_messages") or []),
                        "tools_json": _safe_json(payload.get("available_tools") or []),
                        "ctx_json": _safe_json(payload.get("kiosk_context") or {}),
                        "raw_resp_json": _safe_json(payload["raw_response"]) if payload.get("raw_response") is not None else None,
                        "parsed_resp_json": _safe_json(payload.get("parsed_response") or {}),
                        "parse_err_json": _safe_json(payload.get("parse_errors") or []),
                        "retry_json": _safe_json(payload.get("retry_info") or {}),
                    },
                )
                if payload.get("provider") or payload.get("model"):
                    cur.execute(
                        """
                        UPDATE interaction_sessions
                        SET provider = COALESCE(%(provider)s, provider),
                            model = COALESCE(%(model)s, model),
                            updated_at = NOW()
                        WHERE session_id = %(session_id)s
                        """,
                        payload,
                    )
            conn.commit()

        elif op == "insert_tool_execution":
            sid = payload["session_id"]
            with conn.cursor() as cur:
                self._ensure_session_row_sync(cur, sid)
                cur.execute(
                    """
                    INSERT INTO tool_executions (
                        tool_execution_id, session_id, turn_id, invocation_id, execution_order,
                        tool_call_id, tool_name, raw_arguments, model_arguments, validated_arguments,
                        validation_outcome, validation_error, started_at, ended_at, duration_ms,
                        status, result, error_detail, retry_info, returned_to_model, returned_payload, idempotency_key
                    ) VALUES (
                        %(tool_execution_id)s::uuid, %(session_id)s, %(turn_id)s, %(invocation_id)s::uuid, %(execution_order)s,
                        %(tool_call_id)s, %(tool_name)s, %(raw_arguments)s, %(model_args_json)s::jsonb, %(val_args_json)s::jsonb,
                        %(validation_outcome)s, %(validation_error)s, %(started_at)s, %(ended_at)s, %(duration_ms)s,
                        %(status)s, %(result_json)s::jsonb, %(error_detail)s, %(retry_json)s::jsonb,
                        %(returned_to_model)s, %(returned_payload_json)s::jsonb, %(idempotency_key)s
                    )
                    ON CONFLICT (idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
                    """,
                    {
                        **payload,
                        "model_args_json": _safe_json(payload["model_arguments"]) if payload.get("model_arguments") is not None else None,
                        "val_args_json": _safe_json(payload["validated_arguments"]) if payload.get("validated_arguments") is not None else None,
                        "result_json": _safe_json(payload["result"]) if payload.get("result") is not None else None,
                        "retry_json": _safe_json(payload.get("retry_info") or {}),
                        "returned_payload_json": _safe_json(payload["returned_payload"]) if payload.get("returned_payload") is not None else None,
                    },
                )
            conn.commit()

        elif op == "insert_pos_snapshot":
            sid = payload["session_id"]
            with conn.cursor() as cur:
                self._ensure_session_row_sync(cur, sid)
                cur.execute(
                    """
                    INSERT INTO pos_state_snapshots (
                        snapshot_id, session_id, turn_id, event_id, tool_execution_id, boundary,
                        cart_before, mutation_requested, mutation_committed, cart_after,
                        item_count, cart_total, order_id, checkout_outcome,
                        success, partial_success, error_detail, created_at, idempotency_key
                    ) VALUES (
                        %(snapshot_id)s::uuid, %(session_id)s, %(turn_id)s, %(event_id)s::uuid, %(tool_execution_id)s::uuid, %(boundary)s,
                        %(cart_before_json)s::jsonb, %(mut_req_json)s::jsonb, %(mut_com_json)s::jsonb, %(cart_after_json)s::jsonb,
                        %(item_count)s, %(cart_total)s, %(order_id)s, %(checkout_outcome)s,
                        %(success)s, %(partial_success)s, %(error_detail)s, %(created_at)s, %(idempotency_key)s
                    )
                    ON CONFLICT (idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
                    """,
                    {
                        **payload,
                        "cart_before_json": _safe_json(payload["cart_before"]) if payload.get("cart_before") is not None else None,
                        "mut_req_json": _safe_json(payload["mutation_requested"]) if payload.get("mutation_requested") is not None else None,
                        "mut_com_json": _safe_json(payload["mutation_committed"]) if payload.get("mutation_committed") is not None else None,
                        "cart_after_json": _safe_json(payload.get("cart_after") or []),
                    },
                )
            conn.commit()

        elif op == "insert_assistant_response":
            sid = payload["session_id"]
            with conn.cursor() as cur:
                self._ensure_session_row_sync(cur, sid)
                cur.execute(
                    """
                    INSERT INTO assistant_responses (
                        response_id, session_id, turn_id, invocation_id, text, language,
                        tool_execution_ids, generated_at, delivered_to_frontend, delivered_at,
                        tts_status, tts_provider, tts_voice, tts_latency_ms,
                        interrupted, cancelled, idempotency_key
                    ) VALUES (
                        %(response_id)s::uuid, %(session_id)s, %(turn_id)s, %(invocation_id)s::uuid, %(text)s, %(language)s,
                        %(te_ids_json)s::jsonb, %(generated_at)s, %(delivered_to_frontend)s, %(delivered_at)s,
                        %(tts_status)s, %(tts_provider)s, %(tts_voice)s, %(tts_latency_ms)s,
                        %(interrupted)s, %(cancelled)s, %(idempotency_key)s
                    )
                    ON CONFLICT (idempotency_key) WHERE idempotency_key IS NOT NULL DO NOTHING
                    """,
                    {
                        **payload,
                        "te_ids_json": _safe_json(payload.get("tool_execution_ids") or []),
                    },
                )
                if payload.get("language"):
                    cur.execute(
                        """
                        UPDATE interaction_sessions
                        SET primary_language = COALESCE(primary_language, %(language)s),
                            updated_at = NOW()
                        WHERE session_id = %(session_id)s
                        """,
                        payload,
                    )
            conn.commit()

        elif op == "update_assistant_response":
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE assistant_responses
                    SET delivered_to_frontend = COALESCE(%(delivered_to_frontend)s, delivered_to_frontend),
                        delivered_at = COALESCE(%(delivered_at)s, delivered_at),
                        tts_status = COALESCE(%(tts_status)s, tts_status),
                        tts_provider = COALESCE(%(tts_provider)s, tts_provider),
                        tts_voice = COALESCE(%(tts_voice)s, tts_voice),
                        tts_latency_ms = COALESCE(%(tts_latency_ms)s, tts_latency_ms),
                        interrupted = COALESCE(%(interrupted)s, interrupted),
                        cancelled = COALESCE(%(cancelled)s, cancelled)
                    WHERE response_id = (
                        SELECT response_id
                        FROM assistant_responses
                        WHERE session_id = %(session_id)s
                          AND (%(turn_id)s::text IS NULL OR turn_id = %(turn_id)s)
                        ORDER BY generated_at DESC
                        LIMIT 1
                    )
                    """,
                    payload,
                )
            conn.commit()

        elif op == "insert_audit_log":
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO archive_audit_log (audit_id, action, actor, details, created_at)
                    VALUES (%(audit_id)s::uuid, %(action)s, %(actor)s, %(details_json)s::jsonb, %(created_at)s)
                    """,
                    {**payload, "details_json": _safe_json(payload.get("details") or {})},
                )
            conn.commit()

        self._last_success_at = _now_utc().isoformat()

    def _drain_retries(self) -> None:
        while self._retry_buffer:
            op, payload = self._retry_buffer[0]
            self._retry_count += 1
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
            "Interaction archive PostgreSQL write failed (%s); preserving POS flow (retry_buffer=%d).",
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
        if self._closed:
            return True
        done = threading.Event()
        self._queue.put(("flush", done))
        return done.wait(timeout=timeout)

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

    # ------------------------------------------------------------------
    # Operational Visibility & Developer Inspection
    # ------------------------------------------------------------------

    def get_status_summary(self) -> Dict[str, Any]:
        """Returns aggregate health & count metrics without exposing raw customer transcripts."""
        summary: Dict[str, Any] = {
            "recording_enabled": is_interaction_recording_enabled(),
            "retention_days": get_archive_retention_days(),
            "connected": False,
            "pending_queue": self._queue.qsize(),
            "retry_buffer": len(self._retry_buffer),
            "retry_count": self._retry_count,
            "failed_writes": self._failed_write_count,
            "dropped_events": self._dropped_events_count,
            "capture_failures": self._capture_failures_count,
            "last_error": self._last_error,
            "last_success_at": self._last_success_at,
            "sessions_recorded": None,
            "events_recorded": None,
            "model_invocations_recorded": None,
            "tool_executions_recorded": None,
            "tool_execution_failures": None,
            "incomplete_sessions": None,
            "pos_snapshots_recorded": None,
            "assistant_responses_recorded": None,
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
                    cur.execute("SELECT COUNT(*) FROM interaction_sessions")
                    summary["sessions_recorded"] = int(cur.fetchone()[0])
                    cur.execute("SELECT COUNT(*) FROM interaction_events")
                    summary["events_recorded"] = int(cur.fetchone()[0])
                    cur.execute("SELECT COUNT(*) FROM model_invocations")
                    summary["model_invocations_recorded"] = int(cur.fetchone()[0])
                    cur.execute("SELECT COUNT(*) FROM tool_executions")
                    summary["tool_executions_recorded"] = int(cur.fetchone()[0])
                    cur.execute(
                        "SELECT COUNT(*) FROM tool_executions WHERE status IN ('failure', 'rejected', 'timeout', 'cancelled')"
                    )
                    summary["tool_execution_failures"] = int(cur.fetchone()[0])
                    cur.execute(
                        "SELECT COUNT(*) FROM interaction_sessions WHERE completeness_status != 'complete' OR status IN ('abandoned', 'timed_out', 'interrupted', 'error', 'incomplete')"
                    )
                    summary["incomplete_sessions"] = int(cur.fetchone()[0])
                    cur.execute("SELECT COUNT(*) FROM pos_state_snapshots")
                    summary["pos_snapshots_recorded"] = int(cur.fetchone()[0])
                    cur.execute("SELECT COUNT(*) FROM assistant_responses")
                    summary["assistant_responses_recorded"] = int(cur.fetchone()[0])
                summary["connected"] = True
        except Exception as exc:
            summary["last_error"] = type(exc).__name__
        return summary

    def get_session_trace(self, session_id: str, *, actor: str = "developer") -> Optional[Dict[str, Any]]:
        """Fetches full ordered trace for a single session (for authorized inspection) and logs audit access."""
        if psycopg is None or not session_id:
            return None
        with psycopg.connect(self.dsn, connect_timeout=self._connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT row_to_json(s) FROM interaction_sessions s WHERE session_id = %s",
                    (session_id,),
                )
                row = cur.fetchone()
                if not row:
                    return None
                session_obj = row[0]

                cur.execute(
                    "SELECT row_to_json(e) FROM interaction_events e WHERE session_id = %s ORDER BY sequence_number ASC",
                    (session_id,),
                )
                events = [r[0] for r in cur.fetchall()]

                cur.execute(
                    "SELECT row_to_json(m) FROM model_invocations m WHERE session_id = %s ORDER BY started_at ASC, invocation_order ASC",
                    (session_id,),
                )
                invocations = [r[0] for r in cur.fetchall()]

                cur.execute(
                    "SELECT row_to_json(t) FROM tool_executions t WHERE session_id = %s ORDER BY started_at ASC, execution_order ASC",
                    (session_id,),
                )
                tools = [r[0] for r in cur.fetchall()]

                cur.execute(
                    "SELECT row_to_json(p) FROM pos_state_snapshots p WHERE session_id = %s ORDER BY created_at ASC",
                    (session_id,),
                )
                snapshots = [r[0] for r in cur.fetchall()]

                cur.execute(
                    "SELECT row_to_json(a) FROM assistant_responses a WHERE session_id = %s ORDER BY generated_at ASC",
                    (session_id,),
                )
                responses = [r[0] for r in cur.fetchall()]

        self.record_audit_log(
            action="inspect_session",
            actor=actor,
            details={"session_id": session_id},
        )
        return {
            "session": session_obj,
            "events": events,
            "model_invocations": invocations,
            "tool_executions": tools,
            "pos_snapshots": snapshots,
            "assistant_responses": responses,
        }

    def purge_expired_sessions(self, retention_days: Optional[int] = None, *, actor: str = "retention_job") -> int:
        """Deletes sessions older than `retention_days` (cascade deletes child rows)."""
        days = retention_days if retention_days is not None else get_archive_retention_days()
        if days is None or days <= 0 or psycopg is None:
            return 0
        with psycopg.connect(self.dsn, connect_timeout=self._connect_timeout) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM interaction_sessions WHERE started_at < NOW() - (%s * INTERVAL '1 day')",
                    (days,),
                )
                deleted = cur.rowcount
            conn.commit()
        self.record_audit_log(
            action="retention_purge",
            actor=actor,
            details={"retention_days": days, "deleted_sessions": deleted},
        )
        return int(deleted)


interaction_archive = InteractionArchiveStore()
atexit.register(interaction_archive.close)
