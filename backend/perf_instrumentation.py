"""
End-to-End Performance Instrumentation for TheAtom Prasadam Backend.

Provides low-overhead, toggleable correlation ID propagation (`interaction_id`),
high-resolution `time.perf_counter()` span tracking, LLM/tool/DB/TTS breakdown
accounting, structured logging (`prasadam.perf`), and readable interaction summaries.

Strictly measurement-only:
- Never modifies customer-facing messages, menu logic, cart logic, or TTS routing.
- Never logs API keys, authorization headers, credentials, or sensitive payloads.
- Easily disabled via PRASADAM_PERF_ENABLED=false.
"""

from __future__ import annotations

import os
import json
import uuid
import time
import logging
import resource
import subprocess
import sys
import threading
import contextvars
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

perf_logger = logging.getLogger("prasadam.perf")

_MAX_STORED_INTERACTIONS = 200


def is_perf_enabled() -> bool:
    """Returns True unless PRASADAM_PERF_ENABLED explicitly disables instrumentation."""
    raw = os.getenv("PRASADAM_PERF_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off", "disabled"}


def is_perf_verbose() -> bool:
    """Controls per-span structured JSON log lines (disabled by default; enable via PRASADAM_PERF_VERBOSE=true)."""
    if not is_perf_enabled():
        return False
    raw = os.getenv("PRASADAM_PERF_VERBOSE", "false").strip().lower()
    return raw in {"1", "true", "yes", "on", "enabled"}


def generate_interaction_id() -> str:
    return f"ix_{uuid.uuid4().hex[:10]}"


def sanitize_interaction_id(raw_id: Optional[str]) -> str:
    candidate = (raw_id or "").strip()
    if not candidate or len(candidate) > 64:
        return generate_interaction_id()
    safe = "".join(ch for ch in candidate if ch.isalnum() or ch in "-_")
    return safe or generate_interaction_id()


def _sample_memory_mb() -> Dict[str, Optional[float]]:
    """Samples backend RSS (in MB) cleanly, plus optional local inference engine RSS."""
    out: Dict[str, Optional[float]] = {}
    try:
        maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports ru_maxrss in bytes; Linux reports KiB.
        out["backend_rss_mb"] = round(maxrss / (1024.0 * 1024.0) if sys.platform == "darwin" else maxrss / 1024.0, 2)
    except Exception:
        out["backend_rss_mb"] = None

    raw_mem = os.getenv("PRASADAM_PERF_MEMORY", "false").strip().lower()
    if raw_mem in {"1", "true", "yes", "on"}:
        try:
            ps_out = subprocess.check_output(
                ["ps", "-axo", "rss=,comm="],
                text=True,
                timeout=1.5,
            )
            llama_kb = 0.0
            lmstudio_kb = 0.0
            for line in ps_out.splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) != 2:
                    continue
                try:
                    kb = float(parts[0])
                except ValueError:
                    continue
                comm = parts[1].lower()
                if "llama-server" in comm:
                    llama_kb += kb
                elif "lm studio" in comm or "llm_engine" in comm or ".lmstudio/" in comm:
                    lmstudio_kb += kb
            if llama_kb > 0:
                out["llama_server_rss_mb"] = round(llama_kb / 1024.0, 1)
            if lmstudio_kb > 0:
                out["lm_studio_rss_mb"] = round(lmstudio_kb / 1024.0, 1)
        except Exception:
            pass
    return out


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class InteractionPerfRecord:
    """Aggregates backend spans across /message, /tts, /stt, /screen, /clarification/* for one interaction_id."""

    def __init__(self, interaction_id: str, session_id: Optional[str] = None):
        self.interaction_id = interaction_id
        self.session_id = session_id or "default"
        self.created_iso = _now_iso()
        self.t0_perf = time.perf_counter()
        self.endpoints: List[Dict[str, Any]] = []
        self.spans: List[Dict[str, Any]] = []
        self.llm_calls: List[Dict[str, Any]] = []
        self.tool_calls: List[Dict[str, Any]] = []
        self.db_queries: List[Dict[str, Any]] = []
        self.product_match_calls: List[Dict[str, Any]] = []
        self.cart_modifications: List[Dict[str, Any]] = []
        self.tts_syntheses: List[Dict[str, Any]] = []
        self.stt_calls: List[Dict[str, Any]] = []
        self.stage_totals_ms: Dict[str, float] = {}
        self.counters: Dict[str, int] = {}
        self.notes: List[str] = []
        self.turn_meta: Dict[str, Any] = {}
        self.provider_provenance: Dict[str, Any] = {}
        self._lock = threading.RLock()

    def add_span(
        self,
        *,
        stage: str,
        operation: str,
        duration_ms: float,
        started_iso: Optional[str] = None,
        offset_ms: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        dur = round(float(duration_ms), 3)
        entry = {
            "interaction_id": self.interaction_id,
            "ts": started_iso or _now_iso(),
            "offset_ms": round(float(offset_ms if offset_ms is not None else ((time.perf_counter() - self.t0_perf) * 1000.0)), 3),
            "stage": stage,
            "operation": operation,
            "duration_ms": dur,
        }
        if meta:
            entry["meta"] = _sanitize_meta(meta)

        with self._lock:
            self.spans.append(entry)
            self.stage_totals_ms[stage] = round(self.stage_totals_ms.get(stage, 0.0) + dur, 3)

        if is_perf_verbose():
            perf_logger.info("[PERF_SPAN] %s", json.dumps(entry, ensure_ascii=False))

    def increment_counter(self, key: str, amount: int = 1) -> None:
        with self._lock:
            self.counters[key] = self.counters.get(key, 0) + amount

    def record_llm_call(self, payload: Dict[str, Any]) -> None:
        clean = _sanitize_meta(payload)
        # Never fabricate or surface ttft_ms on non-streaming requests
        if "ttft_ms" in clean and clean["ttft_ms"] is None:
            clean.pop("ttft_ms", None)
        with self._lock:
            clean["call_index"] = len(self.llm_calls) + 1
            self.llm_calls.append(clean)

    def record_tool_call(self, payload: Dict[str, Any]) -> None:
        clean = _sanitize_meta(payload)
        with self._lock:
            clean["call_index"] = len(self.tool_calls) + 1
            self.tool_calls.append(clean)

    def record_db_query(self, operation: str, duration_ms: float, count: int = 0) -> None:
        with self._lock:
            self.db_queries.append({
                "operation": operation,
                "duration_ms": round(float(duration_ms), 3),
                "count": int(count),
            })

    def record_product_match(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self.product_match_calls.append(_sanitize_meta(payload))

    def record_cart_modification(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self.cart_modifications.append(_sanitize_meta(payload))

    def record_tts(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self.tts_syntheses.append(_sanitize_meta(payload))

    def record_stt(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            self.stt_calls.append(_sanitize_meta(payload))

    def record_endpoint(self, path: str, method: str, status_code: int, duration_ms: float) -> None:
        with self._lock:
            self.endpoints.append({
                "ts": _now_iso(),
                "method": method,
                "path": path,
                "status_code": int(status_code),
                "duration_ms": round(float(duration_ms), 3),
            })

    def add_note(self, note: str) -> None:
        with self._lock:
            if note not in self.notes:
                self.notes.append(note)

    def record_turn_meta(self, meta: Dict[str, Any]) -> None:
        """Store turn-level metadata (e.g. tool_calling_rounds, provider provenance)."""
        clean = _sanitize_meta(meta)
        if not clean:
            return
        with self._lock:
            self.turn_meta.update(clean)
            for key in _PROVENANCE_KEYS:
                if key in clean:
                    self.provider_provenance[key] = clean[key]

    def set_provider_provenance(
        self,
        provenance: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Record explicit provider provenance (primary/actual provider, model, fallback details)."""
        merged: Dict[str, Any] = {}
        if provenance:
            merged.update(provenance)
        if kwargs:
            merged.update(kwargs)
        clean = _sanitize_meta(merged)
        if not clean:
            return
        with self._lock:
            self.provider_provenance.update(clean)

    def _compute_round_counts(self) -> tuple[int, int]:
        distinct_rounds = {c.get("round") for c in self.llm_calls if c.get("round") is not None}
        unrounded_calls = sum(1 for c in self.llm_calls if c.get("round") is None)
        computed_llm_rounds = len(distinct_rounds) + unrounded_calls

        tool_rounds_with_label = {
            c.get("round")
            for c in self.llm_calls
            if int(c.get("tool_count") or 0) > 0 and c.get("round") is not None
        }
        unrounded_tool_calls = sum(
            1 for c in self.llm_calls
            if int(c.get("tool_count") or 0) > 0 and c.get("round") is None
        )
        computed_tool_rounds = len(tool_rounds_with_label) + unrounded_tool_calls
        if computed_tool_rounds == 0 and self.tool_calls:
            distinct_tool_rounds = {t.get("round") for t in self.tool_calls if t.get("round") is not None}
            computed_tool_rounds = len(distinct_tool_rounds) if distinct_tool_rounds else 1

        llm_rounds = (
            int(self.turn_meta["llm_rounds"])
            if self.turn_meta.get("llm_rounds") is not None
            else computed_llm_rounds
        )
        tool_calling_rounds = (
            int(self.turn_meta["tool_calling_rounds"])
            if self.turn_meta.get("tool_calling_rounds") is not None
            else computed_tool_rounds
        )
        return llm_rounds, tool_calling_rounds

    def _build_provider_provenance(self) -> Dict[str, Any]:
        explicit = dict(self.provider_provenance)
        seen_providers: List[str] = []
        for c in self.llm_calls:
            prov = c.get("provider")
            if prov and str(prov) not in seen_providers:
                seen_providers.append(str(prov))

        first_call = self.llm_calls[0] if self.llm_calls else None
        ok_calls = [c for c in self.llm_calls if c.get("ok") is not False]
        ref_call = ok_calls[-1] if ok_calls else (self.llm_calls[-1] if self.llm_calls else None)

        derived_primary = first_call.get("provider") if first_call else None
        derived_actual = ref_call.get("provider") if ref_call else None
        derived_model = ref_call.get("model") if ref_call else None

        primary_provider = (
            explicit["primary_provider"]
            if explicit.get("primary_provider") is not None
            else derived_primary
        )
        actual_provider = (
            explicit["actual_provider"]
            if explicit.get("actual_provider") is not None
            else derived_actual
        )
        model = (
            explicit["model"]
            if explicit.get("model") is not None
            else derived_model
        )

        derived_fallback_attempted = (
            len(seen_providers) > 1
            or (
                primary_provider is not None
                and actual_provider is not None
                and primary_provider != actual_provider
            )
        )
        fallback_attempted = (
            bool(explicit["fallback_attempted"])
            if explicit.get("fallback_attempted") is not None
            else derived_fallback_attempted
        )

        if explicit.get("fallback_enabled") is not None:
            fallback_enabled: Optional[bool] = bool(explicit["fallback_enabled"])
        elif fallback_attempted:
            fallback_enabled = True
        else:
            fallback_enabled = None

        if "fallback_provider" in explicit:
            fallback_provider = explicit["fallback_provider"]
        elif fallback_attempted:
            if actual_provider and actual_provider != primary_provider:
                fallback_provider = actual_provider
            elif len(seen_providers) > 1:
                fallback_provider = seen_providers[-1]
            else:
                fallback_provider = None
        else:
            fallback_provider = None

        provenance: Dict[str, Any] = {
            "primary_provider": primary_provider,
            "actual_provider": actual_provider,
            "model": model,
            "fallback_enabled": fallback_enabled,
            "fallback_attempted": fallback_attempted,
            "fallback_provider": fallback_provider,
            "fallback_reason": explicit.get("fallback_reason"),
        }
        for k, v in explicit.items():
            if k not in provenance:
                provenance[k] = v
        return provenance

    def summarize(self) -> Dict[str, Any]:
        with self._lock:
            llm_total_ms = round(sum(float(c.get("duration_ms", 0.0)) for c in self.llm_calls), 3)
            tool_total_ms = round(sum(float(c.get("duration_ms", 0.0)) for c in self.tool_calls), 3)
            db_total_ms = round(sum(float(c.get("duration_ms", 0.0)) for c in self.db_queries), 3)
            match_total_ms = round(sum(float(c.get("duration_ms", 0.0)) for c in self.product_match_calls), 3)
            cart_total_ms = round(sum(float(c.get("duration_ms", 0.0)) for c in self.cart_modifications), 3)
            tts_total_ms = round(sum(float(c.get("duration_ms", 0.0)) for c in self.tts_syntheses), 3)
            stt_total_ms = round(sum(float(c.get("duration_ms", 0.0)) for c in self.stt_calls), 3)

            context_load_ms = round(self.stage_totals_ms.get("context_load", 0.0), 3)
            validation_ms = round(self.stage_totals_ms.get("request_validation", 0.0), 3)
            response_gen_ms = round(self.stage_totals_ms.get("response_generation", 0.0), 3)
            serialization_ms = round(self.stage_totals_ms.get("response_serialization", 0.0), 3)
            audio_delivery_backend_ms = round(self.stage_totals_ms.get("audio_delivery", 0.0), 3)

            message_ep_ms = round(
                sum(
                    float(e["duration_ms"])
                    for e in self.endpoints
                    if e["path"] in {"/message", "/message/stream"}
                ),
                3,
            )
            stt_ep_ms = round(
                sum(float(e["duration_ms"]) for e in self.endpoints if e["path"] == "/stt"),
                3,
            )
            tts_ep_ms = round(
                sum(float(e["duration_ms"]) for e in self.endpoints if e["path"] == "/tts"),
                3,
            )
            effective_stt_ms = stt_ep_ms if stt_ep_ms > 0 else stt_total_ms
            total_backend_processing_ms = round(message_ep_ms + tts_ep_ms + effective_stt_ms, 3)
            pos_execution_ms = round(tool_total_ms + cart_total_ms + match_total_ms, 3)

            llm_round_totals: "OrderedDict[str, float]" = OrderedDict()
            for idx, call in enumerate(self.llm_calls, start=1):
                raw_round = call.get("round")
                round_key = str(raw_round) if raw_round is not None else str(idx)
                llm_round_totals[round_key] = round(
                    llm_round_totals.get(round_key, 0.0) + float(call.get("duration_ms", 0.0)),
                    3,
                )
            llm_rounds_breakdown = [
                {"round": k, "duration_ms": v}
                for k, v in llm_round_totals.items()
            ]
            tts_first_vals = [
                float(t["tts_first_audio_ms"])
                for t in self.tts_syntheses
                if t.get("tts_first_audio_ms") is not None
            ]
            tts_first_audio_ms = round(tts_first_vals[0], 3) if tts_first_vals else (
                round(float(self.tts_syntheses[0].get("duration_ms") or 0.0), 3)
                if self.tts_syntheses
                else None
            )

            # Identify slowest atomic operation across all recorded leaf spans (excluding aggregate wrappers)
            leaf_candidates = [
                s for s in self.spans
                if s["stage"] not in {"api_endpoint", "turn_total"}
            ]
            slowest = max(leaf_candidates, key=lambda s: float(s.get("duration_ms", 0.0)), default=None)

            models_used = sorted({
                f"{c.get('provider')}:{c.get('model')}"
                for c in self.llm_calls
                if c.get("model")
            })
            prompt_tokens = sum(int(c.get("prompt_tokens") or 0) for c in self.llm_calls)
            cached_tokens = sum(int(c.get("cached_tokens") or 0) for c in self.llm_calls)
            output_tokens = sum(int(c.get("output_tokens") or 0) for c in self.llm_calls)
            reasoning_tokens = sum(int(c.get("reasoning_tokens") or 0) for c in self.llm_calls)
            total_tokens = sum(int(c.get("total_tokens") or 0) for c in self.llm_calls)
            llm_prep_ms = round(sum(float(c.get("prep_ms") or 0.0) for c in self.llm_calls), 3)
            ttft_vals = [float(c["ttft_ms"]) for c in self.llm_calls if c.get("ttft_ms") is not None]
            prefill_vals = [float(c["prefill_ms"]) for c in self.llm_calls if c.get("prefill_ms") is not None]
            decode_vals = [float(c["decode_ms"]) for c in self.llm_calls if c.get("decode_ms") is not None]
            prompt_tps_vals = [float(c["prompt_tok_per_s"]) for c in self.llm_calls if c.get("prompt_tok_per_s") is not None]
            gen_tps_vals = [float(c["gen_tok_per_s"]) for c in self.llm_calls if c.get("gen_tok_per_s") is not None]
            first_ttft_ms = round(ttft_vals[0], 3) if ttft_vals else None
            total_prefill_ms = round(sum(prefill_vals), 3) if prefill_vals else None
            total_decode_ms = round(sum(decode_vals), 3) if decode_vals else None
            uncached_prompt_tokens = max(0, prompt_tokens - cached_tokens)
            avg_prompt_tps = (
                round(sum(prompt_tps_vals) / len(prompt_tps_vals), 2)
                if prompt_tps_vals
                else (
                    round(uncached_prompt_tokens / (total_prefill_ms / 1000.0), 2)
                    if total_prefill_ms and total_prefill_ms > 0 and uncached_prompt_tokens > 0
                    else None
                )
            )
            avg_gen_tps = (
                round(sum(gen_tps_vals) / len(gen_tps_vals), 2)
                if gen_tps_vals
                else (
                    round(output_tokens / (total_decode_ms / 1000.0), 2)
                    if total_decode_ms and total_decode_ms > 0 and output_tokens > 0
                    else None
                )
            )
            draft_rounds_total = sum(int(c.get("draft_rounds") or 0) for c in self.llm_calls)
            draft_n_total = sum(int(c.get("draft_n") or 0) for c in self.llm_calls)
            draft_acc_total = sum(int(c.get("draft_n_accepted") or 0) for c in self.llm_calls)
            draft_kinds = sorted({str(c.get("draft_kind")) for c in self.llm_calls if c.get("draft_kind")})
            request_prep_ms = round(validation_ms + context_load_ms + llm_prep_ms, 3)
            llm_rounds, tool_calling_rounds = self._compute_round_counts()
            provider_provenance = self._build_provider_provenance()
            memory_mb = _sample_memory_mb()

            return {
                "interaction_id": self.interaction_id,
                "session_id": self.session_id,
                "created_at": self.created_iso,
                "endpoints": list(self.endpoints),
                "stages_ms": {
                    "request_validation": validation_ms,
                    "context_load": context_load_ms,
                    "request_prep": request_prep_ms,
                    "llm_processing": llm_total_ms,
                    "llm_prefill": total_prefill_ms,
                    "llm_decode": total_decode_ms,
                    "ttft_first_call": first_ttft_ms,
                    "tool_execution": tool_total_ms,
                    "database_operations": db_total_ms,
                    "product_matching": match_total_ms,
                    "cart_modification": cart_total_ms,
                    "pos_execution": pos_execution_ms,
                    "response_generation": response_gen_ms,
                    "response_serialization": serialization_ms,
                    "tts_first_audio": tts_first_audio_ms,
                    "tts_synthesis": tts_total_ms,
                    "audio_delivery_backend": audio_delivery_backend_ms,
                    "stt_backend": stt_total_ms,
                    "stt_endpoint_total": stt_ep_ms,
                    "message_endpoint_total": message_ep_ms,
                    "tts_endpoint_total": tts_ep_ms,
                    "total_backend_processing": total_backend_processing_ms,
                },
                "mtp_stats": {
                    "draft_kind": draft_kinds[0] if len(draft_kinds) == 1 else (",".join(draft_kinds) if draft_kinds else None),
                    "draft_rounds": draft_rounds_total,
                    "draft_n": draft_n_total,
                    "draft_n_accepted": draft_acc_total,
                    "draft_accept_rate": round(draft_acc_total / draft_n_total, 4) if draft_n_total > 0 else None,
                },
                "llm_calls": list(self.llm_calls),
                "llm_call_count": len(self.llm_calls),
                "llm_rounds": llm_rounds,
                "llm_rounds_breakdown": llm_rounds_breakdown,
                "tool_calling_rounds": tool_calling_rounds,
                "llm_models": models_used,
                "provider_provenance": provider_provenance,
                "token_usage": {
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "uncached_prompt_tokens": uncached_prompt_tokens,
                    "output_tokens": output_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "total_tokens": total_tokens,
                },
                "throughput": {
                    "prompt_tok_per_s": avg_prompt_tps,
                    "gen_tok_per_s": avg_gen_tps,
                    "cache_hit_ratio": round(cached_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0,
                },
                "memory_mb": memory_mb,
                "tool_calls": list(self.tool_calls),
                "tool_call_count": len(self.tool_calls),
                "db_queries": list(self.db_queries),
                "product_match_calls": list(self.product_match_calls),
                "cart_modifications": list(self.cart_modifications),
                "tts_syntheses": list(self.tts_syntheses),
                "slowest_operation": (
                    {
                        "stage": slowest["stage"],
                        "operation": slowest["operation"],
                        "duration_ms": slowest["duration_ms"],
                        "meta": slowest.get("meta"),
                    }
                    if slowest
                    else None
                ),
                "counters": dict(self.counters),
                "notes": list(self.notes),
                "turn_meta": dict(self.turn_meta),
                "spans": list(self.spans),
            }

    def format_table(self) -> str:
        s = self.summarize()
        st = s["stages_ms"]
        lines = [
            f"INTERACTION: {self.interaction_id} (session={self.session_id})",
            "| Backend Stage | Duration |",
            "|---|---:|",
            f"| Request validation | {st['request_validation']:.1f} ms |",
            f"| Conversation context load | {st['context_load']:.1f} ms |",
            f"| LLM processing ({s['llm_call_count']} calls) | {st['llm_processing']:.1f} ms |",
            f"| Tool execution ({s['tool_call_count']} calls) | {st['tool_execution']:.1f} ms |",
            f"| Database/catalog queries ({len(s['db_queries'])} ops) | {st['database_operations']:.1f} ms |",
            f"| Product matching ({len(s['product_match_calls'])} ops) | {st['product_matching']:.1f} ms |",
            f"| Cart modification ({len(s['cart_modifications'])} ops) | {st['cart_modification']:.1f} ms |",
            f"| Response generation & validation | {st['response_generation']:.1f} ms |",
            f"| Response serialization | {st['response_serialization']:.1f} ms |",
            f"| TTS synthesis ({len(s['tts_syntheses'])} calls) | {st['tts_synthesis']:.1f} ms |",
            f"| Total backend processing (/message + /tts) | {st['total_backend_processing']:.1f} ms |",
        ]
        slow = s["slowest_operation"]
        if slow:
            lines.append(f"Slowest backend op: {slow['stage']}:{slow['operation']} = {slow['duration_ms']:.1f} ms")
        if s["llm_models"] or s["llm_call_count"]:
            tu = s["token_usage"]
            lines.append(
                f"LLM models={s['llm_models']} tokens={tu} reasoning_tokens={tu.get('reasoning_tokens', 0)} "
                f"llm_rounds={s['llm_rounds']} tool_calling_rounds={s['tool_calling_rounds']}"
            )
        prov = s["provider_provenance"]
        if prov.get("primary_provider") or prov.get("actual_provider"):
            lines.append(
                f"Provider provenance: primary={prov.get('primary_provider')} "
                f"actual={prov.get('actual_provider')} model={prov.get('model')} "
                f"fallback_attempted={prov.get('fallback_attempted')} "
                f"fallback_provider={prov.get('fallback_provider')}"
            )
        return "\n".join(lines)

    def format_performance_summary(self) -> str:
        """Formats one concise per-turn backend performance block for console logging."""
        s = self.summarize()
        st = s["stages_ms"]
        stt_val = st["stt_backend"] if self.stt_calls else (st.get("stt_endpoint_total") or 0.0)
        stt_str = f"{round(stt_val)} ms" if (self.stt_calls or stt_val > 0) else "N/A"

        lines = [
            f"[PRASADAM PERFORMANCE] Turn: {self.interaction_id}",
            "Frontend → Backend: N/A",
            f"STT: {stt_str}",
        ]
        breakdown = s.get("llm_rounds_breakdown") or []
        rounds_map = {str(item.get("round") or ""): float(item.get("duration_ms") or 0.0) for item in breakdown}
        lines.append(f"LLM Round 1: {round(rounds_map['1'])} ms" if "1" in rounds_map else "LLM Round 1: N/A")
        lines.append(f"LLM Round 2: {round(rounds_map['2'])} ms" if "2" in rounds_map else "LLM Round 2: N/A")
        for item in breakdown:
            rlabel = str(item.get("round") or "")
            if rlabel not in {"1", "2"}:
                dur = round(float(item.get("duration_ms") or 0.0))
                heading = f"LLM Round {rlabel}" if rlabel.isdigit() else f"LLM Round ({rlabel})"
                lines.append(f"{heading}: {dur} ms")
        lines.append(
            f"LLM Total: {round(st['llm_processing'])} ms" if s["llm_call_count"] > 0 else "LLM Total: N/A"
        )

        pos_ms = st["tool_execution"] if s["tool_call_count"] > 0 else st["cart_modification"]
        pos_str = f"{round(pos_ms)} ms" if (s["tool_call_count"] > 0 or pos_ms > 0) else "N/A"
        lines.append(f"POS / Tools: {pos_str}")
        lines.append(f"Backend Total: {round(st['total_backend_processing'])} ms")

        tts_groups: "OrderedDict[tuple[str, str], float]" = OrderedDict()
        lang_map = {"en": "English", "kn": "Kannada", "hi": "Hindi"}
        eng_map = {"kokoro": "Kokoro", "google-cloud-tts": "Google", "macos-say": "macOS Say"}
        for t in s.get("tts_syntheses") or []:
            raw_lang = str(t.get("lang") or "en").strip().lower()
            raw_eng = str(t.get("engine") or "unknown").strip().lower()
            lang_lbl = lang_map.get(raw_lang, raw_lang.upper())
            eng_lbl = eng_map.get(raw_eng, str(t.get("engine") or "unknown"))
            k = (lang_lbl, eng_lbl)
            tts_groups[k] = tts_groups.get(k, 0.0) + float(t.get("duration_ms") or 0.0)

        kokoro_ms = tts_groups.get(("English", "Kokoro"))
        google_ms = tts_groups.get(("Kannada", "Google"))
        lines.append(f"TTS English / Kokoro: {round(kokoro_ms)} ms" if kokoro_ms is not None else "TTS English / Kokoro: N/A")
        lines.append(f"TTS Kannada / Google: {round(google_ms)} ms" if google_ms is not None else "TTS Kannada / Google: N/A")
        for (lang_lbl, eng_lbl), dur_ms in tts_groups.items():
            if (lang_lbl, eng_lbl) not in {("English", "Kokoro"), ("Kannada", "Google")}:
                lines.append(f"TTS {lang_lbl} / {eng_lbl}: {round(dur_ms)} ms")

        lines.append("Backend → Frontend: N/A")
        lines.append("Total → Audio Playback: N/A")
        return "\n".join(lines)


class _PerfStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: "OrderedDict[str, InteractionPerfRecord]" = OrderedDict()

    def get_or_create(self, interaction_id: str, session_id: Optional[str] = None) -> InteractionPerfRecord:
        iid = sanitize_interaction_id(interaction_id)
        with self._lock:
            rec = self._records.get(iid)
            if rec is None:
                rec = InteractionPerfRecord(iid, session_id=session_id)
                self._records[iid] = rec
                while len(self._records) > _MAX_STORED_INTERACTIONS:
                    self._records.popitem(last=False)
            elif session_id and rec.session_id in ("", "default"):
                rec.session_id = session_id
            return rec

    def get(self, interaction_id: str) -> Optional[InteractionPerfRecord]:
        with self._lock:
            return self._records.get(interaction_id)

    def recent(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._records.values())[-max(1, min(limit, 100)):]
        return [rec.summarize() for rec in reversed(items)]


perf_store = _PerfStore()
_current_record: contextvars.ContextVar[Optional[InteractionPerfRecord]] = contextvars.ContextVar(
    "prasadam_perf_record", default=None
)


_FORBIDDEN_META_KEYS = {
    "api_key",
    "authorization",
    "access_token",
    "refresh_token",
    "id_token",
    "secret",
    "password",
    "xi-api-key",
    "bearer",
    "key",
    "reasoning_content",
}

_SAFE_TOKEN_KEYS = {
    "prompt_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "initial_input_tokens",
}

_PROVENANCE_KEYS = {
    "primary_provider",
    "actual_provider",
    "primary_model",
    "actual_model",
    "model",
    "adapter",
    "fallback_enabled",
    "fallback_attempted",
    "fallback_provider",
    "fallback_model",
    "fallback_reason",
    "fallback_succeeded",
}


def _sanitize_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in (meta or {}).items():
        kl = str(k).lower()
        if any(bad == kl or (bad in kl and kl not in _SAFE_TOKEN_KEYS) for bad in _FORBIDDEN_META_KEYS):
            out[k] = "[REDACTED]"
        elif isinstance(v, str) and len(v) > 220:
            out[k] = v[:220] + "..."
        else:
            out[k] = v
    return out


def get_current_perf_record() -> Optional[InteractionPerfRecord]:
    if not is_perf_enabled():
        return None
    return _current_record.get()


def start_perf_context(
    interaction_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Optional[tuple[InteractionPerfRecord, contextvars.Token]]:
    if not is_perf_enabled():
        return None
    rec = perf_store.get_or_create(sanitize_interaction_id(interaction_id), session_id=session_id)
    tok = _current_record.set(rec)
    return rec, tok


def end_perf_context(token: Optional[contextvars.Token]) -> None:
    if token is not None:
        try:
            _current_record.reset(token)
        except ValueError:
            _current_record.set(None)


@contextmanager
def perf_span(stage: str, operation: str, *, meta: Optional[Dict[str, Any]] = None):
    rec = get_current_perf_record()
    if rec is None:
        yield None
        return
    t0 = time.perf_counter()
    started_iso = _now_iso()
    offset_ms = (t0 - rec.t0_perf) * 1000.0
    span_meta: Dict[str, Any] = dict(meta or {})
    try:
        yield span_meta
    finally:
        dur_ms = (time.perf_counter() - t0) * 1000.0
        rec.add_span(
            stage=stage,
            operation=operation,
            duration_ms=dur_ms,
            started_iso=started_iso,
            offset_ms=offset_ms,
            meta=span_meta,
        )


def _compact_llm_call_entry(c: Dict[str, Any]) -> Dict[str, Any]:
    item: Dict[str, Any] = {
        "round": c.get("round"),
        "adapter": c.get("adapter", "generate_content"),
        "provider": c.get("provider"),
        "model": c.get("model"),
        "duration_ms": c.get("duration_ms"),
        "prep_ms": c.get("prep_ms"),
        "http_ms": c.get("http_ms"),
        "prefill_ms": c.get("prefill_ms"),
        "decode_ms": c.get("decode_ms"),
        "prompt_tok_per_s": c.get("prompt_tok_per_s"),
        "gen_tok_per_s": c.get("gen_tok_per_s"),
        "prompt_tokens": c.get("prompt_tokens"),
        "cached_tokens": c.get("cached_tokens", 0),
        "output_tokens": c.get("output_tokens"),
        "reasoning_tokens": c.get("reasoning_tokens", 0),
        "total_tokens": c.get("total_tokens"),
        "prompt_chars": c.get("prompt_chars"),
        "payload_bytes": c.get("payload_bytes"),
        "system_instruction_bytes": c.get("system_instruction_bytes"),
        "tool_schema_bytes": c.get("tool_schema_bytes"),
        "contents_bytes": c.get("contents_bytes"),
        "layer_a_hash": c.get("layer_a_hash"),
        "interaction_api_id": c.get("interaction_api_id"),
        "previous_interaction_id": c.get("previous_interaction_id"),
    }
    if c.get("ttft_ms") is not None:
        item["ttft_ms"] = c.get("ttft_ms")
    if c.get("draft_kind") is not None:
        item["draft_kind"] = c.get("draft_kind")
        item["draft_rounds"] = c.get("draft_rounds")
        item["draft_n"] = c.get("draft_n")
        item["draft_n_accepted"] = c.get("draft_n_accepted")
    if c.get("exposed_tools") is not None:
        item["exposed_tools"] = c.get("exposed_tools")
    return item


def build_compact_header_payload(rec: InteractionPerfRecord, endpoint_path: str) -> str:
    """
    Returns a compact JSON string safe for HTTP response headers (X-Perf-Backend).
    Contains ONLY stage durations, counts, model names, and slowest op — zero payloads or secrets.
    """
    s = rec.summarize()
    st = s["stages_ms"]
    payload = {
        "interaction_id": rec.interaction_id,
        "endpoint": endpoint_path,
        "stages_ms": st,
        "llm_call_count": s["llm_call_count"],
        "llm_rounds": s["llm_rounds"],
        "llm_rounds_breakdown": s.get("llm_rounds_breakdown", []),
        "tool_calling_rounds": s["tool_calling_rounds"],
        "provider_provenance": s["provider_provenance"],
        "llm_calls": [_compact_llm_call_entry(c) for c in s["llm_calls"]],
        "tool_call_count": s["tool_call_count"],
        "tool_calls": [
            {"name": t.get("name"), "duration_ms": t.get("duration_ms")}
            for t in s["tool_calls"]
        ],
        "tts": [
            {
                "engine": t.get("engine"),
                "voice": t.get("voice"),
                "lang": t.get("lang"),
                "duration_ms": t.get("duration_ms"),
                "tts_first_audio_ms": t.get("tts_first_audio_ms"),
                "cache_hit": t.get("cache_hit"),
                "audio_bytes": t.get("audio_bytes"),
                "provider_http_ms": t.get("provider_http_ms"),
                "transcode_ms": t.get("transcode_ms"),
            }
            for t in s["tts_syntheses"]
        ],
        "token_usage": s["token_usage"],
        "mtp_stats": s.get("mtp_stats", {}),
        "turn_meta": {
            k: s["turn_meta"].get(k)
            for k in ("pre_stream_setup_ms", "stream_iter_ms")
            if s["turn_meta"].get(k) is not None
        },
        "slowest_operation": s["slowest_operation"],
        "notes": s["notes"],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def log_sla_breach_if_needed(
    *,
    interaction_id: str,
    first_audio_ms: float,
    threshold_ms: float = 3000.0,
    stages_ms: Optional[Dict[str, Any]] = None,
) -> bool:
    """Logs the exact bottleneck stage(s) whenever customer-perceived first audio exceeds 3s."""
    if first_audio_ms <= threshold_ms:
        return False
    stages = dict(stages_ms or {})
    ranked = sorted(
        (
            (k, float(v))
            for k, v in stages.items()
            if isinstance(v, (int, float))
            and k not in {"total_backend_processing", "message_endpoint_total", "tts_endpoint_total"}
            and float(v) > 0
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    top_str = ", ".join(f"{k}={v:.1f}ms" for k, v in ranked[:4]) or "unknown"
    perf_logger.warning(
        "[PERF_SLA_BREACH] interaction=%s first_audio_ms=%.1f target_ms=%.1f exceeded_by=%.1fms top_stages=[%s]",
        interaction_id,
        first_audio_ms,
        threshold_ms,
        first_audio_ms - threshold_ms,
        top_str,
    )
    return True
