"""
Experimental Gemini Interactions API Adapter for TheAtom Prasadam.
------------------------------------------------------------------
Isolated prototype implementing Google's stateful `/v1beta/interactions`
(`previous_interaction_id`) mechanism alongside (without altering) the
production `ModelAdapter` (`generateContent` + Groq fallback).

Key design points:
- Enabled ONLY when explicitly selected via `GEMINI_ADAPTER=interactions`
  or explicit `gemini_adapter="interactions"` parameter.
- Reuses `GEMINI_API_KEY`, `GEMINI_MODEL`, and timeout settings securely.
- Never hardcodes or logs API keys.
- Supplies interaction-scoped `system_instruction` and active `tools` subset
  on every call (per official Interactions API specification).
- Tracks `interaction_id`, typed `steps` (`function_call` / `model_output`),
  `function_result` continuations, and `usage` metrics into `perf_instrumentation`.
- Detects expired/deleted/invalid `previous_interaction_id` (`404 not_found` /
  `400 invalid_request`) explicitly so callers can recover cleanly from backend
  `SessionConversationMemory` without losing carts or mutating twice.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

from perf_instrumentation import get_current_perf_record, perf_span

logger = logging.getLogger("prasadam.gemini_interactions")


class GeminiInteractionsAdapter:
    """
    Isolated experimental HTTP client for Gemini `/v1beta/interactions`.
    Returns normalized dicts matching `ModelAdapter.generate_with_tools()`.
    """

    DEFAULT_USER_AGENT = "TheAtom-Prasadam-Kiosk/1.0"
    DEFAULT_GEMINI_MODEL = "gemini-flash-lite-latest"
    INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

    def __init__(self) -> None:
        self.gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        self.gemini_model = (os.getenv("GEMINI_MODEL") or self.DEFAULT_GEMINI_MODEL).strip()
        self._rate_limited_until = 0.0
        self.last_error: Optional[str] = None

    @staticmethod
    def _has_valid_key(key: Optional[str]) -> bool:
        k = (key or "").strip()
        return bool(k and not k.startswith("your_"))

    @staticmethod
    def _sanitize_error(err: Any) -> str:
        cleaned = re.sub(r"([?&]key=)[^&\s\"']+", r"\1REDACTED", str(err or ""))
        return re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", cleaned)

    def _get_gemini_key(self) -> str:
        return (os.getenv("GEMINI_API_KEY") or self.gemini_key or "").strip()

    def _get_gemini_model(self) -> str:
        return (os.getenv("GEMINI_MODEL") or self.gemini_model or self.DEFAULT_GEMINI_MODEL).strip()

    def _resolve_timeout(self, timeout: Optional[float]) -> float:
        if timeout is not None:
            return float(timeout)
        try:
            raw = float(os.getenv("GEMINI_TIMEOUT", "10.0"))
            return min(raw, 25.0) if raw > 0 else 10.0
        except (TypeError, ValueError):
            return 10.0

    @classmethod
    def _sanitize_schema_lowercase(cls, schema: Any, defs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Normalizes JSON Schema / Pydantic schemas into lowercase JSON Schema types accepted by Interactions tools."""
        if not isinstance(schema, dict):
            return {"type": "object"}
        root_defs = defs or schema.get("$defs") or schema.get("definitions") or {}

        if "$ref" in schema and isinstance(schema["$ref"], str):
            ref_name = schema["$ref"].rsplit("/", 1)[-1]
            if ref_name in root_defs:
                return cls._sanitize_schema_lowercase(root_defs[ref_name], root_defs)

        if "anyOf" in schema and isinstance(schema["anyOf"], list):
            non_null = [s for s in schema["anyOf"] if isinstance(s, dict) and s.get("type") != "null"]
            chosen = cls._sanitize_schema_lowercase(non_null[0], root_defs) if non_null else {"type": "string"}
            if "description" in schema and "description" not in chosen:
                chosen["description"] = schema["description"]
            return chosen

        out: Dict[str, Any] = {}
        raw_type = schema.get("type")
        if isinstance(raw_type, str):
            out["type"] = raw_type.lower()
        elif "properties" in schema:
            out["type"] = "object"

        for k in ("description", "enum", "required"):
            if k in schema and schema[k] is not None:
                out[k] = [str(v) for v in schema["enum"]] if k == "enum" else schema[k]

        if "properties" in schema and isinstance(schema["properties"], dict):
            out["properties"] = {
                pname: cls._sanitize_schema_lowercase(pschema, root_defs)
                for pname, pschema in schema["properties"].items()
            }
        if "items" in schema and isinstance(schema["items"], dict):
            out["items"] = cls._sanitize_schema_lowercase(schema["items"], root_defs)
        return out

    @classmethod
    def _build_interactions_tools(cls, tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for t in tools or []:
            params = t.get("parameters") or {"type": "object", "properties": {}}
            out.append({
                "type": "function",
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": cls._sanitize_schema_lowercase(params),
            })
        return out

    @staticmethod
    def _build_interactions_input(
        messages: List[Dict[str, Any]],
        *,
        is_continuation: bool,
    ) -> Any:
        """
        Converts normalized internal `messages` into Gemini Interactions `input`:
        - For tool continuations (messages containing `role == "tool"`), emits
          `[{"type": "function_result", "name", "call_id", "result"}, ...]`.
        - For single-turn continuation (`is_continuation=True`, single user message),
          emits clean text string (Layer C + utterance) without re-sending history.
        - For fresh interactions (`is_continuation=False`) with multi-turn reconstructed
          history (Layer B fallback/recovery), formats valid steps-based `step_list`
          using `{"type": "user_input"|"model_output", "content": [{"type": "text", "text": ...}]}`.
        """
        msgs = list(messages or [])
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if is_continuation and tool_msgs:
            items: List[Dict[str, Any]] = []
            for tm in tool_msgs:
                raw_content = tm.get("content")
                result_str = raw_content if isinstance(raw_content, str) else json.dumps(raw_content, ensure_ascii=False)
                items.append({
                    "type": "function_result",
                    "name": str(tm.get("name") or "tool"),
                    "call_id": str(tm.get("tool_call_id") or ""),
                    "result": result_str,
                })
            return items

        non_tool = [m for m in msgs if m.get("role") in ("user", "assistant")]
        if len(non_tool) == 1 and non_tool[0].get("role") == "user":
            return str(non_tool[0].get("content") or "")

        steps: List[Dict[str, Any]] = []
        for m in non_tool:
            stype = "model_output" if m.get("role") == "assistant" else "user_input"
            txt = str(m.get("content") or "").strip()
            if not txt:
                continue
            if steps and steps[-1]["type"] == stype:
                prev_txt = steps[-1]["content"][0]["text"]
                steps[-1]["content"][0]["text"] = f"{prev_txt}\n\n{txt}"
            else:
                steps.append({
                    "type": stype,
                    "content": [{"type": "text", "text": txt}],
                })
        if len(steps) == 1 and steps[0]["type"] == "user_input":
            return steps[0]["content"][0]["text"]
        return steps

    @staticmethod
    def _parse_steps(data: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
        """Extracts natural text and native `function_call` steps from `steps` (or legacy `outputs`)."""
        steps = data.get("steps") or data.get("outputs") or []
        text_chunks: List[str] = []
        tool_calls: List[Dict[str, Any]] = []

        for idx, step in enumerate(steps):
            if not isinstance(step, dict):
                continue
            stype = step.get("type")
            if stype == "function_call":
                raw_args = step.get("arguments")
                arg_err = None
                if raw_args is None:
                    parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                elif isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception as je:
                        parsed_args = {}
                        arg_err = f"Invalid JSON args: {je}"
                else:
                    parsed_args = {}
                    arg_err = "Tool args must be an object"

                call_id = str(step.get("id") or step.get("call_id") or f"int_{idx}_{uuid.uuid4().hex[:8]}")
                tool_calls.append({
                    "id": call_id,
                    "name": str(step.get("name") or ""),
                    "arguments": parsed_args,
                    "raw_arguments": raw_args if isinstance(raw_args, str) else json.dumps(parsed_args, ensure_ascii=False),
                    "argument_error": arg_err,
                })
            elif stype == "model_output":
                for part in (step.get("content") or []):
                    if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                        text_chunks.append(str(part["text"]))
            elif stype == "text" and step.get("text"):
                text_chunks.append(str(step["text"]))

        return "".join(text_chunks).strip(), tool_calls

    @staticmethod
    def _is_expired_or_invalid_interaction_error(code: Optional[int], err_body: str, had_prev_id: bool) -> bool:
        if not had_prev_id:
            return False
        low = (err_body or "").lower()
        if code == 404 or "not_found" in low or "requested entity was not found" in low:
            return True
        if code == 400 and (
            "invalid_request" in low
            or "previous_interaction_id" in low
            or "invalid argument" in low
            or "expired" in low
        ):
            return True
        return False

    def delete_interaction(self, interaction_id: Optional[str], timeout: float = 5.0) -> bool:
        """Best-effort cleanup via `DELETE /v1beta/interactions/{id}`. Never raises."""
        iid = (interaction_id or "").strip()
        api_key = self._get_gemini_key()
        if not iid or not self._has_valid_key(api_key):
            return False
        try:
            req = urllib.request.Request(
                f"{self.INTERACTIONS_URL}/{iid}",
                headers={"x-goog-api-key": api_key, "User-Agent": self.DEFAULT_USER_AGENT},
                method="DELETE",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= getattr(resp, "status", 200) < 300
        except Exception as exc:
            logger.debug("Interactions cleanup notice for %s: %s", iid, self._sanitize_error(exc))
            return False

    def generate_with_tools(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        previous_interaction_id: Optional[str] = None,
        store: bool = True,
        timeout: Optional[float] = None,
        temperature: float = 0.1,
        max_tokens: int = 512,
        tool_choice: str = "auto",
        retry_transient: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes a single stateful/stateless turn or tool continuation against
        `POST /v1beta/interactions`. Never silently switches providers or adapters.
        """
        api_key = self._get_gemini_key()
        model = self._get_gemini_model()
        self.last_error = None
        if not self._has_valid_key(api_key):
            return {
                "ok": False,
                "content": "",
                "tool_calls": [],
                "finish_reason": "NO_API_KEY",
                "provider": None,
                "model": model,
                "adapter": "interactions",
                "provider_opaque": {},
                "interaction_expired_or_invalid": False,
                "error": "GEMINI_API_KEY not configured",
                "provider_errors": {"gemini_interactions": "GEMINI_API_KEY not configured"},
            }

        now = time.time()
        if now < self._rate_limited_until:
            return {
                "ok": False,
                "content": "",
                "tool_calls": [],
                "finish_reason": "BACKED_OFF",
                "provider": None,
                "model": model,
                "adapter": "interactions",
                "provider_opaque": {},
                "interaction_expired_or_invalid": False,
                "error": "Gemini Interactions adapter backed off",
                "provider_errors": {"gemini_interactions": "backed_off"},
            }

        eff_timeout = self._resolve_timeout(timeout)
        t_prep0 = time.perf_counter()
        prev_id = (previous_interaction_id or "").strip() or None
        is_cont = bool(prev_id)

        payload: Dict[str, Any] = {
            "model": model,
            "input": self._build_interactions_input(messages, is_continuation=is_cont),
            "generation_config": {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        }
        if not store:
            payload["store"] = False
        if prev_id:
            payload["previous_interaction_id"] = prev_id
        if system_prompt:
            payload["system_instruction"] = system_prompt
        if tools and tool_choice.lower() != "none":
            int_tools = self._build_interactions_tools(tools)
            if int_tools:
                payload["tools"] = int_tools

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        sys_instr_bytes = len(system_prompt.encode("utf-8")) if system_prompt else 0
        tool_schema_bytes = len(json.dumps(payload["tools"], ensure_ascii=False).encode("utf-8")) if "tools" in payload else 0
        input_bytes = len(json.dumps(payload["input"], ensure_ascii=False).encode("utf-8"))
        layer_a_hash = hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()[:12] if system_prompt else ""
        payload_bytes = len(body_bytes)
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        prompt_chars = len(system_prompt or "") + sum(len(str(m.get("content") or "")) for m in (messages or []))
        perf_rec = get_current_perf_record()

        attempts = 2 if retry_transient else 1
        last_err = ""
        expired_or_invalid = False

        for attempt in range(attempts):
            t_call0 = time.perf_counter()
            try:
                req = urllib.request.Request(
                    self.INTERACTIONS_URL,
                    data=body_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": api_key,
                        "User-Agent": self.DEFAULT_USER_AGENT,
                    },
                    method="POST",
                )
                with perf_span(
                    "llm",
                    f"gemini_interactions:{model}",
                    meta={
                        "adapter": "interactions",
                        "provider": "gemini",
                        "model": model,
                        "attempt": attempt + 1,
                        "payload_bytes": payload_bytes,
                        "system_instruction_bytes": sys_instr_bytes,
                        "tool_schema_bytes": tool_schema_bytes,
                        "contents_bytes": input_bytes,
                        "layer_a_hash": layer_a_hash,
                        "has_previous_interaction_id": bool(prev_id),
                    },
                ) as span_meta:
                    with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                        raw_bytes = resp.read()
                    http_ms = (time.perf_counter() - t_call0) * 1000.0
                    data = json.loads(raw_bytes.decode("utf-8"))

                    interaction_id = data.get("id")
                    status = str(data.get("status") or "")
                    resolved_model = str(data.get("model") or model)
                    usage = data.get("usage") or {}
                    p_tok = int(usage.get("total_input_tokens") or 0)
                    c_tok = int(usage.get("total_cached_tokens") or 0)
                    o_tok = int(usage.get("total_output_tokens") or 0)
                    t_tok = int(usage.get("total_tokens") or (p_tok + o_tok))

                    text, tool_calls = self._parse_steps(data)
                    if tool_choice.lower() == "none" and tool_calls:
                        tool_calls = []

                    total_call_ms = (prep_ms if attempt == 0 else 0.0) + http_ms
                    if span_meta is not None:
                        span_meta.update({
                            "ok": True,
                            "finish_reason": status or "STOP",
                            "http_ms": round(http_ms, 3),
                            "prep_ms": round(prep_ms, 3),
                            "prompt_tokens": p_tok,
                            "cached_tokens": c_tok,
                            "output_tokens": o_tok,
                            "total_tokens": t_tok,
                            "tool_count": len(tool_calls),
                            "response_bytes": len(raw_bytes),
                            "interaction_api_id": interaction_id,
                            "previous_interaction_id": prev_id,
                        })
                    if perf_rec:
                        perf_rec.record_llm_call({
                            "adapter": "interactions",
                            "provider": "gemini",
                            "model": resolved_model,
                            "attempt": attempt + 1,
                            "prep_ms": round(prep_ms, 3),
                            "http_ms": round(http_ms, 3),
                            "duration_ms": round(total_call_ms, 3),
                            "prompt_tokens": p_tok,
                            "cached_tokens": c_tok,
                            "output_tokens": o_tok,
                            "total_tokens": t_tok,
                            "initial_input_tokens": int(usage.get("initial_input_tokens") or 0),
                            "prompt_chars": prompt_chars,
                            "payload_bytes": payload_bytes,
                            "system_instruction_bytes": sys_instr_bytes,
                            "tool_schema_bytes": tool_schema_bytes,
                            "contents_bytes": input_bytes,
                            "layer_a_hash": layer_a_hash,
                            "response_bytes": len(raw_bytes),
                            "tool_count": len(tool_calls),
                            "interaction_api_id": interaction_id,
                            "previous_interaction_id": prev_id,
                            "ok": True,
                            "finish_reason": status or "completed",
                        })

                    return {
                        "ok": True,
                        "content": text,
                        "tool_calls": tool_calls,
                        "finish_reason": status or "STOP",
                        "provider": "gemini",
                        "model": resolved_model,
                        "adapter": "interactions",
                        "provider_opaque": {
                            "interaction_id": interaction_id,
                            "previous_interaction_id": prev_id,
                            "interaction_status": status,
                            "steps": data.get("steps") or [],
                        },
                        "usage": {
                            "prompt_tokens": p_tok,
                            "cached_tokens": c_tok,
                            "output_tokens": o_tok,
                            "total_tokens": t_tok,
                            "initial_input_tokens": int(usage.get("initial_input_tokens") or 0),
                        },
                        "interaction_expired_or_invalid": False,
                        "error": None,
                    }

            except urllib.error.HTTPError as he:
                http_ms = (time.perf_counter() - t_call0) * 1000.0
                err_body = ""
                try:
                    err_body = he.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                last_err = self._sanitize_error(f"HTTP Error {he.code}: {he.reason} {err_body[:240]}".strip())
                self.last_error = last_err
                expired_or_invalid = self._is_expired_or_invalid_interaction_error(he.code, err_body, bool(prev_id))
                should_retry = False
                if he.code == 429:
                    self._rate_limited_until = time.time() + 60.0
                elif he.code in (500, 502, 503, 504) and attempt + 1 < attempts:
                    time.sleep(0.15)
                    should_retry = True
                if perf_rec:
                    perf_rec.record_llm_call({
                        "adapter": "interactions",
                        "provider": "gemini",
                        "model": model,
                        "attempt": attempt + 1,
                        "prep_ms": round(prep_ms, 3),
                        "http_ms": round(http_ms, 3),
                        "duration_ms": round(http_ms, 3),
                        "prompt_chars": prompt_chars,
                        "payload_bytes": payload_bytes,
                        "system_instruction_bytes": sys_instr_bytes,
                        "tool_schema_bytes": tool_schema_bytes,
                        "contents_bytes": input_bytes,
                        "layer_a_hash": layer_a_hash,
                        "tool_count": 0,
                        "interaction_api_id": None,
                        "previous_interaction_id": prev_id,
                        "interaction_expired_or_invalid": expired_or_invalid,
                        "ok": False,
                        "finish_reason": f"HTTP_{he.code}",
                        "will_retry": should_retry,
                    })
                if not should_retry:
                    break
            except Exception as exc:
                http_ms = (time.perf_counter() - t_call0) * 1000.0
                last_err = self._sanitize_error(f"{type(exc).__name__}: {exc}")
                self.last_error = last_err
                should_retry = (
                    attempt + 1 < attempts
                    and ("remotedisconnected" in last_err.lower() or "timed out" in last_err.lower())
                )
                if perf_rec:
                    perf_rec.record_llm_call({
                        "adapter": "interactions",
                        "provider": "gemini",
                        "model": model,
                        "attempt": attempt + 1,
                        "prep_ms": round(prep_ms, 3),
                        "duration_ms": round(http_ms, 3),
                        "prompt_chars": prompt_chars,
                        "payload_bytes": payload_bytes,
                        "system_instruction_bytes": sys_instr_bytes,
                        "tool_schema_bytes": tool_schema_bytes,
                        "contents_bytes": input_bytes,
                        "layer_a_hash": layer_a_hash,
                        "tool_count": 0,
                        "previous_interaction_id": prev_id,
                        "ok": False,
                        "finish_reason": "ERROR",
                        "will_retry": should_retry,
                    })
                if not should_retry:
                    break

        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "finish_reason": "EXPIRED_INTERACTION" if expired_or_invalid else "ERROR",
            "provider": None,
            "model": model,
            "adapter": "interactions",
            "provider_opaque": {"previous_interaction_id": prev_id},
            "interaction_expired_or_invalid": expired_or_invalid,
            "error": last_err or "Gemini Interactions API call failed",
            "provider_errors": {"gemini_interactions": last_err or "failed"},
        }
