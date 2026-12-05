"""
Shared LLM Provider Adapter for TheAtom Prasadam (LM Studio, Gemini, Groq).
Centralizes HTTP transport, structured JSON generation support, timeouts,
rate-limit/auth backoff protections, and transient error handling.
"""

import os
import re
import time
import uuid
import json
import socket
import hashlib
import logging
import threading
import urllib.request
import urllib.error
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger("prasadam.model_adapter")

from perf_instrumentation import get_current_perf_record, perf_span

_ORIG_URLLIB_OPEN = urllib.request.urlopen


class _RequestsStreamAdapter:
    """Adapts a streaming `requests.Response` to `urllib` `.headers`/`.read()`/`.readline()`."""

    def __init__(self, resp: requests.Response):
        self._resp = resp
        self.headers = resp.headers
        self._lines_iter = resp.iter_lines(decode_unicode=False)

    def read(self) -> bytes:
        return self._resp.content

    def readline(self) -> bytes:
        try:
            line = next(self._lines_iter)
            return (line + b"\n") if line is not None else b""
        except StopIteration:
            return b""

    def __enter__(self) -> "_RequestsStreamAdapter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._resp.close()
        except Exception:
            pass


class ModelAdapter:
    """
    Lightweight, dependency-free HTTP LLM adapter.
    Supports local LM Studio (OpenAI-compatible), Google Gemini REST API,
    and Groq REST API with configurable primary/fallback routing,
    shared rate-limit/connection backoff protections, structured JSON support,
    and provider-neutral native tool/function calling.
    """

    DEFAULT_USER_AGENT = "TheAtom-Prasadam-Kiosk/1.0"
    DEFAULT_GEMINI_MODEL = "gemini-flash-lite-latest"
    DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
    DEFAULT_LM_STUDIO_BASE_URL = "http://127.0.0.1:1234/v1"
    DEFAULT_LM_STUDIO_MODEL = "qwen3.5-4b"
    DEFAULT_LM_STUDIO_TIMEOUT = 30.0
    DEFAULT_LLAMA_SERVER_BASE_URL = "http://127.0.0.1:11234/v1"
    DEFAULT_LLAMA_SERVER_MODEL = "qwen3.5-4b"
    DEFAULT_LLM_PROVIDER = "lm_studio"
    DEFAULT_FALLBACK_PROVIDER = "gemini"
    SUPPORTED_PROVIDERS = ("lm_studio", "llama_server", "gemini", "groq")
    GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self):
        self.gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        self.gemini_model = (os.getenv("GEMINI_MODEL") or self.DEFAULT_GEMINI_MODEL).strip()
        self.groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
        self.groq_model = (os.getenv("GROQ_MODEL") or self.DEFAULT_GROQ_MODEL).strip()
        self.lm_studio_base_url = (
            os.getenv("LM_STUDIO_BASE_URL") or self.DEFAULT_LM_STUDIO_BASE_URL
        ).strip().rstrip("/")
        self.lm_studio_model = (
            os.getenv("LM_STUDIO_MODEL") or self.DEFAULT_LM_STUDIO_MODEL
        ).strip()
        self.lm_studio_api_key = (os.getenv("LM_STUDIO_API_KEY") or "").strip()
        self.llama_server_base_url = (
            os.getenv("LLAMA_SERVER_BASE_URL") or self.DEFAULT_LLAMA_SERVER_BASE_URL
        ).strip().rstrip("/")
        self.llama_server_model = (
            os.getenv("LLAMA_SERVER_MODEL") or self.DEFAULT_LLAMA_SERVER_MODEL
        ).strip()

        self.llm_provider = self._normalize_provider(
            os.getenv("LLM_PROVIDER"), self.DEFAULT_LLM_PROVIDER
        )
        self.llm_fallback_provider = self._normalize_provider(
            os.getenv("LLM_FALLBACK_PROVIDER"), self.DEFAULT_FALLBACK_PROVIDER
        )
        self.llm_fallback_enabled = self._parse_bool(
            os.getenv("LLM_FALLBACK_ENABLED"), default=False
        )

        self._gemini_rate_limited_until = 0.0
        self._groq_failed_until = 0.0
        self._lm_studio_failed_until = 0.0
        self._llama_server_failed_until = 0.0
        self._http_local = threading.local()
        self.last_provider_used: Optional[str] = None
        self.last_error: Optional[str] = None

    def _get_http_session(self) -> requests.Session:
        sess = getattr(self._http_local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._http_local.session = sess
        return sess

        chain = self._resolve_provider_chain()
        self.provider = next((p for p in chain if self._is_provider_configured(p)), None)

        logger.info(
            "ModelAdapter initialized (primary=%s, fallback=%s, fallback_enabled=%s, active=%s)",
            self._get_primary_provider(),
            self._get_fallback_provider(),
            self._is_fallback_enabled(),
            self.provider,
        )

    @staticmethod
    def _parse_bool(val: Optional[str], default: bool = False) -> bool:
        if val is None or not val.strip():
            return default
        return val.strip().lower() in ("1", "true", "yes", "on")

    @classmethod
    def _normalize_provider(cls, val: Optional[str], default: str) -> str:
        norm = (val or "").strip().lower()
        if norm in cls.SUPPORTED_PROVIDERS:
            return norm
        if norm:
            logger.warning("Unknown LLM provider '%s'; defaulting to '%s'.", norm, default)
        return default

    @staticmethod
    def _has_valid_key(key: Optional[str]) -> bool:
        k = (key or "").strip()
        return bool(
            k
            and not k.startswith("your_")
            and k.lower() not in ("placeholder", "none", "null", "changeme", "<your_api_key>")
        )

    @staticmethod
    def _sanitize_error(err: Any) -> str:
        msg = re.sub(r'key=[^&\s"\']+', 'key=REDACTED', str(err or ""))
        msg = re.sub(r'(?i)(bearer\s+)[A-Za-z0-9._\-~+/=]+', r'\1REDACTED', msg)
        return msg

    def _get_gemini_key(self) -> str:
        return (os.getenv("GEMINI_API_KEY") or self.gemini_key or "").strip()

    def _get_gemini_model(self) -> str:
        return (os.getenv("GEMINI_MODEL") or self.gemini_model or self.DEFAULT_GEMINI_MODEL).strip()

    def _get_groq_key(self) -> str:
        return (os.getenv("GROQ_API_KEY") or self.groq_key or "").strip()

    def _get_groq_model(self) -> str:
        return (os.getenv("GROQ_MODEL") or self.groq_model or self.DEFAULT_GROQ_MODEL).strip()

    def _get_lm_studio_base_url(self) -> str:
        raw = os.getenv("LM_STUDIO_BASE_URL") or self.lm_studio_base_url or self.DEFAULT_LM_STUDIO_BASE_URL
        return raw.strip().rstrip("/")

    def _get_lm_studio_model(self) -> str:
        return (os.getenv("LM_STUDIO_MODEL") or self.lm_studio_model or self.DEFAULT_LM_STUDIO_MODEL).strip()

    def _get_lm_studio_api_key(self) -> str:
        return (os.getenv("LM_STUDIO_API_KEY") or self.lm_studio_api_key or "").strip()

    def _get_llama_server_base_url(self) -> str:
        raw = os.getenv("LLAMA_SERVER_BASE_URL") or getattr(self, "llama_server_base_url", self.DEFAULT_LLAMA_SERVER_BASE_URL)
        return raw.strip().rstrip("/")

    def _get_llama_server_model(self) -> str:
        return (os.getenv("LLAMA_SERVER_MODEL") or getattr(self, "llama_server_model", self.DEFAULT_LLAMA_SERVER_MODEL)).strip()

    def _should_stream_openai_compat(self) -> bool:
        raw = os.getenv("LM_STUDIO_STREAM")
        if raw is None or not raw.strip():
            return True
        return raw.strip().lower() in ("1", "true", "yes", "on")

    def _get_lm_studio_reasoning_effort(self) -> Optional[str]:
        raw = os.getenv("LM_STUDIO_REASONING_EFFORT")
        val = "none" if raw is None else raw.strip().lower()
        if val in ("", "unset", "inherit", "default"):
            return None
        if val in ("none", "minimal", "low", "medium", "high", "xhigh"):
            return val
        return "none"

    def _resolve_lm_studio_max_tokens(self, max_tokens: int) -> int:
        raw = (os.getenv("LM_STUDIO_MAX_TOKENS") or "").strip()
        if raw:
            try:
                parsed = int(raw)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass
        return max_tokens

    def _get_primary_provider(self) -> str:
        raw = os.getenv("LLM_PROVIDER")
        if raw is None or not raw.strip():
            return self._normalize_provider(self.llm_provider, self.DEFAULT_LLM_PROVIDER)
        return self._normalize_provider(raw, self.DEFAULT_LLM_PROVIDER)

    def _get_fallback_provider(self) -> str:
        raw = os.getenv("LLM_FALLBACK_PROVIDER")
        if raw is None or not raw.strip():
            return self._normalize_provider(self.llm_fallback_provider, self.DEFAULT_FALLBACK_PROVIDER)
        return self._normalize_provider(raw, self.DEFAULT_FALLBACK_PROVIDER)

    def _is_fallback_enabled(self) -> bool:
        raw = os.getenv("LLM_FALLBACK_ENABLED")
        if raw is None or not raw.strip():
            return bool(self.llm_fallback_enabled)
        return raw.strip().lower() in ("1", "true", "yes", "on")

    def _resolve_provider_chain(self) -> List[str]:
        """Returns the ordered list of allowed providers for the current configuration."""
        primary = self._get_primary_provider()
        chain = [primary]
        if self._is_fallback_enabled():
            fallback = self._get_fallback_provider()
            if fallback and fallback != primary:
                chain.append(fallback)
        return chain

    def _is_provider_configured(self, provider: str) -> bool:
        if provider == "lm_studio":
            return bool(self._get_lm_studio_base_url() and self._get_lm_studio_model())
        if provider == "llama_server":
            return bool(self._get_llama_server_base_url() and self._get_llama_server_model())
        if provider == "gemini":
            return self._has_valid_key(self._get_gemini_key())
        if provider == "groq":
            return self._has_valid_key(self._get_groq_key())
        return False

    def _is_provider_backed_off(self, provider: str, now: Optional[float] = None) -> bool:
        ts = time.time() if now is None else now
        if provider == "lm_studio":
            return ts < self._lm_studio_failed_until
        if provider == "llama_server":
            return ts < self._llama_server_failed_until
        if provider == "gemini":
            return ts < self._gemini_rate_limited_until
        if provider == "groq":
            return ts < self._groq_failed_until
        return False

    @property
    def is_available(self) -> bool:
        return any(self._is_provider_configured(p) for p in self._resolve_provider_chain())

    def _resolve_gemini_timeout(self, timeout: Optional[float]) -> float:
        if timeout is not None:
            return float(timeout)
        try:
            raw = float(os.getenv("GEMINI_TIMEOUT", "4.0"))
            return min(raw, 8.0) if raw > 0 else 4.0
        except (TypeError, ValueError):
            return 4.0

    def _resolve_groq_timeout(self, timeout: Optional[float], default: float = 6.0) -> float:
        if timeout is not None:
            return float(timeout)
        try:
            raw = float(os.getenv("GROQ_TIMEOUT", str(default)))
            return min(raw, 12.0) if raw > 0 else default
        except (TypeError, ValueError):
            return default

    def _resolve_lm_studio_timeout(self, timeout: Optional[float]) -> float:
        if timeout is not None:
            return float(timeout)
        try:
            raw = float(os.getenv("LM_STUDIO_TIMEOUT", str(self.DEFAULT_LM_STUDIO_TIMEOUT)))
            return min(raw, 120.0) if raw > 0 else self.DEFAULT_LM_STUDIO_TIMEOUT
        except (TypeError, ValueError):
            return self.DEFAULT_LM_STUDIO_TIMEOUT

    def _handle_gemini_error(
        self,
        exc: Exception,
        *,
        attempt: int,
        attempts: int,
        gen_config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Normalizes Gemini errors and applies shared backoff protections.
        Returns (should_retry, sanitized_error)."""
        if isinstance(exc, urllib.error.HTTPError):
            err_str = self._sanitize_error(f"HTTP Error {exc.code}: {exc.reason}")
            self.last_error = err_str
            if exc.code == 400 and gen_config is not None and "responseSchema" in gen_config:
                logger.warning("Gemini rejected responseSchema (HTTP 400); retrying with responseMimeType=application/json.")
                gen_config.pop("responseSchema", None)
                return True, err_str
            if exc.code in (401, 403, 404):
                self._gemini_rate_limited_until = time.time() + 300.0
                logger.warning("Gemini auth/model error (%s). Backing off for 300s.", exc.code)
                return False, err_str
            if exc.code == 429:
                self._gemini_rate_limited_until = time.time() + 60.0
                logger.warning("Gemini 429 rate limit encountered. Backing off for 60s.")
                return False, err_str
            if exc.code == 503:
                if attempt + 1 < attempts:
                    logger.warning("Gemini 503 transient unavailability; retrying once.")
                    time.sleep(0.15)
                    return True, err_str
                self._gemini_rate_limited_until = time.time() + 60.0
                logger.warning("Gemini 503 unavailable. Backing off for 60s.")
                return False, err_str
            logger.warning("Gemini API HTTP error: %s", err_str)
            return False, err_str

        err_str = self._sanitize_error(exc)
        self.last_error = err_str
        if "429" in err_str:
            self._gemini_rate_limited_until = time.time() + 60.0
            logger.warning("Gemini 429 rate limit encountered. Backing off for 60s.")
            return False, err_str
        if "503" in err_str:
            if attempt + 1 < attempts:
                time.sleep(0.15)
                return True, err_str
            self._gemini_rate_limited_until = time.time() + 60.0
            logger.warning("Gemini 503 unavailable. Backing off for 60s.")
            return False, err_str
        if attempt + 1 < attempts and ("RemoteDisconnected" in err_str or "timed out" in err_str.lower()):
            logger.warning("Gemini transient issue (%s); retrying once.", err_str)
            return True, err_str
        logger.warning("Gemini API call failed: %s", err_str)
        return False, err_str

    def _handle_groq_error(
        self,
        exc: Exception,
        model: str,
        *,
        attempt: int = 0,
        attempts: int = 1,
    ) -> Tuple[bool, str]:
        """Normalizes Groq errors and applies shared backoff protections."""
        if isinstance(exc, urllib.error.HTTPError):
            err_str = self._sanitize_error(f"HTTP Error {exc.code}: {exc.reason}")
            self.last_error = err_str
            if exc.code in (401, 403):
                self._groq_failed_until = time.time() + 300.0
                logger.warning("Groq authentication failure (%s). Backing off for 300s.", exc.code)
                return False, err_str
            if exc.code in (429, 503):
                if attempt + 1 < attempts:
                    delay = 0.15
                    if exc.code == 429:
                        try:
                            ra = float(exc.headers.get("Retry-After", "1.5") if exc.headers else "1.5")
                            delay = min(max(ra, 0.5), 2.5)
                        except (TypeError, ValueError):
                            delay = 1.5
                    logger.warning("Groq %s transient limit; retrying once in %.2fs.", exc.code, delay)
                    time.sleep(delay)
                    return True, err_str
                self._groq_failed_until = time.time() + 60.0
                logger.warning("Groq transient/rate-limit (%s). Backing off for 60s.", exc.code)
                return False, err_str
            if exc.code == 404:
                self._groq_failed_until = time.time() + 300.0
                logger.warning("Groq model '%s' unavailable (404). Backing off for 300s.", model)
                return False, err_str
            logger.warning("Groq API HTTP error: %s", err_str)
            return False, err_str

        err_str = self._sanitize_error(exc)
        self.last_error = err_str
        if "403" in err_str or "401" in err_str:
            self._groq_failed_until = time.time() + 300.0
            logger.warning("Groq authentication failure (401/403). Backing off for 300s.")
        else:
            if attempt + 1 < attempts and ("RemoteDisconnected" in err_str or "timed out" in err_str.lower()):
                return True, err_str
            logger.warning("Groq API call failed: %s", err_str)
        return False, err_str

    @staticmethod
    def _extract_http_error_detail(exc: urllib.error.HTTPError) -> str:
        """Safely extracts a short single-line detail from an HTTPError without exposing secrets."""
        detail = str(getattr(exc, "reason", "") or "")
        try:
            if getattr(exc, "fp", None) is not None:
                raw = exc.read(512)
                if raw:
                    decoded = raw.decode("utf-8", errors="replace").strip()
                    try:
                        parsed = json.loads(decoded)
                        if isinstance(parsed, dict):
                            err_obj = parsed.get("error")
                            if isinstance(err_obj, dict) and err_obj.get("message"):
                                detail = str(err_obj["message"])
                            elif isinstance(err_obj, str) and err_obj:
                                detail = err_obj
                            elif parsed.get("message"):
                                detail = str(parsed["message"])
                    except Exception:
                        if decoded:
                            detail = decoded
        except Exception:
            pass
        detail = " ".join(detail.split())
        if len(detail) > 180:
            detail = detail[:177] + "..."
        return detail or "Error"

    def _handle_lm_studio_error(
        self,
        exc: Exception,
        model: str,
        *,
        attempt: int = 0,
        attempts: int = 1,
        payload: Optional[Dict[str, Any]] = None,
        provider_name: str = "lm_studio",
    ) -> Tuple[bool, str]:
        """Normalizes LM Studio / llama-server local HTTP errors with short recovery backoff (10-15s).
        Returns (should_retry, sanitized_error)."""
        label = "llama-server" if provider_name == "llama_server" else "LM Studio"

        def _set_backoff(secs: float) -> None:
            until = time.time() + secs
            if provider_name == "llama_server":
                self._llama_server_failed_until = until
            else:
                self._lm_studio_failed_until = until

        if isinstance(exc, urllib.error.HTTPError):
            detail = self._extract_http_error_detail(exc)
            err_str = self._sanitize_error(f"{label} HTTP {exc.code}: {detail}")
            self.last_error = err_str
            if exc.code == 400:
                if payload is not None and "response_format" in payload and attempt + 1 < attempts:
                    logger.warning("%s rejected response_format (HTTP 400); retrying without response_format.", label)
                    payload.pop("response_format", None)
                    return True, err_str
                logger.warning("%s request error (HTTP 400): %s", label, err_str)
                return False, err_str
            if exc.code in (401, 403):
                _set_backoff(15.0)
                logger.warning("%s auth error (%s). Backing off for 15s.", label, exc.code)
                return False, err_str
            if exc.code == 404:
                _set_backoff(12.0)
                logger.warning("%s model '%s' not loaded or endpoint missing (404). Backing off for 12s.", label, model)
                return False, err_str
            if exc.code == 429 or exc.code >= 500:
                if attempt + 1 < attempts:
                    logger.warning("%s HTTP %s transient error; retrying once.", label, exc.code)
                    time.sleep(0.15)
                    return True, err_str
                _set_backoff(12.0)
                logger.warning("%s HTTP %s error. Backing off for 12s.", label, exc.code)
                return False, err_str
            logger.warning("%s API HTTP error: %s", label, err_str)
            return False, err_str

        if isinstance(exc, urllib.error.URLError):
            reason = exc.reason
            reason_str = self._sanitize_error(reason)
            reason_lower = reason_str.lower()
            if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in reason_lower:
                err_str = f"{label} request timed out"
                self.last_error = err_str
                _set_backoff(15.0)
                logger.warning("%s. Backing off for 15s.", err_str)
                return False, err_str
            if (
                isinstance(reason, ConnectionRefusedError)
                or "connection refused" in reason_lower
                or getattr(reason, "errno", None) in (61, 111)
            ):
                err_str = f"{label} connection refused"
                self.last_error = err_str
                _set_backoff(12.0)
                logger.warning("%s. Backing off for 12s.", err_str)
                return False, err_str
            if (
                isinstance(reason, ConnectionResetError)
                or "connection reset" in reason_lower
                or "remotedisconnected" in reason_lower
            ):
                err_str = f"{label} connection reset: {reason_str}" if reason_str else f"{label} connection reset"
                self.last_error = err_str
                if attempt + 1 < attempts:
                    logger.warning("%s connection reset; retrying once.", label)
                    return True, err_str
                _set_backoff(10.0)
                logger.warning("%s. Backing off for 10s.", err_str)
                return False, err_str
            err_str = f"{label} connection error: {reason_str}" if reason_str else f"{label} connection error"
            self.last_error = err_str
            _set_backoff(12.0)
            logger.warning("%s. Backing off for 12s.", err_str)
            return False, err_str

        raw_msg = self._sanitize_error(exc)
        raw_lower = raw_msg.lower()
        if isinstance(exc, (TimeoutError, socket.timeout)) or "timed out" in raw_lower:
            err_str = "LM Studio request timed out"
            self.last_error = err_str
            self._lm_studio_failed_until = time.time() + 15.0
            logger.warning("%s. Backing off for 15s.", err_str)
            return False, err_str
        if isinstance(exc, ConnectionRefusedError) or "connection refused" in raw_lower:
            err_str = "LM Studio connection refused"
            self.last_error = err_str
            self._lm_studio_failed_until = time.time() + 12.0
            logger.warning("%s. Backing off for 12s.", err_str)
            return False, err_str
        if (
            isinstance(exc, ConnectionResetError)
            or "remotedisconnected" in type(exc).__name__.lower()
            or "remotedisconnected" in raw_lower
            or "connection reset" in raw_lower
        ):
            err_str = self._sanitize_error(f"LM Studio connection reset: {raw_msg or type(exc).__name__}")
            self.last_error = err_str
            if attempt + 1 < attempts:
                logger.warning("LM Studio connection reset; retrying once.")
                return True, err_str
            self._lm_studio_failed_until = time.time() + 10.0
            logger.warning("%s. Backing off for 10s.", err_str)
            return False, err_str

        if "stream error:" in raw_lower or isinstance(exc, requests.RequestException):
            err_str = self._sanitize_error(f"{label} error: {raw_msg}")
            self.last_error = err_str
            if attempt + 1 < attempts and "tool_call_parse_error" in raw_lower:
                logger.warning("%s tool_call_parse_error; retrying once.", label)
                return True, err_str
            logger.warning("%s request failed: %s", label, err_str)
            return False, err_str

        err_str = self._sanitize_error(f"LM Studio error ({type(exc).__name__}): {raw_msg}")
        self.last_error = err_str
        logger.warning("LM Studio API call failed: %s", err_str)
        return False, err_str

    # ------------------------------------------------------------------
    # Schema & Message Normalization for Native Tool Calling
    # ------------------------------------------------------------------

    @classmethod
    def _sanitize_gemini_schema(cls, schema: Any, defs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Converts standard JSON Schema / Pydantic v2 schema to Gemini functionDeclarations schema."""
        if not isinstance(schema, dict):
            return {"type": "OBJECT"}
        root_defs = defs or schema.get("$defs") or schema.get("definitions") or {}

        if "$ref" in schema and isinstance(schema["$ref"], str):
            ref_name = schema["$ref"].rsplit("/", 1)[-1]
            if ref_name in root_defs:
                return cls._sanitize_gemini_schema(root_defs[ref_name], root_defs)

        if "anyOf" in schema and isinstance(schema["anyOf"], list):
            non_null = [s for s in schema["anyOf"] if isinstance(s, dict) and s.get("type") != "null"]
            chosen = cls._sanitize_gemini_schema(non_null[0], root_defs) if non_null else {"type": "STRING"}
            if any(isinstance(s, dict) and s.get("type") == "null" for s in schema["anyOf"]):
                chosen["nullable"] = True
            if "description" in schema and "description" not in chosen:
                chosen["description"] = schema["description"]
            return chosen

        out: Dict[str, Any] = {}
        type_map = {
            "object": "OBJECT",
            "string": "STRING",
            "integer": "INTEGER",
            "number": "NUMBER",
            "boolean": "BOOLEAN",
            "array": "ARRAY",
        }
        raw_type = schema.get("type")
        if isinstance(raw_type, str):
            out["type"] = type_map.get(raw_type.lower(), raw_type.upper())
        elif "properties" in schema:
            out["type"] = "OBJECT"

        for k in ("description", "enum", "required", "nullable"):
            if k in schema and schema[k] is not None:
                if k == "enum":
                    out["enum"] = [str(v) for v in schema["enum"]]
                else:
                    out[k] = schema[k]

        if "properties" in schema and isinstance(schema["properties"], dict):
            out["properties"] = {
                pname: cls._sanitize_gemini_schema(pschema, root_defs)
                for pname, pschema in schema["properties"].items()
            }
        if "items" in schema and isinstance(schema["items"], dict):
            out["items"] = cls._sanitize_gemini_schema(schema["items"], root_defs)
        return out

    @classmethod
    def _build_gemini_tool_declarations(cls, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        decls = []
        for t in tools or []:
            params = t.get("parameters") or {"type": "object", "properties": {}}
            decls.append({
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": cls._sanitize_gemini_schema(params),
            })
        return [{"functionDeclarations": decls}] if decls else []

    @staticmethod
    def _build_openai_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Formats canonical tool declarations into OpenAI-compatible function tools."""
        out = []
        for t in tools or []:
            out.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                },
            })
        return out

    @classmethod
    def _build_groq_tools(cls, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Backward-compatible alias for _build_openai_tools."""
        return cls._build_openai_tools(tools)

    @staticmethod
    def _build_gemini_contents(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        contents: List[Dict[str, Any]] = []
        pending_tool_parts: List[Dict[str, Any]] = []

        def _append_user_part(part: Dict[str, Any]) -> None:
            if contents and contents[-1].get("role") == "user":
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})

        def _flush_tools():
            nonlocal pending_tool_parts
            if pending_tool_parts:
                if contents and contents[-1].get("role") == "user":
                    contents[-1]["parts"].extend(pending_tool_parts)
                else:
                    contents.append({"role": "user", "parts": list(pending_tool_parts)})
                pending_tool_parts = []

        for msg in messages or []:
            role = msg.get("role")
            if role == "tool":
                raw_content = msg.get("content")
                if isinstance(raw_content, str):
                    try:
                        parsed = json.loads(raw_content)
                    except Exception:
                        parsed = {"result": raw_content}
                else:
                    parsed = raw_content
                resp_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
                fn_resp: Dict[str, Any] = {
                    "name": msg.get("name") or "tool",
                    "response": resp_obj,
                }
                if msg.get("tool_call_id"):
                    fn_resp["id"] = msg["tool_call_id"]
                pending_tool_parts.append({"functionResponse": fn_resp})
                continue

            _flush_tools()
            if role == "user":
                text = str(msg.get("content") or "")
                if text:
                    _append_user_part({"text": text})
            elif role == "assistant":
                opaque = msg.get("provider_opaque") or {}
                gem_parts = opaque.get("gemini_parts")
                if isinstance(gem_parts, list) and gem_parts:
                    contents.append({"role": "model", "parts": gem_parts})
                else:
                    parts: List[Dict[str, Any]] = []
                    if msg.get("content"):
                        parts.append({"text": str(msg["content"])})
                    for tc in msg.get("tool_calls") or []:
                        fc: Dict[str, Any] = {
                            "name": tc["name"],
                            "args": tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {},
                        }
                        if tc.get("id"):
                            fc["id"] = tc["id"]
                        parts.append({"functionCall": fc})
                    if parts:
                        contents.append({"role": "model", "parts": parts})

        _flush_tools()
        return contents

    @staticmethod
    def _build_openai_messages(system_prompt: str, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Formats conversation turns into OpenAI-compatible chat messages."""
        out: List[Dict[str, Any]] = []
        if system_prompt:
            out.append({"role": "system", "content": system_prompt})
        for msg in messages or []:
            role = msg.get("role")
            if role == "user":
                out.append({"role": "user", "content": str(msg.get("content") or "")})
            elif role == "assistant":
                tcs = msg.get("tool_calls") or []
                entry: Dict[str, Any] = {"role": "assistant"}
                if tcs:
                    entry["content"] = msg.get("content") or None
                    entry["tool_calls"] = [
                        {
                            "id": tc.get("id") or f"call_{idx}",
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(
                                    tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {},
                                    ensure_ascii=False,
                                ),
                            },
                        }
                        for idx, tc in enumerate(tcs)
                    ]
                else:
                    entry["content"] = str(msg.get("content") or "")
                out.append(entry)
            elif role == "tool":
                raw_content = msg.get("content")
                content_str = raw_content if isinstance(raw_content, str) else json.dumps(raw_content, ensure_ascii=False)
                out.append({
                    "role": "tool",
                    "tool_call_id": str(msg.get("tool_call_id") or ""),
                    "content": content_str,
                })
        return out

    @classmethod
    def _build_groq_messages(cls, system_prompt: str, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Backward-compatible alias for _build_openai_messages."""
        return cls._build_openai_messages(system_prompt, messages)

    def _get_openai_compat_config(
        self,
        provider_name: str,
        timeout: Optional[float],
        default_groq_timeout: float = 6.0,
    ) -> Tuple[str, Dict[str, str], str, float]:
        """Resolves endpoint URL, headers, model, and effective timeout for OpenAI-compatible providers."""
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "User-Agent": self.DEFAULT_USER_AGENT,
        }
        if provider_name == "lm_studio":
            url = f"{self._get_lm_studio_base_url()}/chat/completions"
            api_key = self._get_lm_studio_api_key()
            if self._has_valid_key(api_key):
                headers["Authorization"] = f"Bearer {api_key}"
            model = self._get_lm_studio_model()
            eff_timeout = self._resolve_lm_studio_timeout(timeout)
            return url, headers, model, eff_timeout

        if provider_name == "llama_server":
            url = f"{self._get_llama_server_base_url()}/chat/completions"
            model = self._get_llama_server_model()
            eff_timeout = self._resolve_lm_studio_timeout(timeout)
            return url, headers, model, eff_timeout

        if provider_name == "groq":
            url = self.GROQ_CHAT_COMPLETIONS_URL
            api_key = self._get_groq_key()
            if self._has_valid_key(api_key):
                headers["Authorization"] = f"Bearer {api_key}"
            model = self._get_groq_model()
            eff_timeout = self._resolve_groq_timeout(timeout, default=default_groq_timeout)
            return url, headers, model, eff_timeout

        raise ValueError(f"Unsupported OpenAI-compatible provider: {provider_name}")

    @staticmethod
    def _parse_openai_tool_calls(raw_tool_calls: Any, provider_name: str) -> List[Dict[str, Any]]:
        """Parses OpenAI-compatible tool_calls safely, preserving IDs and recording argument_error."""
        tool_calls: List[Dict[str, Any]] = []
        for idx, tc in enumerate(raw_tool_calls or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments")
            arg_err = None
            if raw_args is None or raw_args == "":
                parsed_args: Dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            elif isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                    else:
                        parsed_args = {}
                        arg_err = "Tool arguments JSON must be an object"
                except Exception as je:
                    parsed_args = {}
                    arg_err = f"Invalid JSON arguments: {je}"
            else:
                parsed_args = {}
                arg_err = "Unsupported tool arguments format"

            tool_calls.append({
                "id": str(tc.get("id") or f"{provider_name}_{idx}_{uuid.uuid4().hex[:8]}"),
                "name": str(fn.get("name") or ""),
                "arguments": parsed_args,
                "raw_arguments": raw_args if isinstance(raw_args, str) else json.dumps(parsed_args, ensure_ascii=False),
                "argument_error": arg_err,
            })
        return tool_calls

    def _invoke_provider_with_tools(
        self,
        provider_name: str,
        *,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        timeout: Optional[float],
        groq_timeout: Optional[float],
        lm_studio_timeout: Optional[float],
        temperature: float,
        max_tokens: int,
        tool_choice: str,
        retry_transient: bool,
        on_text_delta: Optional[Callable[[str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        if provider_name in ("lm_studio", "llama_server"):
            return self._generate_openai_compat_with_tools(
                provider_name=provider_name,
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                timeout=lm_studio_timeout if lm_studio_timeout is not None else timeout,
                temperature=temperature,
                max_tokens=max_tokens,
                tool_choice=tool_choice,
                retry_transient=retry_transient,
                on_text_delta=on_text_delta,
                cancel_check=cancel_check,
            )
        if provider_name == "gemini":
            return self._generate_gemini_with_tools(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
                tool_choice=tool_choice,
                retry_transient=retry_transient,
            )
        if provider_name == "groq":
            return self._generate_groq_with_tools(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                timeout=groq_timeout,
                temperature=temperature,
                max_tokens=max_tokens,
                tool_choice=tool_choice,
                retry_transient=retry_transient,
            )
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "finish_reason": "PROVIDER_UNAVAILABLE",
            "provider": provider_name,
            "model": None,
            "provider_opaque": {},
            "error": f"Unsupported provider: {provider_name}",
        }

    def generate_with_tools(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        timeout: Optional[float] = None,
        groq_timeout: Optional[float] = None,
        lm_studio_timeout: Optional[float] = None,
        temperature: float = 0.1,
        max_tokens: int = 512,
        tool_choice: str = "auto",
        retry_transient: bool = True,
        on_text_delta: Optional[Callable[[str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """
        Provider-neutral native tool/function calling across configured primary
        and optional fallback providers, preserving backoff protections and
        strict fallback isolation.
        """
        now = time.time()
        self.last_provider_used = None
        self.last_error = None
        provider_errors: Dict[str, str] = {}

        primary = self._get_primary_provider()
        fallback_enabled = self._is_fallback_enabled()
        configured_fallback = self._get_fallback_provider() if fallback_enabled else None
        effective_fallback = (
            configured_fallback
            if (fallback_enabled and configured_fallback and configured_fallback != primary)
            else None
        )

        primary_error: Optional[str] = None
        if not self._is_provider_configured(primary):
            primary_error = "not_configured"
            provider_errors[primary] = primary_error
        elif self._is_provider_backed_off(primary, now):
            primary_error = "backed_off"
            provider_errors[primary] = primary_error
        else:
            res = self._invoke_provider_with_tools(
                primary,
                system_prompt=system_prompt,
                messages=messages,
                tools=tools or [],
                timeout=timeout,
                groq_timeout=groq_timeout,
                lm_studio_timeout=lm_studio_timeout,
                temperature=temperature,
                max_tokens=max_tokens,
                tool_choice=tool_choice,
                retry_transient=retry_transient,
                on_text_delta=on_text_delta,
                cancel_check=cancel_check,
            )
            if res.get("ok"):
                self.last_provider_used = primary
                res["provider"] = primary
                res["primary_provider"] = primary
                res["fallback_enabled"] = fallback_enabled
                res["fallback_attempted"] = False
                res["fallback_provider"] = None
                res["primary_error"] = None
                res["provider_errors"] = provider_errors
                return res
            if res.get("cancelled"):
                return res
            primary_error = self._sanitize_error(res.get("error") or f"{primary} failed")
            provider_errors[primary] = primary_error

        fallback_attempted = False
        fallback_provider_used: Optional[str] = None
        if effective_fallback:
            now = time.time()
            if not self._is_provider_configured(effective_fallback):
                provider_errors[effective_fallback] = "not_configured"
            elif self._is_provider_backed_off(effective_fallback, now):
                provider_errors[effective_fallback] = "backed_off"
            else:
                fallback_attempted = True
                fallback_provider_used = effective_fallback
                res = self._invoke_provider_with_tools(
                    effective_fallback,
                    system_prompt=system_prompt,
                    messages=messages,
                    tools=tools or [],
                    timeout=timeout,
                    groq_timeout=groq_timeout,
                    lm_studio_timeout=lm_studio_timeout,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tool_choice=tool_choice,
                    retry_transient=retry_transient,
                )
                if res.get("ok"):
                    self.last_provider_used = effective_fallback
                    res["provider"] = effective_fallback
                    res["primary_provider"] = primary
                    res["fallback_enabled"] = True
                    res["fallback_attempted"] = True
                    res["fallback_provider"] = effective_fallback
                    res["primary_error"] = primary_error
                    res["provider_errors"] = provider_errors
                    return res
                fb_err = self._sanitize_error(res.get("error") or f"{effective_fallback} failed")
                provider_errors[effective_fallback] = fb_err

        final_err = self._sanitize_error(
            self.last_error or primary_error or "All LLM providers unavailable"
        )
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "finish_reason": "PROVIDER_UNAVAILABLE",
            "provider": None,
            "model": None,
            "primary_provider": primary,
            "fallback_enabled": fallback_enabled,
            "fallback_attempted": fallback_attempted,
            "fallback_provider": fallback_provider_used,
            "primary_error": primary_error,
            "provider_opaque": {},
            "error": final_err,
            "provider_errors": provider_errors,
        }

    def _generate_gemini_with_tools(
        self,
        *,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        timeout: Optional[float],
        temperature: float,
        max_tokens: int,
        tool_choice: str,
        retry_transient: bool,
    ) -> Dict[str, Any]:
        api_key = self._get_gemini_key()
        model = self._get_gemini_model()
        eff_timeout = self._resolve_gemini_timeout(timeout)

        t_prep0 = time.perf_counter()
        contents = self._build_gemini_contents(messages)
        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        sys_obj = {"parts": [{"text": system_prompt}]} if system_prompt else None
        if sys_obj is not None:
            payload["systemInstruction"] = sys_obj
        gem_tools = self._build_gemini_tool_declarations(tools)
        if gem_tools:
            payload["tools"] = gem_tools
            mode_map = {"auto": "AUTO", "required": "ANY", "any": "ANY", "none": "NONE"}
            payload["toolConfig"] = {
                "functionCallingConfig": {"mode": mode_map.get(tool_choice.lower(), "AUTO")}
            }

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        sys_instr_bytes = len(json.dumps(sys_obj, ensure_ascii=False).encode("utf-8")) if sys_obj is not None else 0
        tool_schema_bytes = len(json.dumps(gem_tools, ensure_ascii=False).encode("utf-8")) if gem_tools else 0
        contents_bytes = len(json.dumps(contents, ensure_ascii=False).encode("utf-8"))
        layer_a_hash = hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()[:12] if system_prompt else ""
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        prompt_chars = len(system_prompt or "") + sum(len(str(m.get("content") or "")) for m in (messages or []))
        payload_bytes = len(body_bytes)
        perf_rec = get_current_perf_record()

        attempts = 2 if retry_transient else 1
        last_err = ""
        for attempt in range(attempts):
            t_call0 = time.perf_counter()
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
                req = urllib.request.Request(
                    url,
                    data=body_bytes,
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": self.DEFAULT_USER_AGENT,
                    },
                )
                with perf_span(
                    "llm",
                    f"gemini:{model}",
                    meta={
                        "provider": "gemini",
                        "model": model,
                        "attempt": attempt + 1,
                        "payload_bytes": payload_bytes,
                        "system_instruction_bytes": sys_instr_bytes,
                        "tool_schema_bytes": tool_schema_bytes,
                        "contents_bytes": contents_bytes,
                        "layer_a_hash": layer_a_hash,
                    },
                ) as span_meta:
                    with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                        raw_bytes = resp.read()
                    http_ms = (time.perf_counter() - t_call0) * 1000.0
                    data = json.loads(raw_bytes.decode("utf-8"))
                    usage = data.get("usageMetadata") or {}
                    p_tok = int(usage.get("promptTokenCount") or 0)
                    c_tok = int(usage.get("cachedContentTokenCount") or 0)
                    o_tok = int(usage.get("candidatesTokenCount") or 0)
                    t_tok = int(usage.get("totalTokenCount") or (p_tok + o_tok))
                    candidates = data.get("candidates", [])
                    if not candidates:
                        if span_meta is not None:
                            span_meta.update({"ok": False, "finish_reason": "NO_CANDIDATES", "http_ms": round(http_ms, 3), "cached_tokens": c_tok})
                        if perf_rec:
                            perf_rec.record_llm_call({
                                "provider": "gemini", "model": model, "attempt": attempt + 1,
                                "prep_ms": round(prep_ms, 3), "http_ms": round(http_ms, 3),
                                "duration_ms": round(prep_ms + http_ms, 3),
                                "prompt_tokens": p_tok, "cached_tokens": c_tok,
                                "output_tokens": o_tok, "total_tokens": t_tok,
                                "prompt_chars": prompt_chars, "payload_bytes": payload_bytes,
                                "system_instruction_bytes": sys_instr_bytes,
                                "tool_schema_bytes": tool_schema_bytes,
                                "contents_bytes": contents_bytes,
                                "layer_a_hash": layer_a_hash,
                                "tool_count": 0, "ok": False, "finish_reason": "NO_CANDIDATES",
                            })
                        return {
                            "ok": False,
                            "content": "",
                            "tool_calls": [],
                            "finish_reason": "NO_CANDIDATES",
                            "provider": "gemini",
                            "model": model,
                            "provider_opaque": {},
                            "error": "Gemini returned no candidates",
                        }
                    cand = candidates[0]
                    finish_reason = cand.get("finishReason", "")
                    parts = cand.get("content", {}).get("parts", []) or []
                    text_parts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
                    text = "".join(text_parts).strip()

                    tool_calls: List[Dict[str, Any]] = []
                    for idx, part in enumerate(parts):
                        if "functionCall" in part and isinstance(part["functionCall"], dict):
                            fc = part["functionCall"]
                            raw_args = fc.get("args")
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

                            call_id = str(fc.get("id") or f"gem_{idx}_{uuid.uuid4().hex[:8]}")
                            tool_calls.append({
                                "id": call_id,
                                "name": str(fc.get("name") or ""),
                                "arguments": parsed_args,
                                "raw_arguments": raw_args if isinstance(raw_args, str) else json.dumps(parsed_args),
                                "argument_error": arg_err,
                            })

                    total_call_ms = (prep_ms if attempt == 0 else 0.0) + (time.perf_counter() - t_call0) * 1000.0
                    if span_meta is not None:
                        span_meta.update({
                            "ok": not (finish_reason == "MALFORMED_FUNCTION_CALL" and not tool_calls and not text),
                            "finish_reason": finish_reason,
                            "http_ms": round(http_ms, 3),
                            "prep_ms": round(prep_ms, 3),
                            "prompt_tokens": p_tok,
                            "cached_tokens": c_tok,
                            "output_tokens": o_tok,
                            "total_tokens": t_tok,
                            "tool_count": len(tool_calls),
                            "response_bytes": len(raw_bytes),
                        })

                    if finish_reason == "MALFORMED_FUNCTION_CALL" and not tool_calls and not text:
                        last_err = "MALFORMED_FUNCTION_CALL"
                        if perf_rec:
                            perf_rec.record_llm_call({
                                "provider": "gemini", "model": model, "attempt": attempt + 1,
                                "prep_ms": round(prep_ms, 3), "http_ms": round(http_ms, 3),
                                "duration_ms": round(total_call_ms, 3),
                                "prompt_tokens": p_tok, "cached_tokens": c_tok,
                                "output_tokens": o_tok, "total_tokens": t_tok,
                                "prompt_chars": prompt_chars, "payload_bytes": payload_bytes,
                                "system_instruction_bytes": sys_instr_bytes,
                                "tool_schema_bytes": tool_schema_bytes,
                                "contents_bytes": contents_bytes,
                                "layer_a_hash": layer_a_hash,
                                "tool_count": 0, "ok": False, "finish_reason": finish_reason,
                            })
                        if attempt + 1 < attempts:
                            continue
                        return {
                            "ok": False,
                            "content": "",
                            "tool_calls": [],
                            "finish_reason": finish_reason,
                            "provider": "gemini",
                            "model": model,
                            "provider_opaque": {},
                            "error": last_err,
                        }

                    if perf_rec:
                        perf_rec.record_llm_call({
                            "provider": "gemini", "model": model, "attempt": attempt + 1,
                            "prep_ms": round(prep_ms, 3), "http_ms": round(http_ms, 3),
                            "duration_ms": round(total_call_ms, 3),
                            "prompt_tokens": p_tok, "cached_tokens": c_tok,
                            "output_tokens": o_tok, "total_tokens": t_tok,
                            "prompt_chars": prompt_chars, "payload_bytes": payload_bytes,
                            "system_instruction_bytes": sys_instr_bytes,
                            "tool_schema_bytes": tool_schema_bytes,
                            "contents_bytes": contents_bytes,
                            "layer_a_hash": layer_a_hash,
                            "response_bytes": len(raw_bytes),
                            "tool_count": len(tool_calls), "ok": True, "finish_reason": finish_reason,
                        })

                    return {
                        "ok": True,
                        "content": text,
                        "tool_calls": tool_calls,
                        "finish_reason": finish_reason,
                        "provider": "gemini",
                        "model": model,
                        "provider_opaque": {"gemini_parts": parts},
                        "usage": {
                            "prompt_tokens": p_tok,
                            "cached_tokens": c_tok,
                            "output_tokens": o_tok,
                            "total_tokens": t_tok,
                        },
                        "error": None,
                    }
            except Exception as e:
                should_retry, last_err = self._handle_gemini_error(e, attempt=attempt, attempts=attempts)
                if perf_rec:
                    perf_rec.record_llm_call({
                        "provider": "gemini", "model": model, "attempt": attempt + 1,
                        "prep_ms": round(prep_ms, 3),
                        "duration_ms": round((time.perf_counter() - t_call0) * 1000.0, 3),
                        "prompt_chars": prompt_chars, "payload_bytes": payload_bytes,
                        "system_instruction_bytes": sys_instr_bytes,
                        "tool_schema_bytes": tool_schema_bytes,
                        "contents_bytes": contents_bytes,
                        "layer_a_hash": layer_a_hash,
                        "tool_count": 0, "ok": False, "finish_reason": "ERROR",
                        "will_retry": should_retry,
                    })
                if not should_retry:
                    break

        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "finish_reason": "ERROR",
            "provider": "gemini",
            "model": model,
            "provider_opaque": {},
            "error": last_err or "Gemini tool request failed",
        }

    @staticmethod
    def _consume_openai_sse_stream(
        resp: Any,
        t_call0: float,
        on_text_delta: Optional[Callable[[str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[Dict[str, Any], Optional[float], int]:
        """Consumes either an OpenAI SSE stream or a raw JSON response body safely."""
        headers_obj = getattr(resp, "headers", None)
        content_type = ""
        if headers_obj is not None:
            try:
                content_type = str(headers_obj.get("Content-Type") or headers_obj.get("content-type") or "").lower()
            except Exception:
                content_type = ""

        # If unit test mock or non-streaming JSON endpoint, read single JSON payload cleanly
        if "text/event-stream" not in content_type and not hasattr(resp, "readline"):
            raw_bytes = resp.read()
            return json.loads(raw_bytes.decode("utf-8")), None, len(raw_bytes)

        if "text/event-stream" not in content_type:
            raw_bytes = resp.read()
            raw_text = raw_bytes.decode("utf-8", errors="replace").lstrip()
            if not raw_text.startswith("data:"):
                return json.loads(raw_text), None, len(raw_bytes)
            lines_iter = raw_text.splitlines()
        else:
            lines_iter = None

        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls_acc: Dict[int, Dict[str, Any]] = {}
        finish_reason = ""
        model_name = None
        usage: Dict[str, Any] = {}
        timings: Optional[Dict[str, Any]] = None
        stats: Optional[Dict[str, Any]] = None
        sse_error: Optional[str] = None
        ttft_ms: Optional[float] = None
        total_bytes = 0

        def _handle_sse_line(raw_line: Any) -> bool:
            nonlocal finish_reason, model_name, usage, timings, stats, sse_error, ttft_ms, total_bytes
            if isinstance(raw_line, (bytes, bytearray)):
                total_bytes += len(raw_line)
                line = raw_line.decode("utf-8", errors="replace").strip()
            else:
                line = str(raw_line).strip()
                total_bytes += len(line.encode("utf-8"))
            if not line or not line.startswith("data:"):
                return False
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                return True
            ev = json.loads(data_str)
            if ev.get("error"):
                err_obj = ev["error"]
                sse_error = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                return True
            if ev.get("model") and not model_name:
                model_name = ev.get("model")
            if isinstance(ev.get("usage"), dict) and ev["usage"]:
                usage = ev["usage"]
            if isinstance(ev.get("timings"), dict):
                timings = ev["timings"]
            if isinstance(ev.get("stats"), dict):
                stats = ev["stats"]
            choices = ev.get("choices") or []
            if choices:
                ch0 = choices[0] or {}
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta")
                if isinstance(delta, dict):
                    d_txt = delta.get("content")
                    d_rc = delta.get("reasoning_content") or delta.get("reasoning")
                    d_tc = delta.get("tool_calls")
                    if ttft_ms is None and (d_txt or d_rc or d_tc):
                        ttft_ms = (time.perf_counter() - t_call0) * 1000.0
                    if d_txt:
                        d_txt_str = str(d_txt)
                        content_parts.append(d_txt_str)
                        if on_text_delta is not None and not tool_calls_acc:
                            try:
                                on_text_delta(d_txt_str)
                            except Exception:
                                pass
                    if d_rc:
                        reasoning_parts.append(str(d_rc))
                    if isinstance(d_tc, list):
                        for tc_delta in d_tc:
                            if not isinstance(tc_delta, dict):
                                continue
                            idx = int(tc_delta.get("index") or 0)
                            slot = tool_calls_acc.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc_delta.get("id"):
                                slot["id"] = str(tc_delta["id"])
                            if tc_delta.get("type"):
                                slot["type"] = str(tc_delta["type"])
                            fn = tc_delta.get("function") or {}
                            if fn.get("name"):
                                slot["function"]["name"] += str(fn["name"])
                            if fn.get("arguments") is not None:
                                slot["function"]["arguments"] += str(fn["arguments"])
                elif isinstance(ch0.get("message"), dict):
                    msg_obj = ch0["message"]
                    if msg_obj.get("content"):
                        content_parts.append(str(msg_obj["content"]))
                    if msg_obj.get("tool_calls"):
                        for idx, tc_full in enumerate(msg_obj["tool_calls"]):
                            tool_calls_acc[idx] = tc_full
            return False

        if lines_iter is not None:
            for ln in lines_iter:
                if cancel_check is not None and cancel_check():
                    sse_error = sse_error or "cancelled"
                    break
                if _handle_sse_line(ln):
                    break
        else:
            while True:
                if cancel_check is not None and cancel_check():
                    sse_error = sse_error or "cancelled"
                    break
                raw_ln = resp.readline()
                if not raw_ln:
                    break
                if _handle_sse_line(raw_ln):
                    break

        ordered_tools = [tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())]
        assembled_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts) if content_parts else None,
        }
        if reasoning_parts:
            assembled_msg["reasoning_content"] = "".join(reasoning_parts)
        if ordered_tools:
            assembled_msg["tool_calls"] = ordered_tools

        out_obj: Dict[str, Any] = {
            "model": model_name,
            "choices": [{"finish_reason": finish_reason, "message": assembled_msg}],
            "usage": usage,
        }
        if timings is not None:
            out_obj["timings"] = timings
        if stats is not None:
            out_obj["stats"] = stats
        if sse_error is not None:
            out_obj["sse_error"] = sse_error
        return out_obj, ttft_ms, total_bytes

    def _generate_openai_compat_with_tools(
        self,
        *,
        provider_name: str,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        timeout: Optional[float],
        temperature: float,
        max_tokens: int,
        tool_choice: str,
        retry_transient: bool,
        on_text_delta: Optional[Callable[[str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        url, headers, model, eff_timeout = self._get_openai_compat_config(
            provider_name, timeout=timeout, default_groq_timeout=6.0
        )

        t_prep0 = time.perf_counter()
        openai_messages = self._build_openai_messages(system_prompt, messages)
        eff_max_tokens = (
            self._resolve_lm_studio_max_tokens(max_tokens)
            if provider_name in ("lm_studio", "llama_server")
            else max_tokens
        )
        use_stream = (
            provider_name in ("lm_studio", "llama_server")
            and self._should_stream_openai_compat()
        )
        payload: Dict[str, Any] = {
            "model": model,
            "messages": openai_messages,
            "temperature": temperature,
            "max_tokens": eff_max_tokens,
        }
        if use_stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}
        if provider_name == "llama_server":
            payload["cache_prompt"] = True
        if provider_name in ("lm_studio", "llama_server"):
            eff_reasoning = self._get_lm_studio_reasoning_effort()
            if eff_reasoning is not None:
                payload["reasoning_effort"] = eff_reasoning
                if eff_reasoning == "none":
                    payload["enable_thinking"] = False
        openai_tools = self._build_openai_tools(tools)
        if openai_tools:
            payload["tools"] = openai_tools
            payload["tool_choice"] = (
                "required" if tool_choice.lower() in ("required", "any") else tool_choice.lower()
            )

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        sys_bytes = len((system_prompt or "").encode("utf-8"))
        contents_bytes = len(json.dumps(messages or [], ensure_ascii=False).encode("utf-8"))
        layer_a_hash = hashlib.sha256((system_prompt or "").encode("utf-8")).hexdigest()[:12]
        prompt_chars = len(system_prompt or "") + sum(len(str(m.get("content") or "")) for m in (messages or []))
        payload_bytes = len(body_bytes)
        tool_schema_bytes = len(json.dumps(openai_tools, ensure_ascii=False).encode("utf-8")) if openai_tools else 0
        perf_rec = get_current_perf_record()

        provider_label = "llama-server" if provider_name == "llama_server" else ("LM Studio" if provider_name == "lm_studio" else "Groq")
        attempts = 2 if retry_transient else 1
        last_err = ""
        use_session = (
            provider_name in ("lm_studio", "llama_server")
            and urllib.request.urlopen is _ORIG_URLLIB_OPEN
        )

        for attempt in range(attempts):
            if cancel_check is not None and cancel_check():
                return {
                    "ok": False,
                    "content": "",
                    "tool_calls": [],
                    "finish_reason": "CANCELLED",
                    "provider": provider_name,
                    "model": model,
                    "provider_opaque": {},
                    "cancelled": True,
                    "error": "Request cancelled",
                }
            t_call0 = time.perf_counter()
            try:
                with perf_span(
                    "llm",
                    f"{provider_name}:{model}",
                    meta={
                        "provider": provider_name,
                        "model": model,
                        "attempt": attempt + 1,
                        "payload_bytes": payload_bytes,
                        "tool_schema_bytes": tool_schema_bytes,
                    },
                ) as span_meta:
                    if use_session:
                        s_resp = self._get_http_session().post(
                            url,
                            data=body_bytes,
                            headers=headers,
                            timeout=eff_timeout,
                            stream=use_stream,
                        )
                        if s_resp.status_code >= 400:
                            err_body = s_resp.text[:300]
                            s_resp.close()
                            raise RuntimeError(f"HTTP {s_resp.status_code} from {provider_label}: {err_body}")
                        with _RequestsStreamAdapter(s_resp) as resp:
                            data, ttft_ms, resp_bytes_len = self._consume_openai_sse_stream(
                                resp, t_call0, on_text_delta=on_text_delta, cancel_check=cancel_check
                            )
                    else:
                        req = urllib.request.Request(url, data=body_bytes, headers=headers)
                        with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                            data, ttft_ms, resp_bytes_len = self._consume_openai_sse_stream(
                                resp, t_call0, on_text_delta=on_text_delta, cancel_check=cancel_check
                            )
                    if cancel_check is not None and cancel_check():
                        return {
                            "ok": False,
                            "content": "",
                            "tool_calls": [],
                            "finish_reason": "CANCELLED",
                            "provider": provider_name,
                            "model": model,
                            "provider_opaque": {},
                            "cancelled": True,
                            "error": "Request cancelled",
                        }
                    if data.get("sse_error"):
                        raise RuntimeError(f"{provider_label} stream error: {data['sse_error']}")
                    http_ms = (time.perf_counter() - t_call0) * 1000.0
                    usage = data.get("usage") or {}
                    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
                    stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
                    p_tok = int(usage.get("prompt_tokens") or 0)
                    o_tok = int(usage.get("completion_tokens") or 0)
                    t_tok = int(usage.get("total_tokens") or (p_tok + o_tok))
                    prompt_details = usage.get("prompt_tokens_details")
                    cached_tokens = int(
                        (prompt_details if isinstance(prompt_details, dict) else {}).get("cached_tokens")
                        or timings.get("cache_n")
                        or 0
                    )
                    comp_details = usage.get("completion_tokens_details")
                    reasoning_tokens = int(
                        (comp_details if isinstance(comp_details, dict) else {}).get("reasoning_tokens") or 0
                    )
                    prefill_ms = (
                        float(timings["prompt_ms"])
                        if timings.get("prompt_ms") is not None
                        else (round(ttft_ms, 3) if ttft_ms is not None else None)
                    )
                    decode_ms = (
                        float(timings["predicted_ms"])
                        if timings.get("predicted_ms") is not None
                        else (
                            float(stats["generation_time"]) * 1000.0
                            if stats.get("generation_time") is not None
                            else (round(max(0.0, http_ms - ttft_ms), 3) if ttft_ms is not None else None)
                        )
                    )
                    uncached_tok = max(0, p_tok - cached_tokens)
                    prompt_tok_per_s = (
                        float(timings["prompt_per_second"])
                        if timings.get("prompt_per_second") is not None
                        else (
                            round(uncached_tok / (prefill_ms / 1000.0), 2)
                            if prefill_ms and prefill_ms > 0 and uncached_tok > 0
                            else None
                        )
                    )
                    gen_tok_per_s = (
                        float(timings["predicted_per_second"])
                        if timings.get("predicted_per_second") is not None
                        else (
                            float(stats["tokens_per_second"])
                            if stats.get("tokens_per_second") is not None
                            else (
                                round(o_tok / (decode_ms / 1000.0), 2)
                                if decode_ms and decode_ms > 0 and o_tok > 0
                                else None
                            )
                        )
                    )

                    choices = data.get("choices", [])
                    if not choices:
                        err_msg = f"{provider_label} returned no choices"
                        self.last_error = err_msg
                        if span_meta is not None:
                            span_meta.update({
                                "ok": False,
                                "finish_reason": "NO_CHOICES",
                                "http_ms": round(http_ms, 3),
                                "prep_ms": round(prep_ms, 3),
                                "prompt_tokens": p_tok,
                                "cached_tokens": cached_tokens,
                                "output_tokens": o_tok,
                                "reasoning_tokens": reasoning_tokens,
                                "total_tokens": t_tok,
                            })
                        if perf_rec:
                            perf_rec.record_llm_call({
                                "provider": provider_name,
                                "model": model,
                                "attempt": attempt + 1,
                                "prep_ms": round(prep_ms, 3),
                                "http_ms": round(http_ms, 3),
                                "duration_ms": round(prep_ms + http_ms, 3),
                                **({"ttft_ms": round(ttft_ms, 3)} if ttft_ms is not None else {}),
                                **({"prefill_ms": round(prefill_ms, 3)} if prefill_ms is not None else {}),
                                **({"decode_ms": round(decode_ms, 3)} if decode_ms is not None else {}),
                                **({"prompt_tok_per_s": round(prompt_tok_per_s, 2)} if prompt_tok_per_s is not None else {}),
                                **({"gen_tok_per_s": round(gen_tok_per_s, 2)} if gen_tok_per_s is not None else {}),
                                "prompt_tokens": p_tok,
                                "cached_tokens": cached_tokens,
                                "output_tokens": o_tok,
                                "reasoning_tokens": reasoning_tokens,
                                "total_tokens": t_tok,
                                "prompt_chars": prompt_chars,
                                "payload_bytes": payload_bytes,
                                "system_instruction_bytes": sys_bytes,
                                "tool_schema_bytes": tool_schema_bytes,
                                "contents_bytes": contents_bytes,
                                "layer_a_hash": layer_a_hash,
                                "tool_count": 0,
                                "ok": False,
                                "finish_reason": "NO_CHOICES",
                            })
                        return {
                            "ok": False,
                            "content": "",
                            "tool_calls": [],
                            "finish_reason": "NO_CHOICES",
                            "provider": provider_name,
                            "model": model,
                            "provider_opaque": {},
                            "error": err_msg,
                        }

                    ch = choices[0]
                    finish_reason = str(ch.get("finish_reason") or "")
                    msg = ch.get("message") or {}
                    # Strictly use assistant content; never leak reasoning_content / reasoning.
                    raw_content = msg.get("content")
                    text = str(raw_content).strip() if raw_content is not None else ""
                    has_reasoning = bool(str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip())
                    tool_calls = self._parse_openai_tool_calls(msg.get("tool_calls"), provider_name)
                    total_call_ms = (prep_ms if attempt == 0 else 0.0) + (time.perf_counter() - t_call0) * 1000.0

                    if not text and not tool_calls:
                        fail_reason = "REASONING_ONLY" if has_reasoning else "EMPTY_CONTENT"
                        if has_reasoning and finish_reason == "length":
                            err_msg = (
                                f"{provider_label} returned empty assistant content "
                                "(reasoning exhausted max_tokens; finish_reason=length)"
                            )
                        elif has_reasoning:
                            err_msg = (
                                f"{provider_label} returned empty assistant content "
                                f"(reasoning-only response; finish_reason={finish_reason or 'unknown'})"
                            )
                        elif finish_reason == "length":
                            err_msg = (
                                f"{provider_label} returned empty assistant content "
                                "(truncated at max_tokens; finish_reason=length)"
                            )
                        else:
                            err_msg = (
                                f"{provider_label} returned empty assistant content "
                                f"(finish_reason={finish_reason or 'unknown'})"
                            )
                        self.last_error = err_msg
                        if span_meta is not None:
                            span_meta.update({
                                "ok": False,
                                "finish_reason": fail_reason,
                                "http_ms": round(http_ms, 3),
                                "prep_ms": round(prep_ms, 3),
                                "prompt_tokens": p_tok,
                                "cached_tokens": cached_tokens,
                                "output_tokens": o_tok,
                                "reasoning_tokens": reasoning_tokens,
                                "total_tokens": t_tok,
                                "tool_count": 0,
                                "response_bytes": resp_bytes_len,
                            })
                        if perf_rec:
                            perf_rec.record_llm_call({
                                "provider": provider_name,
                                "model": model,
                                "attempt": attempt + 1,
                                "prep_ms": round(prep_ms, 3),
                                "http_ms": round(http_ms, 3),
                                "duration_ms": round(total_call_ms, 3),
                                **({"ttft_ms": round(ttft_ms, 3)} if ttft_ms is not None else {}),
                                **({"prefill_ms": round(prefill_ms, 3)} if prefill_ms is not None else {}),
                                **({"decode_ms": round(decode_ms, 3)} if decode_ms is not None else {}),
                                **({"prompt_tok_per_s": round(prompt_tok_per_s, 2)} if prompt_tok_per_s is not None else {}),
                                **({"gen_tok_per_s": round(gen_tok_per_s, 2)} if gen_tok_per_s is not None else {}),
                                "prompt_tokens": p_tok,
                                "cached_tokens": cached_tokens,
                                "output_tokens": o_tok,
                                "reasoning_tokens": reasoning_tokens,
                                "total_tokens": t_tok,
                                "prompt_chars": prompt_chars,
                                "payload_bytes": payload_bytes,
                                "system_instruction_bytes": sys_bytes,
                                "tool_schema_bytes": tool_schema_bytes,
                                "contents_bytes": contents_bytes,
                                "layer_a_hash": layer_a_hash,
                                "response_bytes": resp_bytes_len,
                                "tool_count": 0,
                                "ok": False,
                                "finish_reason": fail_reason,
                            })
                        return {
                            "ok": False,
                            "content": "",
                            "tool_calls": [],
                            "finish_reason": fail_reason,
                            "provider": provider_name,
                            "model": model,
                            "provider_opaque": {},
                            "usage": {
                                "prompt_tokens": p_tok,
                                "cached_tokens": cached_tokens,
                                "output_tokens": o_tok,
                                "reasoning_tokens": reasoning_tokens,
                                "total_tokens": t_tok,
                            },
                            "error": err_msg,
                        }

                    if span_meta is not None:
                        span_meta.update({
                            "ok": True,
                            "finish_reason": finish_reason,
                            "http_ms": round(http_ms, 3),
                            "prep_ms": round(prep_ms, 3),
                            **({"ttft_ms": round(ttft_ms, 3)} if ttft_ms is not None else {}),
                            **({"prefill_ms": round(prefill_ms, 3)} if prefill_ms is not None else {}),
                            **({"decode_ms": round(decode_ms, 3)} if decode_ms is not None else {}),
                            **({"prompt_tok_per_s": round(prompt_tok_per_s, 2)} if prompt_tok_per_s is not None else {}),
                            **({"gen_tok_per_s": round(gen_tok_per_s, 2)} if gen_tok_per_s is not None else {}),
                            "prompt_tokens": p_tok,
                            "cached_tokens": cached_tokens,
                            "output_tokens": o_tok,
                            "reasoning_tokens": reasoning_tokens,
                            "total_tokens": t_tok,
                            "tool_count": len(tool_calls),
                            "response_bytes": resp_bytes_len,
                        })
                    if perf_rec:
                        mtp_fields: Dict[str, Any] = {}
                        for mk in ("draft_kind", "draft_rounds", "draft_n", "draft_n_accepted"):
                            if timings.get(mk) is not None:
                                mtp_fields[mk] = timings.get(mk)
                        perf_rec.record_llm_call({
                            "provider": provider_name,
                            "model": model,
                            "attempt": attempt + 1,
                            "prep_ms": round(prep_ms, 3),
                            "http_ms": round(http_ms, 3),
                            "duration_ms": round(total_call_ms, 3),
                            **({"ttft_ms": round(ttft_ms, 3)} if ttft_ms is not None else {}),
                            **({"prefill_ms": round(prefill_ms, 3)} if prefill_ms is not None else {}),
                            **({"decode_ms": round(decode_ms, 3)} if decode_ms is not None else {}),
                            **({"prompt_tok_per_s": round(prompt_tok_per_s, 2)} if prompt_tok_per_s is not None else {}),
                            **({"gen_tok_per_s": round(gen_tps_to_log := gen_tok_per_s, 2)} if gen_tok_per_s is not None else {}),
                            **mtp_fields,
                            "prompt_tokens": p_tok,
                            "cached_tokens": cached_tokens,
                            "output_tokens": o_tok,
                            "reasoning_tokens": reasoning_tokens,
                            "total_tokens": t_tok,
                            "prompt_chars": prompt_chars,
                            "payload_bytes": payload_bytes,
                            "system_instruction_bytes": sys_bytes,
                            "tool_schema_bytes": tool_schema_bytes,
                            "contents_bytes": contents_bytes,
                            "layer_a_hash": layer_a_hash,
                            "response_bytes": resp_bytes_len,
                            "tool_count": len(tool_calls),
                            "ok": True,
                            "finish_reason": finish_reason,
                        })

                    sanitized_msg = (
                        {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}
                        if isinstance(msg, dict)
                        else {}
                    )
                    return {
                        "ok": True,
                        "content": text,
                        "tool_calls": tool_calls,
                        "finish_reason": finish_reason,
                        "provider": provider_name,
                        "model": model,
                        "provider_opaque": {f"{provider_name}_message": sanitized_msg},
                        "usage": {
                            "prompt_tokens": p_tok,
                            "cached_tokens": cached_tokens,
                            "output_tokens": o_tok,
                            "reasoning_tokens": reasoning_tokens,
                            "total_tokens": t_tok,
                        },
                        "error": None,
                    }
            except Exception as e:
                if provider_name in ("lm_studio", "llama_server"):
                    should_retry, last_err = self._handle_lm_studio_error(
                        e, model, attempt=attempt, attempts=attempts, provider_name=provider_name
                    )
                else:
                    should_retry, last_err = self._handle_groq_error(
                        e, model, attempt=attempt, attempts=attempts
                    )
                if perf_rec:
                    perf_rec.record_llm_call({
                        "provider": provider_name,
                        "model": model,
                        "attempt": attempt + 1,
                        "prep_ms": round(prep_ms, 3),
                        "duration_ms": round((time.perf_counter() - t_call0) * 1000.0, 3),
                        "prompt_chars": prompt_chars,
                        "payload_bytes": payload_bytes,
                        "system_instruction_bytes": sys_bytes,
                        "tool_schema_bytes": tool_schema_bytes,
                        "contents_bytes": contents_bytes,
                        "layer_a_hash": layer_a_hash,
                        "tool_count": 0,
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
            "finish_reason": "ERROR",
            "provider": provider_name,
            "model": model,
            "provider_opaque": {},
            "error": last_err or f"{provider_label} tool request failed",
        }

    def _generate_groq_with_tools(
        self,
        *,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        timeout: Optional[float],
        temperature: float,
        max_tokens: int,
        tool_choice: str,
        retry_transient: bool,
    ) -> Dict[str, Any]:
        return self._generate_openai_compat_with_tools(
            provider_name="groq",
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
            retry_transient=retry_transient,
        )

    def _generate_lm_studio_with_tools(
        self,
        *,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        timeout: Optional[float],
        temperature: float,
        max_tokens: int,
        tool_choice: str,
        retry_transient: bool,
    ) -> Dict[str, Any]:
        return self._generate_openai_compat_with_tools(
            provider_name="lm_studio",
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
            retry_transient=retry_transient,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: Optional[float] = None,
        *,
        temperature: float = 0.1,
        max_tokens: int = 256,
        json_mode: bool = False,
        response_schema: Optional[Dict[str, Any]] = None,
        groq_timeout: float = 3.5,
        lm_studio_timeout: Optional[float] = None,
        retry_transient: bool = False,
    ) -> Optional[str]:
        """
        Generates text or structured JSON via the configured provider chain
        (primary with optional fallback) and shared backoff protections.
        """
        self.last_provider_used = None
        self.last_error = None

        for provider_name in self._resolve_provider_chain():
            now = time.time()
            if not self._is_provider_configured(provider_name):
                continue
            if self._is_provider_backed_off(provider_name, now):
                continue

            if provider_name == "lm_studio":
                res = self.generate_lm_studio(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    timeout=lm_studio_timeout if lm_studio_timeout is not None else timeout,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    response_schema=response_schema,
                    retry_transient=retry_transient,
                    raise_on_error=False,
                )
            elif provider_name == "gemini":
                res = self.generate_gemini(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    timeout=timeout,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    response_schema=response_schema,
                    retry_transient=retry_transient,
                    raise_on_error=False,
                )
            elif provider_name == "groq":
                res = self.generate_groq(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    timeout=groq_timeout,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    retry_transient=retry_transient,
                    raise_on_error=False,
                )
            else:
                continue

            if res is not None:
                self.last_provider_used = provider_name
                return res

        return None

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: Optional[float] = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 600,
        response_schema: Optional[Dict[str, Any]] = None,
        groq_timeout: float = 4.0,
        lm_studio_timeout: Optional[float] = None,
        retry_transient: bool = True,
    ) -> Optional[str]:
        """Convenience wrapper for structured JSON output generation."""
        return self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            response_schema=response_schema,
            groq_timeout=groq_timeout,
            lm_studio_timeout=lm_studio_timeout,
            retry_transient=retry_transient,
        )

    def generate_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: Optional[float] = None,
        *,
        temperature: float = 0.1,
        max_tokens: int = 256,
        json_mode: bool = False,
        response_schema: Optional[Dict[str, Any]] = None,
        retry_transient: bool = False,
        raise_on_error: bool = False,
        return_metadata: bool = False,
    ) -> Any:
        """Calls Gemini generateContent REST API with optional JSON mode and backoff."""
        api_key = self._get_gemini_key()
        model = self._get_gemini_model()
        eff_timeout = self._resolve_gemini_timeout(timeout)

        combined_prompt = f"{system_prompt}\n\n{user_prompt}".strip() if system_prompt else user_prompt
        gen_config: Dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"
            if response_schema:
                gen_config["responseSchema"] = response_schema

        attempts = 2 if retry_transient else 1
        last_exc: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
                payload = {
                    "contents": [{"role": "user", "parts": [{"text": combined_prompt}]}],
                    "generationConfig": gen_config,
                }
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": self.DEFAULT_USER_AGENT,
                    },
                )
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    candidates = data.get("candidates", [])
                    if not candidates:
                        return ("", "") if return_metadata else None
                    cand = candidates[0]
                    finish_reason = cand.get("finishReason", "")
                    parts = cand.get("content", {}).get("parts", [])
                    text_parts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
                    text = "".join(text_parts).strip() if text_parts else ""
                    if return_metadata:
                        return text, finish_reason
                    return text or None
            except Exception as e:
                last_exc = e
                should_retry, _ = self._handle_gemini_error(
                    e,
                    attempt=attempt,
                    attempts=attempts,
                    gen_config=gen_config,
                )
                if should_retry:
                    continue
                break

        if raise_on_error and last_exc is not None:
            raise last_exc
        return ("", "") if return_metadata else None

    def _generate_openai_compat(
        self,
        *,
        provider_name: str,
        system_prompt: str,
        user_prompt: str,
        timeout: Optional[float],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        response_schema: Optional[Dict[str, Any]],
        retry_transient: bool,
        raise_on_error: bool,
    ) -> Optional[str]:
        """Shared OpenAI-compatible text/JSON generation helper for LM Studio and Groq."""
        url, headers, model, eff_timeout = self._get_openai_compat_config(
            provider_name, timeout=timeout, default_groq_timeout=3.5
        )
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            if provider_name == "lm_studio" and response_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": response_schema},
                }
            else:
                payload["response_format"] = {"type": "json_object"}

        attempts = 2 if (retry_transient or (provider_name == "lm_studio" and json_mode)) else 1
        last_exc: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                )
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    choices = data.get("choices", [])
                    if choices:
                        msg = choices[0].get("message") or {}
                        raw_content = msg.get("content")
                        content = str(raw_content).strip() if raw_content is not None else ""
                        if content:
                            return content
                        provider_label = "LM Studio" if provider_name == "lm_studio" else "Groq"
                        self.last_error = f"{provider_label} returned empty assistant content"
                    return None
            except Exception as e:
                last_exc = e
                if provider_name == "lm_studio":
                    should_retry, _ = self._handle_lm_studio_error(
                        e, model, attempt=attempt, attempts=attempts, payload=payload
                    )
                else:
                    should_retry, _ = self._handle_groq_error(
                        e, model, attempt=attempt, attempts=attempts
                    )
                if should_retry:
                    continue
                break

        if raise_on_error and last_exc is not None:
            raise last_exc
        return None

    def generate_lm_studio(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: Optional[float] = None,
        *,
        temperature: float = 0.1,
        max_tokens: int = 256,
        json_mode: bool = False,
        response_schema: Optional[Dict[str, Any]] = None,
        retry_transient: bool = False,
        raise_on_error: bool = False,
    ) -> Optional[str]:
        """Calls local LM Studio OpenAI-compatible chat completions REST API."""
        return self._generate_openai_compat(
            provider_name="lm_studio",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            response_schema=response_schema,
            retry_transient=retry_transient,
            raise_on_error=raise_on_error,
        )

    def generate_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        timeout: float = 3.5,
        *,
        temperature: float = 0.1,
        max_tokens: int = 256,
        json_mode: bool = False,
        retry_transient: bool = False,
        raise_on_error: bool = False,
    ) -> Optional[str]:
        """Calls Groq chat completions REST API with optional JSON object mode and backoff."""
        return self._generate_openai_compat(
            provider_name="groq",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=timeout,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            response_schema=None,
            retry_transient=retry_transient,
            raise_on_error=raise_on_error,
        )

    # Backward-compatible aliases
    def _call_gemini(self, system_prompt: str, user_prompt: str, timeout: float = 4.0) -> Optional[str]:
        return self.generate_gemini(system_prompt, user_prompt, timeout=timeout, temperature=0.1, max_tokens=256)

    def _call_groq(self, system_prompt: str, user_prompt: str, timeout: float = 4.0) -> Optional[str]:
        return self.generate_groq(system_prompt, user_prompt, timeout=timeout, temperature=0.1, max_tokens=256)
