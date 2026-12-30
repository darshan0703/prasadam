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
import subprocess
import threading
import urllib.request
import urllib.error
from urllib.parse import urlparse
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger("prasadam.model_adapter")

from perf_instrumentation import get_current_perf_record, perf_span

_ORIG_URLLIB_OPEN = urllib.request.urlopen
_LM_STUDIO_RECOVERY_LOCK = threading.Lock()
_LM_STUDIO_PRELOAD_GUARD = threading.Lock()
_LM_STUDIO_PRELOAD_IN_FLIGHT = False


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
    DEFAULT_LM_STUDIO_MODEL = "qwen3.5-4b-mlx"
    DEFAULT_LM_STUDIO_DRAFT_MODEL = ""
    DEFAULT_LM_STUDIO_CONTEXT_LENGTH = 32768
    DEFAULT_LMS_CLI_PATH = "/Users/darshan/.lmstudio/bin/lms"
    DEFAULT_LM_STUDIO_TIMEOUT = 60.0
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
        self.last_lm_studio_readiness_ok: Optional[bool] = None
        self.last_lm_studio_readiness_error: Optional[str] = None
        self._lm_studio_ready_cache_ts: float = 0.0
        self._lm_studio_ready_cache_key: Optional[Tuple[str, str, str, int, str]] = None
        self._resolved_lm_studio_model: Optional[str] = None
        self._resolved_lm_studio_configured_key: Optional[str] = None
        self._resolved_lm_studio_format: Optional[str] = None
        self._resolved_lm_studio_engine: Optional[str] = None
        self._resolved_lm_studio_supports_reasoning_toggle: Optional[bool] = None

    def _get_http_session(self) -> requests.Session:
        sess = getattr(self._http_local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._http_local.session = sess
        return sess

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

    def _get_lm_studio_api_root(self) -> str:
        base = self._get_lm_studio_base_url()
        if base.endswith("/v1"):
            return base[:-3].rstrip("/")
        parsed = urlparse(base)
        if parsed.scheme and parsed.netloc:
            return f"{parsed.scheme}://{parsed.netloc}"
        return base

    def _get_lm_studio_model(self) -> str:
        return (os.getenv("LM_STUDIO_MODEL") or self.lm_studio_model or self.DEFAULT_LM_STUDIO_MODEL).strip()

    def _get_lm_studio_draft_model(self) -> str:
        raw = os.getenv("LM_STUDIO_DRAFT_MODEL")
        if raw is not None:
            return raw.strip()
        return self.DEFAULT_LM_STUDIO_DRAFT_MODEL

    def _get_lm_studio_require_speculative(self) -> str:
        raw = (os.getenv("LM_STUDIO_REQUIRE_SPECULATIVE") or "auto").strip().lower()
        if raw in ("1", "true", "yes", "on", "required"):
            return "true"
        if raw in ("0", "false", "no", "off", "disabled"):
            return "false"
        return "auto"

    def _allow_lm_studio_format_alias(self) -> bool:
        if self._parse_bool(os.getenv("LM_STUDIO_EXACT_MODEL_MATCH"), default=False):
            return False
        return self._parse_bool(os.getenv("LM_STUDIO_ALLOW_FORMAT_VARIANT_ALIAS"), default=True)

    @staticmethod
    def _normalize_lm_studio_family_base(model_id: str) -> str:
        s = (model_id or "").strip().lower()
        if "/" in s:
            s = s.rsplit("/", 1)[-1]
        if "@" in s:
            s = s.split("@", 1)[0]
        for suffix in ("-mlx-4bit", "-mlx-8bit", "-mlx", "-gguf", ".gguf"):
            if s.endswith(suffix):
                s = s[: -len(suffix)]
                break
        return s

    @classmethod
    def _is_lm_studio_format_alias_match(cls, expected_model: str, model_entry: Dict[str, Any]) -> bool:
        expected_base = cls._normalize_lm_studio_family_base(expected_model)
        if not expected_base:
            return False
        key = str(model_entry.get("key") or "").strip()
        ident = str(model_entry.get("indexedModelIdentifier") or "").strip()
        for cand in (key, ident):
            if cand and cls._normalize_lm_studio_family_base(cand) == expected_base:
                return True
        return False

    def _should_require_speculative_draft(
        self,
        *,
        model_format: str,
        inst_engine: str,
        expected_draft: str,
    ) -> bool:
        mode = self._get_lm_studio_require_speculative()
        if mode == "true":
            return True
        if mode == "false":
            return False
        if model_format == "mlx" or inst_engine == "mlx-llm":
            return False
        return bool(expected_draft and expected_draft.lower() not in ("none", "off", "false", "disabled"))

    def _get_effective_lm_studio_model(self) -> str:
        configured = self._get_lm_studio_model()
        if (
            self._resolved_lm_studio_model
            and self._resolved_lm_studio_configured_key == configured
        ):
            return self._resolved_lm_studio_model
        return configured

    def _lm_studio_forces_reasoning(self, model_name: Optional[str] = None) -> bool:
        configured = self._get_lm_studio_model()
        if (
            self._resolved_lm_studio_configured_key == configured
            and self._resolved_lm_studio_supports_reasoning_toggle is not None
        ):
            return not self._resolved_lm_studio_supports_reasoning_toggle
        name_l = str(model_name or self._get_effective_lm_studio_model()).strip().lower()
        return name_l.endswith("-mlx") or "-mlx-" in name_l or self._resolved_lm_studio_format == "mlx"

    def _get_lm_studio_context_length(self) -> int:
        raw = (os.getenv("LM_STUDIO_CONTEXT_LENGTH") or "").strip()
        if raw:
            try:
                val = int(raw)
                if val > 0:
                    return val
            except ValueError:
                pass
        return self.DEFAULT_LM_STUDIO_CONTEXT_LENGTH

    def _get_lms_cli_path(self) -> str:
        return (os.getenv("LMS_CLI_PATH") or self.DEFAULT_LMS_CLI_PATH).strip()

    def _fetch_lm_studio_v1_models(self, timeout: float = 2.5) -> Dict[str, Any]:
        url = f"{self._get_lm_studio_api_root()}/api/v1/models"
        headers: Dict[str, str] = {"User-Agent": self.DEFAULT_USER_AGENT}
        api_key = self._get_lm_studio_api_key()
        if self._has_valid_key(api_key):
            headers["Authorization"] = f"Bearer {api_key}"
        resp = self._get_http_session().get(url, headers=headers, timeout=timeout)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} from LM Studio /api/v1/models: {resp.text[:200]}")
        return resp.json()

    def _inspect_lm_studio_model_state(self, timeout: float = 2.5) -> Dict[str, Any]:
        expected_model = self._get_lm_studio_model()
        expected_draft = self._get_lm_studio_draft_model()
        expected_ctx = self._get_lm_studio_context_length()
        payload = self._fetch_lm_studio_v1_models(timeout=timeout)
        models = payload.get("models") or []

        matched_entries: List[Dict[str, Any]] = []
        matching_instances: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        matching_ids: List[str] = []

        for model_entry in models:
            key = str(model_entry.get("key") or "").strip()
            ident = str(model_entry.get("indexedModelIdentifier") or "").strip()
            exact_entry = (
                key == expected_model
                or (ident and ident.lower() == expected_model.lower())
            )
            entry_instances = model_entry.get("loaded_instances") or []
            entry_matched = exact_entry
            for inst in entry_instances:
                inst_id = str(inst.get("id") or "").strip()
                if exact_entry or inst_id == expected_model or inst_id.startswith(f"{expected_model}:"):
                    entry_matched = True
                    matching_instances.append((model_entry, inst))
                    if inst_id and inst_id not in matching_ids:
                        matching_ids.append(inst_id)
            if entry_matched:
                matched_entries.append(model_entry)

        alias_used = False
        if not matched_entries and self._allow_lm_studio_format_alias():
            for model_entry in models:
                if self._is_lm_studio_format_alias_match(expected_model, model_entry):
                    alias_used = True
                    matched_entries.append(model_entry)
                    for inst in model_entry.get("loaded_instances") or []:
                        inst_id = str(inst.get("id") or "").strip()
                        matching_instances.append((model_entry, inst))
                        if inst_id and inst_id not in matching_ids:
                            matching_ids.append(inst_id)

        target_entry = matched_entries[0] if matched_entries else None
        target_key = str(target_entry.get("key") or expected_model).strip() if target_entry else expected_model
        target_format = str(target_entry.get("format") or "").strip().lower() if target_entry else ""
        target_caps = (target_entry.get("capabilities") or {}) if target_entry else {}

        if target_entry is not None:
            self._resolved_lm_studio_configured_key = expected_model
            self._resolved_lm_studio_model = target_key
            self._resolved_lm_studio_format = target_format or None
            self._resolved_lm_studio_supports_reasoning_toggle = isinstance(target_caps.get("reasoning"), dict)

        if not matching_instances:
            avail_keys = [str(m.get("key") or "").strip() for m in models if m.get("key")]
            if target_entry is None:
                reason = (
                    f"Target model '{expected_model}' is not available or loaded in LM Studio"
                    + (f" (available: {', '.join(avail_keys)})" if avail_keys else "")
                )
            else:
                reason = f"Target model '{target_key}' is not loaded in LM Studio"
            return {
                "status": "NOT_LOADED",
                "matching_ids": [],
                "count": 0,
                "target_key": target_key,
                "target_format": target_format,
                "alias_used": alias_used,
                "require_speculative": self._should_require_speculative_draft(
                    model_format=target_format,
                    inst_engine="",
                    expected_draft=expected_draft,
                ),
                "reason": reason,
                "actual": None,
            }

        first_entry, first_inst = matching_instances[0]
        first_id = str(first_inst.get("id") or "").strip()
        first_cfg = first_inst.get("config") or {}
        first_format = str(first_entry.get("format") or target_format or "").strip().lower()
        first_engine = str(first_inst.get("engine") or "").strip().lower()
        first_caps = first_entry.get("capabilities") or target_caps or {}

        self._resolved_lm_studio_configured_key = expected_model
        self._resolved_lm_studio_model = first_id or target_key
        self._resolved_lm_studio_format = first_format or None
        self._resolved_lm_studio_engine = first_engine or None
        self._resolved_lm_studio_supports_reasoning_toggle = isinstance(first_caps.get("reasoning"), dict)

        require_speculative = self._should_require_speculative_draft(
            model_format=first_format,
            inst_engine=first_engine,
            expected_draft=expected_draft,
        )

        actual_summary = {
            "id": first_id,
            "key": str(first_entry.get("key") or target_key).strip(),
            "format": first_format,
            "engine": first_engine,
            "context_length": first_cfg.get("context_length"),
            "speculative_draft_simple": bool(first_cfg.get("speculative_draft_simple")),
            "speculative_draft_model": str(first_cfg.get("speculative_draft_model") or "").strip(),
            "speculative_required": require_speculative,
            "reasoning_toggle_supported": isinstance(first_caps.get("reasoning"), dict),
            "remaining_ttl_seconds": first_inst.get("remaining_ttl_seconds"),
        }

        if len(matching_instances) > 1:
            return {
                "status": "MISMATCH",
                "matching_ids": matching_ids,
                "count": len(matching_instances),
                "target_key": target_key,
                "target_format": first_format,
                "alias_used": alias_used,
                "require_speculative": require_speculative,
                "reason": f"Multiple instances loaded for '{target_key}' ({', '.join(matching_ids)})",
                "actual": actual_summary,
            }

        mismatches: List[str] = []
        valid_ids = {expected_model, target_key}
        if first_id not in valid_ids:
            mismatches.append(f"id='{first_id}' != '{target_key}'")
        if actual_summary["context_length"] != expected_ctx:
            mismatches.append(f"context_length={actual_summary['context_length']} != {expected_ctx}")
        if require_speculative:
            if not actual_summary["speculative_draft_simple"]:
                mismatches.append("speculative_draft_simple=False")
            if expected_draft and actual_summary["speculative_draft_model"].lower() != expected_draft.lower():
                mismatches.append(
                    f"speculative_draft_model='{actual_summary['speculative_draft_model']}' != '{expected_draft}'"
                )

        if not mismatches:
            return {
                "status": "MATCH",
                "matching_ids": matching_ids,
                "count": 1,
                "target_key": target_key,
                "target_format": first_format,
                "alias_used": alias_used,
                "require_speculative": require_speculative,
                "reason": "ok",
                "actual": actual_summary,
            }

        return {
            "status": "MISMATCH",
            "matching_ids": matching_ids,
            "count": 1,
            "target_key": target_key,
            "target_format": first_format,
            "alias_used": alias_used,
            "require_speculative": require_speculative,
            "reason": "; ".join(mismatches),
            "actual": actual_summary,
        }

    def ensure_lm_studio_model_ready(
        self,
        *,
        allow_recovery: Optional[bool] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """
        Verifies LM Studio has exactly one configured target instance loaded at the required
        context length (and GGUF speculative draft only when applicable) before inference.
        """
        if cancel_check is not None and cancel_check():
            return {"ok": False, "cancelled": True, "error": "Request cancelled"}

        cache_ttl = float(os.getenv("LM_STUDIO_PREFLIGHT_CACHE_TTL", "15.0"))
        cache_key = (
            self._get_lm_studio_base_url(),
            self._get_lm_studio_model(),
            self._get_lm_studio_draft_model(),
            self._get_lm_studio_context_length(),
            self._get_lm_studio_require_speculative(),
        )
        now_m = time.monotonic()
        if (
            cache_ttl > 0
            and self.last_lm_studio_readiness_ok is True
            and self._lm_studio_ready_cache_key == cache_key
            and (now_m - self._lm_studio_ready_cache_ts) < cache_ttl
        ):
            return {"ok": True, "recovered": False, "cached": True, "state": None}

        try:
            state = self._inspect_lm_studio_model_state(timeout=2.5)
        except Exception as exc:
            err = f"LM Studio preflight failed while checking /api/v1/models: {self._sanitize_error(exc)}"
            self.last_lm_studio_readiness_ok = False
            self.last_lm_studio_readiness_error = err
            self._lm_studio_ready_cache_ts = 0.0
            return {"ok": False, "error": err, "state": None}

        if state["status"] == "MATCH":
            self.last_lm_studio_readiness_ok = True
            self.last_lm_studio_readiness_error = None
            self._lm_studio_ready_cache_ts = time.monotonic()
            self._lm_studio_ready_cache_key = cache_key
            return {"ok": True, "recovered": False, "state": state}

        do_recover = (
            self._parse_bool(os.getenv("LM_STUDIO_AUTO_RECOVERY"), default=True)
            if allow_recovery is None
            else bool(allow_recovery)
        )
        if not do_recover:
            err = f"LM Studio model configuration mismatch ({state['reason']}); automatic recovery disabled."
            self.last_lm_studio_readiness_ok = False
            self.last_lm_studio_readiness_error = err
            return {"ok": False, "error": err, "state": state}

        acquired = _LM_STUDIO_RECOVERY_LOCK.acquire(timeout=90.0)
        if not acquired:
            err = "Timed out waiting for concurrent LM Studio recovery lock."
            self.last_lm_studio_readiness_ok = False
            self.last_lm_studio_readiness_error = err
            return {"ok": False, "error": err, "state": state}

        try:
            if cancel_check is not None and cancel_check():
                return {"ok": False, "cancelled": True, "error": "Request cancelled"}

            recheck = self._inspect_lm_studio_model_state(timeout=2.5)
            if recheck["status"] == "MATCH":
                self.last_lm_studio_readiness_ok = True
                self.last_lm_studio_readiness_error = None
                self._lm_studio_ready_cache_ts = time.monotonic()
                self._lm_studio_ready_cache_key = cache_key
                return {"ok": True, "recovered": False, "state": recheck}

            lms_cli = self._get_lms_cli_path()
            if not (lms_cli and os.path.isfile(lms_cli) and os.access(lms_cli, os.X_OK)):
                err = (
                    f"LM Studio CLI not executable at '{lms_cli}'; refusing inference on misconfigured model "
                    f"({recheck['reason']})."
                )
                self.last_lm_studio_readiness_ok = False
                self.last_lm_studio_readiness_error = err
                return {"ok": False, "error": err, "state": recheck}

            expected_model = recheck.get("target_key") or self._get_lm_studio_model()
            expected_draft = self._get_lm_studio_draft_model()
            expected_ctx = self._get_lm_studio_context_length()
            require_speculative = bool(recheck.get("require_speculative"))

            if recheck["matching_ids"]:
                logger.warning(
                    "LM Studio preflight detected misconfigured %s (%s); unloading target instance(s) %s.",
                    expected_model,
                    recheck["reason"],
                    recheck["matching_ids"],
                )
                for unload_id in recheck["matching_ids"]:
                    try:
                        res_unload = subprocess.run(
                            [lms_cli, "unload", unload_id],
                            timeout=15.0,
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        err = f"Timed out unloading LM Studio instance '{unload_id}'."
                        self.last_lm_studio_readiness_ok = False
                        self.last_lm_studio_readiness_error = err
                        return {"ok": False, "error": err, "state": recheck}
                    if res_unload.returncode != 0:
                        detail = (res_unload.stderr or res_unload.stdout or "").strip()
                        err = f"Failed to unload LM Studio instance '{unload_id}': {detail}"
                        self.last_lm_studio_readiness_ok = False
                        self.last_lm_studio_readiness_error = err
                        return {"ok": False, "error": err, "state": recheck}

                unload_deadline = time.monotonic() + 10.0
                cleared = False
                while time.monotonic() < unload_deadline:
                    if cancel_check is not None and cancel_check():
                        return {"ok": False, "cancelled": True, "error": "Request cancelled"}
                    post_unload = self._inspect_lm_studio_model_state(timeout=2.5)
                    if post_unload["status"] == "NOT_LOADED":
                        cleared = True
                        break
                    time.sleep(0.5)
                if not cleared:
                    err = "Conflicting LM Studio instances remained loaded after unload."
                    self.last_lm_studio_readiness_ok = False
                    self.last_lm_studio_readiness_error = err
                    return {"ok": False, "error": err, "state": recheck}

            logger.warning(
                "Reloading LM Studio model %s (format=%s, context=%d, speculative=%s) via CLI...",
                expected_model,
                recheck.get("target_format") or "auto",
                expected_ctx,
                expected_draft if require_speculative else "none",
            )
            load_cmd = [
                lms_cli,
                "load",
                expected_model,
                "--context-length",
                str(expected_ctx),
                "--identifier",
                expected_model,
                "-y",
            ]
            if require_speculative and expected_draft:
                load_cmd.extend([
                    "--speculative-draft-simple",
                    "--speculative-draft-model",
                    expected_draft,
                ])
            try:
                res_load = subprocess.run(
                    load_cmd,
                    timeout=90.0,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                err = f"Timed out loading LM Studio model '{expected_model}' via CLI."
                self.last_lm_studio_readiness_ok = False
                self.last_lm_studio_readiness_error = err
                return {"ok": False, "error": err, "state": recheck}

            if res_load.returncode != 0:
                detail = (res_load.stderr or res_load.stdout or "").strip()
                err = f"Failed to load LM Studio model '{expected_model}' via CLI: {detail}"
                self.last_lm_studio_readiness_ok = False
                self.last_lm_studio_readiness_error = err
                return {"ok": False, "error": err, "state": recheck}

            verify_deadline = time.monotonic() + 10.0
            final_state = None
            while time.monotonic() < verify_deadline:
                if cancel_check is not None and cancel_check():
                    return {"ok": False, "cancelled": True, "error": "Request cancelled"}
                final_state = self._inspect_lm_studio_model_state(timeout=2.5)
                if final_state["status"] == "MATCH":
                    self.last_lm_studio_readiness_ok = True
                    self.last_lm_studio_readiness_error = None
                    self._lm_studio_ready_cache_ts = time.monotonic()
                    self._lm_studio_ready_cache_key = cache_key
                    logger.info(
                        "LM Studio recovery verified '%s' (context_length=%s, format=%s).",
                        expected_model,
                        expected_ctx,
                        final_state.get("target_format") or "auto",
                    )
                    return {"ok": True, "recovered": True, "state": final_state}
                time.sleep(0.5)

            reason = final_state["reason"] if final_state else "verification_unavailable"
            err = f"LM Studio post-recovery verification failed ({reason}); refusing inference."
            self.last_lm_studio_readiness_ok = False
            self.last_lm_studio_readiness_error = err
            return {"ok": False, "error": err, "state": final_state}
        finally:
            _LM_STUDIO_RECOVERY_LOCK.release()

    def _should_run_lm_studio_preflight(self) -> bool:
        if self._get_primary_provider() != "lm_studio":
            return False
        if not self._parse_bool(os.getenv("LM_STUDIO_STRICT_PREFLIGHT"), default=True):
            return False
        if os.getenv("PYTEST_CURRENT_TEST") and not self._parse_bool(
            os.getenv("LM_STUDIO_PREFLIGHT_IN_TESTS"), default=False
        ):
            return False
        return (
            (
                urllib.request.urlopen is _ORIG_URLLIB_OPEN
                and isinstance(self._get_http_session(), requests.Session)
            )
            or self._parse_bool(os.getenv("LM_STUDIO_PREFLIGHT_IN_TESTS"), default=False)
        )

    def preload_lm_studio_model_async(self, *, force: bool = False) -> bool:
        """
        Triggers non-blocking background LM Studio model verification/loading via
        ensure_lm_studio_model_ready(). Deduplicates concurrent Start requests and
        shares _LM_STUDIO_RECOVERY_LOCK with inference preflight.
        """
        global _LM_STUDIO_PRELOAD_IN_FLIGHT
        if not force and not self._should_run_lm_studio_preflight():
            return False

        with _LM_STUDIO_PRELOAD_GUARD:
            if _LM_STUDIO_PRELOAD_IN_FLIGHT or _LM_STUDIO_RECOVERY_LOCK.locked():
                return False
            _LM_STUDIO_PRELOAD_IN_FLIGHT = True

        def _worker() -> None:
            global _LM_STUDIO_PRELOAD_IN_FLIGHT
            try:
                res = self.ensure_lm_studio_model_ready()
                if not res.get("ok"):
                    logger.warning(
                        "Background LM Studio preload did not complete cleanly: %s",
                        res.get("error"),
                    )
            except Exception as exc:
                logger.warning(
                    "Unexpected error during background LM Studio preload: %s",
                    self._sanitize_error(exc),
                )
            finally:
                with _LM_STUDIO_PRELOAD_GUARD:
                    _LM_STUDIO_PRELOAD_IN_FLIGHT = False

        try:
            thread = threading.Thread(
                target=_worker,
                name="lmstudio-session-preload",
                daemon=True,
            )
            thread.start()
            return True
        except Exception as exc:
            with _LM_STUDIO_PRELOAD_GUARD:
                _LM_STUDIO_PRELOAD_IN_FLIGHT = False
            logger.warning(
                "Could not launch background LM Studio preload thread: %s",
                self._sanitize_error(exc),
            )
            return False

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

    def _resolve_lm_studio_max_tokens(self, max_tokens: int, model_name: Optional[str] = None) -> int:
        raw = (os.getenv("LM_STUDIO_MAX_TOKENS") or "").strip()
        if raw:
            try:
                parsed = int(raw)
                if parsed > 0:
                    return parsed
            except ValueError:
                pass
        if max_tokens > 16 and self._lm_studio_forces_reasoning(model_name):
            return max(max_tokens, 640)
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
        record_backoff: bool = True,
    ) -> Tuple[bool, str]:
        """Normalizes LM Studio / llama-server local HTTP errors with short recovery backoff (10-15s).
        Returns (should_retry, sanitized_error)."""
        label = "llama-server" if provider_name == "llama_server" else "LM Studio"

        def _set_backoff(secs: float) -> None:
            if not record_backoff:
                return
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
            err_str = f"{label} request timed out"
            self.last_error = err_str
            _set_backoff(15.0)
            if record_backoff:
                logger.warning("%s. Backing off for 15s.", err_str)
            else:
                logger.warning("%s (backoff skipped).", err_str)
            return False, err_str
        if isinstance(exc, ConnectionRefusedError) or "connection refused" in raw_lower:
            err_str = f"{label} connection refused"
            self.last_error = err_str
            _set_backoff(12.0)
            if record_backoff:
                logger.warning("%s. Backing off for 12s.", err_str)
            else:
                logger.warning("%s (backoff skipped).", err_str)
            return False, err_str
        if (
            isinstance(exc, ConnectionResetError)
            or "remotedisconnected" in type(exc).__name__.lower()
            or "remotedisconnected" in raw_lower
            or "connection reset" in raw_lower
        ):
            err_str = self._sanitize_error(f"{label} connection reset: {raw_msg or type(exc).__name__}")
            self.last_error = err_str
            if attempt + 1 < attempts:
                logger.warning("%s connection reset; retrying once.", label)
                return True, err_str
            _set_backoff(10.0)
            if record_backoff:
                logger.warning("%s. Backing off for 10s.", err_str)
            else:
                logger.warning("%s (backoff skipped).", err_str)
            return False, err_str

        if "stream error:" in raw_lower or isinstance(exc, requests.RequestException):
            err_str = self._sanitize_error(f"{label} error: {raw_msg}")
            self.last_error = err_str
            if attempt + 1 < attempts and (
                "tool_call_parse_error" in raw_lower
                or isinstance(exc, (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError))
            ):
                logger.warning("%s transient transport error (%s); retrying once.", label, type(exc).__name__)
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
    def _sanitize_gemini_schema(
        cls,
        schema: Any,
        defs: Optional[Dict[str, Any]] = None,
        *,
        uppercase_types: bool = True,
    ) -> Dict[str, Any]:
        """Converts standard JSON Schema / Pydantic v2 schema to Gemini or Interactions tool schema."""
        if not isinstance(schema, dict):
            return {"type": "OBJECT" if uppercase_types else "object"}
        root_defs = defs or schema.get("$defs") or schema.get("definitions") or {}

        if "$ref" in schema and isinstance(schema["$ref"], str):
            ref_name = schema["$ref"].rsplit("/", 1)[-1]
            if ref_name in root_defs:
                return cls._sanitize_gemini_schema(
                    root_defs[ref_name], root_defs, uppercase_types=uppercase_types
                )

        if "anyOf" in schema and isinstance(schema["anyOf"], list):
            non_null = [s for s in schema["anyOf"] if isinstance(s, dict) and s.get("type") != "null"]
            chosen = (
                cls._sanitize_gemini_schema(non_null[0], root_defs, uppercase_types=uppercase_types)
                if non_null
                else {"type": "STRING" if uppercase_types else "string"}
            )
            if uppercase_types and any(isinstance(s, dict) and s.get("type") == "null" for s in schema["anyOf"]):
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
            out["type"] = type_map.get(raw_type.lower(), raw_type.upper()) if uppercase_types else raw_type.lower()
        elif "properties" in schema:
            out["type"] = "OBJECT" if uppercase_types else "object"

        allowed_keys = ("description", "enum", "required", "nullable") if uppercase_types else ("description", "enum", "required")
        for k in allowed_keys:
            if k in schema and schema[k] is not None:
                if k == "enum":
                    out["enum"] = [str(v) for v in schema["enum"]]
                else:
                    out[k] = schema[k]

        if "properties" in schema and isinstance(schema["properties"], dict):
            out["properties"] = {
                pname: cls._sanitize_gemini_schema(pschema, root_defs, uppercase_types=uppercase_types)
                for pname, pschema in schema["properties"].items()
            }
        if "items" in schema and isinstance(schema["items"], dict):
            out["items"] = cls._sanitize_gemini_schema(
                schema["items"], root_defs, uppercase_types=uppercase_types
            )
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
            model = self._get_effective_lm_studio_model()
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
        record_backoff: bool = True,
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
                record_backoff=record_backoff,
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
        record_backoff: bool = True,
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
        primary_res: Dict[str, Any] = {}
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
                record_backoff=record_backoff,
            )
            primary_res = res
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
            "primary_finish_reason": primary_res.get("finish_reason"),
            "provider": None,
            "model": None,
            "primary_provider": primary,
            "fallback_enabled": fallback_enabled,
            "fallback_attempted": fallback_attempted,
            "fallback_provider": fallback_provider_used,
            "primary_error": primary_error,
            "usage": primary_res.get("usage"),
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
        record_backoff: bool = True,
    ) -> Dict[str, Any]:
        url, headers, model, eff_timeout = self._get_openai_compat_config(
            provider_name, timeout=timeout, default_groq_timeout=6.0
        )

        use_session = (
            provider_name in ("lm_studio", "llama_server")
            and urllib.request.urlopen is _ORIG_URLLIB_OPEN
        )
        should_preflight_lm_studio = (
            provider_name == "lm_studio" and self._should_run_lm_studio_preflight()
        )
        if should_preflight_lm_studio:
            preflight = self.ensure_lm_studio_model_ready(cancel_check=cancel_check)
            if preflight.get("cancelled"):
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
            if not preflight.get("ok"):
                err_msg = self._sanitize_error(
                    preflight.get("error") or "LM Studio model configuration check failed"
                )
                self.last_error = err_msg
                logger.error("Blocking LM Studio inference due to configuration guard: %s", err_msg)
                return {
                    "ok": False,
                    "content": "",
                    "tool_calls": [],
                    "finish_reason": "LM_STUDIO_MISCONFIGURED",
                    "provider": provider_name,
                    "model": model,
                    "provider_opaque": {},
                    "error": err_msg,
                }
            model = self._get_effective_lm_studio_model()

        t_prep0 = time.perf_counter()
        openai_messages = self._build_openai_messages(system_prompt, messages)
        eff_max_tokens = (
            self._resolve_lm_studio_max_tokens(max_tokens, model_name=model)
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
                        e,
                        model,
                        attempt=attempt,
                        attempts=attempts,
                        provider_name=provider_name,
                        record_backoff=record_backoff,
                    )
                    if should_retry and use_session:
                        try:
                            old_sess = getattr(self._http_local, "session", None)
                            if old_sess is not None:
                                old_sess.close()
                        except Exception:
                            pass
                        self._http_local.session = None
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

    def prefill_with_tools(
        self,
        *,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        timeout: float = 5.0,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """
        Executes a strictly read-only prompt prefill (max_tokens=0, cache_prompt=True)
        against llama_server / lm_studio. Discards any 1-token output and NEVER returns
        or executes tool_calls.
        """
        provider_name = self._get_primary_provider()
        if provider_name not in ("llama_server", "lm_studio"):
            return {"ok": False, "prefill_only": True, "skipped": True, "reason": f"unsupported_provider:{provider_name}"}
        if not self._is_provider_configured(provider_name):
            return {"ok": False, "prefill_only": True, "skipped": True, "reason": "not_configured"}
        if cancel_check is not None and cancel_check():
            return {"ok": False, "prefill_only": True, "cancelled": True}

        url, headers, model, _ = self._get_openai_compat_config(
            provider_name, timeout=timeout, default_groq_timeout=timeout
        )
        openai_messages = self._build_openai_messages(system_prompt, messages)
        openai_tools = self._build_openai_tools(tools or [])
        payload: Dict[str, Any] = {
            "model": model,
            "messages": openai_messages,
            "temperature": 0.0,
            "max_tokens": 0,
            "stream": False,
            "cache_prompt": True,
        }
        eff_reasoning = self._get_lm_studio_reasoning_effort()
        if eff_reasoning is not None:
            payload["reasoning_effort"] = eff_reasoning
            if eff_reasoning == "none":
                payload["enable_thinking"] = False
        if openai_tools:
            payload["tools"] = openai_tools
            payload["tool_choice"] = "auto"

        t0 = time.perf_counter()
        try:
            body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            sess = self._get_http_session()
            resp = sess.post(url, data=body_bytes, headers=headers, timeout=timeout)
            dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "prefill_only": True,
                    "duration_ms": dur_ms,
                    "error": f"HTTP {resp.status_code}",
                }
            data = resp.json() if resp.content else {}
            timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            pt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
            return {
                "ok": True,
                "prefill_only": True,
                "provider": provider_name,
                "model": data.get("model") or model,
                "duration_ms": dur_ms,
                "cache_n": timings.get("cache_n", pt_details.get("cached_tokens")),
                "prompt_n": timings.get("prompt_n"),
                "prompt_ms": timings.get("prompt_ms"),
                "prompt_tokens": usage.get("prompt_tokens"),
            }
        except Exception as exc:
            return {
                "ok": False,
                "prefill_only": True,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": self._sanitize_error(exc),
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
