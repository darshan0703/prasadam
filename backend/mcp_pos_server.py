"""
Standalone Local MCP Server (stdio JSON-RPC 2.0) for TheAtom Prasadam POS Tools.

Exposes the nine existing Prasadam POS tools from `backend/cashier_tools.py`
to LM Studio / local LLM clients (e.g., Qwen3.5 4B) inside an isolated benchmark
session without importing FastAPI, TTS, or modifying any production backend files.

Important STDIO invariant:
- Standard output carries strictly newline-delimited JSON-RPC 2.0 MCP frames.
- All logging, diagnostics, and redirected prints go to standard error.
"""

from __future__ import annotations

import ast
import copy
import fcntl
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

# Ensure backend directory is importable regardless of launch working directory
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Preserve raw binary stdout strictly for MCP JSON-RPC frames and redirect all
# text logging / incidental stdout writes to stderr before importing backend modules.
_PROTO_OUT = sys.stdout.buffer
sys.stdout = sys.stderr

logging.basicConfig(
    level=os.getenv("PRASADAM_MCP_LOG_LEVEL", "WARNING").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
    force=True,
)
logger = logging.getLogger("prasadam.mcp_pos_server")

from dotenv import load_dotenv

load_dotenv(BACKEND_DIR / ".env", override=False)

from menu_data import SECTION_ITEMS_DB  # noqa: E402
from conversation_memory import DialogueTurn, SessionConversationMemory  # noqa: E402
from cashier_tools import (  # noqa: E402
    TOOL_DECLARATIONS,
    TurnExecutionContext,
    apply_cart_actions,
    calculate_cart_totals,
)

MCP_SERVER_NAME = "prasadam-pos"
MCP_SERVER_VERSION = "1.0.0"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
DEFAULT_MCP_STATE_DIR = "/tmp/prasadam_mcp_sessions"
STATE_SCHEMA_VERSION = 1


class CorruptedSessionStateError(RuntimeError):
    """Raised when an existing persistent session JSON file fails integrity validation."""


def resolve_state_dir(explicit_dir: Optional[str] = None) -> Path:
    raw = explicit_dir if explicit_dir is not None else os.getenv("PRASADAM_MCP_STATE_DIR", "")
    chosen = (raw or "").strip() or DEFAULT_MCP_STATE_DIR
    return Path(chosen).expanduser().resolve()


def sanitize_session_filename_stem(session_id: str) -> str:
    """
    Maps a session ID deterministically to a safe filename stem (no extension).
    Preserves clean alphanumeric/dot/underscore/hyphen IDs verbatim (e.g. 'qwen-benchmark-session')
    and sanitizes + hashes any non-safe or traversal-like IDs so distinct IDs never collide.
    """
    raw = (session_id or "").strip() or "qwen-benchmark-session"
    if re.fullmatch(r"[A-Za-z0-9._-]+", raw) and raw not in (".", "..") and len(raw) <= 96 and not raw.startswith("."):
        return raw
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-") or "session"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"{cleaned[:64]}_{digest}"


def load_canonical_catalogue() -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """
    Loads authoritative Prasadam catalogue structures without importing backend/api.py
    (avoiding FastAPI app instantiation, static mounts, TTS, and LLM adapter startup).
    Reuses SECTION_ITEMS_DB from menu_data.py and extracts the literal MENU_STRUCTURE
    definition from api.py via AST inspection so zero menu data is duplicated.
    """
    api_path = BACKEND_DIR / "api.py"
    tree = ast.parse(api_path.read_text(encoding="utf-8"), filename=str(api_path))
    menu_structure: Optional[List[Dict[str, Any]]] = None
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "MENU_STRUCTURE"
        ):
            menu_structure = ast.literal_eval(node.value)
            break

    if not isinstance(menu_structure, list) or not menu_structure:
        raise RuntimeError(f"Failed to load MENU_STRUCTURE from {api_path}")

    all_items_by_id: Dict[str, Dict[str, Any]] = {}
    for sec_id, items in SECTION_ITEMS_DB.items():
        for item in items:
            all_items_by_id[item["id"]] = {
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

    section_items_db: Dict[str, List[Dict[str, Any]]] = {}
    for sec_id, items in SECTION_ITEMS_DB.items():
        matched = [all_items_by_id[it["id"]] for it in items if it.get("id") in all_items_by_id]
        if matched:
            section_items_db[sec_id] = matched

    return all_items_by_id, menu_structure, section_items_db


class StandalonePrasadamMCPAdapter:
    """
    Isolated single-session benchmark host for the 9 Prasadam POS tools.

    Maintains durable session memory, cart, order records, clarification state,
    browse selection, and UI navigation state persisted atomically per session_id
    so LM Studio plugin process restarts restore the exact same benchmark session,
    while constructing a fresh TurnExecutionContext per tool invocation so cross-turn
    repeat orders are not blocked by intra-turn deduplication signatures.
    """

    def __init__(
        self,
        session_id: Optional[str] = None,
        *,
        state_dir: Optional[str] = None,
        reset_on_init: Optional[bool] = None,
    ):
        env_sid = (os.getenv("PRASADAM_SESSION_ID") or "").strip()
        self.session_id: str = (session_id or env_sid or "qwen-benchmark-session").strip()
        self.all_items, self.menu_structure, self.section_items_db = load_canonical_catalogue()
        self._lock = threading.RLock()

        self.state_dir: Path = resolve_state_dir(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.safe_session_id: str = sanitize_session_filename_stem(self.session_id)
        self.state_path: Path = (self.state_dir / f"{self.safe_session_id}.json").resolve()
        if self.state_path.parent != self.state_dir:
            raise ValueError(f"Unsafe resolved session path: {self.state_path}")
        self.lock_path: Path = self.state_path.with_suffix(".lock")

        self.cart: List[Dict[str, Any]] = []
        self.orders_store: Dict[str, Dict[str, Any]] = {}
        self.memory = SessionConversationMemory(session_id=self.session_id)
        self.session_state: Dict[str, Any] = self._build_state_dict()
        self._corrupted_state_error: Optional[str] = None

        env_reset = (os.getenv("PRASADAM_MCP_RESET_SESSION") or "").strip().lower() in {"1", "true", "yes"}
        should_reset = env_reset if reset_on_init is None else bool(reset_on_init)

        with self._session_locked():
            if should_reset:
                self._reset_session_locked()
            else:
                try:
                    self._load_state_locked()
                except CorruptedSessionStateError as exc:
                    self._corrupted_state_error = str(exc)

    @contextmanager
    def _session_locked(self) -> Iterator[None]:
        """Serializes both intra-process threads and multi-process access to the session file."""
        with self._lock:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with open(self.lock_path, "a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _init_clean_in_memory(self) -> None:
        self.cart = []
        self.orders_store = {}
        self.memory = SessionConversationMemory(session_id=self.session_id)
        self.session_state = self._build_state_dict()
        self._corrupted_state_error = None

    def _reset_session_locked(self) -> None:
        self._init_clean_in_memory()
        if self.state_path.exists():
            self.state_path.unlink()

    def reset_session(self) -> None:
        """Explicitly clears the persisted benchmark session file and resets memory."""
        with self._session_locked():
            self._reset_session_locked()

    def _serialize_memory(self) -> Dict[str, Any]:
        mem = self.memory
        return {
            "max_turns": int(mem.max_turns),
            "dialogue_turns": [t.model_dump() for t in mem.dialogue_turns],
            "active_screen": mem.active_screen,
            "active_category": mem.active_category,
            "active_section": mem.active_section,
            "recently_discussed_items": list(mem.recently_discussed_items),
            "selected_item_id": mem.selected_item_id,
            "last_added_item_id": mem.last_added_item_id,
            "last_action_result": mem.last_action_result,
            "pending_clarification": mem.pending_clarification,
            "browse_selection": mem.browse_selection,
            "pending_order_quantity": int(mem.pending_order_quantity),
            "customer_preferences": dict(mem.customer_preferences),
            "last_options_shown": list(mem.last_options_shown),
            "cheapest_item": mem.cheapest_item,
            "rejected_items": list(mem.rejected_items),
            "pending_checkout": bool(mem.pending_checkout),
            "pending_clear_cart": bool(mem.pending_clear_cart),
            "last_order_number": mem.last_order_number,
            "conversational_phase": mem.conversational_phase,
            "customer_language": mem.customer_language,
            "language_preference": mem.language_preference,
            "last_input_modality": mem.last_input_modality,
            "gemini_interaction_id": mem.gemini_interaction_id,
            "gemini_interaction_updated_at": mem.gemini_interaction_updated_at,
            "created_at": float(mem.created_at),
            "updated_at": float(mem.updated_at),
        }

    def _serialize_state_payload(self) -> Dict[str, Any]:
        return {
            "version": STATE_SCHEMA_VERSION,
            "session_id": self.session_id,
            "saved_at": time.time(),
            "cart": [dict(i) for i in self.cart],
            "orders_store": dict(self.orders_store),
            "memory": self._serialize_memory(),
        }

    def _validate_and_apply_state(self, raw_text: str) -> None:
        if not raw_text.strip():
            raise CorruptedSessionStateError("Session state file is empty.")
        try:
            payload = json.loads(raw_text)
        except Exception as exc:
            raise CorruptedSessionStateError(f"Invalid JSON in session state file: {exc}") from exc

        if not isinstance(payload, dict):
            raise CorruptedSessionStateError("Session state root must be a JSON object.")
        if payload.get("version") != STATE_SCHEMA_VERSION:
            raise CorruptedSessionStateError(f"Unsupported session state version: {payload.get('version')!r}")
        if payload.get("session_id") != self.session_id:
            raise CorruptedSessionStateError(
                f"Session ID mismatch: expected {self.session_id!r}, got {payload.get('session_id')!r}"
            )

        raw_cart = payload.get("cart")
        raw_orders = payload.get("orders_store")
        raw_mem = payload.get("memory")
        if not isinstance(raw_cart, list) or not all(isinstance(it, dict) for it in raw_cart):
            raise CorruptedSessionStateError("'cart' must be a list of item dicts.")
        for it in raw_cart:
            if not (it.get("id") or it.get("item_id")):
                raise CorruptedSessionStateError("Cart entry missing item id.")
            qty = it.get("quantity", 1)
            price = it.get("price", 0)
            if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
                raise CorruptedSessionStateError(f"Invalid cart line quantity: {qty!r}")
            if not isinstance(price, (int, float)) or isinstance(price, bool) or price < 0:
                raise CorruptedSessionStateError(f"Invalid cart line price: {price!r}")

        if not isinstance(raw_orders, dict):
            raise CorruptedSessionStateError("'orders_store' must be a JSON object.")
        if not isinstance(raw_mem, dict):
            raise CorruptedSessionStateError("'memory' must be a JSON object.")

        raw_turns = raw_mem.get("dialogue_turns", [])
        if not isinstance(raw_turns, list):
            raise CorruptedSessionStateError("'memory.dialogue_turns' must be a list.")
        try:
            turns = [DialogueTurn.model_validate(t) for t in raw_turns]
        except Exception as exc:
            raise CorruptedSessionStateError(f"Invalid dialogue turn entry: {exc}") from exc

        max_turns = raw_mem.get("max_turns", 8)
        pending_qty = raw_mem.get("pending_order_quantity", 1)
        if not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns <= 0:
            raise CorruptedSessionStateError(f"Invalid memory.max_turns: {max_turns!r}")
        if not isinstance(pending_qty, int) or isinstance(pending_qty, bool) or pending_qty <= 0:
            raise CorruptedSessionStateError(f"Invalid memory.pending_order_quantity: {pending_qty!r}")

        active_screen = raw_mem.get("active_screen", "home")
        if not isinstance(active_screen, str) or not active_screen:
            raise CorruptedSessionStateError(f"Invalid memory.active_screen: {active_screen!r}")

        for list_key in ("recently_discussed_items", "last_options_shown", "rejected_items"):
            val = raw_mem.get(list_key, [])
            if not isinstance(val, list):
                raise CorruptedSessionStateError(f"'memory.{list_key}' must be a list.")
        for dict_key in ("customer_preferences",):
            val = raw_mem.get(dict_key, {})
            if not isinstance(val, dict):
                raise CorruptedSessionStateError(f"'memory.{dict_key}' must be an object.")
        for opt_dict_key in ("last_action_result", "pending_clarification", "browse_selection", "cheapest_item"):
            val = raw_mem.get(opt_dict_key)
            if val is not None and not isinstance(val, dict):
                raise CorruptedSessionStateError(f"'memory.{opt_dict_key}' must be an object or null.")

        mem = SessionConversationMemory(session_id=self.session_id, max_turns=max_turns)
        mem.dialogue_turns = turns
        mem.active_screen = active_screen
        mem.active_category = raw_mem.get("active_category")
        mem.active_section = raw_mem.get("active_section")
        mem.recently_discussed_items = list(raw_mem.get("recently_discussed_items", []))
        mem.selected_item_id = raw_mem.get("selected_item_id")
        mem.last_added_item_id = raw_mem.get("last_added_item_id")
        mem.last_action_result = copy.deepcopy(raw_mem.get("last_action_result"))
        mem.pending_clarification = copy.deepcopy(raw_mem.get("pending_clarification"))
        mem.browse_selection = copy.deepcopy(raw_mem.get("browse_selection"))
        mem.pending_order_quantity = pending_qty
        mem.customer_preferences = copy.deepcopy(raw_mem.get("customer_preferences", {}))
        mem.last_options_shown = copy.deepcopy(raw_mem.get("last_options_shown", []))
        mem.cheapest_item = copy.deepcopy(raw_mem.get("cheapest_item"))
        mem.rejected_items = list(raw_mem.get("rejected_items", []))
        mem.pending_checkout = bool(raw_mem.get("pending_checkout", False))
        mem.pending_clear_cart = bool(raw_mem.get("pending_clear_cart", False))
        mem.last_order_number = raw_mem.get("last_order_number")
        mem.conversational_phase = str(raw_mem.get("conversational_phase") or "browsing")
        mem.customer_language = str(raw_mem.get("customer_language") or "en")
        mem.language_preference = str(raw_mem.get("language_preference") or "AUTO")
        mem.last_input_modality = raw_mem.get("last_input_modality")
        mem.gemini_interaction_id = raw_mem.get("gemini_interaction_id")
        mem.gemini_interaction_updated_at = raw_mem.get("gemini_interaction_updated_at")
        mem.created_at = float(raw_mem.get("created_at") or time.time())
        mem.updated_at = float(raw_mem.get("updated_at") or time.time())

        self.cart = [dict(i) for i in raw_cart]
        self.orders_store = copy.deepcopy(raw_orders)
        self.memory = mem
        self.session_state = self._build_state_dict()
        self._corrupted_state_error = None

    def _load_state_locked(self) -> None:
        if not self.state_path.exists():
            self._init_clean_in_memory()
            return
        try:
            raw_text = self.state_path.read_text(encoding="utf-8")
            self._validate_and_apply_state(raw_text)
        except CorruptedSessionStateError as exc:
            logger.error("Corrupted MCP session file '%s': %s", self.state_path, exc)
            raise
        except Exception as exc:
            logger.error("Failed reading MCP session file '%s': %s", self.state_path, exc)
            raise CorruptedSessionStateError(f"Unreadable session state file: {exc}") from exc

    def _save_state_locked(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        payload = self._serialize_state_payload()
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.state_dir),
                prefix=f".{self.safe_session_id}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = tmp_file.name
                tmp_file.write(serialized)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, self.state_path)
            tmp_path = None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def _build_state_dict(self) -> Dict[str, Any]:
        state = self.memory.to_state_dict()
        state["offline_cart"] = list(self.cart)
        return state

    def _mutate_benchmark_cart(self, actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        with self._lock:
            snapshot = apply_cart_actions(self.cart, actions, self.all_items)
            self.cart = [dict(item) for item in snapshot.get("cart", [])]
            self.session_state["offline_cart"] = list(self.cart)
            return snapshot

    def list_mcp_tools(self) -> List[Dict[str, Any]]:
        """Returns all 9 existing POS tool declarations unchanged for MCP tools/list."""
        tools: List[Dict[str, Any]] = []
        for decl in TOOL_DECLARATIONS:
            tools.append({
                "name": decl["name"],
                "description": decl.get("description", ""),
                "inputSchema": copy.deepcopy(decl.get("parameters") or {"type": "object", "properties": {}}),
            })
        return tools

    def call_mcp_tool(self, name: str, raw_args: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Executes a single MCP tools/call with durable load-execute-save persistence."""
        with self._session_locked():
            try:
                self._load_state_locked()
            except CorruptedSessionStateError as exc:
                self._corrupted_state_error = str(exc)
                err_payload = {
                    "success": False,
                    "corrupted_state": True,
                    "error": (
                        f"Session state file '{self.state_path}' is corrupted ({exc}). "
                        "Refusing to discard state silently or treat this session as empty."
                    ),
                }
                return {
                    "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                    "isError": True,
                }

            self.session_state = self._build_state_dict()
            ctx = TurnExecutionContext(
                session_id=self.session_id,
                all_items=self.all_items,
                menu_structure=self.menu_structure,
                section_items_db=self.section_items_db,
                initial_cart=self.cart,
                cart_mutator=self._mutate_benchmark_cart,
                orders_store=self.orders_store,
                memory=self.memory,
                state=self.session_state,
            )
            ctx.begin_round()
            try:
                result = ctx.execute_tool(name, raw_args if isinstance(raw_args, dict) else {})
            except Exception as exc:
                logger.exception("Unhandled error in MCP tool '%s'", name)
                result = {"success": False, "error": f"Tool execution error for '{name}': {exc}"}

            self.session_state = self._build_state_dict()
            self._save_state_locked()
            is_error = (
                result.get("success") is False
                and result.get("partial_success") is not True
            )
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(result, ensure_ascii=False),
                    }
                ],
                "isError": bool(is_error),
            }


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Optional[Any] = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class StdioMCPServer:
    """Minimal, spec-compliant JSON-RPC 2.0 stdio transport for MCP."""

    def __init__(self, adapter: Optional[StandalonePrasadamMCPAdapter] = None):
        self.adapter = adapter or StandalonePrasadamMCPAdapter()

    def handle_request(self, message: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(message, dict):
            return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object.")

        has_id = "id" in message
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params")

        if not isinstance(method, str) or not method:
            return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method.") if has_id else None

        # Notifications (no id) require no response per JSON-RPC 2.0 / MCP spec
        if not has_id:
            return None

        if params is not None and not isinstance(params, dict):
            return _jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object.")
        params_dict: Dict[str, Any] = params or {}

        if method == "initialize":
            client_proto = params_dict.get("protocolVersion")
            negotiated_proto = (
                client_proto
                if isinstance(client_proto, str) and client_proto in SUPPORTED_PROTOCOL_VERSIONS
                else DEFAULT_PROTOCOL_VERSION
            )
            return _jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated_proto,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": MCP_SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return _jsonrpc_result(req_id, {"tools": self.adapter.list_mcp_tools()})

        if method == "tools/call":
            tool_name = params_dict.get("name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                return _jsonrpc_error(req_id, -32602, "Invalid params: 'name' must be a non-empty string.")
            raw_args = params_dict.get("arguments")
            if raw_args is not None and not isinstance(raw_args, dict):
                return _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be a JSON object.")
            call_result = self.adapter.call_mcp_tool(tool_name, raw_args or {})
            return _jsonrpc_result(req_id, call_result)

        return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    @staticmethod
    def _write_frame(payload: Dict[str, Any]) -> None:
        encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        _PROTO_OUT.write(encoded)
        _PROTO_OUT.flush()

    def serve_forever(self) -> int:
        logger.info("Starting %s MCP stdio server (session=%s)", MCP_SERVER_NAME, self.adapter.session_id)
        try:
            while True:
                raw_line = sys.stdin.buffer.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception as exc:
                    self._write_frame(_jsonrpc_error(None, -32700, f"Parse error: {exc}"))
                    continue

                if isinstance(msg, list):
                    if not msg:
                        self._write_frame(_jsonrpc_error(None, -32600, "Invalid Request: empty batch."))
                        continue
                    responses = []
                    for item in msg:
                        resp = self.handle_request(item)
                        if resp is not None:
                            responses.append(resp)
                    if responses:
                        self._write_frame(responses)  # type: ignore[arg-type]
                    continue

                resp = self.handle_request(msg)
                if resp is not None:
                    self._write_frame(resp)
        except KeyboardInterrupt:
            logger.info("MCP stdio server interrupted; shutting down cleanly.")
        except BrokenPipeError:
            logger.info("MCP stdio client closed pipe; shutting down.")
        return 0


def main() -> int:
    server = StdioMCPServer()
    return server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
