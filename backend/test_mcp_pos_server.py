"""
Subprocess STDIO Protocol, Tool Execution, Continuity, and Failure Tests
for the standalone Prasadam POS MCP Server (backend/mcp_pos_server.py).
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

BACKEND_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = BACKEND_DIR / "mcp_pos_server.py"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from cashier_tools import TOOL_DECLARATIONS  # noqa: E402
from mcp_pos_server import load_canonical_catalogue, sanitize_session_filename_stem  # noqa: E402

ALL_ITEMS_BY_ID, _, _ = load_canonical_catalogue()


class MCPSubprocessClient:
    """Drives backend/mcp_pos_server.py over real stdin/stdout pipes."""

    def __init__(
        self,
        session_id: str = "pytest-mcp-session",
        *,
        state_dir: Optional[Path] = None,
        reset_session: bool = False,
    ):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(BACKEND_DIR)
        env["PYTHONUNBUFFERED"] = "1"
        env["PRASADAM_SESSION_ID"] = session_id
        if state_dir is not None:
            env["PRASADAM_MCP_STATE_DIR"] = str(state_dir)
        if reset_session:
            env["PRASADAM_MCP_RESET_SESSION"] = "1"
        else:
            env.pop("PRASADAM_MCP_RESET_SESSION", None)
        self.proc = subprocess.Popen(
            [sys.executable, str(SERVER_SCRIPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(BACKEND_DIR),
            env=env,
        )
        self._next_id = 1

    def __enter__(self) -> "MCPSubprocessClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> bytes:
        stderr_data = b""
        if self.proc.poll() is None:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
            try:
                _, stderr_data = self.proc.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                _, stderr_data = self.proc.communicate()
        return stderr_data

    def request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        frame: Dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            frame["params"] = params
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write((json.dumps(frame, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        raw_resp = self.proc.stdout.readline()
        assert raw_resp, f"EOF waiting for response to {method} (stderr={self.proc.stderr.read().decode(errors='replace')})"
        resp = json.loads(raw_resp.decode("utf-8"))
        assert resp.get("jsonrpc") == "2.0"
        assert resp.get("id") == req_id
        return resp

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        frame: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            frame["params"] = params
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(frame, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def raw_line(self, text: str) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write((text + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        raw_resp = self.proc.stdout.readline()
        assert raw_resp, "Expected JSON-RPC error frame after malformed line"
        return json.loads(raw_resp.decode("utf-8"))

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> tuple[Dict[str, Any], bool]:
        resp = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        assert "result" in resp, f"Unexpected JSON-RPC error: {resp}"
        res = resp["result"]
        content = res.get("content") or []
        assert len(content) == 1 and content[0].get("type") == "text"
        payload = json.loads(content[0]["text"])
        return payload, bool(res.get("isError", False))


def test_mcp_protocol_lifecycle_schemas_and_stdio_cleanliness(tmp_path):
    """Verifies MCP handshake, ping, exact 9 schemas matching TOOL_DECLARATIONS, and stdout framing."""
    with MCPSubprocessClient(session_id="proto-test", state_dir=tmp_path) as client:
        init_resp = client.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest-client", "version": "1.0"},
            },
        )
        init_res = init_resp["result"]
        assert init_res["protocolVersion"] == "2024-11-05"
        assert init_res["serverInfo"]["name"] == "prasadam-pos"
        assert "tools" in init_res["capabilities"]

        client.notify("notifications/initialized")

        ping_resp = client.request("ping")
        assert ping_resp["result"] == {}

        # Malformed JSON must return JSON-RPC -32700 without corrupting subsequent frames
        bad_resp = client.raw_line("{not-valid-json")
        assert bad_resp["error"]["code"] == -32700

        tools_resp = client.request("tools/list")
        tools = tools_resp["result"]["tools"]
        assert len(tools) == 9
        assert [t["name"] for t in tools] == [d["name"] for d in TOOL_DECLARATIONS]
        for mcp_tool, orig_decl in zip(tools, TOOL_DECLARATIONS):
            assert mcp_tool["description"] == orig_decl.get("description", "")
            assert mcp_tool["inputSchema"] == orig_decl.get("parameters")

        # Clean EOF shutdown returns exit code 0 and stdout contained no non-protocol noise
        client.close()
        assert client.proc.returncode == 0


def test_mcp_all_nine_tools_real_catalogue_and_state_continuity(tmp_path):
    """
    Verifies all 9 tools execute real deterministic POS logic and persist benchmark
    state cleanly across consecutive requests in a single stdio server process:
    1. Empty start -> policy & browse & item details.
    2. Ambiguous 'Masala Dosa' opens clarification preserving quantity.
    3. Resolve clarification -> cart gets exact quantity & authoritative price.
    4. Later 'Black Coffee' accumulates cleanly, then repeat 'Black Coffee' accumulates qty=2 without duplicate line.
    5. Modify quantity & replace item cleanly.
    6. Checkout safeguards & clear-cart confirmation sequence.
    """
    with MCPSubprocessClient(session_id="continuity-test", state_dir=tmp_path) as client:
        client.request("initialize", {"protocolVersion": "2024-11-05"})
        client.notify("notifications/initialized")

        # 1. Policy check
        pol, err = client.call_tool("get_restaurant_policy_or_order", {"topic": "payment_methods"})
        assert not err and pol["success"] is True
        assert any(m["id"] == "demo_upi" for m in pol["supported_methods"])

        # 2. Browse subset & verify read-only Kannada browse output + navigate_kiosk
        br, err = client.call_tool("browse_or_search_menu", {"query": "Paneer Dosa", "section_id": "dose_special", "mode": "browse"})
        assert not err and br["success"] is True
        assert {it["id"] for it in br["items"]} == {"paneer_plain_dosa", "paneer_masala_dosa"}

        nav, err = client.call_tool("navigate_kiosk", {"target_screen": "menu_items", "section_id": "dose_special"})
        assert not err and nav["screen"] == "menu_items"

        # 3. Inspect item details dynamically
        target_coffee_id = "black_coffee"
        det, err = client.call_tool("get_item_details", {"item_id": target_coffee_id})
        assert not err and det["item"]["id"] == target_coffee_id
        coffee_price = float(ALL_ITEMS_BY_ID[target_coffee_id]["price"])

        # 4. Cart starts empty
        cart0, err = client.call_tool("get_cart_and_compare", {})
        assert not err and cart0["is_empty"] is True and cart0["cart_count"] == 0

        # 5. Request 'Masala Dosa' (qty=2) via find_and_order_items -> real clarification triggered
        ord_res, err = client.call_tool("find_and_order_items", {"items": [{"query": "Masala Dosa", "quantity": 2}]})
        assert not err and ord_res["success"] is True
        assert "clarification" in ord_res and ord_res["clarification"]["active"] is True
        assert ord_res["clarification"]["requested_quantity"] == 2
        candidates = ord_res["clarification"]["options"]
        assert len(candidates) >= 2
        chosen = next(opt for opt in candidates if opt.get("available", True))
        chosen_id = chosen["id"]
        chosen_price = float(ALL_ITEMS_BY_ID[chosen_id]["price"])

        # Confirm intermediate browse check preserves pending clarification across MCP calls
        still_empty, err = client.call_tool("get_cart_and_compare", {})
        assert not err and still_empty["cart_count"] == 0

        # 6. Resolve clarification with chosen candidate -> cart adds qty=2 at authoritative price
        resolved, err = client.call_tool("resolve_clarification", {"action": "select", "item_id": chosen_id})
        assert not err and resolved["success"] is True
        assert resolved["clarification"] is None
        assert resolved["cart_count"] == 2
        assert resolved["cart_total"] == pytest.approx(2 * chosen_price)

        # 7. Add unambiguous Black Coffee in later interaction
        add_cof1, err = client.call_tool("find_and_order_items", {"items": [{"query": "Black Coffee", "quantity": 1}]})
        assert not err and add_cof1["success"] is True
        assert add_cof1["cart_count"] == 3

        # 8. Legitimate repeat order of Black Coffee in later turn MUST NOT be blocked by dedupe and must merge cleanly
        add_cof2, err = client.call_tool("find_and_order_items", {"items": [{"query": "Black Coffee", "quantity": 1}]})
        assert not err and add_cof2["success"] is True
        assert add_cof2["cart_count"] == 4

        cart_mid, err = client.call_tool("get_cart_and_compare", {"budget": 500})
        assert not err
        assert cart_mid["cart_count"] == 4
        assert len(cart_mid["cart"]) == 2  # No duplicate cart lines!
        qty_by_id = {line["id"]: line["quantity"] for line in cart_mid["cart"]}
        assert qty_by_id == {chosen_id: 2, target_coffee_id: 2}
        assert cart_mid["cart_total"] == pytest.approx(2 * chosen_price + 2 * coffee_price)
        assert cart_mid["budget_check"]["within_budget"] is True

        # 9. Change quantity & replace item via modify_cart
        mod, err = client.call_tool(
            "modify_cart",
            {"operations": [{"op": "set_quantity", "item_id": target_coffee_id, "quantity": 3}]},
        )
        assert not err and mod["success"] is True
        assert mod["cart_count"] == 5
        assert mod["cart_total"] == pytest.approx(2 * chosen_price + 3 * coffee_price)

        jaggery_price = float(ALL_ITEMS_BY_ID["jaggery_coffee"]["price"])
        rep, err = client.call_tool(
            "modify_cart",
            {"operations": [{"op": "replace", "remove_item_id": target_coffee_id, "item_id": "jaggery_coffee", "quantity": 2}]},
        )
        assert not err and rep["success"] is True
        assert rep["cart_count"] == 4
        assert rep["cart_total"] == pytest.approx(2 * chosen_price + 2 * jaggery_price)
        assert {line["id"]: line["quantity"] for line in rep["cart"]} == {chosen_id: 2, "jaggery_coffee": 2}

        # 10. Checkout initiate -> cancel -> request_clear_cart -> confirm_clear_cart
        chk, err = client.call_tool("checkout_control", {"action": "initiate_checkout"})
        assert not err and chk["requires_confirmation"] is True and chk["screen"] == "cart"
        chk_c, err = client.call_tool("checkout_control", {"action": "cancel_checkout"})
        assert not err and chk_c["success"] is True

        req_clr, err = client.call_tool("checkout_control", {"action": "request_clear_cart"})
        assert not err and req_clr["requires_confirmation"] is True
        conf_clr, err = client.call_tool("checkout_control", {"action": "confirm_clear_cart"})
        assert not err and conf_clr["cart_count"] == 0 and conf_clr["cart_total"] == 0.0


def test_mcp_failure_handling_does_not_corrupt_benchmark_state(tmp_path):
    """Verifies invalid calls return MCP errors and leave cart & clarification state intact."""
    with MCPSubprocessClient(session_id="failure-test", state_dir=tmp_path) as client:
        client.request("initialize", {"protocolVersion": "2024-11-05"})
        client.notify("notifications/initialized")

        # 1. Empty-cart checkout blocked cleanly
        empty_chk, is_err = client.call_tool("checkout_control", {"action": "initiate_checkout"})
        assert is_err and empty_chk["success"] is False

        # 2. Unknown tool blocked cleanly without crashing server
        unk, is_err = client.call_tool("nonexistent_pos_tool", {})
        assert is_err and unk["success"] is False

        # 3. Invalid arguments (Pydantic extra="forbid") rejected cleanly
        bad_args, is_err = client.call_tool("navigate_kiosk", {"target_screen": "cart", "unexpected_param": 123})
        assert is_err and bad_args["success"] is False

        # 4. Seed 1 valid item + 1 pending clarification to prove later failures don't corrupt state
        seed_coffee, is_err = client.call_tool("modify_cart", {"operations": [{"op": "add", "item_id": "black_coffee", "quantity": 1}]})
        assert not is_err and seed_coffee["cart_count"] == 1
        coffee_price = float(ALL_ITEMS_BY_ID["black_coffee"]["price"])

        ord_ambig, is_err = client.call_tool("find_and_order_items", {"items": [{"query": "Masala Dosa", "quantity": 3}]})
        assert not is_err and ord_ambig["clarification"]["active"] is True

        # 5. Confirm-clear without prior request_clear_cart must fail and leave cart untouched
        unconfirmed_clr, is_err = client.call_tool("checkout_control", {"action": "confirm_clear_cart"})
        assert is_err and unconfirmed_clr["success"] is False

        # 6. Invalid item ID in modify_cart & invalid candidate in resolve_clarification must fail safely
        bad_add, is_err = client.call_tool("modify_cart", {"operations": [{"op": "add", "item_id": "does_not_exist_123", "quantity": 1}]})
        assert is_err and bad_add["success"] is False

        bad_clar, is_err = client.call_tool("resolve_clarification", {"action": "select", "item_id": "black_coffee"})
        assert is_err and bad_clar["success"] is False

        # Verify original cart (1x Black Coffee) AND pending Masala Dosa (qty=3) survived all errors!
        cart_after, is_err = client.call_tool("get_cart_and_compare", {})
        assert not is_err and cart_after["cart_count"] == 1
        assert cart_after["cart_total"] == pytest.approx(coffee_price)

        good_cand = next(o["id"] for o in ord_ambig["clarification"]["options"] if o.get("available", True))
        good_res, is_err = client.call_tool("resolve_clarification", {"action": "select", "item_id": good_cand})
        assert not is_err and good_res["success"] is True
        assert good_res["cart_count"] == 4


def _init_mcp(client: MCPSubprocessClient) -> None:
    client.request("initialize", {"protocolVersion": "2024-11-05"})
    client.notify("notifications/initialized")


def test_cross_restart_cart_persists_paneer_masala_dosa(tmp_path):
    """Test A: Cart survives full MCP process termination and restart for same session_id."""
    sid = "qwen-benchmark-session"
    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as proc_a:
        _init_mcp(proc_a)
        res1, err1 = proc_a.call_tool(
            "find_and_order_items",
            {"items": [{"query": "Paneer Masala Dosa", "quantity": 1}]},
        )
        assert not err1 and res1["success"] is True
        assert res1["cart_count"] == 1
        assert res1["cart_total"] == 130.0
    assert (tmp_path / f"{sid}.json").exists()

    # Subprocess B starts from cold Python process with exact same session_id
    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as proc_b:
        _init_mcp(proc_b)
        res2, err2 = proc_b.call_tool("get_cart_and_compare", {})
        assert not err2 and res2["success"] is True
        assert res2["cart_count"] == 1
        assert res2["cart_total"] == 130.0
        assert res2["is_empty"] is False
        assert len(res2["cart"]) == 1
        assert res2["cart"][0]["id"] == "paneer_masala_dosa"
        assert res2["cart"][0]["quantity"] == 1


def test_cross_restart_clarification_survives_and_resolves(tmp_path):
    """Test B: Ambiguous Masala Dosa clarification & requested quantity survive process restart."""
    sid = "clarify-restart-session"
    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as proc_a:
        _init_mcp(proc_a)
        ord_res, err = proc_a.call_tool(
            "find_and_order_items",
            {"items": [{"query": "Masala Dosa", "quantity": 3}]},
        )
        assert not err and ord_res["clarification"]["active"] is True
        assert ord_res["clarification"]["requested_quantity"] == 3
        chosen_id = next(o["id"] for o in ord_res["clarification"]["options"] if o.get("available", True))
        expected_price = float(ALL_ITEMS_BY_ID[chosen_id]["price"])

    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as proc_b:
        _init_mcp(proc_b)
        res_clar, err = proc_b.call_tool(
            "resolve_clarification",
            {"action": "select", "item_id": chosen_id},
        )
        assert not err and res_clar["success"] is True
        assert res_clar["clarification"] is None
        assert res_clar["cart_count"] == 3
        assert res_clar["cart_total"] == pytest.approx(3 * expected_price)


def test_cross_restart_multi_item_pending_order_queue_survives(tmp_path):
    """Test C: Pending Idli x2 and Filter Coffee x1 queue survives restart during Masala Dosa clarification."""
    sid = "multi-pending-restart"
    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as proc_a:
        _init_mcp(proc_a)
        res_a, err = proc_a.call_tool(
            "find_and_order_items",
            {
                "items": [
                    {"query": "Masala Dosa", "quantity": 1},
                    {"query": "Idli", "quantity": 2},
                    {"query": "Filter Coffee", "quantity": 1},
                ]
            },
        )
        assert not err and res_a["clarification"]["active"] is True
        assert res_a["clarification"]["pending_item"] == "Masala Dosa"
        assert res_a["clarification"]["pending_requests"] == [
            {"query": "Idli", "quantity": 2},
            {"query": "Filter Coffee", "quantity": 1},
        ]
        dosa_id = next(o["id"] for o in res_a["clarification"]["options"] if o.get("available", True))

    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as proc_b:
        _init_mcp(proc_b)
        res_b, err = proc_b.call_tool("resolve_clarification", {"action": "select", "item_id": dosa_id})
        assert not err and res_b["success"] is True
        assert res_b["cart_count"] == 1
        # Pending Idli x2 & Filter Coffee x1 survived the restart and advanced automatically!
        assert res_b["clarification"]["active"] is True
        assert res_b["clarification"]["pending_item"] == "Idli"
        assert res_b["clarification"]["requested_quantity"] == 2
        assert res_b["clarification"]["pending_requests"] == [{"query": "Filter Coffee", "quantity": 1}]


def test_session_isolation_and_safe_filename_sanitization(tmp_path):
    """Test D: Independent session IDs never share carts or memory, and traversal/collision IDs stay isolated."""
    assert sanitize_session_filename_stem("qwen-benchmark-session") == "qwen-benchmark-session"
    assert sanitize_session_filename_stem("../../etc/passwd") != sanitize_session_filename_stem(".._.._etc_passwd")
    assert "/" not in sanitize_session_filename_stem("../../etc/passwd")

    with MCPSubprocessClient(session_id="qwen-benchmark-session", state_dir=tmp_path) as sess_a:
        _init_mcp(sess_a)
        res_a, err_a = sess_a.call_tool(
            "find_and_order_items",
            {"items": [{"query": "Paneer Masala Dosa", "quantity": 1}]},
        )
        assert not err_a and res_a["cart_count"] == 1

    with MCPSubprocessClient(session_id="qwen-benchmark-session-2", state_dir=tmp_path) as sess_b:
        _init_mcp(sess_b)
        res_b, err_b = sess_b.call_tool("get_cart_and_compare", {})
        assert not err_b and res_b["is_empty"] is True and res_b["cart_count"] == 0

    # Verify explicit reset flag clears only targeted session without disturbing session B's empty state
    with MCPSubprocessClient(session_id="qwen-benchmark-session", state_dir=tmp_path, reset_session=True) as sess_a_reset:
        _init_mcp(sess_a_reset)
        res_rst, err_rst = sess_a_reset.call_tool("get_cart_and_compare", {})
        assert not err_rst and res_rst["is_empty"] is True and res_rst["cart_count"] == 0


def test_repeated_process_restarts_preserve_cumulative_mutations(tmp_path):
    """Test E: Add item -> restart -> modify/add -> restart -> verify final cart, screen, & clear-cart gating."""
    sid = "repeated-restarts-session"
    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as p1:
        _init_mcp(p1)
        r1, e1 = p1.call_tool("find_and_order_items", {"items": [{"query": "Paneer Masala Dosa", "quantity": 1}]})
        assert not e1 and r1["cart_count"] == 1
        nav1, e_nav = p1.call_tool("navigate_kiosk", {"target_screen": "cart"})
        assert not e_nav and nav1["screen"] == "cart"

    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as p2:
        _init_mcp(p2)
        r2, e2 = p2.call_tool(
            "modify_cart",
            {
                "operations": [
                    {"op": "set_quantity", "item_id": "paneer_masala_dosa", "quantity": 2},
                    {"op": "add", "item_id": "black_coffee", "quantity": 1},
                ]
            },
        )
        assert not e2 and r2["cart_count"] == 3
        req_clr, e_clr = p2.call_tool("checkout_control", {"action": "request_clear_cart"})
        assert not e_clr and req_clr["requires_confirmation"] is True

    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as p3:
        _init_mcp(p3)
        final_cart, e3 = p3.call_tool("get_cart_and_compare", {})
        assert not e3
        assert final_cart["cart_count"] == 3
        expected_tot = 2 * float(ALL_ITEMS_BY_ID["paneer_masala_dosa"]["price"]) + float(ALL_ITEMS_BY_ID["black_coffee"]["price"])
        assert final_cart["cart_total"] == pytest.approx(expected_tot)
        assert {it["id"]: it["quantity"] for it in final_cart["cart"]} == {"paneer_masala_dosa": 2, "black_coffee": 1}

        # Pending clear-cart confirmation flag also survived restart into p3!
        clr_ok, e_clr_ok = p3.call_tool("checkout_control", {"action": "confirm_clear_cart"})
        assert not e_clr_ok and clr_ok["cart_count"] == 0


def test_corrupted_state_file_refuses_silent_empty_reset(tmp_path):
    """Test F: Corrupted existing session file fails explicitly, logs to stderr, and is NOT silently treated as empty."""
    sid = "corrupted-session"
    corrupt_file = tmp_path / f"{sid}.json"
    corrupt_payload = "{not-valid-json!!!"
    corrupt_file.write_text(corrupt_payload, encoding="utf-8")

    with MCPSubprocessClient(session_id=sid, state_dir=tmp_path) as client:
        _init_mcp(client)
        res, is_err = client.call_tool("get_cart_and_compare", {})
        assert is_err is True
        assert res["success"] is False
        assert res.get("corrupted_state") is True
        assert "corrupt" in res["error"].lower()
        # Must NEVER pretend the session has cart_count=0 / is_empty=True!
        assert "is_empty" not in res
        stderr_out = client.close().decode(errors="replace")
        assert "corrupted" in stderr_out.lower()

    # Corrupted file must not have been silently wiped or overwritten with empty state
    assert corrupt_file.read_text(encoding="utf-8") == corrupt_payload
