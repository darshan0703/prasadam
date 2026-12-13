import json
import struct
import urllib.request
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from api import app, conversation_engine, session_carts
from model_adapter import ModelAdapter
from perf_instrumentation import (
    InteractionPerfRecord,
    log_sla_breach_if_needed,
)
from tts_service import DualLanguageTTSService, kokoro_tts


client = TestClient(app)


def _fake_sse_response(lines):
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    resp = MagicMock()
    resp.headers = {"Content-Type": "text/event-stream"}
    buf = raw.splitlines(keepends=True)
    idx = {"i": 0}

    def _readline():
        i = idx["i"]
        if i >= len(buf):
            return b""
        idx["i"] = i + 1
        return buf[i]

    resp.readline = _readline
    resp.read = lambda: raw
    resp.__enter__ = lambda s: resp
    resp.__exit__ = lambda s, *a: None
    return resp


def test_perf_timing_contract_records_tts_first_audio_pos_and_mtp_stats():
    rec = InteractionPerfRecord("ix_contract_1", "sess_1")
    rec.record_llm_call({
        "provider": "lm_studio",
        "model": "gemma-4",
        "duration_ms": 910.0,
        "ttft_ms": 340.0,
        "draft_kind": "mtp",
        "draft_rounds": 10,
        "draft_n": 30,
        "draft_n_accepted": 21,
        "prompt_tokens": 1800,
        "cached_tokens": 1750,
        "output_tokens": 35,
    })
    rec.record_tool_call({"name": "find_and_order_items", "duration_ms": 4.2})
    rec.record_cart_modification({"op": "add", "duration_ms": 1.1})
    rec.record_tts({
        "engine": "kokoro",
        "lang": "en",
        "duration_ms": 380.0,
        "tts_first_audio_ms": 210.0,
        "cache_hit": False,
        "audio_bytes": 12000,
    })
    s = rec.summarize()
    assert s["stages_ms"]["tts_first_audio"] == 210.0
    assert s["stages_ms"]["pos_execution"] == 5.3
    assert s["mtp_stats"]["draft_kind"] == "mtp"
    assert s["mtp_stats"]["draft_n"] == 30
    assert s["mtp_stats"]["draft_n_accepted"] == 21
    assert s["mtp_stats"]["draft_accept_rate"] == 0.7
    assert log_sla_breach_if_needed(
        interaction_id="ix_contract_1",
        first_audio_ms=3400.0,
        stages_ms=s["stages_ms"],
    ) is True
    assert log_sla_breach_if_needed(
        interaction_id="ix_contract_1",
        first_audio_ms=2500.0,
        stages_ms=s["stages_ms"],
    ) is False


def test_kokoro_wav_header_and_clause_split():
    meta = kokoro_tts.synthesize_with_metadata("One moment please.")
    assert meta["engine"] == "kokoro"
    assert meta["sample_rate"] == 24000
    assert meta["content_type"] == "audio/wav"
    assert meta["audio_bytes"][:4] == b"RIFF"
    assert meta["audio_bytes"][8:12] == b"WAVE"


def test_tts_clause_splitter_preserves_multilingual_boundaries():
    clauses_en = DualLanguageTTSService.split_speech_clauses(
        "Added 1x Masala Dosa to your order. Anything else today?"
    )
    assert len(clauses_en) == 2
    assert clauses_en[0].startswith("Added 1x Masala Dosa")

    clauses_kn = DualLanguageTTSService.split_speech_clauses(
        "ಮಸಾಲೆ ದೋಸೆ ನಿಮ್ಮ ಆರ್ಡರ್‌ಗೆ ಸೇರಿಸಲಾಗಿದೆ. ಇನ್ನೇನಾದರೂ ಬೇಕೇ?"
    )
    assert len(clauses_kn) == 2


def test_model_adapter_sends_enable_thinking_false_and_streams_text_deltas():
    adapter = ModelAdapter()
    captured_payloads = []
    streamed = []

    def fake_urlopen(req, timeout=30.0):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _fake_sse_response([
            'data: {"choices":[{"delta":{"content":"Hello! "},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"Welcome to Prasadam."},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":120,"completion_tokens":8,"prompt_tokens_details":{"cached_tokens":100}},"timings":{"draft_kind":"mtp","draft_rounds":3,"draft_n":9,"draft_n_accepted":6}}',
            'data: [DONE]',
        ])

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = adapter.generate_with_tools(
            system_prompt="sys",
            messages=[{"role": "user", "content": "Hi"}],
            tools=[],
            on_text_delta=lambda ch: streamed.append(ch),
        )

    assert res["ok"] is True
    assert streamed == ["Hello! ", "Welcome to Prasadam."]
    assert captured_payloads[0]["enable_thinking"] is False
    assert captured_payloads[0]["reasoning_effort"] == "none"


def test_variant_e_prompt_is_compact_and_retains_catalogue_and_safety():
    prompt_e = conversation_engine._build_system_prompt(variant="E")
    prompt_d = conversation_engine._build_system_prompt(variant="D")
    assert len(prompt_e) < len(prompt_d)
    assert "CATALOGUE DIRECTORY" in prompt_e
    assert "modify_cart" in prompt_e
    assert "find_and_order_items" in prompt_e


def test_message_stream_emits_pos_state_before_audio_chunk_and_completes():
    sid = "stream-pos-safety-test"
    session_carts[sid] = []
    call_idx = {"n": 0}

    def fake_gen(*args, **kwargs):
        call_idx["n"] += 1
        return {
            "ok": True,
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_1",
                    "name": "find_and_order_items",
                    "arguments": {"items": [{"query": "Black Coffee", "quantity": 1}]},
                    "argument_error": None,
                }
            ],
            "finish_reason": "tool_calls",
            "provider": "lm_studio",
            "model": "gemma-4-test",
            "provider_opaque": {},
            "usage": {"prompt_tokens": 500, "cached_tokens": 450, "completion_tokens": 20},
        }

    fake_audio = b"RIFF" + b"\x00" * 120
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_gen), \
         patch("api.kokoro_tts.synthesize_with_metadata", return_value={
             "audio_bytes": fake_audio,
             "content_type": "audio/wav",
             "engine": "kokoro",
             "voice": "af_heart",
             "lang": "en",
         }):
        resp = client.post(
            "/message/stream",
            json={
                "message": "One Black Coffee please",
                "session_id": sid,
                "language_preference": "en",
            },
        )

    assert resp.status_code == 200
    events = [json.loads(ln) for ln in resp.text.splitlines() if ln.strip()]
    ev_types = [e["type"] for e in events]
    assert "pos_state" in ev_types
    assert "audio_chunk" in ev_types
    assert "complete" in ev_types
    assert ev_types.index("pos_state") < ev_types.index("audio_chunk")
    complete_ev = next(e for e in events if e["type"] == "complete")
    assert complete_ev["response"]["data"]["cart_count"] == 1


def test_layer_c_stability_ordering_and_prefix_cache_warmup():
    sid = "layer-c-stability-test"
    mem = conversation_engine.memory_manager.get_memory(sid)
    mem.reset_session()
    lc = conversation_engine._build_layer_c_live_context(
        memory=mem,
        effective_cart=[{"id": "black_coffee", "name": "Black Coffee", "price": 25.0, "quantity": 1}],
        merged_ui={},
        language_preference="AUTO",
        detected_language="en",
        stt_metadata={"language_probability": 0.95},
    )
    rendered = conversation_engine._format_user_turn_with_layer_c(
        raw_msg="Remove one Black Coffee",
        layer_c=lc,
        language_preference="AUTO",
    )
    # Least-volatile fields must precede volatile cart, STT metadata, and utterance
    idx_lang = rendered.index("LANGUAGE PREFERENCE:")
    idx_state = rendered.index("INTERACTION STATE:")
    idx_disp = rendered.index("CURRENTLY DISPLAYED OPTIONS:")
    idx_cart = rendered.index("LIVE AUTHORITATIVE CART:")
    idx_stt = rendered.index("STT METADATA:")
    idx_msg = rendered.index("CUSTOMER MESSAGE:")
    assert idx_lang < idx_state < idx_disp < idx_cart < idx_stt < idx_msg

    # Verify Variant D & E avoid Python-style fn(...) tool examples that break Gemma 4 tool parsing
    for v in ("D", "E"):
        sp = conversation_engine._build_system_prompt(variant=v)
        assert "browse_or_search_menu(" not in sp
        assert "resolve_clarification(" not in sp

    # Verify warm_prefix_cache() sends identical static system prompt & tool schemas
    seen_calls = []

    def fake_warm(**kwargs):
        seen_calls.append(kwargs)
        return {
            "ok": True,
            "content": "OK",
            "tool_calls": [],
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 3250, "cached_tokens": 3250, "completion_tokens": 1},
        }

    with patch.object(conversation_engine.model_adapter, "_get_primary_provider", return_value="lm_studio"), \
         patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_warm):
        res = conversation_engine.warm_prefix_cache(prompt_variant="D", force=True)

    assert res["variant"] == "D"
    assert len(res["probes"]) == 5
    assert len({c["system_prompt"] for c in seen_calls}) == 1
    assert all(c["max_tokens"] == 1 for c in seen_calls)


def test_fast_post_tool_navigation_reply_and_clean_history(monkeypatch):
    from cashier_tools import TurnExecutionContext
    from api import ALL_ITEMS_BY_ID, MENU_STRUCTURE, SECTION_ITEMS_DB

    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")
    sid = "fast-nav-history-test"
    mem = conversation_engine.memory_manager.get_memory(sid)
    mem.reset_session()

    # 1. History builder must not inject [POS Tools: ...] bracketed tags that small models mimic
    mem.record_turn(
        user_message="Show me drinks",
        assistant_response="Here are our Beverages & Sweets options.",
        intent="show_category",
        tool_results_summary="navigate_kiosk(subcategories:beverages_and_sweets) -> OK",
    )
    hist = mem.build_history_messages(max_turns=2)
    assert len(hist) == 2
    assert hist[1]["content"] == "Here are our Beverages & Sweets options."
    assert "[POS Tools:" not in hist[1]["content"]

    def _new_ctx():
        return TurnExecutionContext(
            session_id=sid,
            all_items=ALL_ITEMS_BY_ID,
            menu_structure=MENU_STRUCTURE,
            section_items_db=SECTION_ITEMS_DB,
            initial_cart=[],
            cart_mutator=lambda s, c: None,
            orders_store={},
            memory=mem,
            state={},
        )

    # 2. Fast post-tool navigation reply handles subcategories and previous cleanly
    exec_ctx = _new_ctx()
    exec_ctx.begin_round()
    exec_ctx.record_external_tool_outcome("navigate_kiosk", {"target_screen": "subcategories"}, {"success": True})
    exec_ctx.target_screen = "subcategories"
    exec_ctx.target_category_id = "beverages_and_sweets"
    exec_ctx.last_intent = "show_category"
    reply_sub = conversation_engine._try_build_fast_post_tool_reply(
        exec_ctx=exec_ctx,
        memory=mem,
        raw_msg="Show me drinks.",
        language_preference="AUTO",
        starting_screen="home",
        starting_category=None,
        starting_section=None,
    )
    assert reply_sub and "Beverages & Sweets" in reply_sub

    exec_ctx_prev = _new_ctx()
    exec_ctx_prev.begin_round()
    exec_ctx_prev.record_external_tool_outcome("navigate_kiosk", {"target_screen": "previous"}, {"success": True})
    exec_ctx_prev.target_screen = "previous"
    exec_ctx_prev.last_intent = "go_back"
    reply_prev = conversation_engine._try_build_fast_post_tool_reply(
        exec_ctx=exec_ctx_prev,
        memory=mem,
        raw_msg="Go back",
        language_preference="AUTO",
        starting_screen="subcategories",
        starting_category="beverages_and_sweets",
        starting_section=None,
    )
    assert reply_prev == "Sure, I've gone back to the previous screen."


def test_kokoro_short_clause_split():
    clauses = DualLanguageTTSService.split_speech_clauses(
        "Added 1x Black Coffee (₹25) to your order. Cart total is ₹25."
    )
    assert len(clauses) == 2
    assert clauses[0].startswith("Added 1x Black Coffee")


def test_message_stream_finalizes_browse_fallback_navigation_before_pos_state(monkeypatch):
    sid = "stream-browse-nav-fast-test"
    session_carts[sid] = []
    client.post("/screen", json={"screen": "categories", "session_id": sid})
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "true")
    monkeypatch.setenv("PRASADAM_FAST_BROWSE_REPLY", "true")

    def fake_gen(*args, **kwargs):
        return {
            "ok": True,
            "content": "",
            "tool_calls": [
                {
                    "id": "tc_b1",
                    "name": "browse_or_search_menu",
                    "arguments": {"mode": "browse", "query": "Beverages"},
                    "argument_error": None,
                }
            ],
            "finish_reason": "tool_calls",
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "provider_opaque": {},
            "usage": {"prompt_tokens": 400, "cached_tokens": 350, "completion_tokens": 15},
        }

    fake_audio = b"RIFF" + b"\x00" * 120
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_gen), \
         patch("api.kokoro_tts.synthesize_with_metadata", return_value={
             "audio_bytes": fake_audio,
             "content_type": "audio/wav",
             "engine": "kokoro",
             "voice": "af_heart",
             "lang": "en",
         }):
        resp = client.post(
            "/message/stream",
            json={
                "message": "Show me the beverages.",
                "session_id": sid,
                "screen": "categories",
                "language_preference": "en",
            },
        )

    assert resp.status_code == 200
    events = [json.loads(ln) for ln in resp.text.splitlines() if ln.strip()]
    pos_events = [e for e in events if e["type"] == "pos_state"]
    assert len(pos_events) >= 1
    first_pos = pos_events[0]
    assert first_pos["screen"] == "menu_items"
    assert first_pos["section_id"] == "hot_beverages"
    assert first_pos["actions"] == [
        {
            "type": "navigate",
            "payload": {
                "screen": "menu_items",
                "section_id": "hot_beverages",
                "category_id": "beverages_and_sweets",
            },
        }
    ]
    ev_types = [e["type"] for e in events]
    assert ev_types.index("pos_state") < ev_types.index("audio_chunk")
    complete_ev = next(e for e in events if e["type"] == "complete")
    assert complete_ev["response"]["screen"] == "menu_items"
    assert complete_ev["response"]["actions"] == first_pos["actions"]


def test_message_stream_post_loop_fallback_navigation_emits_updated_pos_state_and_complete(monkeypatch):
    sid = "stream-browse-nav-postloop-test"
    session_carts[sid] = []
    client.post("/screen", json={"screen": "categories", "session_id": sid})
    monkeypatch.setenv("PRASADAM_FAST_POST_TOOL_REPLY", "false")

    call_idx = {"n": 0}

    def fake_gen(*args, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return {
                "ok": True,
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_b1",
                        "name": "browse_or_search_menu",
                        "arguments": {"mode": "browse", "query": "Beverages"},
                        "argument_error": None,
                    }
                ],
                "finish_reason": "tool_calls",
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "provider_opaque": {},
                "usage": {"prompt_tokens": 400, "cached_tokens": 350, "completion_tokens": 15},
            }
        return {
            "ok": True,
            "content": "We have Jaggery Coffee and Black Coffee in Hot Beverages.",
            "tool_calls": [],
            "finish_reason": "stop",
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "provider_opaque": {},
            "usage": {"prompt_tokens": 480, "cached_tokens": 400, "completion_tokens": 18},
        }

    fake_audio = b"RIFF" + b"\x00" * 120
    with patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_gen), \
         patch("api.kokoro_tts.synthesize_with_metadata", return_value={
             "audio_bytes": fake_audio,
             "content_type": "audio/wav",
             "engine": "kokoro",
             "voice": "af_heart",
             "lang": "en",
         }):
        resp = client.post(
            "/message/stream",
            json={
                "message": "Show me the beverages.",
                "session_id": sid,
                "screen": "categories",
                "language_preference": "en",
            },
        )

    assert resp.status_code == 200
    events = [json.loads(ln) for ln in resp.text.splitlines() if ln.strip()]
    pos_events = [e for e in events if e["type"] == "pos_state"]
    assert len(pos_events) == 2
    assert pos_events[0]["actions"] == []
    assert pos_events[1]["screen"] == "menu_items"
    assert pos_events[1]["section_id"] == "hot_beverages"
    assert pos_events[1]["actions"] == [
        {
            "type": "navigate",
            "payload": {
                "screen": "menu_items",
                "section_id": "hot_beverages",
                "category_id": "beverages_and_sweets",
            },
        }
    ]
    complete_ev = next(e for e in events if e["type"] == "complete")
    assert complete_ev["response"]["screen"] == "menu_items"
    assert complete_ev["response"]["actions"] == pos_events[1]["actions"]

