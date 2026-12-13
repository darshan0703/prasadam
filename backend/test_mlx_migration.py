"""Targeted regression tests for GGUF-to-MLX migration compatibility."""

import asyncio
import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from conversation_service import PrasadamConversationEngine  # noqa: E402
from menu_data import ALL_ITEMS_BY_ID, MENU_STRUCTURE  # noqa: E402
from model_adapter import ModelAdapter  # noqa: E402
import api  # noqa: E402


def _mlx_catalog(
    *,
    loaded_id: str | None = "qwen3.5-4b-mlx",
    loaded_key: str = "qwen3.5-4b-mlx",
    ctx: int = 32768,
    extra_models: list | None = None,
):
    models = [
        {
            "type": "llm",
            "key": "qwen3.5-0.8b-mlx",
            "indexedModelIdentifier": "lmstudio-community/Qwen3.5-0.8B-MLX-4bit",
            "format": "mlx",
            "architecture": "qwen3_5",
            "params_string": "0.8B",
            "capabilities": {"vision": True, "trained_for_tool_use": True},
            "loaded_instances": [],
        },
        {
            "type": "llm",
            "key": "qwen3.5-4b-mlx",
            "indexedModelIdentifier": "lmstudio-community/Qwen3.5-4B-MLX-4bit",
            "format": "mlx",
            "architecture": "qwen3_5",
            "params_string": "4B",
            "capabilities": {"vision": True, "trained_for_tool_use": True},
            "loaded_instances": (
                [{"id": loaded_id, "engine": "mlx-llm", "config": {"context_length": ctx, "parallel": 4}}]
                if loaded_id and loaded_key == "qwen3.5-4b-mlx"
                else []
            ),
        },
        {
            "type": "llm",
            "key": "qwen3.5-2b",
            "indexedModelIdentifier": "lmstudio-community/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf",
            "format": "gguf",
            "architecture": "qwen35",
            "params_string": "2B",
            "capabilities": {"trained_for_tool_use": True, "reasoning": {"allowed_options": ["off", "on"]}},
            "loaded_instances": (
                [{"id": loaded_id, "engine": "llama.cpp", "config": {"context_length": ctx}}]
                if loaded_id and loaded_key == "qwen3.5-2b"
                else []
            ),
        },
    ]
    if extra_models:
        models.extend(extra_models)
    return {"models": models}


def test_mlx_model_discovery_and_legacy_alias_without_speculative_requirement(monkeypatch):
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b")
    monkeypatch.delenv("LM_STUDIO_DRAFT_MODEL", raising=False)
    monkeypatch.delenv("LM_STUDIO_REQUIRE_SPECULATIVE", raising=False)

    adapter = ModelAdapter()
    with patch.object(adapter, "_fetch_lm_studio_v1_models", return_value=_mlx_catalog()):
        res = adapter.ensure_lm_studio_model_ready(allow_recovery=False)

    assert res["ok"] is True
    assert res["state"]["status"] == "MATCH"
    assert res["state"]["actual"]["id"] == "qwen3.5-4b-mlx"
    assert res["state"]["actual"]["format"] == "mlx"
    assert res["state"]["actual"]["speculative_required"] is False
    assert adapter._get_effective_lm_studio_model() == "qwen3.5-4b-mlx"


def test_exact_mlx_model_match_succeeds(monkeypatch):
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b-mlx")
    adapter = ModelAdapter()
    with patch.object(adapter, "_fetch_lm_studio_v1_models", return_value=_mlx_catalog()):
        res = adapter.ensure_lm_studio_model_ready(allow_recovery=False)

    assert res["ok"] is True
    assert res["state"]["alias_used"] is False
    assert adapter._get_effective_lm_studio_model() == "qwen3.5-4b-mlx"


def test_wrong_model_loaded_fails_startup_clearly(monkeypatch):
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b-mlx")
    adapter = ModelAdapter()
    # qwen3.5-2b is loaded, qwen3.5-4b-mlx is NOT loaded -> must NOT silently match 2B
    with patch.object(
        adapter,
        "_fetch_lm_studio_v1_models",
        return_value=_mlx_catalog(loaded_id="qwen3.5-2b", loaded_key="qwen3.5-2b"),
    ):
        res = adapter.ensure_lm_studio_model_ready(allow_recovery=False)

    assert res["ok"] is False
    assert res["state"]["status"] == "NOT_LOADED"
    assert "not loaded" in res["error"].lower()


def test_context_length_mismatch_fails_startup_clearly(monkeypatch):
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b-mlx")
    adapter = ModelAdapter()
    with patch.object(adapter, "_fetch_lm_studio_v1_models", return_value=_mlx_catalog(ctx=8192)):
        res = adapter.ensure_lm_studio_model_ready(allow_recovery=False)

    assert res["ok"] is False
    assert res["state"]["status"] == "MISMATCH"
    assert "context_length=8192 != 32768" in res["error"]


def test_provider_unavailable_is_distinct_from_model_mismatch(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b-mlx")
    adapter = ModelAdapter()

    with patch.object(adapter, "_fetch_lm_studio_v1_models", side_effect=ConnectionRefusedError("Connection refused")):
        res = adapter.ensure_lm_studio_model_ready(allow_recovery=False)

    assert res["ok"] is False
    assert res["state"] is None
    assert "preflight failed while checking /api/v1/models" in res["error"]


def test_mlx_recovery_cli_omits_gguf_speculative_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b-mlx")
    fake_lms = tmp_path / "lms"
    fake_lms.write_text("#!/bin/sh\nexit 0\n")
    fake_lms.chmod(0o755)
    monkeypatch.setenv("LMS_CLI_PATH", str(fake_lms))

    adapter = ModelAdapter()
    catalogs = [
        _mlx_catalog(loaded_id=None),
        _mlx_catalog(loaded_id=None),
        _mlx_catalog(loaded_id="qwen3.5-4b-mlx"),
    ]
    seen_cmds = []

    def _fake_run(cmd, **kwargs):
        seen_cmds.append(cmd)
        m = MagicMock()
        m.returncode = 0
        m.stdout = ""
        m.stderr = ""
        return m

    with patch.object(adapter, "_fetch_lm_studio_v1_models", side_effect=catalogs), \
         patch("model_adapter.subprocess.run", side_effect=_fake_run):
        res = adapter.ensure_lm_studio_model_ready(allow_recovery=True)

    assert res["ok"] is True
    assert res["recovered"] is True
    assert len(seen_cmds) == 1
    cmd = seen_cmds[0]
    assert "--speculative-draft-simple" not in cmd
    assert "--speculative-draft-model" not in cmd
    assert "qwen3.5-4b-mlx" in cmd


def test_mlx_forced_reasoning_headroom_and_warmup_continuation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b-mlx")
    monkeypatch.delenv("LM_STUDIO_MAX_TOKENS", raising=False)
    monkeypatch.delenv("PRASADAM_RESPONSE_MAX_TOKENS", raising=False)

    engine = PrasadamConversationEngine(ALL_ITEMS_BY_ID, MENU_STRUCTURE)
    adapter = engine.model_adapter
    adapter._resolved_lm_studio_configured_key = "qwen3.5-4b-mlx"
    adapter._resolved_lm_studio_model = "qwen3.5-4b-mlx"
    adapter._resolved_lm_studio_format = "mlx"
    adapter._resolved_lm_studio_supports_reasoning_toggle = False

    # Chat/tool budgets receive headroom >= 640 while probes <= 16 stay untouched
    assert adapter._resolve_lm_studio_max_tokens(1) == 1
    assert adapter._resolve_lm_studio_max_tokens(8) == 8
    assert adapter._resolve_lm_studio_max_tokens(220) == 640

    # Warmup continues across all 5 probes when probe 1 prefilled prompt_tokens > 0 despite REASONING_ONLY
    calls = []

    def _fake_gen(**kwargs):
        calls.append(kwargs)
        return {
            "ok": False,
            "content": "",
            "tool_calls": [],
            "finish_reason": "REASONING_ONLY",
            "usage": {"prompt_tokens": 4750, "cached_tokens": 4700 if len(calls) > 1 else 0, "completion_tokens": 1},
            "error": "LM Studio returned empty assistant content (reasoning exhausted max_tokens; finish_reason=length)",
        }

    with patch.object(adapter, "generate_with_tools", side_effect=_fake_gen):
        wm = engine.warm_prefix_cache(prompt_variant="D", force=True)

    assert len(calls) == 5
    assert len(wm["probes"]) == 5
    assert all(p["warmed"] is True for p in wm["probes"])


def test_api_lifespan_startup_fails_when_wrong_model_loaded(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b-mlx")
    monkeypatch.setenv("PRASADAM_TEST_LM_STUDIO_READINESS", "true")
    monkeypatch.delenv("PRASADAM_LM_STUDIO_PREVERIFIED", raising=False)

    async def _enter():
        async with api.app.router.lifespan_context(api.app):
            pass

    with patch.object(
        api.conversation_engine.model_adapter,
        "_fetch_lm_studio_v1_models",
        return_value=_mlx_catalog(loaded_id="qwen3.5-2b", loaded_key="qwen3.5-2b"),
    ):
        with pytest.raises(RuntimeError, match="not loaded"):
            asyncio.run(_enter())


def test_api_lifespan_startup_and_health_succeed_with_mlx_model(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b")
    monkeypatch.setenv("PRASADAM_TEST_LM_STUDIO_READINESS", "true")
    monkeypatch.setenv("PRASADAM_WARM_PREFIX_CACHE", "false")
    monkeypatch.delenv("PRASADAM_LM_STUDIO_PREVERIFIED", raising=False)

    api.conversation_engine.model_adapter.last_lm_studio_readiness_ok = None
    api.conversation_engine.model_adapter._lm_studio_ready_cache_ts = 0.0

    with patch.object(
        api.conversation_engine.model_adapter,
        "_fetch_lm_studio_v1_models",
        return_value=_mlx_catalog(),
    ), patch("api.kokoro_tts.warm_up"), patch("api.multilingual_stt_service.warm_up_english_model"):
        with TestClient(api.app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "running"


def test_lm_studio_timeout_backoff_and_recovery_preserved(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "lm_studio")
    monkeypatch.setenv("LM_STUDIO_MODEL", "qwen3.5-4b-mlx")
    monkeypatch.setenv("LM_STUDIO_STRICT_PREFLIGHT", "false")
    adapter = ModelAdapter()
    adapter._lm_studio_failed_until = 0.0

    with patch.object(adapter, "_get_http_session") as mock_sess:
        mock_sess.return_value.post.side_effect = TimeoutError("timed out")
        res_fail = adapter.generate_with_tools(
            system_prompt="You are a cashier.",
            messages=[{"role": "user", "content": "Hello"}],
            tools=[],
            retry_transient=False,
        )

    assert res_fail["ok"] is False
    assert "timed out" in (res_fail["error"] or "").lower()
    assert adapter._lm_studio_failed_until > 0.0
    assert adapter._is_provider_backed_off("lm_studio") is True

    # Next call during backoff fails fast with provider outage rather than hanging
    res_backed = adapter.generate_with_tools(
        system_prompt="You are a cashier.",
        messages=[{"role": "user", "content": "Hello"}],
        tools=[],
        retry_transient=False,
    )
    assert res_backed["ok"] is False
    assert res_backed["finish_reason"] == "PROVIDER_UNAVAILABLE"

    # Once backoff window expires, requests succeed again cleanly
    adapter._lm_studio_failed_until = 0.0
    fake_stream = [
        b'data: {"model":"qwen3.5-4b-mlx","choices":[{"delta":{"content":"Welcome to Prasadam!"},"finish_reason":null}]}\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5}}\n',
        b"data: [DONE]\n",
    ]
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.headers = {"Content-Type": "text/event-stream"}
    fake_resp.iter_lines.return_value = iter(fake_stream)
    with patch.object(adapter, "_get_http_session") as mock_sess2:
        mock_sess2.return_value.post.return_value = fake_resp
        res_ok = adapter.generate_with_tools(
            system_prompt="You are a cashier.",
            messages=[{"role": "user", "content": "Hello"}],
            tools=[],
            retry_transient=False,
        )
    assert res_ok["ok"] is True
    assert res_ok["content"] == "Welcome to Prasadam!"
    assert res_ok["model"] == "qwen3.5-4b-mlx"
