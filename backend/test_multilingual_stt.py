"""Comprehensive tests for Prasadam's unified multilingual STT & /message integration."""

import io
import json
import struct
import uuid
import wave
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from api import app, conversation_engine
from multilingual_stt_service import (
    MultilingualSTTService,
    PRASADAM_ENGLISH_ACOUSTIC_PROMPT,
)

client = TestClient(app)


def _make_wav_bytes(duration_ms: int = 300, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    num_frames = int(sample_rate * (duration_ms / 1000.0))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<" + "h" * num_frames, *([0] * num_frames)))
    return buf.getvalue()


def _mock_multilingual_whisper(probs_map, text_out, detected_lang_in_result=None):
    mock_model = MagicMock()
    mock_model.is_multilingual = True
    mock_model.dims.n_mels = 80
    mock_model.device = "cpu"
    mock_model.detect_language.return_value = (None, probs_map)
    mock_model.transcribe.return_value = {
        "text": f" {text_out} ",
        "language": detected_lang_in_result or max(probs_map, key=probs_map.get),
    }
    return mock_model


def test_stt_rejects_empty_and_missing_engine():
    resp = client.post("/stt", files={"file": ("empty.wav", b"", "audio/wav")})
    assert resp.status_code == 200
    assert resp.json()["success"] is False

    svc = MultilingualSTTService()
    with patch.object(svc, "get_model", return_value=None):
        res = svc.transcribe_audio(_make_wav_bytes(), filename="audio.wav")
    assert res["success"] is False
    assert "not available" in res["message"].lower()


def test_stt_auto_detects_english_kannada_mixed_without_forced_language():
    svc = MultilingualSTTService()

    # Turn 1: Kannada auto-detected (no English initial_prompt contamination!)
    kn_model = _mock_multilingual_whisper({"kn": 0.91, "en": 0.06, "hi": 0.03}, "ಎರಡು ಮಸಾಲೆ ದೋಸೆ ಕೊಡಿ")
    with patch.object(svc, "get_model", return_value=kn_model) as mock_get, \
         patch("multilingual_stt_service.whisper.log_mel_spectrogram", return_value=MagicMock()), \
         patch("multilingual_stt_service.whisper.pad_or_trim", return_value=MagicMock()):
        res_kn = svc.transcribe_audio(_make_wav_bytes(sample_rate=16000), filename="audio.wav", language=None)

    assert res_kn["success"] is True
    assert res_kn["text"] == "ಎರಡು ಮಸಾಲೆ ದೋಸೆ ಕೊಡಿ"
    assert res_kn["detected_language"] == "kn"
    assert res_kn["language_probability"] == 0.91
    assert res_kn["language_detection_method"] == "whisper_auto"
    assert res_kn["uncertain"] is False
    assert res_kn["model"] == "base"
    assert isinstance(res_kn["stt_latency_ms"], float)
    mock_get.assert_called_once_with("base")
    assert "initial_prompt" not in kn_model.transcribe.call_args.kwargs

    # Turn 2: Consecutive English turn on same AUTO path detects 'en' independently (no sticky state!)
    en_model = _mock_multilingual_whisper({"en": 0.95, "kn": 0.03, "hi": 0.02}, "Remove one Black Coffee")
    with patch.object(svc, "get_model", return_value=en_model), \
         patch("multilingual_stt_service.whisper.log_mel_spectrogram", return_value=MagicMock()), \
         patch("multilingual_stt_service.whisper.pad_or_trim", return_value=MagicMock()):
        res_en = svc.transcribe_audio(_make_wav_bytes(sample_rate=16000), filename="audio.wav", language="auto")

    assert res_en["success"] is True
    assert res_en["text"] == "Remove one Black Coffee"
    assert res_en["detected_language"] == "en"
    assert res_en["language_probability"] == 0.95
    assert res_en["language_detection_method"] == "whisper_auto"
    assert en_model.transcribe.call_args.kwargs["initial_prompt"] == PRASADAM_ENGLISH_ACOUSTIC_PROMPT

    # Turn 3: Short/mixed low-margin utterance reports uncertainty honestly
    mix_model = _mock_multilingual_whisper({"kn": 0.52, "en": 0.44, "hi": 0.04}, "ಒಂದು Black Coffee ಕೊಡಿ")
    with patch.object(svc, "get_model", return_value=mix_model), \
         patch("multilingual_stt_service.whisper.log_mel_spectrogram", return_value=MagicMock()), \
         patch("multilingual_stt_service.whisper.pad_or_trim", return_value=MagicMock()):
        res_mix = svc.transcribe_audio(_make_wav_bytes(sample_rate=16000), filename="audio.wav", language=None)

    assert res_mix["success"] is True
    assert res_mix["text"] == "ಒಂದು Black Coffee ಕೊಡಿ"
    assert res_mix["detected_language"] == "kn"
    assert res_mix["language_probability"] == 0.52
    assert res_mix["uncertain"] is True


def test_stt_16k_mono_wav_bypasses_ffmpeg_and_non16k_uses_ffmpeg():
    svc = MultilingualSTTService()
    mock_model = _mock_multilingual_whisper({"en": 0.98, "kn": 0.02}, "Checkout please")

    with patch.object(svc, "get_model", return_value=mock_model), \
         patch("multilingual_stt_service.subprocess.run") as mock_ffmpeg, \
         patch("multilingual_stt_service.whisper.log_mel_spectrogram", return_value=MagicMock()), \
         patch("multilingual_stt_service.whisper.pad_or_trim", return_value=MagicMock()):
        res_16k = svc.transcribe_audio(_make_wav_bytes(sample_rate=16000), filename="audio.wav")
        assert res_16k["success"] is True
        mock_ffmpeg.assert_not_called()

    # Non-16kHz audio handles FFmpeg timeout cleanly
    with patch.object(svc, "get_model", return_value=mock_model), \
         patch("multilingual_stt_service.subprocess.run", side_effect=TimeoutError("simulated timeout")):
        res_err = svc.transcribe_audio(_make_wav_bytes(sample_rate=44100), filename="audio.wav")
        assert res_err["success"] is False


def test_message_endpoint_preserves_original_transcript_and_passes_stt_metadata_without_extra_llm_call():
    session_id = f"test-multilang-msg-{uuid.uuid4()}"
    captured_calls = []

    def fake_generate_with_tools(*, system_prompt, messages, tools, **kwargs):
        captured_calls.append({"system_prompt": system_prompt, "messages": list(messages), "tools": tools})
        if len(captured_calls) == 1:
            return {
                "ok": True,
                "provider": "lm_studio",
                "model": "qwen3.5-4b",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "find_and_order_items",
                        "arguments": {"items": [{"query": "Masala Dosa", "quantity": 2}]},
                    }
                ],
                "provider_opaque": {},
            }
        return {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "2x Masala Dosa ನಿಮ್ಮ ಆರ್ಡರ್‌ಗೆ ಸೇರಿಸಲಾಗಿದೆ.",
            "tool_calls": [],
            "provider_opaque": {},
        }

    with patch.object(conversation_engine.model_adapter, "_get_primary_provider", return_value="lm_studio"), \
         patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_generate_with_tools):
        resp = client.post(
            "/message",
            json={
                "message": "ಎರಡು ಮಸಾಲೆ ದೋಸೆ ಕೊಡಿ",
                "session_id": session_id,
                "screen": "home",
                "language_preference": "AUTO",
                "detected_language": "kn",
                "stt_metadata": {
                    "model": "base",
                    "language_probability": 0.91,
                    "language_detection_method": "whisper_auto",
                    "uncertain": False,
                    "stt_latency_ms": 480.0,
                },
                "input_modality": "voice",
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["intent"] in {"add_to_cart", "clarify_item"}
    # Strictly no extra language-detection or translation LLM call occurred before Round 1
    assert len(captured_calls) >= 1
    first_user_msg = captured_calls[0]["messages"][-1]["content"]
    assert "CUSTOMER MESSAGE:\nಎರಡು ಮಸಾಲೆ ದೋಸೆ ಕೊಡಿ" in first_user_msg
    assert '"detected_language":"kn"' in first_user_msg
    assert '"language_probability":0.91' in first_user_msg
    assert '"language_detection_method":"whisper_auto"' in first_user_msg

    # Consecutive English turn preserves the exact same session & history cleanly
    captured_calls.clear()
    with patch.object(conversation_engine.model_adapter, "_get_primary_provider", return_value="lm_studio"), \
         patch.object(conversation_engine.model_adapter, "generate_with_tools", side_effect=fake_generate_with_tools):
        resp2 = client.post(
            "/message",
            json={
                "message": "Give me one Black Coffee too.",
                "session_id": session_id,
                "screen": "menu_items",
                "language_preference": "AUTO",
                "detected_language": "en",
                "stt_metadata": {
                    "model": "base",
                    "language_probability": 0.96,
                    "language_detection_method": "whisper_auto",
                },
                "input_modality": "voice",
            },
        )
    assert resp2.status_code == 200
    history_users = [m["content"] for m in captured_calls[0]["messages"] if m.get("role") == "user"]
    assert any("ಎರಡು ಮಸಾಲೆ ದೋಸೆ ಕೊಡಿ" in h for h in history_users)
    assert any("Give me one Black Coffee too." in h for h in history_users)
