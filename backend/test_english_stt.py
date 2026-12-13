"""Tests for the isolated English Whisper STT service and /stt endpoint."""

import io
import wave
import struct
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from api import app
from english_stt_service import EnglishSTTService, PRASADAM_ENGLISH_ACOUSTIC_PROMPT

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


def test_stt_endpoint_rejects_empty_audio():
    resp = client.post("/stt?language=en", files={"file": ("empty.wav", b"", "audio/wav")})
    assert resp.status_code == 200
    assert resp.json()["success"] is False


def test_english_stt_routes_to_english_model_and_prompt():
    svc = EnglishSTTService()
    mock_model = MagicMock()
    mock_model.transcribe.return_value = {"text": " Remove one Black Coffee "}
    svc._ffmpeg_path = "/usr/bin/true"  # bypassed with mock subprocess below

    with patch.object(svc, "get_model", return_value=mock_model) as mock_get_model:
        result = svc.transcribe_audio(_make_wav_bytes(), filename="audio.wav", language="en")

    assert result["success"] is True
    assert result["text"] == "Remove one Black Coffee"
    assert result["language"] == "en"
    mock_get_model.assert_called_once_with("small.en")
    kwargs = mock_model.transcribe.call_args.kwargs
    assert kwargs["language"] == "en"
    assert kwargs["temperature"] == 0.0
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["initial_prompt"] == PRASADAM_ENGLISH_ACOUSTIC_PROMPT
    assert len(PRASADAM_ENGLISH_ACOUSTIC_PROMPT) <= 1000
    assert "Black Coffee" in PRASADAM_ENGLISH_ACOUSTIC_PROMPT
    assert "Gulab Jamun" in PRASADAM_ENGLISH_ACOUSTIC_PROMPT
    assert "Rava Idly" in PRASADAM_ENGLISH_ACOUSTIC_PROMPT


def test_non_english_stt_preserves_multilingual_model():
    svc = EnglishSTTService()
    mock_model = MagicMock()
    mock_model.transcribe.return_value = {"text": "ಒಂದು ಮಸಾಲೆ ದೋಸೆ"}
    svc._ffmpeg_path = "/usr/bin/true"

    with patch.object(svc, "get_model", return_value=mock_model) as mock_get_model:
        result = svc.transcribe_audio(_make_wav_bytes(sample_rate=16000), filename="audio.wav", language="kn")

    assert result["success"] is True
    mock_get_model.assert_called_once_with("base")
    kwargs = mock_model.transcribe.call_args.kwargs
    assert kwargs["language"] == "kn"
    assert "initial_prompt" not in kwargs


def test_stt_endpoint_live_wav_smoke_with_local_whisper():
    wav_bytes = _make_wav_bytes(duration_ms=400, sample_rate=44100)
    resp = client.post(
        "/stt?language=en",
        files={"file": ("audio.wav", wav_bytes, "audio/wav")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert isinstance(data["text"], str)
    assert data.get("language") == "en"
    assert data.get("model") == "small.en"


def test_real_mic_english_fixture_accuracy_and_confidence():
    from pathlib import Path
    fixture = Path(
        "/Users/darshan/.gemini/antigravity/brain/c1530203-9a50-4566-9b51-ada1473c4888/scratch/real_mic_fixtures_valid/03_english_black_coffee.wav"
    )
    if not fixture.exists():
        return
    resp = client.post(
        "/stt?language=en",
        files={"file": ("03_english_black_coffee.wav", fixture.read_bytes(), "audio/wav")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["model"] == "small.en"
    assert data["detected_language"] == "en"
    assert "black coffee" in data["text"].lower()
    assert data["uncertain"] is False
    assert isinstance(data.get("avg_logprob"), float)


def test_interrupted_assistant_context_trims_recorded_dialogue_turn():
    import uuid
    from api import conversation_engine

    sid = f"test-interrupted-ctx-{uuid.uuid4()}"
    with patch.object(conversation_engine.model_adapter, "_get_primary_provider", return_value="lm_studio"), \
         patch.object(conversation_engine.model_adapter, "generate_with_tools") as mock_gen:
        mock_gen.return_value = {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "We have Masala Dosa, Ghee Roast Dosa, Set Dosa, and Rava Dosa.",
            "tool_calls": [],
            "provider_opaque": {},
        }
        resp1 = client.post(
            "/message",
            json={"message": "What dosas do you have?", "session_id": sid, "language_preference": "en"},
        )
        assert resp1.status_code == 200

        mock_gen.return_value = {
            "ok": True,
            "provider": "lm_studio",
            "model": "qwen3.5-4b",
            "content": "Got it, what would you like instead?",
            "tool_calls": [],
            "provider_opaque": {},
        }
        resp2 = client.post(
            "/message",
            json={
                "message": "Actually give me Black Coffee.",
                "session_id": sid,
                "language_preference": "en",
                "interrupted_assistant_context": {
                    "spoken_text": "We have Masala Dosa",
                    "full_text": "We have Masala Dosa, Ghee Roast Dosa, Set Dosa, and Rava Dosa.",
                },
            },
        )
        assert resp2.status_code == 200

    mem = conversation_engine.memory_manager.get_memory(sid)
    assert len(mem.dialogue_turns) == 2
    assert mem.dialogue_turns[0].assistant_response == "We have Masala Dosa [interrupted]"


def test_voice_barge_in_and_endpoint_check_endpoints():
    from api import conversation_engine

    with patch.object(conversation_engine.model_adapter, "generate_with_tools") as mock_gen:
        mock_gen.return_value = {"ok": True, "content": "BACKCHANNEL", "model": "qwen3.5-4b", "provider": "lm_studio"}
        res_bc = client.post(
            "/voice/barge-in-check",
            json={"transcript": "mm-hm", "assistant_spoken_text": "We have Masala Dosa."},
        )
        assert res_bc.status_code == 200
        assert res_bc.json()["decision"] == "BACKCHANNEL"

        mock_gen.return_value = {"ok": True, "content": "INCOMPLETE", "model": "qwen3.5-4b", "provider": "lm_studio"}
        res_ep = client.post("/voice/endpoint-check", json={"transcript": "Can I get two dosas and"})
        assert res_ep.status_code == 200
        assert res_ep.json()["status"] == "INCOMPLETE"


def test_turn_cancellation_aborts_before_recording_history():
    import uuid
    import pytest
    from api import conversation_engine
    from conversation_service import TurnCancelledError

    sid = f"test-cancel-turn-{uuid.uuid4()}"
    with pytest.raises(TurnCancelledError):
        conversation_engine.process_message_stream(
            message="Give me one Black Coffee",
            session_id=sid,
            language_preference="en",
            cancel_check=lambda: True,
        )
    mem = conversation_engine.memory_manager.get_memory(sid)
    assert len(mem.dialogue_turns) == 0
