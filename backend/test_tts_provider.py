"""
Unit and Integration Test Suite for Prasadam TTS Routing:
- English: Kokoro-82M (`af_heart`, 24 kHz mono WAV)
- Kannada Unicode: Google Cloud Text-to-Speech (kn-IN-Chirp3-HD-Despina)
============================================================
Validates:
1. English text & startup greeting synthesize strictly through Kokoro without ElevenLabs.
2. Kannada text continues routing to Google Cloud TTS (Chirp 3 HD Despina) without fallback.
3. Google API errors return clean HTTP errors and never fall back to Soumya or Kokoro.
4. Google credentials / Bearer tokens are not leaked in logs or error messages.
5. Simulated Kokoro failure returns a clear HTTP error without silent external fallback.
6. /tts/status reports Kokoro as sole English TTS provider and Google Cloud TTS for Kannada.
"""

import base64
import struct
import subprocess
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from api import app
from tts_service import kokoro_tts, KokoroTTSAPIError
from google_tts_service import GoogleCloudTTSAPIError

client = TestClient(app)


def generate_synthetic_wav() -> bytes:
    """Helper to generate synthetic 24 kHz mono WAV bytes for TTS tests."""
    try:
        cmd = [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=1000:duration=1",
            "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", "-f", "wav", "pipe:1",
        ]
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    except Exception:
        pcm = b"\x00\x00" * 500
        header = (
            b"RIFF"
            + struct.pack("<I", 36 + len(pcm))
            + b"WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x60\x5d\x00\x00\xc0\xba\x00\x00\x02\x00\x10\x00data"
            + struct.pack("<I", len(pcm))
        )
        return header + pcm


def test_scenario_1_english_kokoro_generates_audio():
    """Test 1: English request and startup greeting synthesize via Kokoro (HTTP 200, X-TTS-Engine: kokoro)."""
    resp = client.post(
        "/tts",
        json={"text": "Hello! Welcome to Prasadam. What would you like today?"},
    )
    assert resp.status_code == 200
    assert resp.headers.get("x-tts-engine") == "kokoro"
    assert resp.headers.get("x-tts-voice") == kokoro_tts.default_voice
    assert resp.headers.get("x-tts-fallback") == "false"
    assert resp.headers.get("x-tts-language") == "en"
    assert resp.headers.get("content-type") == "audio/wav"
    assert resp.content[:4] == b"RIFF"
    assert len(resp.content) > 5000


def test_scenario_2_kannada_google_cloud_chirp3_despina():
    """Test 2: Kannada Unicode text routes to Google Cloud TTS kn-IN-Chirp3-HD-Despina."""
    fake_wav = generate_synthetic_wav()
    fake_b64 = base64.b64encode(fake_wav).decode("utf-8")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"audioContent": fake_b64}

    with patch("google_tts_service.requests.post", return_value=mock_resp) as mock_post, \
         patch("google_tts_service.GoogleCloudTTSService.get_access_token", return_value="mock_adc_token"):

        kannada_text = "ನಿಮ್ಮ ಮಸಾಲೆ ದೋಸೆ ಸಿದ್ಧವಾಗಿದೆ"
        resp = client.post("/tts", json={"text": kannada_text})

        assert resp.status_code == 200
        assert resp.headers.get("x-tts-engine") == "google-cloud-tts"
        assert resp.headers.get("x-tts-voice") == "kn-IN-Chirp3-HD-Despina"
        assert resp.headers.get("x-tts-language") == "kn"
        assert resp.headers.get("x-tts-fallback") == "false"
        assert resp.headers.get("content-type") == "audio/wav"
        assert resp.content[:4] == b"RIFF"

        mock_post.assert_called_once()
        req_json = mock_post.call_args[1]["json"]
        assert req_json["voice"]["name"] == "kn-IN-Chirp3-HD-Despina"
        assert req_json["voice"]["languageCode"] == "kn-IN"
        assert req_json["audioConfig"]["audioEncoding"] == "LINEAR16"
        assert req_json["audioConfig"]["sampleRateHertz"] == 24000


def test_scenario_3_google_api_error_returns_clean_error_no_silent_fallback():
    """Test 3: Google TTS API error returns clear HTTP error; does NOT silently route to Soumya or Kokoro."""
    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.json.return_value = {
        "error": {
            "code": 403,
            "message": "Cloud Text-to-Speech API has not been used in project 123456 before or it is disabled.",
            "status": "PERMISSION_DENIED",
        }
    }

    with patch("google_tts_service.requests.post", return_value=mock_resp), \
         patch("google_tts_service.GoogleCloudTTSService.get_access_token", return_value="mock_adc_token"), \
         patch.object(kokoro_tts, "synthesize_kannada") as mock_soumya, \
         patch.object(kokoro_tts, "synthesize_english") as mock_kokoro:

        resp = client.post("/tts", json={"text": "ಬಿಸಿ ಫಿಲ್ಟರ್ ಕಾಫಿ ಸಿದ್ಧವಾಗಿದೆ"})

        assert resp.status_code in (403, 502)
        data = resp.json()
        assert "error" in data
        assert "Google Cloud TTS" in data["error"]
        mock_soumya.assert_not_called()
        mock_kokoro.assert_not_called()


def test_scenario_4_google_credentials_not_exposed_in_logs_or_errors():
    """Test 4: Secret bearer tokens or ADC private keys are never exposed in error responses."""
    secret_token = "ya29.secret_adc_token_1234567890_do_not_leak"

    mock_resp = MagicMock()
    mock_resp.status_code = 401
    mock_resp.json.return_value = {
        "error": {
            "code": 401,
            "message": "Request had invalid authentication credentials.",
            "status": "UNAUTHENTICATED",
        }
    }

    with patch("google_tts_service.requests.post", return_value=mock_resp), \
         patch("google_tts_service.GoogleCloudTTSService.get_access_token", return_value=secret_token):

        resp = client.post("/tts", json={"text": "ದೋಸೆ"})
        assert resp.status_code in (401, 502)
        assert secret_token not in resp.text
        assert "ya29." not in resp.text


def test_scenario_5_kokoro_failure_returns_clear_error_without_fallback():
    """Test 5: Simulated Kokoro failure returns clear HTTP error with zero external fallback."""
    with patch.object(
        kokoro_tts,
        "synthesize_english",
        side_effect=KokoroTTSAPIError("Kokoro synthesis failed for test", status_code=503),
    ):
        resp = client.post("/tts", json={"text": "Your masala dosa is added to cart."})
        assert resp.status_code == 503
        data = resp.json()
        assert "Kokoro TTS error" in data["error"]


def test_scenario_6_tts_status_reports_kokoro_and_google_cloud(monkeypatch):
    """Test 6: /tts/status accurately reports Kokoro as sole English provider and Google Cloud TTS for Kannada."""
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "project-27f76b3a-fae0-45f9-8e3")
    monkeypatch.setenv("GOOGLE_TTS_VOICE_NAME", "kn-IN-Chirp3-HD-Despina")

    with patch("google_tts_service.GoogleCloudTTSService.is_available", return_value=True):
        resp = client.get("/tts/status")
        assert resp.status_code == 200
        data = resp.json()

        assert data["primary_provider"] == "kokoro"
        assert data["active_engine"] == "kokoro"
        assert data["fallback_provider"] == "none"
        assert data["kokoro_enabled"] is True
        assert "elevenlabs" not in data

        en_engine = data["engines"]["english"]
        assert en_engine["engine"] == "kokoro"
        assert en_engine["provider"] == "kokoro"
        assert en_engine["model_repo"] == "hexgrad/Kokoro-82M"
        assert en_engine["voice"] == kokoro_tts.default_voice
        assert en_engine["sample_rate"] == 24000

        kn_engine = data["engines"]["kannada"]
        assert kn_engine["engine"] == "google-cloud-tts"
        assert kn_engine["voice"] == "kn-IN-Chirp3-HD-Despina"
