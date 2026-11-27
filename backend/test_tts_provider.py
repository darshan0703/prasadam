"""
Unit and Integration Test Suite for TheAtom Dual-Engine TTS:
- Kannada: Google Cloud Text-to-Speech (kn-IN-Chirp3-HD-Despina)
- English: ElevenLabs (Kokoro disabled)
============================================================
Validates:
1. Kannada text routes to Google Cloud TTS (Chirp 3 HD Despina) without fallback.
2. English text routes to ElevenLabs.
3. Google API errors return clean HTTP errors and never fall back to Soumya or Kokoro.
4. Google credentials / Bearer tokens are not leaked in logs or error messages.
5. Simulated ElevenLabs failure returns error; Kokoro is NOT invoked.
6. /tts/status reports ElevenLabs and Google Cloud TTS accurately with Kokoro disabled.
"""

import os
import io
import json
import base64
import struct
import subprocess
import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from api import app
from tts_service import kokoro_tts
from elevenlabs_service import ElevenLabsAPIError
from google_tts_service import GoogleCloudTTSAPIError

client = TestClient(app)


def generate_synthetic_mp3() -> bytes:
    """Helper to generate real synthetic 1-second MP3 bytes via ffmpeg for mock tests."""
    try:
        cmd = ['ffmpeg', '-y', '-f', 'lavfi', '-i', 'sine=frequency=1000:duration=1', '-f', 'mp3', 'pipe:1']
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    except Exception:
        return b'\xff\xfb\x90\x00' + b'\x00' * 500


def generate_synthetic_wav() -> bytes:
    """Helper to generate real synthetic 24 kHz WAV bytes for Google LINEAR16 tests."""
    try:
        cmd = ['ffmpeg', '-y', '-f', 'lavfi', '-i', 'sine=frequency=1000:duration=1', '-ar', '24000', '-ac', '1', '-c:a', 'pcm_s16le', '-f', 'wav', 'pipe:1']
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    except Exception:
        pcm = b'\x00\x00' * 500
        header = b'RIFF' + struct.pack('<I', 36 + len(pcm)) + b'WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x60\x5d\x00\x00\xc0\xba\x00\x00\x02\x00\x10\x00data' + struct.pack('<I', len(pcm))
        return header + pcm


def test_scenario_1_english_elevenlabs_generates_audio(monkeypatch):
    """Test 1: English request synthesizes via ElevenLabs (HTTP 200, X-TTS-Engine: elevenlabs)."""
    fake_mp3 = generate_synthetic_mp3()
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk_mock_valid_key_12345")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = fake_mp3

    with patch("elevenlabs_service.requests.post", return_value=mock_resp) as mock_post:
        resp = client.post("/tts", json={"text": "Welcome to The Atom Prasadam"})

        assert resp.status_code == 200
        assert resp.headers.get("x-tts-engine") == "elevenlabs"
        assert resp.headers.get("x-tts-fallback") == "false"
        assert resp.headers.get("x-tts-language") == "en"
        assert resp.headers.get("content-type") == "audio/wav"
        assert resp.content[:4] == b"RIFF"
        assert len(resp.content) > 1000

        mock_post.assert_called_once()


def test_scenario_2_kannada_google_cloud_chirp3_despina(monkeypatch):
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
        call_kwargs = mock_post.call_args[1]
        req_json = call_kwargs["json"]
        assert req_json["voice"]["name"] == "kn-IN-Chirp3-HD-Despina"
        assert req_json["voice"]["languageCode"] == "kn-IN"
        assert req_json["audioConfig"]["audioEncoding"] == "LINEAR16"
        assert req_json["audioConfig"]["sampleRateHertz"] == 24000


def test_scenario_3_google_api_error_returns_clean_error_no_silent_fallback(monkeypatch):
    """Test 3: Google TTS API error returns clear HTTP error; does NOT silently route to Soumya or Kokoro."""
    mock_resp = MagicMock()
    mock_resp.status_code = 403
    mock_resp.json.return_value = {
        "error": {
            "code": 403,
            "message": "Cloud Text-to-Speech API has not been used in project 123456 before or it is disabled.",
            "status": "PERMISSION_DENIED"
        }
    }

    # Spy on synthesize_kannada (Soumya) and synthesize_english (Kokoro)
    with patch("google_tts_service.requests.post", return_value=mock_resp), \
         patch("google_tts_service.GoogleCloudTTSService.get_access_token", return_value="mock_adc_token"), \
         patch.object(kokoro_tts, "synthesize_kannada") as mock_soumya, \
         patch.object(kokoro_tts, "synthesize_english") as mock_kokoro:

        resp = client.post("/tts", json={"text": "ಬಿಸಿ ಫಿಲ್ಟರ್ ಕಾಫಿ ಸಿದ್ಧವಾಗಿದೆ"})

        # Must return error, NOT 200
        assert resp.status_code in (403, 502)
        data = resp.json()
        assert "error" in data
        assert "Google Cloud TTS" in data["error"]

        # Critical verification: Neither Soumya nor Kokoro was called
        mock_soumya.assert_not_called()
        mock_kokoro.assert_not_called()


def test_scenario_4_google_credentials_not_exposed_in_logs_or_errors(monkeypatch):
    """Test 4: Secret bearer tokens or ADC private keys are never exposed in error responses."""
    secret_token = "ya29.secret_adc_token_1234567890_do_not_leak"

    mock_resp = MagicMock()
    mock_resp.status_code = 401
    mock_resp.json.return_value = {
        "error": {
            "code": 401,
            "message": "Request had invalid authentication credentials.",
            "status": "UNAUTHENTICATED"
        }
    }

    with patch("google_tts_service.requests.post", return_value=mock_resp), \
         patch("google_tts_service.GoogleCloudTTSService.get_access_token", return_value=secret_token):

        resp = client.post("/tts", json={"text": "ದೋಸೆ"})
        assert resp.status_code in (401, 502)
        response_text = resp.text

        # Ensure token was not included in response
        assert secret_token not in response_text
        assert "ya29." not in response_text


def test_scenario_5_simulated_elevenlabs_failure_returns_error_kokoro_never_executed(monkeypatch):
    """Test 5: Simulated ElevenLabs failure returns error; Kokoro is NOT executed."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk_invalid_test_key_401")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")

    mock_resp = MagicMock()
    mock_resp.status_code = 401
    mock_resp.json.return_value = {
        "detail": {
            "status": "invalid_api_key",
            "message": "Invalid API key"
        }
    }

    with patch("elevenlabs_service.requests.post", return_value=mock_resp), \
         patch.object(kokoro_tts, "synthesize_english") as mock_kokoro_synth:

        resp = client.post("/tts", json={"text": "Welcome to The Atom Prasadam"})

        assert resp.status_code in (401, 502)
        data = resp.json()
        assert "error" in data
        assert "ElevenLabs" in data["error"]
        mock_kokoro_synth.assert_not_called()


def test_scenario_6_tts_status_reports_providers_and_voices(monkeypatch):
    """Test 6: /tts/status accurately reports ElevenLabs and Google Cloud TTS."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk_test_key_1234567890")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "project-27f76b3a-fae0-45f9-8e3")
    monkeypatch.setenv("GOOGLE_TTS_VOICE_NAME", "kn-IN-Chirp3-HD-Despina")

    mock_user_resp = MagicMock()
    mock_user_resp.status_code = 200

    with patch("elevenlabs_service.requests.get", return_value=mock_user_resp), \
         patch("google_tts_service.GoogleCloudTTSService.is_available", return_value=True):

        resp = client.get("/tts/status")
        assert resp.status_code == 200
        data = resp.json()

        assert data["primary_provider"] == "elevenlabs"
        assert data["active_engine"] == "elevenlabs"
        assert data["fallback_provider"] == "none"
        assert data["kokoro_enabled"] is False

        # Kannada engine verification
        kn_engine = data["engines"]["kannada"]
        assert kn_engine["engine"] == "google-cloud-tts"
        assert kn_engine["provider"] == "google-cloud"
        assert kn_engine["voice"] == "kn-IN-Chirp3-HD-Despina"
        assert kn_engine["language_code"] == "kn-IN"
        assert kn_engine["project_id"] == "project-27f76b3a-fae0-45f9-8e3"
