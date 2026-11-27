"""
ElevenLabs Text-to-Speech (TTS) Service for TheAtom Prasadam
============================================================
Provides high-fidelity neural voice synthesis via the ElevenLabs REST API.
Converts generated audio to 24 kHz 16-bit mono WAV via ffmpeg pipe for
complete format parity with the kiosk's Kokoro and Soumya engines.
"""

import os
import re
import time
import shutil
import logging
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any
import requests
from perf_instrumentation import get_current_perf_record, perf_span

logger = logging.getLogger("prasadam.tts.elevenlabs")

DEFAULT_VOICE_ID = "EXAVITQu4vr4xnSDxMaL"
DEFAULT_MODEL_ID = "eleven_multilingual_v2"
BASE_API_URL = "https://api.elevenlabs.io/v1/text-to-speech"


class ElevenLabsAPIError(Exception):
    """Raised when the ElevenLabs API returns a non-200 HTTP response."""
    def __init__(self, status_code: int, message: str, detail: Optional[Any] = None):
        super().__init__(f"ElevenLabs API error ({status_code}): {message}")
        self.status_code = status_code
        self.message = message
        self.detail = detail


class ElevenLabsTTSService:
    """
    Client for ElevenLabs Text-to-Speech API.
    Handles text normalization, API communication, and audio format conversion.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        voice_id: Optional[str] = None,
        model_id: Optional[str] = None,
        timeout: float = 20.0,
    ):
        self._explicit_key = api_key.strip() if api_key is not None else None
        self._explicit_voice_id = voice_id.strip() if voice_id is not None else None
        self._explicit_model_id = model_id.strip() if model_id is not None else None
        self.timeout = timeout
        self.ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        self.sample_rate = 24000
        self._last_verification_status: Optional[str] = None
        self._last_verification_error: Optional[str] = None
        self._last_verified_at: Optional[float] = None
        self._last_verified_key: Optional[str] = None

    PLACEHOLDER_KEYS = {"PASTE_YOUR_NEW_API_KEY_HERE", "your_api_key_here"}

    def is_configured(self) -> bool:
        """Returns True if an API key is present, non-empty, and not a placeholder."""
        key = self.get_api_key()
        return bool(key and key.strip() and key.strip() not in self.PLACEHOLDER_KEYS)

    def is_authenticated(self) -> bool:
        """Returns True only if authentication has been verified against ElevenLabs."""
        return self._last_verification_status == "verified"

    def is_available(self) -> bool:
        """Returns True if ElevenLabs is configured and eligible to be attempted as primary."""
        return self.is_configured()

    def verify_credentials(self, force: bool = False) -> bool:
        """
        Actively checks credentials against ElevenLabs API.
        Never exposes secrets in logs. Returns True if authentication succeeds.
        """
        if not self.is_configured():
            self._last_verification_status = "unconfigured"
            self._last_verification_error = "API key not configured"
            return False

        if not force and self._last_verification_status == "verified":
            return True

        key = self.get_api_key()
        if not key.startswith("sk_"):
            self._last_verification_status = "failed"
            self._last_verification_error = "API key ID used instead of secret key (must start with 'sk_')"
            return False

        try:
            # 1. First probe: Standard user account check
            resp = requests.get(
                "https://api.elevenlabs.io/v1/user",
                headers={"xi-api-key": key, "User-Agent": "TheAtom-Prasadam-Kiosk/1.0"},
                timeout=5.0,
            )
            if resp.status_code == 200:
                self._last_verification_status = "verified"
                self._last_verification_error = None
                self._last_verified_at = time.time()
                logger.info("ElevenLabs API authentication successfully verified via /v1/user.")
                return True

            # 2. Second probe: Granular API keys with only text_to_speech permission cannot access /v1/user.
            # Probe text_to_speech endpoint directly with empty text (zero character quota cost).
            probe_voice = self.get_voice_id()
            probe_resp = requests.post(
                f"{BASE_API_URL}/{probe_voice}",
                headers={"xi-api-key": key, "Content-Type": "application/json", "User-Agent": "TheAtom-Prasadam-Kiosk/1.0"},
                json={"text": ""},
                timeout=5.0,
            )
            if probe_resp.status_code == 200:
                self._last_verification_status = "verified"
                self._last_verification_error = None
                self._last_verified_at = time.time()
                logger.info("ElevenLabs API authentication successfully verified via granular text-to-speech permission.")
                return True
            else:
                self._last_verification_status = "failed"
                self._last_verification_error = f"HTTP {probe_resp.status_code}"
                logger.warning("ElevenLabs credential verification failed: HTTP %s", probe_resp.status_code)
                return False
        except Exception as e:
            self._last_verification_status = "failed"
            self._last_verification_error = str(e)
            logger.warning("ElevenLabs credential verification exception: %s", repr(e))
            return False

    def get_api_key(self) -> str:
        """Dynamically reads the API key from environment if not set explicitly."""
        if self._explicit_key is not None:
            return self._explicit_key.strip().strip("'\"")
        return os.getenv("ELEVENLABS_API_KEY", "").strip().strip("'\"")

    def get_voice_id(self) -> str:
        """Dynamically reads the voice ID from environment if not set explicitly."""
        if self._explicit_voice_id is not None:
            return self._explicit_voice_id.strip().strip("'\"")
        return os.getenv("ELEVENLABS_VOICE_ID", DEFAULT_VOICE_ID).strip().strip("'\"")

    @property
    def model_id(self) -> str:
        """Dynamically reads the model ID from environment if not set explicitly."""
        if self._explicit_model_id is not None:
            return self._explicit_model_id.strip().strip("'\"")
        return os.getenv("ELEVENLABS_MODEL_ID", DEFAULT_MODEL_ID).strip().strip("'\"")

    def get_masked_key(self) -> str:
        """Returns masked API key for safe logging and diagnostic status."""
        key = self.get_api_key()
        if not key:
            return ""
        if len(key) <= 8:
            return "***"
        return f"{key[:4]}...{key[-4:]}"

    def clean_text(self, text: str) -> str:
        """Prepares text for natural speech synthesis."""
        if not text:
            return ""
        cleaned = text.strip()
        # Normalize Indian rupee symbols and abbreviations
        cleaned = re.sub(r"₹\s*(\d+(?:\.\d+)?)", r"\1 rupees", cleaned)
        cleaned = re.sub(r"(?:Rs\.?|INR)\s*(\d+(?:\.\d+)?)", r"\1 rupees", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"₹", " rupees", cleaned)
        # Remove markdown symbols and brackets
        cleaned = re.sub(r"[*_~`#\[\](){}\"\<\>]", " ", cleaned)
        # Collapse multiple whitespace characters
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def convert_mp3_to_wav(self, mp3_bytes: bytes) -> bytes:
        """
        Converts MP3 audio bytes to 24 kHz 16-bit mono WAV.
        Uses a seekable temporary file so ffmpeg writes exact standard RIFF and data chunk headers.
        Falls back to raw MP3 bytes if ffmpeg is unavailable.
        """
        if not self.ffmpeg_bin or not os.path.exists(self.ffmpeg_bin):
            logger.warning("ffmpeg binary not found at '%s'. Returning direct MP3 stream.", self.ffmpeg_bin)
            return mp3_bytes

        tmp_in = None
        tmp_out = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as in_f:
                in_f.write(mp3_bytes)
                tmp_in = in_f.name

            tmp_out = tmp_in + ".wav"
            cmd = [
                self.ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel", "error",
                "-i", tmp_in,
                "-ar", str(self.sample_rate),
                "-ac", "1",
                "-c:a", "pcm_s16le",
                tmp_out
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=10)
            if res.returncode == 0 and os.path.exists(tmp_out):
                wav_bytes = Path(tmp_out).read_bytes()
                if wav_bytes:
                    return wav_bytes
            logger.error("ffmpeg audio conversion failed (code %d): %s", res.returncode, res.stderr.decode(errors="ignore"))
            return mp3_bytes
        except Exception as e:
            logger.warning("ffmpeg conversion exception: %s. Returning raw MP3 bytes.", repr(e))
            return mp3_bytes
        finally:
            if tmp_in and os.path.exists(tmp_in):
                try:
                    os.unlink(tmp_in)
                except Exception:
                    pass
            if tmp_out and os.path.exists(tmp_out):
                try:
                    os.unlink(tmp_out)
                except Exception:
                    pass

    def synthesize(
        self,
        text: str,
        voice_id: Optional[str] = None,
        stability: float = 0.5,
        similarity_boost: float = 0.75,
    ) -> Dict[str, Any]:
        """
        Synthesizes text using ElevenLabs API.
        Raises ElevenLabsAPIError on any non-200 response.
        """
        api_key = self.get_api_key()
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is not configured or empty.")

        # Use explicit voice ID if provided and valid for ElevenLabs, else default configured voice ID
        if voice_id and len(voice_id) >= 15 and "_" not in voice_id:
            target_voice = voice_id.strip()
        else:
            target_voice = self.get_voice_id()
        clean = self.clean_text(text)
        if not clean:
            clean = "Prasadam order updated."

        url = f"{BASE_API_URL}/{target_voice}"
        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
            "User-Agent": "TheAtom-Prasadam-Kiosk/1.0",
        }
        payload = {
            "text": clean,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": stability,
                "similarity_boost": similarity_boost,
            },
        }

        t_tts0 = time.perf_counter()
        perf_rec = get_current_perf_record()

        logger.info(
            "Calling ElevenLabs TTS (voice=%s, model=%s, text='%s')",
            target_voice, self.model_id, clean[:60]
        )

        t_http0 = time.perf_counter()
        try:
            with perf_span("tts", "elevenlabs_http_post", meta={"voice": target_voice, "model": self.model_id, "text_chars": len(clean)}):
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        except requests.RequestException as e:
            logger.error("ElevenLabs network/connection error: %s", repr(e))
            raise ElevenLabsAPIError(status_code=503, message=f"ElevenLabs connection failed: {e}") from e
        provider_http_ms = (time.perf_counter() - t_http0) * 1000.0

        if resp.status_code != 200:
            error_message = "Unknown ElevenLabs error"
            error_detail = None
            try:
                err_json = resp.json()
                detail = err_json.get("detail", {})
                if isinstance(detail, dict):
                    error_message = detail.get("message") or detail.get("status") or str(detail)
                    error_detail = detail
                elif isinstance(detail, str):
                    error_message = detail
                    error_detail = detail
            except Exception:
                error_message = resp.text[:200]

            if resp.status_code == 401:
                self._last_verification_status = "failed"
                self._last_verification_error = f"HTTP 401: {error_message}"

            logger.error(
                "ElevenLabs API error (HTTP %d): %s (Voice ID: %s)",
                resp.status_code, error_message, target_voice
            )
            raise ElevenLabsAPIError(
                status_code=resp.status_code,
                message=error_message,
                detail=error_detail,
            )

        raw_audio = resp.content
        if not raw_audio:
            raise ElevenLabsAPIError(status_code=502, message="ElevenLabs returned empty audio payload.")

        # Update verified status on successful response
        self._last_verification_status = "verified"
        self._last_verification_error = None
        self._last_verified_at = time.time()

        # Convert to 24 kHz mono WAV for complete parity with Kokoro
        t_conv0 = time.perf_counter()
        with perf_span("tts", "elevenlabs_ffmpeg_mp3_to_wav", meta={"mp3_bytes": len(raw_audio)}):
            processed_audio = self.convert_mp3_to_wav(raw_audio)
        transcode_ms = (time.perf_counter() - t_conv0) * 1000.0
        is_wav = processed_audio[:4] == b"RIFF"
        total_ms = (time.perf_counter() - t_tts0) * 1000.0
        if perf_rec:
            perf_rec.record_tts({
                "engine": "elevenlabs",
                "voice": target_voice,
                "model": self.model_id,
                "lang": "en",
                "duration_ms": round(total_ms, 3),
                "cache_hit": False,
                "audio_bytes": len(processed_audio),
                "mp3_bytes": len(raw_audio),
                "text_chars": len(clean),
                "provider_http_ms": round(provider_http_ms, 3),
                "transcode_ms": round(transcode_ms, 3),
            })

        logger.info(
            "ElevenLabs audio synthesized successfully: %d bytes (%s)",
            len(processed_audio), "24 kHz WAV" if is_wav else "MP3"
        )

        return {
            "audio_bytes": processed_audio,
            "engine": "elevenlabs",
            "voice": target_voice,
            "model": self.model_id,
            "lang": "en",
            "sample_rate": self.sample_rate if is_wav else 44100,
            "content_type": "audio/wav" if is_wav else "audio/mpeg",
        }

    def get_status(self, verify_if_unverified: bool = True) -> Dict[str, Any]:
        """Returns diagnostic details for ElevenLabs TTS."""
        key = self.get_api_key()
        if self._last_verified_key != key:
            self._last_verification_status = None
            self._last_verification_error = None
            self._last_verified_key = key

        is_placeholder = key.strip() in self.PLACEHOLDER_KEYS
        is_configured = bool(key and key.strip() and not is_placeholder)
        starts_with_sk = key.startswith("sk_")

        if not is_configured:
            key_format = "unconfigured"
            self._last_verification_status = "unconfigured"
        elif starts_with_sk:
            key_format = "valid_secret_key_format"
            if verify_if_unverified and self._last_verification_status is None:
                self.verify_credentials()
        else:
            key_format = "api_key_id_format"
            self._last_verification_status = "failed"
            self._last_verification_error = "API key ID used instead of secret key (must start with 'sk_')"

        auth_status = self._last_verification_status or "unverified"
        is_authenticated = (auth_status == "verified")

        return {
            "available": is_configured and is_authenticated,
            "configured": is_configured,
            "authenticated": is_authenticated,
            "verification_status": auth_status,
            "verification_error": self._last_verification_error,
            "is_placeholder": is_placeholder,
            "is_secret_key_format": starts_with_sk,
            "key_format": key_format,
            "voice_id": self.get_voice_id(),
            "model_id": self.model_id,
            "api_key_masked": self.get_masked_key(),
            "sample_rate": self.sample_rate,
            "ffmpeg_available": bool(self.ffmpeg_bin and os.path.exists(self.ffmpeg_bin)),
        }
