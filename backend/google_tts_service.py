"""
Google Cloud Text-to-Speech (TTS) Service for TheAtom Prasadam
============================================================
Provides high-fidelity neural voice synthesis for Kannada using
Google Cloud's Chirp 3 HD voice: kn-IN-Chirp3-HD-Despina.

Authentication:
- Uses Google Application Default Credentials (ADC) via `google.auth.default()`.
- Sets quota project via `GOOGLE_CLOUD_PROJECT` (default: project-27f76b3a-fae0-45f9-8e3).
- Synthesizes directly to 24 kHz 16-bit mono LINEAR16 (WAV) for seamless parity.
- Never logs credentials, tokens, or sensitive headers.
"""

import os
import re
import time
import base64
import logging
import threading
from typing import Optional, Dict, Any
import requests
from requests.adapters import HTTPAdapter
from perf_instrumentation import get_current_perf_record, perf_span

logger = logging.getLogger("prasadam.tts.google")

DEFAULT_PROJECT_ID = "project-27f76b3a-fae0-45f9-8e3"
DEFAULT_VOICE_NAME = "kn-IN-Chirp3-HD-Despina"
DEFAULT_LANGUAGE_CODE = "kn-IN"
# Singapore regional endpoint (~1.05s RTT vs ~2.0-2.5s global from India); still overridable via env.
SYNTHESIZE_URL = (
    os.getenv("GOOGLE_TTS_SYNTHESIZE_URL", "").strip()
    or "https://asia-southeast1-texttospeech.googleapis.com/v1/text:synthesize"
)
_ORIG_REQUESTS_POST = requests.post


class _IPv4HTTPAdapter(HTTPAdapter):
    """Forces IPv4 (AF_INET) on keepalive sessions to avoid IPv6 DNS/handshake stalls."""

    def init_poolmanager(self, *args, **kwargs):
        kwargs["source_address"] = ("0.0.0.0", 0)
        return super().init_poolmanager(*args, **kwargs)

try:
    import google.auth
    from google.auth.transport.requests import Request as GoogleAuthRequest
except ImportError:
    google = None
    GoogleAuthRequest = None


class GoogleCloudTTSAPIError(Exception):
    """Raised when Google Cloud TTS API returns a non-200 HTTP response or network error."""
    def __init__(self, status_code: int, message: str, detail: Optional[Any] = None):
        super().__init__(f"Google Cloud TTS API error ({status_code}): {message}")
        self.status_code = status_code
        self.message = message
        self.detail = detail


class GoogleCloudTTSService:
    """
    Client for Google Cloud Text-to-Speech REST API.
    Authenticates via Application Default Credentials (ADC).
    """

    def __init__(
        self,
        project_id: Optional[str] = None,
        voice_name: Optional[str] = None,
        language_code: Optional[str] = None,
        sample_rate: int = 24000,
        timeout: float = 25.0,
    ):
        self._explicit_project_id = project_id.strip() if project_id else None
        self._explicit_voice_name = voice_name.strip() if voice_name else None
        self._explicit_language_code = language_code.strip() if language_code else None
        self.sample_rate = sample_rate
        self.timeout = timeout
        self._credentials = None
        self._auth_request = GoogleAuthRequest() if GoogleAuthRequest else None
        self._detected_project_id: Optional[str] = None
        self._last_verification_status: Optional[str] = None
        self._last_verification_error: Optional[str] = None
        self._last_verified_at: Optional[float] = None
        self._cache: Dict[Any, Dict[str, Any]] = {}
        self._session: Optional[requests.Session] = None
        self._session_lock = threading.Lock()
        self._auth_lock = threading.Lock()

    def _get_session(self) -> requests.Session:
        with self._session_lock:
            if self._session is None:
                sess = requests.Session()
                adapter = _IPv4HTTPAdapter(pool_connections=4, pool_maxsize=4)
                sess.mount("https://", adapter)
                self._session = sess
            return self._session

    def warm_up(self) -> bool:
        """Pre-acquires ADC OAuth token & opens IPv4 TLS session at startup."""
        try:
            token = self.get_access_token()
            if not token:
                return False
            base = SYNTHESIZE_URL.rsplit("/v1/", 1)[0]
            self._get_session().head(base, timeout=4.0)
            return True
        except Exception:
            return False

    def get_project_id(self) -> str:
        """Dynamically resolves Google Cloud quota project ID."""
        if self._explicit_project_id:
            return self._explicit_project_id
        env_proj = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GOOGLE_TTS_PROJECT_ID")
        if env_proj and env_proj.strip():
            return env_proj.strip().strip("'\"")
        if self._detected_project_id:
            return self._detected_project_id
        return DEFAULT_PROJECT_ID

    def get_voice_name(self) -> str:
        """Dynamically resolves Kannada voice name."""
        if self._explicit_voice_name:
            return self._explicit_voice_name
        return os.getenv("GOOGLE_TTS_VOICE_NAME", DEFAULT_VOICE_NAME).strip().strip("'\"")

    def get_language_code(self) -> str:
        """Dynamically resolves language code."""
        if self._explicit_language_code:
            return self._explicit_language_code
        return os.getenv("GOOGLE_TTS_LANGUAGE_CODE", DEFAULT_LANGUAGE_CODE).strip().strip("'\"")

    def _get_credentials(self):
        """Loads and refreshes ADC credentials safely."""
        if google is None:
            raise GoogleCloudTTSAPIError(
                status_code=500,
                message="google-auth package is not installed."
            )

        if self._credentials is None:
            try:
                creds, default_proj = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
                self._credentials = creds
                if default_proj and not self._detected_project_id:
                    self._detected_project_id = default_proj
            except Exception as e:
                self._last_verification_status = "failed"
                self._last_verification_error = f"ADC resolution failed: {e}"
                logger.error("Failed to acquire Google Application Default Credentials: %s", repr(e))
                raise GoogleCloudTTSAPIError(
                    status_code=401,
                    message="Google Application Default Credentials (ADC) not configured or unavailable."
                ) from e

        try:
            if not self._credentials.valid:
                if self._auth_request is None:
                    self._auth_request = GoogleAuthRequest()
                self._credentials.refresh(self._auth_request)
        except Exception as e:
            self._last_verification_status = "failed"
            self._last_verification_error = f"Token refresh failed: {e}"
            logger.error("Failed to refresh Google ADC token: %s", repr(e))
            raise GoogleCloudTTSAPIError(
                status_code=401,
                message="Failed to authenticate with Google Cloud ADC: token refresh failed."
            ) from e

        return self._credentials

    def get_access_token(self) -> str:
        """Retrieves active OAuth2 access token from ADC."""
        creds = self._get_credentials()
        if not creds.valid:
            if self._auth_request is None:
                self._auth_request = GoogleAuthRequest()
            creds.refresh(self._auth_request)
        return creds.token

    def is_available(self) -> bool:
        """Checks if Google Cloud credentials can be acquired."""
        try:
            self._get_credentials()
            return True
        except Exception:
            return False

    def clean_text_for_kannada(self, text: str) -> str:
        """Prepares Kannada or code-mixed text for speech synthesis."""
        if not text:
            return ""
        cleaned = text.strip()
        # Normalize Indian rupee symbols and abbreviations to Kannada word 'ರೂಪಾಯಿ'
        cleaned = re.sub(r"₹\s*(\d+(?:\.\d+)?)", r"\1 ರೂಪಾಯಿ", cleaned)
        cleaned = re.sub(r"(?:Rs\.?|INR)\s*(\d+(?:\.\d+)?)", r"\1 ರೂಪಾಯಿ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"₹", " ರೂಪಾಯಿ", cleaned)
        # Remove markdown symbols and brackets
        cleaned = re.sub(r"[*_~`#\[\](){}\"\<\>]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def synthesize(
        self,
        text: str,
        voice_name: Optional[str] = None,
        language_code: Optional[str] = None,
        speaking_rate: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Synthesizes Kannada text using Google Cloud Text-to-Speech API.
        Returns 24 kHz 16-bit mono WAV bytes with engine metadata.
        Raises GoogleCloudTTSAPIError on any non-200 HTTP response.
        """
        if not text or not text.strip():
            raise ValueError("Text for speech synthesis cannot be empty.")

        clean_text = self.clean_text_for_kannada(text)
        if not clean_text:
            clean_text = "ಸರಿ."

        t_tts0 = time.perf_counter()
        target_voice = (voice_name or self.get_voice_name()).strip()
        target_lang = (language_code or self.get_language_code()).strip()
        project_id = self.get_project_id()

        with perf_span("tts", "google_adc_token"):
            try:
                token = self.get_access_token()
            except GoogleCloudTTSAPIError:
                raise
            except Exception as e:
                raise GoogleCloudTTSAPIError(
                    status_code=401,
                    message=f"Google ADC token acquisition error: {str(e)}"
                ) from e

        headers = {
            "Authorization": f"Bearer {token}",
            "X-Goog-User-Project": project_id,
            "Content-Type": "application/json",
            "User-Agent": "TheAtom-Prasadam-Kiosk/1.0",
        }

        # Safe speaking rate bounds for LINEAR16 synthesis
        rate = max(0.5, min(2.0, float(speaking_rate)))

        cache_key = (clean_text, target_voice, target_lang, rate)
        perf_rec = get_current_perf_record()
        if cache_key in self._cache:
            cached = dict(self._cache[cache_key])
            dur_ms = (time.perf_counter() - t_tts0) * 1000.0
            with perf_span("tts", "google_tts_cache_hit", meta={"cache_hit": True, "audio_bytes": len(cached.get("audio_bytes") or b""), "text_chars": len(clean_text)}):
                pass
            if perf_rec:
                perf_rec.record_tts({
                    "engine": "google-cloud-tts",
                    "voice": target_voice,
                    "lang": "kn",
                    "duration_ms": round(dur_ms, 3),
                    "cache_hit": True,
                    "audio_bytes": len(cached.get("audio_bytes") or b""),
                    "text_chars": len(clean_text),
                    "provider_http_ms": 0.0,
                })
            logger.info("Serving Google Cloud TTS from in-memory cache: '%s'", clean_text[:60])
            return cached

        payload = {
            "input": {
                "text": clean_text
            },
            "voice": {
                "languageCode": target_lang,
                "name": target_voice,
            },
            "audioConfig": {
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": self.sample_rate,
                "speakingRate": rate,
            }
        }

        logger.info(
            "Calling Google Cloud TTS (voice=%s, lang=%s, rate=%.2f, quota_project=%s, text='%s')",
            target_voice, target_lang, rate, project_id, clean_text[:60]
        )

        t_http0 = time.perf_counter()
        try:
            with perf_span("tts", "google_tts_http_post", meta={"voice": target_voice, "lang": target_lang, "text_chars": len(clean_text)}):
                if requests.post is _ORIG_REQUESTS_POST:
                    resp = self._get_session().post(
                        SYNTHESIZE_URL,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout,
                    )
                else:
                    resp = requests.post(
                        SYNTHESIZE_URL,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout,
                    )
        except requests.RequestException as e:
            logger.error("Google Cloud TTS network/connection error: %s", repr(e))
            raise GoogleCloudTTSAPIError(
                status_code=503,
                message=f"Google Cloud TTS connection failed: {e}"
            ) from e
        provider_http_ms = (time.perf_counter() - t_http0) * 1000.0

        if resp.status_code != 200:
            error_message = "Unknown Google Cloud TTS error"
            error_detail = None
            try:
                err_json = resp.json()
                g_err = err_json.get("error", {})
                if isinstance(g_err, dict):
                    error_message = g_err.get("message") or g_err.get("status") or str(g_err)
                    error_detail = g_err.get("status")
                elif isinstance(g_err, str):
                    error_message = g_err
            except Exception:
                error_message = resp.text[:200]

            logger.error(
                "Google Cloud TTS API error (HTTP %d): %s (Voice: %s, Project: %s)",
                resp.status_code, error_message, target_voice, project_id
            )
            raise GoogleCloudTTSAPIError(
                status_code=resp.status_code,
                message=error_message,
                detail=error_detail,
            )

        try:
            with perf_span("tts", "google_tts_decode_audio"):
                res_data = resp.json()
                audio_content = res_data.get("audioContent")
                if not audio_content:
                    raise ValueError("Google Cloud TTS returned empty audioContent payload.")
                raw_audio = base64.b64decode(audio_content)
        except Exception as e:
            logger.error("Failed to decode Google Cloud TTS audioContent: %s", repr(e))
            raise GoogleCloudTTSAPIError(
                status_code=502,
                message=f"Google Cloud TTS audio decoding error: {e}"
            ) from e

        # Update verified status
        self._last_verification_status = "verified"
        self._last_verification_error = None
        self._last_verified_at = time.time()

        logger.info(
            "Google Cloud TTS audio synthesized successfully: %d bytes (24 kHz WAV)",
            len(raw_audio)
        )

        result = {
            "audio_bytes": raw_audio,
            "engine": "google-cloud-tts",
            "voice": target_voice,
            "lang": "kn",
            "sample_rate": self.sample_rate,
            "content_type": "audio/wav",
            "fallback_used": False,
        }
        self._cache[cache_key] = result
        total_ms = (time.perf_counter() - t_tts0) * 1000.0
        if perf_rec:
            perf_rec.record_tts({
                "engine": "google-cloud-tts",
                "voice": target_voice,
                "lang": "kn",
                "duration_ms": round(total_ms, 3),
                "tts_first_audio_ms": round(total_ms, 3),
                "cache_hit": False,
                "audio_bytes": len(raw_audio),
                "text_chars": len(clean_text),
                "provider_http_ms": round(provider_http_ms, 3),
            })
        return dict(result)

    def get_status(self) -> Dict[str, Any]:
        """Returns diagnostic details for Google Cloud TTS."""
        project_id = self.get_project_id()
        voice_name = self.get_voice_name()
        lang_code = self.get_language_code()
        is_avail = self.is_available()

        return {
            "available": is_avail,
            "provider": "google-cloud",
            "engine": "google-cloud-tts",
            "project_id": project_id,
            "voice_name": voice_name,
            "language_code": lang_code,
            "sample_rate": self.sample_rate,
            "adc_configured": is_avail,
            "last_verification_status": self._last_verification_status or ("verified" if is_avail else "unverified"),
            "last_verification_error": self._last_verification_error,
        }

