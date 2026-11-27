"""
Dual-Engine Text-to-Speech (TTS) Service for TheAtom Prasadam
=============================================================
Supports:
1. Pure Kannada & Code-Mixed Kannada: Native macOS 'Soumya' (kn_IN) neural voice
   via high-performance offline synthesis, resampled via ffmpeg to 24,000 Hz 16-bit mono WAV.
2. English / International: Kokoro-82M KPipeline neural TTS (24,000 Hz 16-bit mono WAV).

Features:
- Automatic language routing: Inspects text for Kannada Unicode characters (\u0C80-\u0CFF).
- Thread-safe audio generation protected by mutex locks.
- Automatic currency/text normalization for both Kannada and English.
- Identical 24 kHz mono WAV format for seamless browser playback.
"""

import os
import io
import re
import shutil
import logging
import threading
import tempfile
import subprocess
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import soundfile as sf
from elevenlabs_service import ElevenLabsTTSService, ElevenLabsAPIError
from google_tts_service import GoogleCloudTTSService, GoogleCloudTTSAPIError
from perf_instrumentation import perf_span

logger = logging.getLogger("prasadam.tts")
logging.basicConfig(level=logging.INFO)

try:
    from pykokoro import GenerationConfig, KokoroSynthesizer, SynthesisConfig
except ImportError:
    GenerationConfig = None
    KokoroSynthesizer = None
    SynthesisConfig = None


class DualLanguageTTSService:
    """
    Unified dual-language TTS service managing both Kokoro-82M (English)
    and native Kannada (Soumya) synthesis to 24 kHz mono WAV.
    """

    SUPPORTED_VOICES: List[str] = [
        "af_heart",   # Default American Female (warm, natural)
        "af_bella",   # American Female (expressive)
        "af_nicole",  # American Female (whispery/soft)
        "af_sarah",   # American Female
        "af_sky",     # American Female
        "am_adam",    # American Male
        "am_michael", # American Male
        "bf_emma",    # British Female
        "bf_isabella",# British Female
        "bm_george",  # British Male
        "bm_lewis",   # British Male
    ]

    def __init__(
        self,
        lang_code: Optional[str] = None,
        default_voice: Optional[str] = None,
        repo_id: str = "hexgrad/Kokoro-82M",
        auto_init: bool = True,
    ):
        self.lang_code = lang_code or os.getenv("KOKORO_LANG", "a")
        self.default_voice = default_voice or os.getenv("KOKORO_VOICE", "af_heart")
        self.repo_id = repo_id
        self.sample_rate = 24000
        self.pipeline: Optional[Any] = None
        self._kokoro_lock = threading.Lock()
        self._kannada_lock = threading.Lock()
        self._init_error: Optional[str] = None
        self._is_initialized = False

        # System binaries
        self.say_bin = shutil.which("say") or "/usr/bin/say"
        self.ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        self.kannada_voice = os.getenv("KANNADA_VOICE", "Soumya")

        # Primary Kannada neural speech provider: Google Cloud TTS (kn-IN-Chirp3-HD-Despina)
        self.google_tts = GoogleCloudTTSService()

        # Primary English neural speech provider: ElevenLabs
        self.elevenlabs = ElevenLabsTTSService()

        # Kokoro toggle: Temporarily disabled per architectural requirement.
        # Kokoro implementation is preserved for future reactivation.
        self.kokoro_enabled = os.getenv("KOKORO_ENABLED", "false").lower() in ("true", "1", "yes")

        if auto_init and self.kokoro_enabled:
            self.initialize()

    def _resolve_kokoro_lang(self) -> str:
        """Maps Kokoro short lang codes ('a', 'b') to pykokoro language identifiers."""
        code = (self.lang_code or "a").strip().lower()
        if code in ("b", "en-gb", "en_gb"):
            return "en-gb"
        if code in ("a", "en", "en-us", "en_us"):
            return "en-us"
        return code

    def _build_kokoro_config(self, voice: Optional[str] = None, speed: float = 1.0) -> Any:
        espeak_bin = shutil.which("espeak-ng") or "/opt/homebrew/bin/espeak-ng"
        if os.path.exists(espeak_bin) and not os.getenv("ESPEAKNG_RUNTIME_EXECUTABLE"):
            os.environ["ESPEAKNG_RUNTIME_EXECUTABLE"] = espeak_bin
        target_voice = voice if (voice and voice in self.SUPPORTED_VOICES) else self.default_voice
        return SynthesisConfig(
            voice=target_voice,
            generation=GenerationConfig(lang=self._resolve_kokoro_lang(), speed=float(speed)),
            long_text_split="sentence",
            long_text_use_spacy=False,
        )

    def initialize(self) -> bool:
        """Initializes the PyKokoro ONNX synthesizer instance once."""
        if self._is_initialized and self.pipeline is not None:
            return True

        with self._kokoro_lock:
            if self._is_initialized and self.pipeline is not None:
                return True

            logger.info("Initializing PyKokoro TTS (lang=%s, default_voice=%s)...", self._resolve_kokoro_lang(), self.default_voice)
            if KokoroSynthesizer is None or SynthesisConfig is None or GenerationConfig is None:
                self._init_error = "pykokoro package is not installed."
                logger.error("Kokoro TTS initialization failed: %s", self._init_error)
                return False

            try:
                cfg = self._build_kokoro_config(voice=self.default_voice, speed=1.0)
                self.pipeline = KokoroSynthesizer(cfg)
                self._is_initialized = True
                self._init_error = None
                logger.info(
                    "PyKokoro TTS initialized! (Voice: %s, Rate: %d Hz). Legacy macOS voice: %s (%s)",
                    self.default_voice,
                    self.sample_rate,
                    self.kannada_voice,
                    "available" if os.path.exists(self.say_bin) else "unavailable",
                )
                return True
            except Exception as e:
                self._init_error = f"PyKokoro model load error: {repr(e)}"
                logger.error("PyKokoro TTS initialization error: %s", self._init_error, exc_info=True)
                return False

    def is_ready(self) -> bool:
        """Checks if Kokoro speech engine is available."""
        if not self.kokoro_enabled:
            return False
        return self._is_initialized and self.pipeline is not None

    def has_kannada_script(self, text: str) -> bool:
        """Checks if the text contains Kannada Unicode characters (\u0C80-\u0CFF)."""
        if not text:
            return False
        return bool(re.search(r"[\u0C80-\u0CFF]", text))

    def clean_text_for_english(self, text: str) -> str:
        """Prepares English text for Kokoro phonemizer."""
        if not text:
            return ""
        cleaned = text.strip()
        cleaned = re.sub(r"₹\s*(\d+(?:\.\d+)?)", r"\1 rupees", cleaned)
        cleaned = re.sub(r"(?:Rs\.?|INR)\s*(\d+(?:\.\d+)?)", r"\1 rupees", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"₹", " rupees", cleaned)
        cleaned = re.sub(r"[\u0C80-\u0CFF]", "", cleaned)  # Strip Kannada characters
        cleaned = re.sub(r"[*_~`#\[\](){}\"\<\>]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def clean_text_for_kannada(self, text: str) -> str:
        """Prepares Kannada or code-mixed text for speech synthesis."""
        if not text:
            return ""
        cleaned = text.strip()
        # Normalize rupee currency to Kannada word 'ರೂಪಾಯಿ'
        cleaned = re.sub(r"₹\s*(\d+(?:\.\d+)?)", r"\1 ರೂಪಾಯಿ", cleaned)
        cleaned = re.sub(r"(?:Rs\.?|INR)\s*(\d+(?:\.\d+)?)", r"\1 ರೂಪಾಯಿ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"₹", " ರೂಪಾಯಿ", cleaned)
        # Remove markdown symbols and brackets
        cleaned = re.sub(r"[*_~`#\[\](){}\"\<\>]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def synthesize_kannada(self, text: str) -> bytes:
        """
        Synthesizes Kannada or code-mixed speech using native macOS 'Soumya' voice
        resampled via ffmpeg to 24,000 Hz 16-bit mono WAV.
        """
        clean_text = self.clean_text_for_kannada(text)
        if not clean_text:
            clean_text = "ಸರಿ."

        with self._kannada_lock:
            with tempfile.TemporaryDirectory() as td:
                aiff_path = Path(td) / "kannada_raw.aiff"
                wav_path = Path(td) / "kannada_24k.wav"

                # Step 1: Synthesize using macOS say
                say_cmd = [self.say_bin, "-v", self.kannada_voice, "-o", str(aiff_path), clean_text]
                logger.info("Generating Kannada audio with %s: '%s'", self.kannada_voice, clean_text[:60])
                res = subprocess.run(say_cmd, capture_output=True, text=True, timeout=10)
                if res.returncode != 0 or not aiff_path.exists():
                    raise RuntimeError(f"macOS say failed: {res.stderr or res.stdout}")

                # Step 2: Resample via ffmpeg to 24,000 Hz 16-bit mono WAV
                ffmpeg_cmd = [
                    self.ffmpeg_bin, "-y", "-i", str(aiff_path),
                    "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)
                ]
                ff_res = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, timeout=10)
                if ff_res.returncode != 0 or not wav_path.exists():
                    raise RuntimeError(f"ffmpeg conversion failed: {ff_res.stderr}")

                audio_bytes = wav_path.read_bytes()
                logger.info("Kannada audio synthesized: %d bytes (24 kHz mono WAV)", len(audio_bytes))
                return audio_bytes

    def synthesize_english(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> bytes:
        """Synthesizes English text using Kokoro-82M (via PyKokoro ONNX runtime)."""
        if not self.kokoro_enabled:
            raise RuntimeError("Kokoro TTS is disabled. ElevenLabs is the active English TTS provider.")
        if not self.is_ready():
            if not self.initialize():
                raise RuntimeError(f"Kokoro TTS is not ready: {self._init_error or 'Unknown initialization error'}")

        clean_text = self.clean_text_for_english(text)
        if not clean_text:
            clean_text = "Prasadam order updated."

        target_voice = voice if (voice and voice in self.SUPPORTED_VOICES) else self.default_voice
        target_lang = self._resolve_kokoro_lang()
        safe_speed = float(speed) if speed and float(speed) > 0 else 1.0

        with self._kokoro_lock:
            try:
                logger.info("Generating PyKokoro audio with voice '%s': '%s'", target_voice, clean_text[:60])
                if abs(safe_speed - 1.0) < 1e-3:
                    rendered = self.pipeline.synthesize_text(
                        clean_text,
                        language=target_lang,
                        voice=target_voice,
                    )
                else:
                    cfg = self._build_kokoro_config(voice=target_voice, speed=safe_speed)
                    with KokoroSynthesizer(cfg) as temp_synth:
                        rendered = temp_synth.synthesize_text(
                            clean_text,
                            language=target_lang,
                            voice=target_voice,
                        )

                raw_audio = getattr(rendered, "audio", None)
                if raw_audio is None:
                    raise RuntimeError("PyKokoro TTS generated empty audio.")

                audio_data = np.asarray(raw_audio, dtype=np.float32).reshape(-1)
                if len(audio_data) == 0:
                    raise RuntimeError("PyKokoro audio data is 0 samples.")

                rendered_sr = int(getattr(rendered, "sample_rate", self.sample_rate) or self.sample_rate)

                # Encode to 24 kHz mono WAV buffer
                buf = io.BytesIO()
                sf.write(buf, audio_data, rendered_sr, format="WAV")
                buf.seek(0)
                audio_bytes = buf.read()

                logger.info(
                    "Kokoro audio generated successfully: %d samples, %d bytes (%.2fs @ %d Hz)",
                    len(audio_data),
                    len(audio_bytes),
                    len(audio_data) / rendered_sr,
                    rendered_sr,
                )
                return audio_bytes

            except Exception as e:
                logger.error("Kokoro synthesis error: %s", repr(e), exc_info=True)
                raise RuntimeError(f"Kokoro synthesis failed: {e}") from e

    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> bytes:
        """
        Unified synthesis router:
        1. If text contains Kannada Unicode characters, routes to native Kannada (Soumya).
        2. If ElevenLabs is configured (API key available), uses ElevenLabs as primary provider.
        3. If ElevenLabs is unavailable (missing or empty key), falls back to Kokoro-82M.
        Always returns 24 kHz mono WAV bytes (or MP3 stream).
        """
        meta = self.synthesize_with_metadata(text, voice=voice, speed=speed)
        return meta["audio_bytes"]

    def synthesize_with_metadata(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Synthesizes text and returns audio bytes with engine metadata.
        
        Provider selection logic:
        1. Kannada script routing: Google Cloud TTS (kn-IN-Chirp3-HD-Despina).
           Direct neural synthesis via Google Cloud REST API with ADC authentication.
           If Google Cloud TTS fails, GoogleCloudTTSAPIError is raised (no silent fallback).
        2. English / Multilingual: ElevenLabs is the ONLY active provider.
           Kokoro automatic fallback is removed per architectural directive.
           If ElevenLabs fails, ElevenLabsAPIError propagates to return a clean HTTP error.
        """
        if not text or not text.strip():
            raise ValueError("Text for speech synthesis cannot be empty.")

        # 1. Kannada script routing: Google Cloud TTS (kn-IN-Chirp3-HD-Despina)
        if self.has_kannada_script(text):
            logger.info("Synthesizing Kannada text with Google Cloud TTS (kn-IN-Chirp3-HD-Despina)")
            with perf_span("tts", "route_kannada_google_cloud"):
                result = self.google_tts.synthesize(text, voice_name=voice, speaking_rate=speed)
            result["fallback_used"] = False
            return result

        # 2. English / Multilingual: ElevenLabs primary; Kokoro fallback when KOKORO_ENABLED=true
        if self.elevenlabs.is_available():
            logger.info("Synthesizing English text with ElevenLabs (primary provider)")
            try:
                with perf_span("tts", "route_english_elevenlabs"):
                    result = self.elevenlabs.synthesize(text, voice_id=voice)
                result["fallback_used"] = False
                return result
            except ElevenLabsAPIError as exc:
                if not self.kokoro_enabled:
                    raise
                logger.warning("ElevenLabs failed (%s); falling back to Kokoro-82M.", exc.message)

        if self.kokoro_enabled:
            fallback_voice = voice if (voice and voice in self.SUPPORTED_VOICES) else self.default_voice
            with perf_span("tts", "route_english_kokoro"):
                audio_bytes = self.synthesize_english(text, voice=fallback_voice, speed=speed)
            return {
                "audio_bytes": audio_bytes,
                "engine": "kokoro",
                "voice": fallback_voice,
                "lang": "en",
                "sample_rate": self.sample_rate,
                "content_type": "audio/wav",
                "fallback_used": True,
            }

        raise ElevenLabsAPIError(
            status_code=503,
            message="ElevenLabs API key is not configured and Kokoro TTS is disabled.",
        )

    def get_status(self) -> Dict[str, Any]:
        """Returns diagnostic details about all configured TTS providers."""
        el_status = self.elevenlabs.get_status()
        google_status = self.google_tts.get_status()
        primary_configured = el_status["configured"]
        kokoro_ready = self.kokoro_enabled and (self.is_ready() or KokoroSynthesizer is not None)
        active_engine = "elevenlabs" if primary_configured else ("kokoro" if kokoro_ready else "none")
        fallback_provider = "kokoro" if self.kokoro_enabled else "none"

        return {
            "ready": (primary_configured or kokoro_ready) and google_status["available"],
            "primary_provider": "elevenlabs",
            "active_engine": active_engine,
            "fallback_provider": fallback_provider,
            "kokoro_enabled": self.kokoro_enabled,
            "engine": active_engine,
            "sample_rate": self.sample_rate,
            "default_voice": self.elevenlabs.get_voice_id() if primary_configured else self.default_voice,
            "supported_voices": self.SUPPORTED_VOICES,
            "elevenlabs": el_status,
            "google_tts": google_status,
            "engines": {
                "elevenlabs": el_status,
                "english": {
                    "engine": "elevenlabs",
                    "voice": self.elevenlabs.get_voice_id(),
                    "kokoro_enabled": self.kokoro_enabled,
                    "fallback_available": kokoro_ready,
                    "fallback_provider": fallback_provider,
                    "fallback_voice": self.default_voice,
                },
                "kannada": {
                    "engine": "google-cloud-tts",
                    "provider": "google-cloud",
                    "voice": self.google_tts.get_voice_name(),
                    "language_code": self.google_tts.get_language_code(),
                    "sample_rate": self.sample_rate,
                    "ready": google_status["available"],
                    "project_id": google_status["project_id"],
                }
            }
        }


# Maintain backward compatibility alias
KokoroTTSService = DualLanguageTTSService

# Global singleton instance
kokoro_tts = DualLanguageTTSService(auto_init=True)
