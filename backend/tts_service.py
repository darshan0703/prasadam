"""
Dual-Engine Text-to-Speech (TTS) Service for TheAtom Prasadam
=============================================================
Supports:
1. English / International: Kokoro-82M PyKokoro neural TTS (24,000 Hz 16-bit mono WAV).
2. Pure Kannada & Code-Mixed Kannada: Google Cloud TTS (`kn-IN-Chirp3-HD-Despina`, 24,000 Hz LINEAR16 WAV).

Features:
- Automatic language routing: Inspects text for Kannada Unicode characters (\u0C80-\u0CFF).
- Thread-safe audio generation protected by mutex locks and in-memory LRU caching.
- Automatic currency/text normalization for both Kannada and English.
- Identical 24 kHz mono WAV format for seamless browser playback.
"""

import os
import io
import re
import time
import hashlib
import shutil
import logging
import threading
import tempfile
import subprocess
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import soundfile as sf
from google_tts_service import GoogleCloudTTSService, GoogleCloudTTSAPIError
from perf_instrumentation import get_current_perf_record, perf_span
from text_utils import (
    clean_text_for_kannada as _shared_clean_text_for_kannada,
    has_kannada_script as _shared_has_kannada_script,
    split_speech_clauses as _shared_split_speech_clauses,
)

logger = logging.getLogger("prasadam.tts")
logging.basicConfig(level=logging.INFO)


class KokoroTTSAPIError(Exception):
    """Raised when Kokoro English TTS is disabled, uninitialized, or fails synthesis."""

    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(message)

try:
    from pykokoro import GenerationConfig, KokoroSynthesizer, SynthesisConfig
except ImportError:
    GenerationConfig = None
    KokoroSynthesizer = None
    SynthesisConfig = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import onnxvoice
except ImportError:
    onnxvoice = None

try:
    from platformdirs import user_cache_path
except ImportError:
    user_cache_path = None


def _sha256_file(path: Path) -> str:
    """Computes the SHA-256 hex digest of a file using bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        self._kokoro_cache: "OrderedDict[Any, bytes]" = OrderedDict()
        self._kokoro_cache_lock = threading.Lock()
        self._init_error: Optional[str] = None
        self._is_initialized = False
        self._resolved_distribution: Optional[str] = None
        self._local_artifacts: Optional[Dict[str, Any]] = None

        # System binaries
        self.say_bin = shutil.which("say") or "/usr/bin/say"
        self.ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        self.kannada_voice = os.getenv("KANNADA_VOICE", "Soumya")

        # Primary Kannada neural speech provider: Google Cloud TTS (kn-IN-Chirp3-HD-Despina)
        self.google_tts = GoogleCloudTTSService()

        # Primary English neural speech provider: Kokoro-82M (enabled by default)
        self.kokoro_enabled = os.getenv("KOKORO_ENABLED", "true").lower() in ("true", "1", "yes")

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

    def _resolve_local_kokoro_artifacts(self, quality: str = "q8") -> Optional[Dict[str, Any]]:
        """
        Resolves locally cached Kokoro artifacts verified against the active onnxvoice
        catalog distribution (working around pykokoro 0.10.13 hardcoding dropped 'r4').
        """
        env_model = os.getenv("KOKORO_MODEL_PATH")
        env_voices = os.getenv("KOKORO_VOICES_PATH")
        env_config = os.getenv("KOKORO_CONFIG_PATH")
        if env_model or env_voices:
            model_path = Path(env_model).expanduser() if env_model else None
            voices_path = Path(env_voices).expanduser() if env_voices else None
            config_path = Path(env_config).expanduser() if env_config else None
            if (
                model_path and model_path.is_file()
                and voices_path and voices_path.is_file()
                and (config_path is None or config_path.is_file())
            ):
                return {
                    "model_path": model_path,
                    "voices_path": voices_path,
                    "model_config_path": config_path,
                    "distribution": os.getenv("KOKORO_DISTRIBUTION") or "local-env",
                }
            logger.warning(
                "Explicit KOKORO_MODEL_PATH/KOKORO_VOICES_PATH/KOKORO_CONFIG_PATH incomplete or missing."
            )
            return None

        cached = self._local_artifacts
        if (
            cached
            and cached.get("quality") == quality
            and Path(cached["model_path"]).is_file()
            and Path(cached["voices_path"]).is_file()
            and Path(cached["model_config_path"]).is_file()
        ):
            return cached

        if onnxvoice is None or user_cache_path is None:
            return None

        try:
            manager = onnxvoice.OnnxVoice(offline=True)
            resolved = manager.catalog.resolve(
                "kokoro:v1.0",
                quality=quality,
                distribution=os.getenv("KOKORO_DISTRIBUTION") or None,
            )
        except Exception as exc:
            logger.warning("Could not resolve offline onnxvoice Kokoro catalog: %s", exc)
            return None

        distribution_id = (resolved.metadata or {}).get("distribution_id")
        role_map: Dict[str, Any] = {}
        for artifact in resolved.artifacts:
            if getattr(artifact, "component", None) is not None:
                continue
            role = getattr(artifact, "role", None)
            if role in ("model", "voices", "vocab") and role not in role_map:
                role_map[role] = artifact

        model_art = role_map.get("model")
        voices_art = role_map.get("voices")
        vocab_art = role_map.get("vocab")
        if not (model_art and voices_art and vocab_art):
            return None
        if not (model_art.sha256 and voices_art.sha256 and vocab_art.sha256):
            return None

        installs_dir = Path(user_cache_path("onnxvoice")) / "installs" / "kokoro"
        if not installs_dir.is_dir():
            return None

        for install_dir in sorted(installs_dir.glob("v1.0--sel-*")):
            if not install_dir.is_dir():
                continue
            model_path = install_dir / model_art.filename
            voices_path = install_dir / voices_art.filename
            config_path = install_dir / vocab_art.filename
            if not (model_path.is_file() and voices_path.is_file() and config_path.is_file()):
                continue
            if (
                (model_art.size and model_path.stat().st_size != model_art.size)
                or (voices_art.size and voices_path.stat().st_size != voices_art.size)
                or (vocab_art.size and config_path.stat().st_size != vocab_art.size)
            ):
                continue
            if (
                _sha256_file(model_path) == model_art.sha256.lower()
                and _sha256_file(voices_path) == voices_art.sha256.lower()
                and _sha256_file(config_path) == vocab_art.sha256.lower()
            ):
                matched = {
                    "model_path": model_path,
                    "voices_path": voices_path,
                    "model_config_path": config_path,
                    "distribution": distribution_id,
                    "quality": quality,
                }
                self._local_artifacts = matched
                return matched

        return None

    def _build_kokoro_config(self, voice: Optional[str] = None, speed: float = 1.0) -> Any:
        espeak_bin = shutil.which("espeak-ng") or "/opt/homebrew/bin/espeak-ng"
        if os.path.exists(espeak_bin) and not os.getenv("ESPEAKNG_RUNTIME_EXECUTABLE"):
            os.environ["ESPEAKNG_RUNTIME_EXECUTABLE"] = espeak_bin
        target_voice = voice if (voice and voice in self.SUPPORTED_VOICES) else self.default_voice
        session_options = None
        if ort is not None:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = 4
            session_options.inter_op_num_threads = 1
        local_artifacts = self._resolve_local_kokoro_artifacts(quality="q8")
        config_kwargs: Dict[str, Any] = {
            "voice": target_voice,
            "generation": GenerationConfig(lang=self._resolve_kokoro_lang(), speed=float(speed)),
            "model_quality": "q8",
            "provider": "cpu",
            "session_options": session_options,
            "long_text_split": "sentence",
            "long_text_use_spacy": False,
        }
        if local_artifacts is not None:
            self._resolved_distribution = local_artifacts["distribution"]
            config_kwargs["model_path"] = local_artifacts["model_path"]
            config_kwargs["voices_path"] = local_artifacts["voices_path"]
            if local_artifacts.get("model_config_path") is not None:
                config_kwargs["model_config_path"] = local_artifacts["model_config_path"]
        else:
            self._resolved_distribution = None
        return SynthesisConfig(**config_kwargs)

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
                    "PyKokoro TTS initialized! (Voice: %s, Rate: %d Hz, Distribution: %s). Legacy macOS voice: %s (%s)",
                    self.default_voice,
                    self.sample_rate,
                    self._resolved_distribution or "pykokoro-default",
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
        return _shared_has_kannada_script(text)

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
        return _shared_clean_text_for_kannada(text)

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
                logger.debug("Generating Kannada audio with %s: '%s'", self.kannada_voice, clean_text[:60])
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
                logger.debug("Kannada audio synthesized: %d bytes (24 kHz mono WAV)", len(audio_bytes))
                return audio_bytes

    def synthesize_english(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> bytes:
        """Synthesizes English text exclusively using Kokoro-82M (via PyKokoro ONNX runtime)."""
        if not self.kokoro_enabled:
            raise KokoroTTSAPIError("Kokoro English TTS is disabled via KOKORO_ENABLED.", status_code=503)
        if not self.is_ready():
            if not self.initialize():
                raise KokoroTTSAPIError(
                    f"Kokoro TTS is not ready: {self._init_error or 'Unknown initialization error'}",
                    status_code=503,
                )

        clean_text = self.clean_text_for_english(text)
        if not clean_text:
            clean_text = "Prasadam order updated."

        target_voice = voice if (voice and voice in self.SUPPORTED_VOICES) else self.default_voice
        target_lang = self._resolve_kokoro_lang()
        safe_speed = float(speed) if speed and float(speed) > 0 else 1.0
        t_k0 = time.perf_counter()
        perf_rec = get_current_perf_record()
        cache_key = (clean_text, target_voice, target_lang, round(safe_speed, 2))

        with self._kokoro_cache_lock:
            cached = self._kokoro_cache.get(cache_key)
            if cached is not None:
                self._kokoro_cache.move_to_end(cache_key)
                dur_ms = (time.perf_counter() - t_k0) * 1000.0
                if perf_rec:
                    perf_rec.record_tts({
                        "engine": "kokoro",
                        "voice": target_voice,
                        "lang": "en",
                        "duration_ms": round(dur_ms, 3),
                        "tts_first_audio_ms": round(dur_ms, 3),
                        "cache_hit": True,
                        "audio_bytes": len(cached),
                        "text_chars": len(clean_text),
                    })
                return cached

        with self._kokoro_lock:
            try:
                logger.debug("Generating PyKokoro audio with voice '%s': '%s'", target_voice, clean_text[:60])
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

                with self._kokoro_cache_lock:
                    self._kokoro_cache[cache_key] = audio_bytes
                    self._kokoro_cache.move_to_end(cache_key)
                    while len(self._kokoro_cache) > 128:
                        self._kokoro_cache.popitem(last=False)

                dur_ms = (time.perf_counter() - t_k0) * 1000.0
                if perf_rec:
                    perf_rec.record_tts({
                        "engine": "kokoro",
                        "voice": target_voice,
                        "lang": "en",
                        "duration_ms": round(dur_ms, 3),
                        "tts_first_audio_ms": round(dur_ms, 3),
                        "cache_hit": False,
                        "audio_bytes": len(audio_bytes),
                        "text_chars": len(clean_text),
                    })

                logger.debug(
                    "Kokoro audio generated successfully: %d samples, %d bytes (%.2fs @ %d Hz, %.1fms)",
                    len(audio_data),
                    len(audio_bytes),
                    len(audio_data) / rendered_sr,
                    rendered_sr,
                    dur_ms,
                )
                return audio_bytes

            except KokoroTTSAPIError:
                raise
            except Exception as e:
                logger.error("Kokoro synthesis error: %s", repr(e), exc_info=True)
                raise KokoroTTSAPIError(f"Kokoro synthesis failed: {e}", status_code=500) from e

    def synthesize(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> bytes:
        """
        Unified synthesis router:
        1. If text contains Kannada Unicode characters, routes to Google Cloud TTS (kn-IN-Chirp3-HD-Despina).
        2. For all English/Latin text, routes directly to Kokoro-82M (`af_heart`).
        Always returns 24 kHz mono WAV bytes.
        """
        meta = self.synthesize_with_metadata(text, voice=voice, speed=speed)
        return meta["audio_bytes"]

    @staticmethod
    def split_speech_clauses(text: str, min_clause_chars: int = 12) -> List[str]:
        """Splits a multi-sentence reply into ordered natural spoken clauses for chunked TTS."""
        return _shared_split_speech_clauses(text, min_clause_chars=min_clause_chars)

    def warm_up(self) -> None:
        """Warms Kokoro English TTS + Google Cloud connection + startup greeting/filler WAV caches."""
        try:
            self.google_tts.warm_up()
        except Exception:
            pass
        if self.kokoro_enabled and not self.is_ready():
            try:
                self.initialize()
            except Exception as exc:
                logger.warning("Kokoro warm-up init error: %s", exc)
        for text_item in (
            "Hello! Welcome to Prasadam. What would you like today?",
            "One moment please.",
            "ದಯವಿಟ್ಟು ಒಂದು ಕ್ಷಣ ನಿರೀಕ್ಷಿಸಿ.",
        ):
            try:
                self.synthesize_with_metadata(text_item)
            except Exception:
                pass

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
           If Google Cloud TTS fails, GoogleCloudTTSAPIError propagates (no silent fallback).
        2. English / Latin: Kokoro-82M is the sole active English TTS provider.
           If Kokoro fails or is disabled, KokoroTTSAPIError propagates clearly (no external fallback).
        """
        if not text or not text.strip():
            raise ValueError("Text for speech synthesis cannot be empty.")

        # 1. Kannada script routing: Google Cloud TTS (kn-IN-Chirp3-HD-Despina)
        if self.has_kannada_script(text):
            logger.debug("Synthesizing Kannada text with Google Cloud TTS (kn-IN-Chirp3-HD-Despina)")
            with perf_span("tts", "route_kannada_google_cloud"):
                result = self.google_tts.synthesize(text, voice_name=voice, speaking_rate=speed)
            result["fallback_used"] = False
            return result

        # 2. English TTS: Kokoro-82M exclusively
        target_voice = voice if (voice and voice in self.SUPPORTED_VOICES) else self.default_voice
        with perf_span("tts", "route_english_kokoro"):
            audio_bytes = self.synthesize_english(text, voice=target_voice, speed=speed)
        return {
            "audio_bytes": audio_bytes,
            "engine": "kokoro",
            "voice": target_voice,
            "model_repo": self.repo_id,
            "lang": "en",
            "sample_rate": self.sample_rate,
            "content_type": "audio/wav",
            "fallback_used": False,
        }

    def get_status(self) -> Dict[str, Any]:
        """Returns diagnostic details about Kokoro English TTS and Google Cloud Kannada TTS."""
        google_status = self.google_tts.get_status()
        kokoro_ready = self.kokoro_enabled and self.is_ready()
        active_engine = "kokoro" if kokoro_ready else "none"

        return {
            "ready": kokoro_ready,
            "primary_provider": "kokoro",
            "active_engine": active_engine,
            "fallback_provider": "none",
            "kokoro_enabled": self.kokoro_enabled,
            "engine": active_engine,
            "model_repo": self.repo_id,
            "sample_rate": self.sample_rate,
            "default_voice": self.default_voice,
            "lang": self._resolve_kokoro_lang(),
            "supported_voices": self.SUPPORTED_VOICES,
            "init_error": self._init_error,
            "google_tts": google_status,
            "engines": {
                "english": {
                    "engine": "kokoro",
                    "provider": "kokoro",
                    "model_repo": self.repo_id,
                    "voice": self.default_voice,
                    "lang": self._resolve_kokoro_lang(),
                    "sample_rate": self.sample_rate,
                    "kokoro_enabled": self.kokoro_enabled,
                    "ready": kokoro_ready,
                },
                "kannada": {
                    "engine": "google-cloud-tts",
                    "provider": "google-cloud",
                    "voice": self.google_tts.get_voice_name(),
                    "language_code": self.google_tts.get_language_code(),
                    "sample_rate": self.sample_rate,
                    "ready": google_status["available"],
                    "project_id": google_status["project_id"],
                },
            },
        }


# Maintain backward compatibility alias
KokoroTTSService = DualLanguageTTSService

# Global singleton instance
kokoro_tts = DualLanguageTTSService(auto_init=True)
