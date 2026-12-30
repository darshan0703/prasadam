"""
Unified Multilingual Whisper STT Service for Prasadam Kiosk.

Provides ONE shared speech-to-text boundary for English, Kannada, and mixed utterances:
- Normal AUTO operation (`language=None` or `"auto"`) runs Whisper native automatic
  language identification (`detect_language`) per utterance without forcing kn/en.
- Preserves exact original transcript text returned by the engine (no translation,
  no transliteration, and zero additional LLM inference calls).
- Applies English acoustic spelling prompt ONLY when English is active/detected so
  Latin characters do not bias non-English decoding.
- Fast-paths already-16kHz mono PCM WAV audio directly via `soundfile` to eliminate
  FFmpeg subprocess overhead; uses FFmpeg cleanly for other sample rates/formats.
- Configurable model boundary (`PRASADAM_MULTILINGUAL_WHISPER_MODEL`, default `base`).
"""

import os
import shutil
import subprocess
import tempfile
import threading
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union

import numpy as np
import soundfile as sf
import torch

try:
    import whisper
except ImportError:  # pragma: no cover - optional if whisper package absent
    whisper = None

from menu_data import SECTION_ITEMS_DB
from stt_vocabulary_builder import dynamic_stt_vocab_builder

logger = logging.getLogger("prasadam.stt")

DEFAULT_MULTILINGUAL_MODEL = os.getenv("PRASADAM_MULTILINGUAL_WHISPER_MODEL", "base")
EXPLICIT_ENGLISH_MODEL = os.getenv("PRASADAM_ENGLISH_WHISPER_MODEL", "small.en")
UNCERTAIN_PROB_THRESHOLD = float(os.getenv("PRASADAM_STT_UNCERTAIN_PROB", "0.65"))
UNCERTAIN_MARGIN_THRESHOLD = float(os.getenv("PRASADAM_STT_UNCERTAIN_MARGIN", "0.15"))
MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_AUDIO_SECONDS = 30.0
ENGLISH_NO_SPEECH_SUPPRESS_PROB = 0.78
ENGLISH_LOW_CONF_LOGPROB = -1.0


def _build_prasadam_english_acoustic_prompt() -> str:
    """Builds a balanced English acoustic spelling hint across all menu sections within Whisper's 224-token limit."""
    return dynamic_stt_vocab_builder.build_fallback_prompt()


PRASADAM_ENGLISH_ACOUSTIC_PROMPT = _build_prasadam_english_acoustic_prompt()
PRASADAM_ENGLISH_ACOUSTIC_PROMPT_TOKENS = dynamic_stt_vocab_builder.tokenize_prompt(
    PRASADAM_ENGLISH_ACOUSTIC_PROMPT
)


class MultilingualSTTService:
    """Thread-safe local Whisper STT service with native automatic language detection."""

    def __init__(self):
        self._models: Dict[str, Any] = {}
        self._lock = threading.Lock()
        # Whisper PyTorch models install mutable forward hooks for KV caching during decode(),
        # so inference calls must never execute concurrently on the shared model instance.
        self._inference_lock = threading.Lock()
        self._ffmpeg_path = self._resolve_ffmpeg_path()

    @staticmethod
    def _resolve_ffmpeg_path() -> Optional[str]:
        found = shutil.which("ffmpeg")
        if found:
            return found
        for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
            if os.path.exists(candidate):
                return candidate
        return None

    @property
    def ffmpeg_available(self) -> bool:
        return bool(self._ffmpeg_path and os.path.exists(self._ffmpeg_path))

    @property
    def whisper_available(self) -> bool:
        return whisper is not None

    def get_model(self, model_name: str):
        if whisper is None:
            return None
        cached = self._models.get(model_name)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._models.get(model_name)
            if cached is None:
                try:
                    # Cap default CPU threads at 4 (Apple Silicon performance cores) to avoid E-core barrier stalls
                    torch.set_num_threads(min(4, max(1, int(os.getenv("PRASADAM_WHISPER_THREADS", "4")))))
                except Exception:
                    pass
                logger.info("Loading Whisper STT model '%s' on CPU...", model_name)
                cached = whisper.load_model(model_name, device="cpu")
                self._models[model_name] = cached
                logger.info("Whisper STT model '%s' loaded and cached.", model_name)
            return cached

    def _warm_model(self, target: str) -> bool:
        try:
            model = self.get_model(target)
            if model is not None and whisper is not None and isinstance(model, whisper.Whisper) and torch is not None:
                try:
                    with torch.no_grad():
                        silent = np.zeros(1600, dtype=np.float32)
                        mel = whisper.log_mel_spectrogram(silent, model.dims.n_mels, padding=whisper.audio.N_SAMPLES)
                        mel_seg = whisper.pad_or_trim(mel, whisper.audio.N_FRAMES).to(model.device)
                        _ = model.encoder(mel_seg.unsqueeze(0))
                except Exception:
                    pass
            return model is not None
        except Exception as exc:
            logger.warning("Whisper model warmup notice (%s): %s", target, exc)
            return False

    def warm_up_default_model(self) -> bool:
        """Pre-loads and warms the configured multilingual Whisper model in memory at startup."""
        target = (os.getenv("PRASADAM_MULTILINGUAL_WHISPER_MODEL") or DEFAULT_MULTILINGUAL_MODEL).strip() or "base"
        return self._warm_model(target)

    def warm_up_english_model(self) -> bool:
        """Pre-loads and warms the configured English-only Whisper model in memory at startup."""
        target = (os.getenv("PRASADAM_ENGLISH_WHISPER_MODEL") or EXPLICIT_ENGLISH_MODEL).strip() or "small.en"
        return self._warm_model(target)

    def _load_audio_16k_mono(self, audio_bytes: bytes, filename: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """
        Loads incoming audio bytes as 16 kHz mono float32 PCM ndarray.
        Bypasses FFmpeg when the upload is already 16 kHz mono WAV for lowest latency.
        """
        ext = Path(filename or "audio.webm").suffix.lstrip(".").lower() or "webm"

        if ext == "wav":
            try:
                import io
                info = sf.info(io.BytesIO(audio_bytes))
                if info.samplerate == 16000 and info.channels == 1:
                    data, _ = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
                    if isinstance(data, np.ndarray) and data.size > 0:
                        return np.asarray(data, dtype=np.float32).reshape(-1), None
            except Exception:
                pass  # Fall back cleanly to FFmpeg below

        if not self.ffmpeg_available:
            return None, "FFmpeg executable not found for audio conversion."

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            in_file = temp_path / f"raw_audio.{ext}"
            wav_file = temp_path / "converted.wav"
            in_file.write_bytes(audio_bytes)

            try:
                conv = subprocess.run(
                    [
                        self._ffmpeg_path,
                        "-y",
                        "-i",
                        str(in_file),
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_file),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            except subprocess.TimeoutExpired:
                return None, "Audio conversion timed out."
            except Exception as exc:
                return None, f"Audio conversion failed: {exc}"

            if conv.returncode != 0 or not wav_file.exists() or wav_file.stat().st_size == 0:
                return None, f"Audio conversion failed: {(conv.stderr or '')[:160]}"

            try:
                data, _ = sf.read(str(wav_file), dtype="float32", always_2d=False)
                arr = np.asarray(data, dtype=np.float32).reshape(-1)
                if arr.size == 0:
                    return None, "Uploaded audio contains zero samples."
                return arr, None
            except Exception as exc:
                return None, f"Failed to read converted WAV audio: {exc}"

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: Optional[str] = None,
        prompt_override: Optional[Union[str, List[int]]] = None,
        prompt_tokens_override: Optional[List[int]] = None,
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Transcribes customer audio via one shared multilingual Whisper path.
        When `language` is None or "auto", runs native per-utterance language detection.
        """
        with self._inference_lock:
            return self._transcribe_audio_unlocked(
                audio_bytes=audio_bytes,
                filename=filename,
                language=language,
                prompt_override=prompt_override,
                prompt_tokens_override=prompt_tokens_override,
                diag_out=diag_out,
            )

    def _transcribe_audio_unlocked(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: Optional[str] = None,
        prompt_override: Optional[Union[str, List[int]]] = None,
        prompt_tokens_override: Optional[List[int]] = None,
        diag_out: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Executes Whisper transcription while caller holds `self._inference_lock`."""
        t0 = time.perf_counter()
        if not audio_bytes:
            return {"success": False, "message": "Uploaded audio file is empty."}
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            return {"success": False, "message": "Uploaded audio exceeds maximum allowed size."}

        raw_lang = (language or "").strip().lower()
        is_auto = not raw_lang or raw_lang == "auto"
        explicit_lang = None if is_auto else raw_lang.split("-")[0]

        use_english_only_model = explicit_lang == "en"
        model_name = (
            (os.getenv("PRASADAM_ENGLISH_WHISPER_MODEL") or EXPLICIT_ENGLISH_MODEL).strip()
            if use_english_only_model
            else (os.getenv("PRASADAM_MULTILINGUAL_WHISPER_MODEL") or DEFAULT_MULTILINGUAL_MODEL).strip()
        )

        model = self.get_model(model_name)
        if model is None:
            return {"success": False, "message": "Whisper transcription engine not available."}

        audio_array, load_err = self._load_audio_16k_mono(audio_bytes, filename)
        if audio_array is None:
            return {"success": False, "message": load_err or "Invalid audio input."}
        if (audio_array.size / 16000.0) > MAX_AUDIO_SECONDS:
            return {"success": False, "message": "Audio duration exceeds maximum allowed limit (30s)."}

        try:
            detected_language: Optional[str] = explicit_lang
            language_probability: Optional[float] = 1.0 if explicit_lang else None
            detection_method = "forced_override"
            uncertain = False
            avg_logprob: Optional[float] = None
            no_speech_prob: Optional[float] = None

            def _detect_from_features(feat: Any) -> None:
                nonlocal detected_language, language_probability, detection_method, uncertain
                if explicit_lang is None and getattr(model, "is_multilingual", False):
                    _, probs = model.detect_language(feat)
                    detected_language = max(probs, key=probs.get)
                    sorted_probs = sorted(probs.values(), reverse=True)
                    top_prob = float(sorted_probs[0]) if sorted_probs else 0.0
                    second_prob = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
                    language_probability = round(top_prob, 4)
                    detection_method = "whisper_auto"
                    uncertain = (
                        top_prob < UNCERTAIN_PROB_THRESHOLD
                        or (top_prob - second_prob) < UNCERTAIN_MARGIN_THRESHOLD
                    )
                elif not getattr(model, "is_multilingual", True):
                    detected_language = "en"
                    detection_method = "english_only_model" if use_english_only_model else "forced_override"

            try:
                beam_size = max(1, int(os.getenv("PRASADAM_WHISPER_BEAM_SIZE", "1")))
            except ValueError:
                beam_size = 1

            is_real_whisper = bool(
                whisper is not None
                and isinstance(model, whisper.Whisper)
                and torch is not None
                and audio_array.size <= whisper.audio.N_SAMPLES
            )

            if is_real_whisper:
                with torch.no_grad():
                    mel = whisper.log_mel_spectrogram(
                        audio_array,
                        model.dims.n_mels,
                        padding=whisper.audio.N_SAMPLES,
                    )
                    mel_segment = whisper.pad_or_trim(mel, whisper.audio.N_FRAMES).to(model.device)
                    # Run the Transformer audio encoder ONCE for both language ID and decoding.
                    audio_features = model.encoder(mel_segment.unsqueeze(0)).squeeze(0)
                    _detect_from_features(audio_features)
                    decode_lang = detected_language or explicit_lang
                    active_en_prompt: Optional[Union[str, List[int]]] = None
                    active_en_prompt_source = "none"
                    if decode_lang == "en":
                        is_ml_model = bool(getattr(model, "is_multilingual", True))
                        if (
                            not is_ml_model
                            and isinstance(prompt_tokens_override, (list, tuple))
                            and 0 < len(prompt_tokens_override) <= 220
                        ):
                            # Pre-tokenized IDs share the exact small.en (multilingual=False) tokenizer.
                            active_en_prompt = [int(t) for t in prompt_tokens_override]
                            active_en_prompt_source = "dynamic_or_fallback_token_ids"
                        elif not is_ml_model and isinstance(prompt_override, (list, tuple)) and 0 < len(prompt_override) <= 220:
                            active_en_prompt = [int(t) for t in prompt_override]
                            active_en_prompt_source = "prompt_override_token_ids"
                        elif isinstance(prompt_override, str) and prompt_override.strip():
                            active_en_prompt = prompt_override.strip()
                            active_en_prompt_source = "prompt_override_str"
                        elif not is_ml_model and PRASADAM_ENGLISH_ACOUSTIC_PROMPT_TOKENS:
                            active_en_prompt = list(PRASADAM_ENGLISH_ACOUSTIC_PROMPT_TOKENS)
                            active_en_prompt_source = "static_fallback_token_ids"
                        else:
                            active_en_prompt = PRASADAM_ENGLISH_ACOUSTIC_PROMPT
                            active_en_prompt_source = "static_fallback_str"
                    if isinstance(diag_out, dict):
                        n_ctx = int(getattr(getattr(model, "dims", None), "n_text_ctx", 448) or 448)
                        max_prompt_toks = n_ctx // 2 - 1
                        if isinstance(active_en_prompt, list):
                            passed_type = "token_ids"
                            passed_tok_count = len(active_en_prompt)
                        elif isinstance(active_en_prompt, str):
                            passed_type = "str"
                            passed_tok_count = dynamic_stt_vocab_builder.count_prompt_tokens(active_en_prompt)
                        else:
                            passed_type = "none"
                            passed_tok_count = 0
                        diag_out.update({
                            "model_name": model_name,
                            "is_multilingual_model": bool(getattr(model, "is_multilingual", False)),
                            "decode_lang": decode_lang,
                            "decode_path": "whisper.decode",
                            "prompt_source_at_decoder": active_en_prompt_source,
                            "passed_type": passed_type,
                            "passed_token_count": passed_tok_count,
                            "whisper_max_prompt_tokens": max_prompt_toks,
                            "silently_truncated": passed_tok_count > max_prompt_toks,
                            "decoder_kv_cache_reused": False,
                        })
                    dec_kwargs: Dict[str, Any] = {
                        "language": decode_lang,
                        "fp16": False,
                        "temperature": 0.0,
                        "prompt": active_en_prompt,
                    }
                    if beam_size > 1:
                        dec_kwargs["beam_size"] = beam_size
                    dec_res = whisper.decode(model, audio_features, whisper.DecodingOptions(**dec_kwargs))
                    transcript = (getattr(dec_res, "text", "") or "").strip()
                    cr = getattr(dec_res, "compression_ratio", 0.0) or 0.0
                    lp = getattr(dec_res, "avg_logprob", 0.0)
                    nsp = getattr(dec_res, "no_speech_prob", 0.0)
                    if cr > 2.4 or (isinstance(lp, (int, float)) and lp < -1.2 and len(transcript) < 6):
                        retry_kw = dict(dec_kwargs)
                        retry_kw.pop("beam_size", None)
                        retry_kw["temperature"] = 0.4
                        dec_retry = whisper.decode(model, audio_features, whisper.DecodingOptions(**retry_kw))
                        retry_txt = (getattr(dec_retry, "text", "") or "").strip()
                        if retry_txt and (getattr(dec_retry, "compression_ratio", 99.0) <= 2.4 or len(retry_txt) > len(transcript)):
                            dec_res = dec_retry
                            transcript = retry_txt
                            lp = getattr(dec_res, "avg_logprob", lp)
                            nsp = getattr(dec_res, "no_speech_prob", nsp)
                    if isinstance(lp, (int, float)):
                        avg_logprob = round(float(lp), 4)
                    if isinstance(nsp, (int, float)):
                        no_speech_prob = round(float(nsp), 4)
                    if explicit_lang == "en" and avg_logprob is not None and no_speech_prob is not None:
                        if no_speech_prob > ENGLISH_NO_SPEECH_SUPPRESS_PROB and avg_logprob < -1.1:
                            transcript = ""
                            uncertain = True
                        elif avg_logprob < ENGLISH_LOW_CONF_LOGPROB or (no_speech_prob > 0.55 and avg_logprob < -0.75):
                            uncertain = True
                    final_lang = getattr(dec_res, "language", None) or detected_language or "en"
            else:
                if explicit_lang is None and getattr(model, "is_multilingual", False):
                    mel = whisper.log_mel_spectrogram(
                        audio_array,
                        model.dims.n_mels,
                        padding=whisper.audio.N_SAMPLES,
                    )
                    mel_segment = whisper.pad_or_trim(mel, whisper.audio.N_FRAMES).to(model.device)
                    _detect_from_features(mel_segment)
                else:
                    _detect_from_features(None)

                decode_lang = detected_language or explicit_lang
                transcribe_kwargs: Dict[str, Any] = {
                    "fp16": False,
                    "temperature": 0.0,
                    "condition_on_previous_text": False,
                }
                if beam_size > 1:
                    transcribe_kwargs["beam_size"] = beam_size
                if decode_lang:
                    transcribe_kwargs["language"] = decode_lang
                # Apply English menu spelling hint ONLY when decoding English so Kannada never gets Latin/loop bias
                if decode_lang == "en":
                    used_override = isinstance(prompt_override, str) and bool(prompt_override.strip())
                    transcribe_kwargs["initial_prompt"] = (
                        prompt_override.strip()
                        if used_override
                        else PRASADAM_ENGLISH_ACOUSTIC_PROMPT
                    )
                    if isinstance(diag_out, dict):
                        ptxt = transcribe_kwargs["initial_prompt"]
                        ptok = dynamic_stt_vocab_builder.count_prompt_tokens(ptxt)
                        diag_out.update({
                            "model_name": model_name,
                            "is_multilingual_model": bool(getattr(model, "is_multilingual", False)),
                            "decode_lang": decode_lang,
                            "decode_path": "model.transcribe",
                            "prompt_source_at_decoder": "prompt_override_str" if used_override else "static_fallback_str",
                            "passed_type": "str",
                            "passed_token_count": ptok,
                            "whisper_max_prompt_tokens": 223,
                            "silently_truncated": ptok > 223,
                            "decoder_kv_cache_reused": False,
                        })

                result = model.transcribe(audio_array, **transcribe_kwargs)
                transcript = (result.get("text") or "").strip()
                final_lang = result.get("language") or detected_language or "en"
            stt_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            return {
                "success": True,
                "text": transcript,
                "detected_language": final_lang,
                "language": final_lang,
                "language_probability": language_probability,
                "language_detection_method": detection_method,
                "uncertain": uncertain,
                "avg_logprob": avg_logprob,
                "no_speech_prob": no_speech_prob,
                "model": model_name,
                "stt_latency_ms": stt_latency_ms,
            }
        except Exception as exc:
            logger.warning("Whisper STT transcription failed: %s", exc)
            return {"success": False, "message": f"Speech recognition failed: {exc}"}

    def transcribe_partial_audio(
        self,
        audio_bytes: bytes,
        filename: str = "partial_audio.wav",
        language: Optional[str] = None,
        prompt_override: Optional[str] = None,
        prompt_tokens_override: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Fast greedy partial transcription for in-flight utterances.
        Never mutates state; skips immediately when Whisper is busy so it never
        corrupts shared PyTorch KV-cache hooks or queues ahead of final /stt.
        """
        if not self._inference_lock.acquire(blocking=False):
            return {"success": False, "cancelled": True, "reason": "stt_busy"}
        try:
            return self._transcribe_audio_unlocked(
                audio_bytes=audio_bytes,
                filename=filename,
                language=language,
                prompt_override=prompt_override,
                prompt_tokens_override=prompt_tokens_override,
            )
        finally:
            self._inference_lock.release()


multilingual_stt_service = MultilingualSTTService()
