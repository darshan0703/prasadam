/**
 * Unified Multilingual Whisper STT Client for Prasadam Kiosk.
 * Dispatches 16-bit PCM WAV audio to backend POST /stt without forcing a language
 * in AUTO mode, returning original transcript plus native STT language metadata.
 */

import { sendAudioForTranscription, sendPartialAudioForTranscription } from "./conversationService";
import { logVoiceEvent } from "./voiceLogger";

export async function sendAudioToWhisper(
  blob,
  { language = "en", interactionId = null, utteranceId = null, signal = null } = {}
) {
  if (!blob || blob.size === 0) {
    return {
      success: false,
      text: "",
      detected_language: null,
      language_probability: null,
      language_detection_method: null,
      uncertain: false,
      model: null,
      stt_latency_ms: 0,
    };
  }

  const start = typeof performance !== "undefined" ? performance.now() : 0;
  const reqLang =
    language === undefined
      ? "en"
      : typeof language === "string" && language.trim() && language.trim().toLowerCase() !== "auto"
        ? language.trim()
        : null;
  logVoiceEvent("STT_TRANSCRIPTION_STARTED", {
    provider: reqLang === "en" ? "whisper_english" : "whisper_multilingual",
    requestedLanguage: reqLang || "auto",
    bytes: blob.size,
    mimeType: blob.type || "audio/wav",
  });

  try {
    const result = await sendAudioForTranscription(blob, blob.type || "audio/wav", {
      language: reqLang,
      interactionId,
      utteranceId,
      signal,
    });
    const roundTripMs =
      typeof performance !== "undefined" ? Math.round(performance.now() - start) : 0;
    const text = result?.text?.trim() ?? "";
    const success = Boolean(result?.success && text);
    const detectedLanguage = result?.detected_language || result?.language || reqLang || "auto";
    const sttLatencyMs =
      typeof result?.stt_latency_ms === "number" ? result.stt_latency_ms : roundTripMs;

    logVoiceEvent("STT_TRANSCRIPT_RECEIVED", {
      provider: reqLang === "en" ? "whisper_english" : "whisper_multilingual",
      success,
      detectedLanguage,
      languageProbability: result?.language_probability ?? null,
      detectionMethod: result?.language_detection_method ?? null,
      uncertain: Boolean(result?.uncertain),
      model: result?.model ?? null,
      sttLatencyMs,
      transcriptChars: text.length,
    });

    return {
      success,
      text,
      detected_language: detectedLanguage,
      language_probability: result?.language_probability ?? null,
      language_detection_method: result?.language_detection_method ?? null,
      uncertain: Boolean(result?.uncertain),
      avg_logprob: result?.avg_logprob ?? null,
      no_speech_prob: result?.no_speech_prob ?? null,
      model: result?.model ?? null,
      stt_latency_ms: sttLatencyMs,
      message: result?.message,
    };
  } catch (error) {
    const roundTripMs =
      typeof performance !== "undefined" ? Math.round(performance.now() - start) : 0;
    if (error?.name === "AbortError") {
      logVoiceEvent("STT_TRANSCRIPTION_ABORTED", { sttLatencyMs: roundTripMs });
      return {
        success: false,
        cancelled: true,
        text: "",
        detected_language: null,
        language_probability: null,
        language_detection_method: null,
        uncertain: false,
        model: null,
        stt_latency_ms: roundTripMs,
      };
    }
    logVoiceEvent("STT_TRANSCRIPT_RECEIVED", {
      provider: "whisper_english",
      success: false,
      error: error?.message || "stt_failed",
      sttLatencyMs: roundTripMs,
    });
    return {
      success: false,
      text: "",
      detected_language: null,
      language_probability: null,
      language_detection_method: null,
      uncertain: false,
      model: null,
      stt_latency_ms: roundTripMs,
      error,
    };
  }
}

export async function sendPartialAudioToWhisper(
  blob,
  { language = "en", utteranceId = null, transcriptVersion = null, signal = null } = {}
) {
  if (!blob || blob.size === 0) return { success: false };
  const reqLang =
    language === undefined
      ? "en"
      : typeof language === "string" && language.trim() && language.trim().toLowerCase() !== "auto"
        ? language.trim()
        : null;
  try {
    return await sendPartialAudioForTranscription(blob, blob.type || "audio/wav", {
      language: reqLang,
      utteranceId,
      transcriptVersion,
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      return { success: false, cancelled: true };
    }
    return { success: false };
  }
}
