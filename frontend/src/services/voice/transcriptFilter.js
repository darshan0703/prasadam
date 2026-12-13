/**
 * Transcript filtering and pre-LLM confidence validation utilities.
 * Prevents non-speech artifacts, Whisper hallucinations, empty/noisy audio,
 * and low-confidence background chatter from polluting the dialogue loop,
 * while preserving short valid customer utterances ("Coffee", "Two idlis", "1").
 */

import { VOICE_CALIBRATION } from "./voiceCalibrationConfig";

export function isNonSpeechTranscript(transcript) {
  const normalized = (transcript || "")
    .trim()
    .toLowerCase()
    .replace(/\s+/g, " ");

  if (!normalized) return true;

  // Bracketed audio descriptions: [applause], (music), etc.
  if (/^(\(|\[).*(\)|\])$/.test(normalized)) {
    return true;
  }

  // Hallucination keywords common in Whisper on silent/noisy audio
  const hallucinationPatterns = [
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subtitles by",
    "transcription by",
    "translated by",
    "[blank_audio]",
    "you",
  ];

  if (hallucinationPatterns.includes(normalized)) {
    return true;
  }

  const soundEventPattern =
    /^(?:a |an )?(?:bell|beep|beeping|alarm|siren|engine|car|horn|music|background noise|noise|indistinct chatter|chatter|laughter|laughing|coughing|cough|sneezing|breathing|applause|clapping|clicking|typing|door|phone|ringing|ringtone)(?: .*)?$/;

  return soundEventPattern.test(normalized);
}

export function isValidTranscript(transcript) {
  if (!transcript) return false;
  const trimmed = transcript.trim();
  if (!trimmed) return false;
  if (trimmed === "[BLANK_AUDIO]") return false;
  // Preserve single-digit customer selections ("1", "2", etc.) while ignoring isolated punctuation
  const stripped = trimmed.replace(/^[\s.,!?;:\-–—"']+|[\s.,!?;:\-–—"']+$/g, "");
  if (!stripped) return false;
  if (stripped.length === 1 && !/^[0-9]$/.test(stripped)) {
    return false;
  }
  return !isNonSpeechTranscript(trimmed);
}

/**
 * Validates Whisper STT output using combined transcript hygiene, duration,
 * and acoustic confidence metadata before allowing submission to the LLM.
 * Never rejects short customer commands ("Coffee", "Two idlis", "1") by word count.
 */
export function validateWhisperTranscript(sttResult, context = {}) {
  const cfg = VOICE_CALIBRATION.TRANSCRIPT_VALIDATION || {};
  const text = (sttResult?.text || "").trim();
  const durationMs = typeof context.durationMs === "number" ? context.durationMs : null;
  const isBargeIn = Boolean(context.isBargeIn);
  const avgLogprob =
    typeof sttResult?.avg_logprob === "number" && Number.isFinite(sttResult.avg_logprob)
      ? sttResult.avg_logprob
      : null;
  const noSpeechProb =
    typeof sttResult?.no_speech_prob === "number" && Number.isFinite(sttResult.no_speech_prob)
      ? sttResult.no_speech_prob
      : null;
  const uncertain = Boolean(sttResult?.uncertain);

  const reasons = [];

  if (!sttResult?.success && !text) {
    reasons.push("stt_unsuccessful_empty");
  }
  if (!text) {
    reasons.push("empty_transcript");
  } else if (!isValidTranscript(text)) {
    reasons.push(isNonSpeechTranscript(text) ? "non_speech_or_hallucination" : "invalid_characters_only");
  }

  if (durationMs !== null && durationMs > 0) {
    const minMs = VOICE_CALIBRATION.UTTERANCE_QUALIFICATION?.minCaptureAudioMs ?? 100;
    if (durationMs < minMs) {
      reasons.push("audio_too_short_for_stt");
    }
  }

  if (avgLogprob !== null) {
    const hardLogprob = cfg.hardRejectAvgLogprob ?? -1.65;
    const softLogprob = cfg.minAvgLogprob ?? -1.15;
    if (avgLogprob < hardLogprob) {
      reasons.push("avg_logprob_below_hard_floor");
    } else if (
      avgLogprob < softLogprob &&
      (uncertain || (noSpeechProb !== null && noSpeechProb > 0.45))
    ) {
      reasons.push("low_avg_logprob_with_uncertainty");
    } else if (uncertain && avgLogprob < (cfg.uncertainLowLogprob ?? -0.95) && noSpeechProb !== null && noSpeechProb > 0.5) {
      reasons.push("uncertain_low_confidence_speech");
    }
  }

  if (noSpeechProb !== null) {
    const hardNoSpeech = cfg.hardMaxNoSpeechProb ?? 0.82;
    const maxNoSpeech = isBargeIn ? (cfg.bargeInMaxNoSpeechProb ?? 0.55) : (cfg.maxNoSpeechProb ?? 0.65);
    if (noSpeechProb > hardNoSpeech) {
      reasons.push("no_speech_prob_above_hard_ceiling");
    } else if (
      noSpeechProb > maxNoSpeech &&
      (uncertain || (avgLogprob !== null && avgLogprob < -0.65) || isBargeIn)
    ) {
      reasons.push(isBargeIn ? "barge_in_no_speech_prob_high" : "no_speech_prob_with_low_confidence");
    }
  }

  return {
    valid: reasons.length === 0,
    text,
    reasons,
    metrics: {
      chars: text.length,
      durationMs,
      avgLogprob,
      noSpeechProb,
      uncertain,
      isBargeIn,
    },
  };
}
