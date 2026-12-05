/**
 * Transcript filtering utilities for speech recognition.
 * Prevents non-speech artifacts, hallucinations, and empty audio from polluting the dialogue loop.
 */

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

  // Hallucination keywords common in tiny whisper on silent audio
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
