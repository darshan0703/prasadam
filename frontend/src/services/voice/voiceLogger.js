/**
 * Structured Voice Runtime Diagnostic Logger for Prasadam Shared Pipeline.
 * Logs audio/VAD/STT lifecycle telemetry without storing raw audio, secrets, or PII.
 *
 * Canonical observable events include:
 * TTS_PLAYBACK_STARTED, TTS_PLAYBACK_COMPLETED, LISTENING_REARM_REQUESTED,
 * LISTENING_REARM_STARTED, LISTENING_REARM_FAILED, MICROPHONE_TRACK_STATE,
 * RECORDER_STARTED, VAD_READY, SPEECH_DETECTED, UTTERANCE_QUALIFIED,
 * STT_STARTED, STT_COMPLETED, TRANSCRIPT_SUBMITTED,
 * TURN_PROCESSING_STARTED, TURN_PROCESSING_COMPLETED,
 * RAW_AUDIO_ACTIVITY, SPEECH_CANDIDATE, SPEECH_CONFIRMED, SPEECH_REJECTED,
 * SPEECH_QUALIFICATION_STARTED, SPEECH_QUALIFICATION_PASSED, SPEECH_QUALIFICATION_REJECTED,
 * TRANSCRIPT_VALIDATION_PASSED, TRANSCRIPT_VALIDATION_REJECTED,
 * LLM_SUBMISSION_ALLOWED, LLM_SUBMISSION_BLOCKED,
 * BARGE_IN_CANDIDATE, BARGE_IN_CONFIRMED, BARGE_IN_REJECTED,
 * NOISE_FLOOR_UPDATED, RECORDING_STARTED, RECORDING_STOPPED,
 * STT_SUBMITTED, MIC_TRACK_ENDED, VOICE_STATE_RECOVERED, MIC_STREAM_SETTINGS
 */

const STORAGE_KEY = "__PRASADAM_VOICE_EVENTS__";
const MAX_EVENTS = 250;
const REDACTED_KEYS = new Set(["accessKey", "picovoiceAccessKey", "apiKey", "token", "audioBuffer"]);
let lastRawActivityLogAt = 0;

function readStoredEvents() {
  if (typeof window === "undefined") return [];
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function writeStoredEvents(events) {
  if (typeof window === "undefined") return;
  try {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(events.slice(-MAX_EVENTS)));
  } catch {
    // Ignore storage quota errors
  }
}

function sanitizePayload(payload = {}) {
  if (!payload || typeof payload !== "object") return {};
  const clean = {};
  for (const [k, v] of Object.entries(payload)) {
    if (REDACTED_KEYS.has(k)) {
      clean[k] = "[REDACTED]";
      continue;
    }
    if (ArrayBuffer.isView(v) || v instanceof ArrayBuffer) {
      clean[k] = `[Binary:${v.byteLength}B]`;
      continue;
    }
    clean[k] = v;
  }
  return clean;
}

const _ALWAYS_CONSOLE_VOICE_EVENTS = new Set([
  "LISTENING_REARM_FAILED",
  "MIC_TRACK_ENDED",
  "VOICE_PREPROCESSING_DEGRADED",
]);

export function isVoiceDebugEnabled() {
  try {
    if (typeof window !== "undefined") {
      if (window.__PRASADAM_VOICE_DEBUG__ === true) return true;
      const ls = window.localStorage?.getItem?.("prasadam_voice_debug");
      if (ls === "true" || ls === "1") return true;
    }
    const envVal = typeof import.meta !== "undefined" ? import.meta.env?.VITE_VOICE_DEBUG : undefined;
    if (envVal === "true" || envVal === "1") return true;
  } catch {
    // Ignore storage/env errors
  }
  return false;
}

if (typeof window !== "undefined") {
  window.__PRASADAM_VOICE_EVENTS__ = readStoredEvents();
}

export function logVoiceEvent(eventName, payload = {}) {
  const timestamp = new Date().toISOString().split("T")[1].replace("Z", "");
  const safePayload = sanitizePayload(payload);
  const entry = {
    timestamp,
    pipeline: "unified_multilingual",
    event: eventName,
    ...safePayload,
  };

  if (typeof window !== "undefined") {
    if (!Array.isArray(window.__PRASADAM_VOICE_EVENTS__)) {
      window.__PRASADAM_VOICE_EVENTS__ = [];
    }
    window.__PRASADAM_VOICE_EVENTS__.push(entry);
    if (window.__PRASADAM_VOICE_EVENTS__.length > MAX_EVENTS) {
      window.__PRASADAM_VOICE_EVENTS__.shift();
    }
    writeStoredEvents(window.__PRASADAM_VOICE_EVENTS__);
  }

  if (isVoiceDebugEnabled() || _ALWAYS_CONSOLE_VOICE_EVENTS.has(eventName)) {
    const summary = Object.keys(safePayload).length > 0 ? ` ${JSON.stringify(safePayload)}` : "";
    console.log(`[PRASADAM_VOICE] ${eventName}${summary}`);
  }
  return entry;
}

export function logRawAudioActivityThrottled(payload = {}, minIntervalMs = 500) {
  const now = Date.now();
  if (now - lastRawActivityLogAt < minIntervalMs) {
    return null;
  }
  lastRawActivityLogAt = now;
  return logVoiceEvent("RAW_AUDIO_ACTIVITY", payload);
}

export function getVoiceEvents(eventName = null) {
  const all = (typeof window !== "undefined" && window.__PRASADAM_VOICE_EVENTS__) || [];
  if (!eventName) return all;
  return all.filter((entry) => entry?.event === eventName);
}

export function clearVoiceEvents() {
  lastRawActivityLogAt = 0;
  if (typeof window !== "undefined") {
    window.__PRASADAM_VOICE_EVENTS__ = [];
    try {
      sessionStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  }
}
