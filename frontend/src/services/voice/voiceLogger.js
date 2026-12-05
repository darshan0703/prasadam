/**
 * Structured Voice Runtime Diagnostic Logger for Prasadam Shared Pipeline.
 * Logs audio/VAD/STT lifecycle telemetry without storing raw audio or PII.
 */

const STORAGE_KEY = "__PRASADAM_VOICE_EVENTS__";
const MAX_EVENTS = 200;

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

if (typeof window !== "undefined") {
  window.__PRASADAM_VOICE_EVENTS__ = readStoredEvents();
}

export function logVoiceEvent(eventName, payload = {}) {
  const timestamp = new Date().toISOString().split("T")[1].replace("Z", "");
  const entry = {
    timestamp,
    pipeline: "unified_multilingual",
    event: eventName,
    ...payload,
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

  const summary = Object.keys(payload).length > 0 ? ` ${JSON.stringify(payload)}` : "";
  console.log(`[PRASADAM_VOICE] ${eventName}${summary}`);
}

export function getVoiceEvents() {
  return (typeof window !== "undefined" && window.__PRASADAM_VOICE_EVENTS__) || [];
}

export function clearVoiceEvents() {
  if (typeof window !== "undefined") {
    window.__PRASADAM_VOICE_EVENTS__ = [];
    try {
      sessionStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  }
}
