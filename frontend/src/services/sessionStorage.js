/**
 * Authoritative client-side kiosk session identifier & greeting-marker storage helpers.
 */

const SESSION_ID_KEY = "session_id";
const GREETING_KEY_PREFIX = "kiosk_greeting_played_";

export function getStoredSessionId(fallback = "") {
  if (typeof window === "undefined") return fallback;
  return sessionStorage.getItem(SESSION_ID_KEY) || localStorage.getItem(SESSION_ID_KEY) || fallback;
}

export function setStoredSessionId(sessionId) {
  if (typeof window === "undefined" || !sessionId) return;
  localStorage.setItem(SESSION_ID_KEY, sessionId);
  sessionStorage.setItem(SESSION_ID_KEY, sessionId);
}

export function clearStoredSessionId({ clearGreetingMarker = true } = {}) {
  if (typeof window === "undefined") return;
  if (clearGreetingMarker) {
    const oldSessionId = sessionStorage.getItem(SESSION_ID_KEY) || localStorage.getItem(SESSION_ID_KEY);
    if (oldSessionId && oldSessionId !== "default-kiosk-session") {
      sessionStorage.removeItem(`${GREETING_KEY_PREFIX}${oldSessionId}`);
    }
  }
  sessionStorage.removeItem(SESSION_ID_KEY);
  localStorage.removeItem(SESSION_ID_KEY);
}
