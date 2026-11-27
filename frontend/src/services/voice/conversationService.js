/**
 * Conversation API Client
 * Sends messages and audio to the unified backend conversation pipeline.
 */

import {
  createInteractionId,
  getActiveInteractionId,
  setActiveInteractionId,
  markPerf,
  recordBackendPerf,
  recordAuxPerfCall,
} from "../../utils/perfTracker";

export function resolveUiScreenAndContext(locationOrPath) {
  if (!locationOrPath) {
    return { screen: null, uiContext: null };
  }
  const pathname =
    typeof locationOrPath === "string"
      ? locationOrPath.split("?")[0]
      : locationOrPath.pathname || "/";
  const search =
    typeof locationOrPath === "string"
      ? (locationOrPath.includes("?") ? "?" + locationOrPath.split("?")[1] : "")
      : locationOrPath.search || "";

  const params = new URLSearchParams(search);
  const groupParam = params.get("group");
  const sectionParam = params.get("section");
  const itemParam = params.get("id") || params.get("item") || params.get("item_id");

  const uiContext = {
    route: `${pathname}${search}`,
  };
  if (groupParam) uiContext.category_id = groupParam;
  if (sectionParam) uiContext.section_id = sectionParam;
  if (itemParam) uiContext.item_id = itemParam;

  const lower = pathname.toLowerCase();
  let screen = null;
  if (lower === "/" || lower === "" || lower === "home") {
    screen = "home";
  } else if (lower.startsWith("/categories")) {
    if (sectionParam) screen = "menu_items";
    else if (groupParam) screen = "subcategories";
    else screen = "categories";
  } else if (lower.startsWith("/menu-items")) {
    screen = "menu_items";
  } else if (lower.startsWith("/product")) {
    screen = "product";
  } else if (lower.startsWith("/clarification")) {
    screen = "clarification";
  } else if (lower.startsWith("/cart")) {
    screen = "cart";
  } else if (lower.startsWith("/order-complete")) {
    screen = "order_complete";
  }

  return { screen, uiContext };
}

export async function sendCustomerMessage(
  message,
  sessionId,
  screen = null,
  languagePreference = "AUTO",
  options = {}
) {
  const sid =
    sessionId ||
    (typeof window !== "undefined" &&
      (sessionStorage.getItem("session_id") || localStorage.getItem("session_id"))) ||
    "default-kiosk-session";

  const interactionId = options?.interactionId || getActiveInteractionId() || createInteractionId("msg");
  setActiveInteractionId(interactionId);

  const payload = {
    message,
    session_id: sid,
    interaction_id: interactionId,
    language_preference: languagePreference || "AUTO",
  };
  if (screen !== undefined && screen !== null) {
    payload.screen = screen;
  }
  if (options?.inputModality) {
    payload.input_modality = options.inputModality;
  }
  if (options?.uiContext && typeof options.uiContext === "object") {
    payload.ui_context = options.uiContext;
  }

  markPerf(interactionId, "backend_request_start", { modality: options?.inputModality || "unknown" });
  const response = await fetch("/message", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Session-ID": sid,
      "X-Interaction-ID": interactionId,
    },
    body: JSON.stringify(payload),
  });
  markPerf(interactionId, "backend_response_start", { http_status: response.status });

  if (!response.ok) {
    throw new Error(`Conversation service error: HTTP ${response.status}`);
  }

  const parsed = await response.json();
  markPerf(interactionId, "backend_response_complete");
  recordBackendPerf(interactionId, "message", response.headers?.get?.("X-Perf-Backend"));
  return parsed;
}

export async function sendAudioForTranscription(blob, mimeType = "audio/webm", options = {}) {
  const formData = new FormData();
  let ext = "webm";
  if (mimeType.includes("mp4")) ext = "m4a";
  else if (mimeType.includes("ogg")) ext = "ogg";

  formData.append("file", blob, `audio.${ext}`);

  const iid = options?.interactionId || getActiveInteractionId();
  const headers = {};
  if (iid) {
    headers["X-Interaction-ID"] = iid;
    markPerf(iid, "stt_request_start", { audio_bytes: blob?.size || 0 });
  }

  const t0 = typeof performance !== "undefined" ? performance.now() : 0;
  const response = await fetch("/stt", {
    method: "POST",
    headers,
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`STT request failed: HTTP ${response.status}`);
  }

  const parsed = await response.json();
  if (iid && typeof performance !== "undefined") {
    markPerf(iid, "stt_response_complete", { stt_ms: Number((performance.now() - t0).toFixed(3)) });
  }
  return parsed;
}

function _resolveSessionId(sessionId) {
  return (
    sessionId ||
    (typeof window !== "undefined" &&
      (sessionStorage.getItem("session_id") || localStorage.getItem("session_id"))) ||
    "default"
  );
}

export async function fetchActiveClarification(sessionId) {
  const sid = _resolveSessionId(sessionId);
  const iid = getActiveInteractionId();
  const headers = { "X-Session-ID": sid };
  if (iid) headers["X-Interaction-ID"] = iid;
  const t0 = typeof performance !== "undefined" ? performance.now() : 0;
  const response = await fetch(
    `/clarification/current?session_id=${encodeURIComponent(sid)}`,
    { headers }
  );
  if (!response.ok) {
    throw new Error(`Clarification lookup failed: HTTP ${response.status}`);
  }
  const resJson = await response.json();
  if (typeof performance !== "undefined") {
    recordAuxPerfCall("fetchActiveClarification", performance.now() - t0, { active: Boolean(resJson?.clarification?.active) }, iid);
  }
  return resJson;
}

export async function submitClarificationSelection(
  itemId,
  orderQuantity = null,
  sessionId = null,
  idempotencyKey = null
) {
  const sid = _resolveSessionId(sessionId);
  const payload = {
    item_id: itemId,
    session_id: sid,
  };
  if (orderQuantity !== null && orderQuantity !== undefined) {
    payload.order_quantity = Number(orderQuantity);
  }
  if (idempotencyKey) {
    payload.idempotency_key = idempotencyKey;
  }

  const response = await fetch("/clarification/resolve", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Session-ID": sid,
    },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errJson = await response.json().catch(() => ({}));
    throw new Error(errJson.detail || errJson.message || `Failed to confirm selection (HTTP ${response.status})`);
  }
  return response.json();
}

export async function cancelActiveClarification(sessionId = null) {
  const sid = _resolveSessionId(sessionId);
  const response = await fetch("/clarification/cancel", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Session-ID": sid,
    },
    body: JSON.stringify({ session_id: sid }),
  });
  if (!response.ok) {
    throw new Error(`Cancel clarification failed: HTTP ${response.status}`);
  }
  return response.json();
}
