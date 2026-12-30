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
  recordCashierStage,
  recordCashierDecisionAndTools,
  recordCashierInput,
} from "../../utils/perfTracker";
import { getStoredSessionId } from "../sessionStorage";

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
  languagePreference = "en",
  options = {}
) {
  const sid = sessionId || getStoredSessionId("default-kiosk-session");

  const interactionId = options?.interactionId || getActiveInteractionId() || createInteractionId("msg");
  setActiveInteractionId(interactionId);

  const idempotencyKey = options?.idempotencyKey || interactionId;
  const payload = {
    message,
    session_id: sid,
    interaction_id: interactionId,
    idempotency_key: idempotencyKey,
    language_preference: languagePreference || "en",
  };
  if (options?.detectedLanguage) {
    payload.detected_language = options.detectedLanguage;
  }
  if (options?.sttMetadata && typeof options.sttMetadata === "object") {
    payload.stt_metadata = options.sttMetadata;
  }
  if (screen !== undefined && screen !== null) {
    payload.screen = screen;
  }
  if (options?.inputModality) {
    payload.input_modality = options.inputModality;
  }
  if (options?.uiContext && typeof options.uiContext === "object") {
    payload.ui_context = options.uiContext;
  }
  if (options?.interruptedAssistantContext && typeof options.interruptedAssistantContext === "object") {
    payload.interrupted_assistant_context = options.interruptedAssistantContext;
  }

  markPerf(interactionId, "backend_request_start", { modality: options?.inputModality || "unknown" });
  recordCashierStage(interactionId, "backend_request_started");

  const wantsStream = Boolean(
    options?.stream &&
      (options?.onAudioChunk || options?.onPosState || options?.onWaitingAck)
  );
  if (wantsStream) {
    let streamCommittedOrErrored = false;
    try {
      const streamResp = await fetch("/message/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-ID": sid,
          "X-Interaction-ID": interactionId,
          "X-Idempotency-Key": idempotencyKey,
        },
        body: JSON.stringify(payload),
        signal: options?.signal,
      });
      if (!streamResp.ok && streamResp.status !== 404 && streamResp.status !== 405 && streamResp.status !== 501) {
        streamCommittedOrErrored = true;
        const errBody = await streamResp.json().catch(() => null);
        const err = new Error(`Conversation service error: HTTP ${streamResp.status}`);
        err.httpStatus = streamResp.status;
        err.backendError = errBody?.detail || null;
        err.errorDetails = errBody?.error_details || null;
        throw err;
      }
      if (streamResp.ok && streamResp.body && typeof streamResp.body.getReader === "function") {
        markPerf(interactionId, "backend_response_start", { http_status: streamResp.status, streamed: true });
        const reader = streamResp.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buf = "";
        let finalResponse = null;

        const handleNdjsonLine = (rawLine) => {
          const trimmed = rawLine.trim();
          if (!trimmed) return;
          const ev = JSON.parse(trimmed);
          if (ev.type === "pos_state") {
            streamCommittedOrErrored = true;
            markPerf(interactionId, "pos_confirmed", { intent: ev.intent, cart_count: ev.cart_count });
            recordCashierStage(interactionId, "pos_state_received");
            recordCashierDecisionAndTools(interactionId, ev);
            options?.onPosState?.(ev);
          } else if (ev.type === "waiting_ack") {
            streamCommittedOrErrored = true;
            options?.onWaitingAck?.(ev);
          } else if (ev.type === "audio_chunk") {
            streamCommittedOrErrored = true;
            options?.onAudioChunk?.(ev);
          } else if (ev.type === "tts_reset") {
            streamCommittedOrErrored = true;
            options?.onTtsReset?.(ev);
          } else if (ev.type === "complete") {
            streamCommittedOrErrored = true;
            if (ev.perf) {
              recordBackendPerf(interactionId, "message", ev.perf);
            }
            if (ev.response) {
              recordCashierStage(interactionId, "backend_response_received");
              recordCashierDecisionAndTools(interactionId, ev.response);
            }
            finalResponse = ev.response;
          } else if (ev.type === "error") {
            streamCommittedOrErrored = true;
            const err = new Error(ev.message || "Streaming conversation failed");
            err.httpStatus = 500;
            err.backendError = ev.message || null;
            err.errorDetails = ev.error_details || null;
            throw err;
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() ?? "";
          for (const ln of lines) {
            handleNdjsonLine(ln);
          }
        }
        buf += decoder.decode();
        if (buf.trim()) {
          handleNdjsonLine(buf);
        }
        markPerf(interactionId, "backend_response_complete", { streamed: true });
        if (finalResponse) {
          return finalResponse;
        }
        if (streamCommittedOrErrored) {
          throw new Error("Streaming conversation ended before final response");
        }
      }
    } catch (streamErr) {
      if (streamErr?.name === "AbortError" || streamCommittedOrErrored) {
        throw streamErr;
      }
      // Clean fallback to synchronous /message only when /message/stream is unavailable (e.g. 404/no reader)
    }
  }

  const response = await fetch("/message", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Session-ID": sid,
      "X-Interaction-ID": interactionId,
      "X-Idempotency-Key": idempotencyKey,
    },
    body: JSON.stringify(payload),
    signal: options?.signal,
  });
  markPerf(interactionId, "backend_response_start", { http_status: response.status });

  if (!response.ok) {
    const errBody = await response.json().catch(() => null);
    const err = new Error(`Conversation service error: HTTP ${response.status}`);
    err.httpStatus = response.status;
    err.backendError = errBody?.detail || null;
    err.errorDetails = errBody?.error_details || null;
    throw err;
  }

  const parsed = await response.json();
  markPerf(interactionId, "backend_response_complete");
  recordBackendPerf(interactionId, "message", response.headers?.get?.("X-Perf-Backend"));
  recordCashierStage(interactionId, "backend_response_received");
  recordCashierDecisionAndTools(interactionId, parsed);
  return parsed;
}

export async function sendAudioForTranscription(blob, mimeType = "audio/webm", options = {}) {
  const formData = new FormData();
  let ext = "webm";
  if (mimeType.includes("wav")) ext = "wav";
  else if (mimeType.includes("mp4")) ext = "m4a";
  else if (mimeType.includes("ogg")) ext = "ogg";

  formData.append("file", blob, `audio.${ext}`);

  const iid = options?.interactionId || getActiveInteractionId();
  const sid = getStoredSessionId("");
  const headers = {};
  if (sid) {
    headers["X-Session-ID"] = sid;
  }
  if (iid) {
    headers["X-Interaction-ID"] = iid;
    markPerf(iid, "stt_request_start", { audio_bytes: blob?.size || 0 });
  }

  const reqLang =
    typeof options?.language === "string" &&
      options.language.trim() &&
      options.language.trim().toLowerCase() !== "auto"
      ? options.language.trim()
      : null;

  const params = new URLSearchParams();
  if (reqLang) params.set("language", reqLang);
  if (options?.utteranceId) params.set("utterance_id", String(options.utteranceId));
  const qs = params.toString();
  const sttUrl = qs ? `/stt?${qs}` : "/stt";

  const t0 = typeof performance !== "undefined" ? performance.now() : 0;
  const response = await fetch(sttUrl, {
    method: "POST",
    headers,
    body: formData,
    signal: options?.signal,
  });
  if (iid) {
    markPerf(iid, "stt_response_start", { http_status: response.status });
  }

  if (!response.ok) {
    throw new Error(`STT request failed: HTTP ${response.status}`);
  }

  recordBackendPerf(iid, "stt", response.headers?.get?.("X-Perf-Backend"));
  const parsed = await response.json();
  if (iid) {
    recordCashierInput(iid, {
      modality: "voice",
      transcript: parsed?.text || null,
      detectedLanguage: parsed?.detected_language || null,
      sttMetadata: parsed,
    });
    recordCashierStage(iid, "stt_completed");
  }
  if (iid && typeof performance !== "undefined") {
    markPerf(iid, "stt_response_complete", { stt_ms: Number((performance.now() - t0).toFixed(3)) });
  }
  return parsed;
}

export async function sendPartialAudioForTranscription(blob, mimeType = "audio/wav", options = {}) {
  const formData = new FormData();
  formData.append("file", blob, "partial_audio.wav");
  const sid = getStoredSessionId("");
  const headers = {};
  if (sid) headers["X-Session-ID"] = sid;

  const params = new URLSearchParams();
  const reqLang =
    typeof options?.language === "string" &&
    options.language.trim() &&
    options.language.trim().toLowerCase() !== "auto"
      ? options.language.trim()
      : null;
  if (reqLang) params.set("language", reqLang);
  if (options?.utteranceId) params.set("utterance_id", String(options.utteranceId));
  if (options?.transcriptVersion != null) params.set("transcript_version", String(options.transcriptVersion));
  const qs = params.toString();

  const response = await fetch(qs ? `/stt/partial?${qs}` : "/stt/partial", {
    method: "POST",
    headers,
    body: formData,
    signal: options?.signal,
  });
  if (!response.ok) {
    return { success: false };
  }
  return response.json();
}

export async function classifyBargeIn(transcript, assistantSpokenText = "", options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), options?.timeoutMs ?? 1200);
  const externalSignal = options?.signal;
  const onExtAbort = () => controller.abort();
  externalSignal?.addEventListener?.("abort", onExtAbort, { once: true });

  try {
    const res = await fetch("/voice/barge-in-check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        transcript: transcript || "",
        assistant_spoken_text: assistantSpokenText || "",
      }),
      signal: controller.signal,
    });
    if (!res.ok) return { decision: "INTERRUPT" };
    const data = await res.json();
    return { decision: data?.decision === "BACKCHANNEL" ? "BACKCHANNEL" : "INTERRUPT" };
  } catch {
    return { decision: "INTERRUPT" };
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener?.("abort", onExtAbort);
  }
}

export async function checkTurnCompleteness(transcript, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), options?.timeoutMs ?? 450);
  const externalSignal = options?.signal;
  const onExtAbort = () => controller.abort();
  externalSignal?.addEventListener?.("abort", onExtAbort, { once: true });

  try {
    const res = await fetch("/voice/endpoint-check", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transcript: transcript || "" }),
      signal: controller.signal,
    });
    if (!res.ok) return { status: "COMPLETE" };
    const data = await res.json();
    return { status: data?.status === "INCOMPLETE" ? "INCOMPLETE" : "COMPLETE" };
  } catch {
    return { status: "COMPLETE" };
  } finally {
    clearTimeout(timer);
    externalSignal?.removeEventListener?.("abort", onExtAbort);
  }
}

function _resolveSessionId(sessionId) {
  return sessionId || getStoredSessionId("default");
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
