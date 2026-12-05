/**
 * End-to-End Frontend Performance Instrumentation for TheAtom Prasadam Kiosk.
 *
 * Uses high-resolution performance.now() timestamps + unique interaction_id correlation
 * across recording, speech recognition, /message API, UI actions/navigation, /tts audio
 * fetch/decode, and HTML5 audio playback.
 *
 * Strictly measurement-only:
 * - Zero diagnostic output on the customer kiosk screen.
 * - Optional-chained safe guards so mock/unit tests work unchanged.
 * - Toggleable via VITE_PERF_ENABLED="false" or localStorage("prasadam_perf_enabled")="false".
 */

const _activeTraces = new Map();
const _completedTraces = [];
const MAX_STORED_TRACES = 100;

let _activeInteractionId = null;

export function isPerfEnabled() {
  try {
    if (typeof window !== "undefined") {
      if (window.__PRASADAM_PERF_ENABLED__ === false) return false;
      const ls = window.localStorage?.getItem?.("prasadam_perf_enabled");
      if (ls === "false" || ls === "0") return false;
    }
    const envVal = typeof import.meta !== "undefined" ? import.meta.env?.VITE_PERF_ENABLED : undefined;
    if (envVal === "false" || envVal === "0") return false;
  } catch {
    // Default enabled in browser/dev unless explicitly disabled
  }
  return true;
}

export function createInteractionId(prefix = "ix") {
  const rand = Math.random().toString(36).slice(2, 8);
  const ts = Date.now().toString(36).slice(-4);
  return `${prefix}_${ts}${rand}`;
}

export function setActiveInteractionId(interactionId) {
  _activeInteractionId = interactionId || null;
}

export function getActiveInteractionId() {
  return _activeInteractionId;
}

function getOrCreateTrace(interactionId) {
  if (!isPerfEnabled() || !interactionId) return null;
  let trace = _activeTraces.get(interactionId);
  if (!trace) {
    trace = {
      interaction_id: interactionId,
      created_iso: new Date().toISOString(),
      marks: {},
      events: [],
      aux_calls: [],
      backend_message_perf: null,
      backend_tts_perf: null,
      meta: {},
      finalized: false,
    };
    _activeTraces.set(interactionId, trace);
  }
  return trace;
}

export function markPerf(interactionId, markName, meta = null) {
  if (!isPerfEnabled() || !interactionId || typeof performance === "undefined") return null;
  const trace = getOrCreateTrace(interactionId);
  if (!trace) return null;
  const now = performance.now();
  const iso = new Date().toISOString();
  trace.marks[markName] = { t_perf: now, iso, ...(meta ? { meta } : {}) };
  trace.events.push({ ts: iso, t_perf: Number(now.toFixed(3)), mark: markName, ...(meta ? { meta } : {}) });
  if (meta) {
    Object.assign(trace.meta, meta);
  }
  return now;
}

export function setPerfMarkAt(interactionId, markName, perfNowVal, meta = null) {
  if (!isPerfEnabled() || !interactionId || typeof perfNowVal !== "number") return null;
  const trace = getOrCreateTrace(interactionId);
  if (!trace) return null;
  const iso = new Date().toISOString();
  trace.marks[markName] = { t_perf: perfNowVal, iso, ...(meta ? { meta } : {}) };
  trace.events.push({ ts: iso, t_perf: Number(perfNowVal.toFixed(3)), mark: markName, ...(meta ? { meta } : {}) });
  if (meta) {
    Object.assign(trace.meta, meta);
  }
  return perfNowVal;
}

export function recordBackendPerf(interactionId, kind, perfHeaderJson) {
  if (!isPerfEnabled() || !interactionId || !perfHeaderJson) return;
  const trace = getOrCreateTrace(interactionId);
  if (!trace) return;
  let parsed = perfHeaderJson;
  if (typeof perfHeaderJson === "string") {
    try {
      parsed = JSON.parse(perfHeaderJson);
    } catch {
      return;
    }
  }
  if (kind === "message") {
    trace.backend_message_perf = parsed;
  } else if (kind === "tts") {
    trace.backend_tts_perf = parsed;
  }
}

export function recordAuxPerfCall(operation, durationMs, meta = null, interactionId = null) {
  if (!isPerfEnabled()) return;
  const iid = interactionId || _activeInteractionId;
  if (!iid) return;
  const trace = getOrCreateTrace(iid);
  if (!trace) return;
  trace.aux_calls.push({
    ts: new Date().toISOString(),
    operation,
    duration_ms: Number(Number(durationMs || 0).toFixed(3)),
    ...(meta ? { meta } : {}),
  });
}

function deltaMs(marks, startKey, endKey) {
  const a = marks?.[startKey]?.t_perf;
  const b = marks?.[endKey]?.t_perf;
  if (typeof a !== "number" || typeof b !== "number") return null;
  return Number(Math.max(0, b - a).toFixed(3));
}

export function buildInteractionSummary(interactionId) {
  const trace = _activeTraces.get(interactionId);
  if (!trace) return null;

  const m = trace.marks;
  const bm = trace.backend_message_perf || {};
  const bt = trace.backend_tts_perf || {};
  const bmSt = bm.stages_ms || {};
  const btSt = bt.stages_ms || {};

  // Speech recognition duration (prefer vad_silence_fired -> transcript_ready so STT excludes VAD hangover; full speech_end -> transcript_ready captures VAD + STT)
  const vadEndpointDelayMs =
    deltaMs(m, "speech_end", "vad_silence_fired") ??
    (typeof m?.speech_end?.meta?.vad_endpoint_delay_ms === "number" ? m.speech_end.meta.vad_endpoint_delay_ms : 0);
  const sttOnlyMs =
    deltaMs(m, "vad_silence_fired", "transcript_ready") ??
    deltaMs(m, "stt_request_start", "stt_response_complete") ??
    0;
  const speechRecMs =
    deltaMs(m, "speech_end", "transcript_ready") ??
    deltaMs(m, "recording_start", "transcript_ready") ??
    0;
  const firstMeaningfulTextMs =
    deltaMs(m, m.speech_end ? "speech_end" : "backend_request_start", "first_meaningful_text") ??
    deltaMs(m, m.speech_end ? "speech_end" : "backend_request_start", "backend_response_complete");

  // Message HTTP timings
  const msgTotalClientMs = deltaMs(m, "backend_request_start", "backend_response_complete");
  const msgHeadersTtfbMs = deltaMs(m, "backend_request_start", "backend_response_start");
  const msgJsonParseMs = deltaMs(m, "backend_response_start", "backend_response_complete");
  const backendMsgMs = Number(bmSt.message_endpoint_total || 0);
  const frontendToBackendOverheadMs =
    typeof msgTotalClientMs === "number"
      ? Number(Math.max(0, msgTotalClientMs - backendMsgMs).toFixed(3))
      : 0;

  // UI Actions
  const uiActionMs = deltaMs(m, "ui_action_start", "ui_action_complete") ?? 0;

  // TTS HTTP + decode timings (distinct from playback!)
  const ttsClientTotalMs = deltaMs(m, "tts_request_start", "tts_audio_received");
  const ttsHeadersTtfbMs = deltaMs(m, "tts_request_start", "tts_response_start");
  const ttsBlobReadMs = deltaMs(m, "tts_response_start", "tts_audio_received");
  const backendTtsMs = Number(btSt.tts_endpoint_total || btSt.tts_synthesis || 0);
  const audioDeliveryMs =
    typeof ttsClientTotalMs === "number"
      ? Number(Math.max(0, ttsClientTotalMs - backendTtsMs).toFixed(3))
      : 0;

  // Playback timings (strictly audio.onplay -> audio.onended)
  const audioPlayTriggerToOnPlayMs = deltaMs(m, "tts_audio_received", "audio_playback_start") ?? 0;
  const audioPlaybackDurationMs = deltaMs(m, "audio_playback_start", "audio_playback_end") ?? 0;

  // End-to-end totals
  const anchorStartKey = m.speech_end
    ? "speech_end"
    : m.backend_request_start
      ? "backend_request_start"
      : "recording_start";

  const timeToFirstAudibleMs = deltaMs(m, anchorStartKey, "audio_playback_start");
  const submitToFirstAudibleMs = deltaMs(m, "backend_request_start", "audio_playback_start");
  const timeToCompleteResponseMs = deltaMs(m, anchorStartKey, "audio_playback_end");
  const timeToCompletePosMs =
    deltaMs(m, "backend_request_start", "pos_confirmed") ??
    (Number(bmSt.pos_execution || 0) > 0 ? Number(bmSt.pos_execution) : null);
  const ttsFirstAudioMs =
    deltaMs(m, "tts_request_start", "tts_audio_received") ??
    deltaMs(m, "backend_request_start", "tts_first_audio") ??
    (typeof btSt.tts_first_audio === "number" ? Number(btSt.tts_first_audio) : null);
  const within3sTarget =
    typeof timeToFirstAudibleMs === "number" ? timeToFirstAudibleMs <= 3000 : null;
  const totalBackendProcessingMs = Number((backendMsgMs + backendTtsMs).toFixed(3));

  const ttsMeta = (bt.tts && bt.tts[0]) || {};
  const ttsStageLabel = ttsMeta.lang === "kn" ? "Kannada TTS synthesis" : "TTS synthesis";

  // Find slowest individual operation combining backend leaf + frontend client spans
  const candidateOps = [];
  if (bm.slowest_operation) {
    candidateOps.push({ side: "backend", ...bm.slowest_operation });
  }
  if (bt.slowest_operation) {
    candidateOps.push({ side: "backend", ...bt.slowest_operation });
  }
  if (speechRecMs > 0) {
    candidateOps.push({ side: "frontend", stage: "speech_recognition", operation: "silence_plus_stt", duration_ms: speechRecMs });
  }
  if (audioDeliveryMs > 0) {
    candidateOps.push({ side: "frontend", stage: "audio_delivery", operation: "tts_blob_transfer_decode", duration_ms: audioDeliveryMs });
  }
  if (uiActionMs > 0) {
    candidateOps.push({ side: "frontend", stage: "ui_action", operation: "handle_kiosk_response", duration_ms: uiActionMs });
  }
  const slowestOp = candidateOps.reduce(
    (best, cur) => (!best || Number(cur.duration_ms || 0) > Number(best.duration_ms || 0) ? cur : best),
    null
  );

  return {
    interaction_id: interactionId,
    created_iso: trace.created_iso,
    modality: trace.meta.modality || "unknown",
    anchor_start: anchorStartKey,
    stages_ms: {
      vad_endpoint_delay: vadEndpointDelayMs,
      stt_only: sttOnlyMs,
      speech_recognition: speechRecMs,
      first_meaningful_text: firstMeaningfulTextMs,
      waiting_ack_played: Boolean(m.waiting_ack_playback_start),
      frontend_to_backend_overhead: frontendToBackendOverheadMs,
      backend_request_validation: Number(bmSt.request_validation || 0),
      backend_context_load: Number(bmSt.context_load || 0),
      llm_processing: Number(bmSt.llm_processing || 0),
      tool_execution: Number(bmSt.tool_execution || 0),
      database_operations: Number(bmSt.database_operations || 0),
      product_matching: Number(bmSt.product_matching || 0),
      cart_modification: Number(bmSt.cart_modification || 0),
      response_generation: Number(bmSt.response_generation || 0),
      response_serialization: Number(bmSt.response_serialization || 0),
      message_client_ttfb: msgHeadersTtfbMs,
      message_client_json_parse: msgJsonParseMs,
      message_client_total: msgTotalClientMs,
      ui_action: uiActionMs,
      tts_synthesis_label: ttsStageLabel,
      tts_synthesis: Number(btSt.tts_synthesis || 0),
      tts_client_ttfb: ttsHeadersTtfbMs,
      tts_client_blob_read: ttsBlobReadMs,
      audio_delivery: audioDeliveryMs,
      audio_play_start_lag: audioPlayTriggerToOnPlayMs,
      total_time_to_audio_playback_start: timeToFirstAudibleMs,
      submit_to_audio_playback_start: submitToFirstAudibleMs,
      time_to_complete_response: timeToCompleteResponseMs,
      time_to_complete_pos: timeToCompletePosMs,
      tts_first_audio: ttsFirstAudioMs,
      total_backend_processing: totalBackendProcessingMs,
      audio_playback_duration: audioPlaybackDurationMs,
    },
    within_3s_target: within3sTarget,
    llm_call_count: Number(bm.llm_call_count || 0),
    llm_calls: bm.llm_calls || [],
    tool_call_count: Number(bm.tool_call_count || 0),
    tool_calls: bm.tool_calls || [],
    token_usage: bm.token_usage || {},
    tts_details: bt.tts || [],
    aux_calls: trace.aux_calls,
    slowest_operation: slowestOp,
    marks: trace.marks,
    events: trace.events,
  };
}

export function formatSummaryTable(summary) {
  if (!summary) return "";
  const st = summary.stages_ms;
  const rows = [
    ["Speech recognition", st.speech_recognition],
    ["Frontend → backend", st.frontend_to_backend_overhead],
    ["LLM processing", st.llm_processing],
    ["Tool execution", st.tool_execution],
    ["Database operations", st.database_operations],
    ["Product matching", st.product_matching],
    ["Cart modification", st.cart_modification],
    ["Response generation", st.response_generation],
    [st.tts_synthesis_label || "TTS synthesis", st.tts_synthesis],
    ["Audio delivery", st.audio_delivery],
    ["UI action execution", st.ui_action],
    ["Total time to audio playback start", st.total_time_to_audio_playback_start],
  ];

  const lines = [
    `INTERACTION: ${summary.interaction_id} (${summary.modality})`,
    "| Stage | Duration |",
    "|---|---:|",
    ...rows.map(([label, val]) => `| ${label} | ${val === null || val === undefined ? "n/a" : `${Math.round(val).toLocaleString("en-US")} ms`} |`),
    `Backend total: ${Math.round(st.total_backend_processing).toLocaleString("en-US")} ms | First audible (from submit): ${st.submit_to_audio_playback_start !== null ? `${Math.round(st.submit_to_audio_playback_start).toLocaleString("en-US")} ms` : "n/a"} | Audio playback duration: ${Math.round(st.audio_playback_duration).toLocaleString("en-US")} ms`,
    `LLM calls: ${summary.llm_call_count} | Tool calls: ${summary.tool_call_count} | Slowest: ${summary.slowest_operation ? `${summary.slowest_operation.stage}:${summary.slowest_operation.operation} (${Math.round(summary.slowest_operation.duration_ms)} ms)` : "n/a"}`,
  ];
  return lines.join("\n");
}

export function finalizeInteractionPerf(interactionId, reason = "completed") {
  if (!isPerfEnabled() || !interactionId) return null;
  const trace = _activeTraces.get(interactionId);
  if (!trace || trace.finalized) return null;
  trace.finalized = true;
  trace.meta.finalize_reason = reason;

  const summary = buildInteractionSummary(interactionId);
  if (!summary) return null;

  _completedTraces.push(summary);
  while (_completedTraces.length > MAX_STORED_TRACES) {
    _completedTraces.shift();
  }
  if (typeof window !== "undefined") {
    window.__PRASADAM_PERF_TRACES__ = [..._completedTraces];
  }

  console.log(`[PERF_SUMMARY]\n${formatSummaryTable(summary)}`);
  console.log("[PERF_TRACE]", JSON.stringify(summary));
  if (typeof summary.stages_ms?.total_time_to_audio_playback_start === "number" && summary.stages_ms.total_time_to_audio_playback_start > 3000) {
    const slow = summary.slowest_operation;
    console.warn(
      `[PERF_SLA_BREACH] interaction=${interactionId} first_audio_ms=${Math.round(summary.stages_ms.total_time_to_audio_playback_start)} target_ms=3000 slowest=${slow ? `${slow.stage}:${slow.operation}(${Math.round(slow.duration_ms)}ms)` : "unknown"}`
    );
  }
  _activeTraces.delete(interactionId);
  return summary;
}

export function getCompletedPerfTraces() {
  return [..._completedTraces];
}
