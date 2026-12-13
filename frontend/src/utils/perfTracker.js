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

export function isPerfVerbose() {
  try {
    if (typeof window !== "undefined") {
      if (window.__PRASADAM_PERF_VERBOSE__ === true || window.__PRASADAM_VOICE_DEBUG__ === true) return true;
      const ls = window.localStorage?.getItem?.("prasadam_perf_verbose");
      if (ls === "true" || ls === "1") return true;
    }
    const envVal = typeof import.meta !== "undefined" ? import.meta.env?.VITE_PERF_VERBOSE : undefined;
    if (envVal === "true" || envVal === "1") return true;
  } catch {
    // Verbose JSON traces disabled by default
  }
  return false;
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

function _createCashierState() {
  return {
    input: {
      modality: null,
      transcript: null,
      detectedLanguage: null,
      sttMetadata: null,
    },
    stages: [],
    decision: null,
    clarification: null,
    intent: null,
    screen: null,
    categoryId: null,
    sectionId: null,
    item: null,
    requestedActions: [],
    operationId: null,
    posMutated: null,
    dialogueTurnPersisted: null,
    toolCalls: [],
    uiOutcome: {
      requestedActions: [],
      targetDisplay: null,
      appliedStatus: "Pending",
      reasons: [],
    },
    response: {
      text: null,
      ttsProvider: null,
      ttsLanguage: null,
      playbackStatus: null,
    },
    error: null,
  };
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
      backend_stt_perf: null,
      backend_message_perf: null,
      backend_tts_perf: null,
      cashier: _createCashierState(),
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
  } else if (kind === "stt") {
    trace.backend_stt_perf = parsed;
  } else if (kind === "tts") {
    trace.backend_tts_perf = parsed;
  }
}

function _normalizeLanguageName(codeOrName) {
  if (!codeOrName) return null;
  const raw = String(codeOrName).trim().toLowerCase();
  if (raw === "en" || raw === "english") return "English";
  if (raw === "kn" || raw === "kannada" || raw === "kn-in") return "Kannada";
  if (raw === "hi" || raw === "hindi") return "Hindi";
  return String(codeOrName).trim();
}

function _normalizeProviderName(engine) {
  if (!engine) return null;
  const raw = String(engine).trim().toLowerCase();
  if (raw === "kokoro") return "Kokoro";
  if (raw === "google-cloud-tts" || raw === "google") return "Google";
  if (raw === "macos-say") return "macOS Say";
  return String(engine).trim();
}

export function recordCashierStage(interactionId, stageName, detail = null) {
  const trace = getOrCreateTrace(interactionId);
  if (!trace || !stageName) return;
  const c = trace.cashier;
  const last = c.stages[c.stages.length - 1];
  if (last?.stage === stageName && (detail == null || last?.detail === detail)) {
    return;
  }
  c.stages.push({
    stage: stageName,
    ...(detail ? { detail } : {}),
    ts: new Date().toISOString(),
  });
}

export function recordCashierInput(
  interactionId,
  { modality = null, transcript = null, detectedLanguage = null, sttMetadata = null } = {}
) {
  const trace = getOrCreateTrace(interactionId);
  if (!trace) return;
  const inp = trace.cashier.input;
  if (modality) {
    inp.modality = String(modality).toLowerCase() === "voice" ? "Voice" : "Text";
    trace.meta.modality = String(modality).toLowerCase();
  }
  if (typeof transcript === "string" && transcript.trim()) {
    inp.transcript = transcript.trim();
  }
  if (detectedLanguage) {
    inp.detectedLanguage = _normalizeLanguageName(detectedLanguage);
  }
  if (sttMetadata && typeof sttMetadata === "object") {
    inp.sttMetadata = {
      ...(inp.sttMetadata || {}),
      ...sttMetadata,
    };
    if (!inp.detectedLanguage && sttMetadata.detected_language) {
      inp.detectedLanguage = _normalizeLanguageName(sttMetadata.detected_language);
    }
  }
}

function _mergeToolCalls(existing, incoming) {
  if (!Array.isArray(incoming) || incoming.length === 0) return existing;
  const map = new Map();
  for (let i = 0; i < existing.length; i += 1) {
    const t = existing[i];
    const k = t?.op_id || `${i}:${t?.name || ""}:${t?.summary || ""}`;
    map.set(k, t);
  }
  for (let i = 0; i < incoming.length; i += 1) {
    const t = incoming[i];
    if (!t || typeof t !== "object") continue;
    const k = t.op_id || `${i}:${t.name || ""}:${t.summary || ""}`;
    map.set(k, { ...(map.get(k) || {}), ...t });
  }
  return Array.from(map.values());
}

export function recordCashierDecisionAndTools(interactionId, payload) {
  const trace = getOrCreateTrace(interactionId);
  if (!trace || !payload || typeof payload !== "object") return;
  const c = trace.cashier;
  const d = payload.data && typeof payload.data === "object" ? payload.data : payload;

  if (payload.intent) c.intent = payload.intent;
  else if (d.intent) c.intent = d.intent;

  if (payload.screen) c.screen = payload.screen;
  else if (d.screen) c.screen = d.screen;

  if (d.category_id !== undefined) c.categoryId = d.category_id;
  if (d.section_id !== undefined) c.sectionId = d.section_id;
  if (d.item && typeof d.item === "object") c.item = d.item;

  if (d.decision && typeof d.decision === "object") {
    c.decision = { ...(c.decision || {}), ...d.decision };
    if (!c.intent && d.decision.intent) c.intent = d.decision.intent;
    if (!c.screen && d.decision.target_screen) c.screen = d.decision.target_screen;
    if (c.categoryId == null && d.decision.category_id != null) c.categoryId = d.decision.category_id;
    if (c.sectionId == null && d.decision.section_id != null) c.sectionId = d.decision.section_id;
  }

  if (d.clarification && typeof d.clarification === "object") {
    c.clarification = d.clarification;
  }
  if (Array.isArray(d.tool_trace)) {
    c.toolCalls = _mergeToolCalls(c.toolCalls, d.tool_trace);
  }
  if (d.operation_id) {
    c.operationId = d.operation_id;
  } else if (Array.isArray(d.pos_operations) && d.pos_operations.length > 0) {
    c.operationId = d.pos_operations[d.pos_operations.length - 1]?.op_id || c.operationId;
  }
  if (typeof d.pos_mutated === "boolean") {
    c.posMutated = Boolean(c.posMutated || d.pos_mutated);
  } else if (d.decision?.cart_outcome?.mutated) {
    c.posMutated = true;
  }
  if (typeof d.dialogue_turn_persisted === "boolean") {
    c.dialogueTurnPersisted = d.dialogue_turn_persisted;
  }

  const reqActs = [];
  if (d.ui_action) reqActs.push(String(d.ui_action));
  if (Array.isArray(payload.actions)) {
    for (const a of payload.actions) {
      if (a && typeof a === "object" && a.type) reqActs.push(String(a.type));
    }
  }
  if (reqActs.length > 0) {
    for (const act of reqActs) {
      if (!c.requestedActions.includes(act)) c.requestedActions.push(act);
    }
  }
  if (payload.message) {
    c.response.text = String(payload.message);
  }
  if (payload.language) {
    c.response.ttsLanguage = _normalizeLanguageName(payload.language);
  }
}

export function recordCashierUiAction(
  interactionId,
  { requestedActions = [], targetDisplay = null, appliedStatus = null, reason = null } = {}
) {
  const trace = getOrCreateTrace(interactionId);
  if (!trace) return;
  const ui = trace.cashier.uiOutcome;
  for (const act of requestedActions || []) {
    if (act && !ui.requestedActions.includes(act)) {
      ui.requestedActions.push(act);
    }
  }
  if (targetDisplay) {
    ui.targetDisplay = targetDisplay;
  }
  if (reason && !ui.reasons.includes(reason)) {
    ui.reasons.push(reason);
  }
  if (appliedStatus === "Yes") {
    ui.appliedStatus = "Yes";
  } else if (appliedStatus === "No") {
    // Only mark No if a concrete failure occurred and no earlier streamed action succeeded
    if (ui.appliedStatus !== "Yes" || reason) {
      ui.appliedStatus = "No";
    }
  } else if (appliedStatus && ui.appliedStatus === "Pending") {
    ui.appliedStatus = appliedStatus;
  }
}

export function recordCashierResponse(
  interactionId,
  { text = null, ttsProvider = null, ttsLanguage = null, playbackStatus = null } = {}
) {
  const trace = getOrCreateTrace(interactionId);
  if (!trace) return;
  const r = trace.cashier.response;
  if (typeof text === "string" && text.trim()) r.text = text.trim();
  if (ttsProvider) r.ttsProvider = _normalizeProviderName(ttsProvider);
  if (ttsLanguage) r.ttsLanguage = _normalizeLanguageName(ttsLanguage);
  if (playbackStatus) r.playbackStatus = playbackStatus;
}

export function recordCashierFailure(
  interactionId,
  { frontendError = null, httpStatus = null, backendError = null, errorDetails = null, recoverable = null } = {}
) {
  const trace = getOrCreateTrace(interactionId);
  if (!trace) return;
  const c = trace.cashier;
  if (errorDetails && typeof errorDetails === "object") {
    if (errorDetails.decision && typeof errorDetails.decision === "object" && !c.decision) {
      c.decision = errorDetails.decision;
    }
    if (Array.isArray(errorDetails.tool_trace) && errorDetails.tool_trace.length > 0) {
      c.toolCalls = _mergeToolCalls(c.toolCalls, errorDetails.tool_trace);
    }
    if (errorDetails.operation_id && !c.operationId) {
      c.operationId = errorDetails.operation_id;
    }
  }
  const latestStage =
    errorDetails?.last_stage ||
    (c.stages.length > 0 ? c.stages[c.stages.length - 1].stage : null);

  c.error = {
    frontendError: frontendError || null,
    httpStatus: httpStatus ?? null,
    backendError: backendError || null,
    lastStage: latestStage || null,
    posCommitted:
      typeof errorDetails?.pos_committed === "boolean"
        ? errorDetails.pos_committed
        : Boolean(c.posMutated),
    dialogueMemoryPersisted:
      typeof errorDetails?.dialogue_memory_persisted === "boolean"
        ? errorDetails.dialogue_memory_persisted
        : Boolean(c.dialogueTurnPersisted),
    responseDelivered:
      typeof errorDetails?.response_delivered === "boolean" ? errorDetails.response_delivered : false,
    recoverable: recoverable !== null ? Boolean(recoverable) : null,
  };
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
  const bs = trace.backend_stt_perf || {};
  const bm = trace.backend_message_perf || {};
  const bt = trace.backend_tts_perf || {};
  const bsSt = bs.stages_ms || {};
  const bmSt = bm.stages_ms || {};
  const btSt = bt.stages_ms || {};
  const bmMeta = bm.turn_meta || {};

  // Speech recognition duration (prefer vad_silence_fired -> transcript_ready so STT excludes VAD hangover; full speech_end -> transcript_ready captures VAD + STT)
  const vadEndpointDelayMs =
    deltaMs(m, "speech_end", "vad_silence_fired") ??
    (typeof m?.speech_end?.meta?.vad_endpoint_delay_ms === "number" ? m.speech_end.meta.vad_endpoint_delay_ms : 0);
  const sttClientTotalMs = deltaMs(m, "stt_request_start", "stt_response_complete");
  const sttHeadersTtfbMs = deltaMs(m, "stt_request_start", "stt_response_start");
  const sttJsonParseMs = deltaMs(m, "stt_response_start", "stt_response_complete");
  const backendSttOnlyMs =
    typeof bsSt.stt_backend === "number" && bsSt.stt_backend > 0
      ? Number(bsSt.stt_backend)
      : typeof bsSt.stt_endpoint_total === "number" && bsSt.stt_endpoint_total > 0
        ? Number(bsSt.stt_endpoint_total)
        : typeof bmSt.stt_backend === "number" && bmSt.stt_backend > 0
          ? Number(bmSt.stt_backend)
          : null;
  const backendSttEpMs = Number(bsSt.stt_endpoint_total || bsSt.stt_backend || bmSt.stt_backend || 0);
  const sttOnlyMs =
    backendSttOnlyMs ??
    sttClientTotalMs ??
    deltaMs(m, "vad_silence_fired", "transcript_ready") ??
    null;
  const speechRecMs =
    deltaMs(m, "speech_end", "transcript_ready") ??
    deltaMs(m, "recording_start", "transcript_ready") ??
    sttOnlyMs ??
    0;
  const firstMeaningfulTextMs =
    deltaMs(m, m.speech_end ? "speech_end" : "backend_request_start", "first_meaningful_text") ??
    deltaMs(m, m.speech_end ? "speech_end" : "backend_request_start", "backend_response_complete");

  // Message & STT HTTP transport timings (strictly from matching monotonic spans; never subtract mismatched clocks)
  const msgTotalClientMs = deltaMs(m, "backend_request_start", "backend_response_complete");
  const msgHeadersTtfbMs = deltaMs(m, "backend_request_start", "backend_response_start");
  const msgJsonParseMs = deltaMs(m, "backend_response_start", "backend_response_complete");
  const backendMsgMs = Number(bmSt.message_endpoint_total || 0);
  const preStreamSetupMs = typeof bmMeta.pre_stream_setup_ms === "number" ? Number(bmMeta.pre_stream_setup_ms) : null;
  const streamIterMs = typeof bmMeta.stream_iter_ms === "number" ? Number(bmMeta.stream_iter_ms) : null;
  const isStreamedMsg = Boolean(
    m?.backend_response_start?.meta?.streamed ||
      bm.endpoint === "/message/stream" ||
      preStreamSetupMs !== null
  );

  const sttReqOverheadMs =
    typeof sttHeadersTtfbMs === "number" && backendSttEpMs > 0
      ? Number(Math.max(0, sttHeadersTtfbMs - backendSttEpMs).toFixed(3))
      : null;
  let msgReqOverheadMs = null;
  if (isStreamedMsg) {
    if (typeof msgHeadersTtfbMs === "number" && preStreamSetupMs !== null) {
      msgReqOverheadMs = Number(Math.max(0, msgHeadersTtfbMs - preStreamSetupMs).toFixed(3));
    }
  } else if (typeof msgHeadersTtfbMs === "number" && backendMsgMs > 0) {
    msgReqOverheadMs = Number(Math.max(0, msgHeadersTtfbMs - backendMsgMs).toFixed(3));
  }
  const frontendToBackendOverheadMs =
    msgReqOverheadMs !== null || sttReqOverheadMs !== null
      ? Number(((sttReqOverheadMs ?? 0) + (msgReqOverheadMs ?? 0)).toFixed(3))
      : null;

  let msgRespDeliveryMs = null;
  if (isStreamedMsg) {
    if (typeof msgJsonParseMs === "number" && streamIterMs !== null) {
      msgRespDeliveryMs = Number(Math.max(0, msgJsonParseMs - streamIterMs).toFixed(3));
    }
  } else if (typeof msgJsonParseMs === "number") {
    msgRespDeliveryMs = msgJsonParseMs;
  }

  // UI Actions
  const uiActionMs = deltaMs(m, "ui_action_start", "ui_action_complete") ?? 0;

  // TTS HTTP + decode timings (includes streamed /message/stream clauses in bm.tts + standalone /tts in bt.tts)
  const ttsClientTotalMs = deltaMs(m, "tts_request_start", "tts_audio_received");
  const ttsHeadersTtfbMs = deltaMs(m, "tts_request_start", "tts_response_start");
  const ttsBlobReadMs = deltaMs(m, "tts_response_start", "tts_audio_received");
  const backendTtsEpMs = Number(btSt.tts_endpoint_total || 0);
  const allTtsEntries = [...(Array.isArray(bm.tts) ? bm.tts : []), ...(Array.isArray(bt.tts) ? bt.tts : [])];
  const synthesizedTtsTotalMs =
    allTtsEntries.length > 0
      ? Number(allTtsEntries.reduce((acc, item) => acc + Number(item?.duration_ms || 0), 0).toFixed(3))
      : typeof btSt.tts_synthesis === "number" && btSt.tts_synthesis > 0
        ? Number(btSt.tts_synthesis)
        : typeof bmSt.tts_synthesis === "number" && bmSt.tts_synthesis > 0
          ? Number(bmSt.tts_synthesis)
          : null;
  const audioDeliveryMs =
    typeof ttsClientTotalMs === "number" && backendTtsEpMs > 0
      ? Number(Math.max(0, ttsClientTotalMs - backendTtsEpMs).toFixed(3))
      : typeof ttsBlobReadMs === "number"
        ? ttsBlobReadMs
        : null;

  const backendToFrontendMs =
    msgRespDeliveryMs !== null || typeof sttJsonParseMs === "number" || typeof ttsBlobReadMs === "number"
      ? Number(((sttJsonParseMs ?? 0) + (msgRespDeliveryMs ?? 0) + (ttsBlobReadMs ?? 0)).toFixed(3))
      : null;

  // LLM per-round breakdown (strictly inference, excluding tool execution)
  let llmRoundsBreakdown = [];
  if (Array.isArray(bm.llm_rounds_breakdown) && bm.llm_rounds_breakdown.length > 0) {
    llmRoundsBreakdown = bm.llm_rounds_breakdown.map((r) => ({
      round: String(r.round),
      duration_ms: Number(r.duration_ms || 0),
    }));
  } else if (Array.isArray(bm.llm_calls) && bm.llm_calls.length > 0) {
    const grouped = new Map();
    bm.llm_calls.forEach((call, idx) => {
      const rKey = call?.round !== undefined && call?.round !== null ? String(call.round) : String(idx + 1);
      grouped.set(rKey, Number(((grouped.get(rKey) || 0) + Number(call?.duration_ms || 0)).toFixed(3)));
    });
    llmRoundsBreakdown = Array.from(grouped.entries()).map(([round, duration_ms]) => ({ round, duration_ms }));
  }

  const llmTotalMs =
    (Array.isArray(bm.llm_calls) && bm.llm_calls.length > 0) || Number(bmSt.llm_processing || 0) > 0
      ? Number(bmSt.llm_processing || 0)
      : null;
  const posToolsMs =
    Number(bm.tool_call_count || 0) > 0
      ? Number(bmSt.tool_execution || 0)
      : Number(bmSt.cart_modification || 0) > 0
        ? Number(bmSt.cart_modification || 0)
        : null;

  // TTS grouped by Language / Provider
  const langLabelMap = { en: "English", kn: "Kannada", hi: "Hindi" };
  const engineLabelMap = { kokoro: "Kokoro", "google-cloud-tts": "Google", "macos-say": "macOS Say" };
  const ttsGroupsMap = new Map();
  for (const t of allTtsEntries) {
    const rawLang = String(t?.lang || "en").trim().toLowerCase();
    const rawEng = String(t?.engine || "unknown").trim().toLowerCase();
    const langLbl = langLabelMap[rawLang] || rawLang.toUpperCase();
    const engLbl = engineLabelMap[rawEng] || String(t?.engine || "unknown");
    const groupKey = `${langLbl} / ${engLbl}`;
    ttsGroupsMap.set(groupKey, Number(((ttsGroupsMap.get(groupKey) || 0) + Number(t?.duration_ms || 0)).toFixed(3)));
  }
  const ttsGroups = Array.from(ttsGroupsMap.entries()).map(([label, duration_ms]) => ({ label, duration_ms }));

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
    (typeof bmSt.tts_first_audio === "number" ? Number(bmSt.tts_first_audio) : null) ??
    (typeof btSt.tts_first_audio === "number" ? Number(btSt.tts_first_audio) : null);
  const within3sTarget =
    typeof timeToFirstAudibleMs === "number" ? timeToFirstAudibleMs <= 3000 : null;
  const hasAnyBackend = backendSttEpMs > 0 || backendMsgMs > 0 || backendTtsEpMs > 0;
  const totalBackendProcessingMs = hasAnyBackend
    ? Number((backendSttEpMs + backendMsgMs + backendTtsEpMs).toFixed(3))
    : null;

  const firstTtsMeta = allTtsEntries[0] || {};
  const ttsStageLabel = firstTtsMeta.lang === "kn" ? "TTS (Kannada / Google)" : "TTS synthesis";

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
      backend_to_frontend_delivery: backendToFrontendMs,
      backend_request_validation: Number(bmSt.request_validation || 0),
      backend_context_load: Number(bmSt.context_load || 0),
      llm_processing: llmTotalMs,
      tool_execution: posToolsMs,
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
      tts_synthesis: synthesizedTtsTotalMs,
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
    llm_rounds_breakdown: llmRoundsBreakdown,
    llm_calls: bm.llm_calls || [],
    tool_call_count: Number(bm.tool_call_count || 0),
    tool_calls: bm.tool_calls || [],
    token_usage: bm.token_usage || {},
    tts_details: allTtsEntries,
    tts_groups: ttsGroups,
    cashier: trace.cashier || _createCashierState(),
    aux_calls: trace.aux_calls,
    slowest_operation: slowestOp,
    marks: trace.marks,
    events: trace.events,
  };
}

function _formatMs(val) {
  return typeof val === "number" && Number.isFinite(val) ? `${Math.round(val)} ms` : "N/A";
}

function _extractUnderstanding(cashier) {
  const toolCalls = Array.isArray(cashier?.toolCalls) ? cashier.toolCalls : [];
  const clar = cashier?.clarification;
  const dec = cashier?.decision || {};

  let requestedEntity = null;
  let requestedCategory = cashier?.categoryId || cashier?.sectionId || dec.category_id || dec.section_id || null;
  const filterParts = [];

  for (const tc of toolCalls) {
    const args = tc?.args && typeof tc.args === "object" ? tc.args : {};
    if (!requestedEntity) {
      if (args.query) requestedEntity = String(args.query);
      else if (args.item_query) requestedEntity = String(args.item_query);
      else if (args.item_name) requestedEntity = String(args.item_name);
      else if (args.target_query) requestedEntity = String(args.target_query);
      else if (Array.isArray(args.items) && args.items.length > 0) {
        const names = args.items.map((it) => it?.query || it?.item_id).filter(Boolean);
        if (names.length > 0) requestedEntity = names.join(", ");
      }
    }
    if (!requestedCategory) {
      requestedCategory = args.section_id || args.category_id || args.category || args.section || null;
    }
    const filterKeys = [
      "dietary_filter",
      "spice_level",
      "serving_temperature",
      "availability_only",
      "max_price",
      "min_price",
      "exclude_ingredients",
    ];
    for (const fk of filterKeys) {
      if (args[fk] !== undefined && args[fk] !== null && args[fk] !== "") {
        const pair = `${fk}=${Array.isArray(args[fk]) ? args[fk].join(",") : args[fk]}`;
        if (!filterParts.includes(pair)) filterParts.push(pair);
      }
    }
    if (Array.isArray(args.items)) {
      for (const it of args.items) {
        if (!it || typeof it !== "object") continue;
        for (const fk of filterKeys) {
          if (it[fk] !== undefined && it[fk] !== null && it[fk] !== "") {
            const pair = `${fk}=${it[fk]}`;
            if (!filterParts.includes(pair)) filterParts.push(pair);
          }
        }
      }
    }
  }

  if (!requestedEntity) {
    requestedEntity = clar?.original_query || clar?.query || cashier?.item?.name || null;
  }

  const clarRequired = Boolean(
    clar?.active || dec?.has_clarification || dec?.decision_type === "clarify"
  );
  const clarReason = clarRequired
    ? clar?.purpose || clar?.display_mode || clar?.mode || clar?.question || null
    : null;

  return {
    intent: cashier?.intent || dec?.intent || null,
    requestedEntity,
    requestedCategory,
    filters: filterParts.length > 0 ? filterParts.join(", ") : null,
    clarRequired: cashier?.decision || clar || cashier?.intent ? (clarRequired ? "Yes" : "No") : "N/A",
    clarReason,
  };
}

function _buildPerformanceLines(summary) {
  const st = summary.stages_ms || {};
  const lines = [
    `[PRASADAM PERFORMANCE] Turn: ${summary.interaction_id}`,
    `Frontend → Backend: ${_formatMs(st.frontend_to_backend_overhead)}`,
    `STT: ${_formatMs(st.stt_only)}`,
  ];

  const rounds = summary.llm_rounds_breakdown || [];
  const roundsMap = new Map(rounds.map((r) => [String(r.round), r.duration_ms]));
  lines.push(`LLM Round 1: ${_formatMs(roundsMap.has("1") ? roundsMap.get("1") : null)}`);
  lines.push(`LLM Round 2: ${_formatMs(roundsMap.has("2") ? roundsMap.get("2") : null)}`);
  for (const r of rounds) {
    const key = String(r.round);
    if (key !== "1" && key !== "2") {
      const label = /^\d+$/.test(key) ? `LLM Round ${key}` : `LLM Round (${key})`;
      lines.push(`${label}: ${_formatMs(r.duration_ms)}`);
    }
  }
  lines.push(`LLM Total: ${_formatMs(st.llm_processing)}`);

  lines.push(`POS / Tools: ${_formatMs(st.tool_execution)}`);
  lines.push(`Backend Total: ${_formatMs(st.total_backend_processing)}`);

  const ttsGroups = summary.tts_groups || [];
  const ttsMap = new Map(ttsGroups.map((g) => [g.label, g.duration_ms]));
  lines.push(`TTS English / Kokoro: ${_formatMs(ttsMap.has("English / Kokoro") ? ttsMap.get("English / Kokoro") : null)}`);
  lines.push(`TTS Kannada / Google: ${_formatMs(ttsMap.has("Kannada / Google") ? ttsMap.get("Kannada / Google") : null)}`);
  for (const grp of ttsGroups) {
    if (grp.label !== "English / Kokoro" && grp.label !== "Kannada / Google") {
      lines.push(`TTS ${grp.label}: ${_formatMs(grp.duration_ms)}`);
    }
  }
  if (ttsGroups.length === 0 && typeof st.tts_synthesis === "number") {
    lines.push(`TTS: ${_formatMs(st.tts_synthesis)}`);
  }

  lines.push(`Backend → Frontend: ${_formatMs(st.backend_to_frontend_delivery)}`);
  lines.push(`Total → Audio Playback: ${_formatMs(st.total_time_to_audio_playback_start)}`);
  if (typeof st.time_to_complete_response === "number") {
    lines.push(`Total → Response Completion: ${_formatMs(st.time_to_complete_response)}`);
  }
  return lines;
}

export function formatSummaryTable(summary) {
  if (!summary) return "";
  return _buildPerformanceLines(summary).join("\n");
}

function _buildCashierSections(summary, reason) {
  const c = summary.cashier || _createCashierState();
  const st = summary.stages_ms || {};
  const inp = c.input || {};
  const dec = c.decision || {};
  const und = _extractUnderstanding(c);
  const ui = c.uiOutcome || {};
  const resp = c.response || {};
  const sttMeta = inp.sttMetadata;

  const sttConfParts = [];
  if (sttMeta && typeof sttMeta === "object") {
    if (typeof sttMeta.avg_logprob === "number") sttConfParts.push(`avg_logprob=${sttMeta.avg_logprob.toFixed(3)}`);
    if (typeof sttMeta.no_speech_prob === "number") sttConfParts.push(`no_speech_prob=${sttMeta.no_speech_prob.toFixed(3)}`);
    if (typeof sttMeta.uncertain === "boolean") sttConfParts.push(`uncertain=${sttMeta.uncertain}`);
  }

  const modalityStr =
    inp.modality ||
    (summary.modality && summary.modality !== "unknown"
      ? summary.modality.toLowerCase() === "voice"
        ? "Voice"
        : "Text"
      : "N/A");

  const sections = [];

  sections.push({
    title: "CUSTOMER INPUT",
    lines: [
      `- Modality: ${modalityStr}`,
      `- Transcript: ${inp.transcript ? JSON.stringify(inp.transcript) : "N/A"}`,
      `- Detected language: ${inp.detectedLanguage || "N/A"}`,
      `- STT confidence/uncertainty: ${sttConfParts.length > 0 ? sttConfParts.join(", ") : "N/A"}`,
    ],
  });

  const undLines = [
    `- Detected intent: ${und.intent || "N/A"}`,
    `- Requested entity: ${und.requestedEntity || "N/A"}`,
    `- Requested category: ${und.requestedCategory || "N/A"}`,
    `- Filters/constraints: ${und.filters || "N/A"}`,
    `- Clarification required: ${und.clarRequired}`,
  ];
  if (und.clarReason) {
    undLines.push(`- Clarification reason: ${und.clarReason}`);
  }
  sections.push({ title: "UNDERSTANDING", lines: undLines });

  const reqOpParts = [];
  if (dec.target_screen) reqOpParts.push(`screen=${dec.target_screen}`);
  if (dec.cart_outcome) {
    reqOpParts.push(`cart=${dec.cart_outcome.cart_count ?? 0} item(s) ₹${Math.round(Number(dec.cart_outcome.cart_total || 0))}`);
  }
  if (c.requestedActions.length > 0) reqOpParts.push(`actions=[${c.requestedActions.join(", ")}]`);

  sections.push({
    title: "DECISION",
    lines: [
      `- Decision type: ${dec.decision_type || "N/A"}`,
      `- Required operation: ${reqOpParts.length > 0 ? reqOpParts.join(", ") : "N/A"}`,
      `- Selected screen: ${dec.target_screen || c.screen || "N/A"}`,
      `- Reason/decision source: ${Array.isArray(dec.provenance) && dec.provenance.length > 0 ? dec.provenance.join(", ") : "N/A"}`,
    ],
  });

  const toolLines = [];
  if (Array.isArray(c.toolCalls) && c.toolCalls.length > 0) {
    c.toolCalls.forEach((tc, idx) => {
      const prefix = c.toolCalls.length > 1 ? `[#${idx + 1}] ` : "";
      toolLines.push(`- ${prefix}Tool called: ${tc.name || "unknown"}`);
      toolLines.push(`- ${prefix}Arguments: ${tc.args && Object.keys(tc.args).length > 0 ? JSON.stringify(tc.args) : "{}"}`);
      toolLines.push(`- ${prefix}Execution status: ${tc.status || (tc.ok === false ? "failed" : "success")}`);
      toolLines.push(`- ${prefix}Result summary: ${tc.summary || (tc.count !== undefined ? `${tc.count} item(s)` : "N/A")}`);
      toolLines.push(`- ${prefix}POS mutation: ${tc.pos_mutation ? "Yes" : "No"}`);
      toolLines.push(`- ${prefix}Operation identifier: ${tc.op_id || c.operationId || "N/A"}`);
    });
  } else {
    toolLines.push("- Tool called: None");
    toolLines.push("- Execution status: N/A");
    toolLines.push("- POS mutation: No");
  }
  sections.push({ title: "TOOL EXECUTION", lines: toolLines });

  const requestedActs = ui.requestedActions?.length > 0 ? ui.requestedActions : c.requestedActions;
  const targetDisplay = ui.targetDisplay || c.sectionId || c.categoryId || c.screen || dec.target_screen || null;
  let appliedText = ui.appliedStatus || "Pending";
  if (ui.reasons && ui.reasons.length > 0) {
    appliedText = `${appliedText} (${ui.reasons.join("; ")})`;
  }
  sections.push({
    title: "UI ACTION",
    lines: [
      `- Action: ${requestedActs && requestedActs.length > 0 ? requestedActs.join(", ") : "none"}`,
      `- Target screen/category: ${targetDisplay || "N/A"}`,
      `- Action applied by frontend: ${appliedText}`,
    ],
  });

  const ttsFirst = (summary.tts_details && summary.tts_details[0]) || {};
  const derivedTtsProvider = resp.ttsProvider || _normalizeProviderName(ttsFirst.engine);
  const derivedTtsLang = resp.ttsLanguage || _normalizeLanguageName(ttsFirst.lang);
  const ttsMetaStr =
    derivedTtsProvider || derivedTtsLang
      ? `${derivedTtsProvider || "N/A"} / ${derivedTtsLang || "N/A"}`
      : "N/A";
  const playbackStatus =
    resp.playbackStatus ||
    (reason === "voice_processing_error" || reason === "tts_exception" || reason === "audio_playback_error"
      ? "failed"
      : reason?.includes("cancelled") || reason?.includes("interrupted") || reason === "turn_aborted" || reason === "turn_superseded"
        ? "interrupted"
        : reason === "no_tts_message" || reason === "empty_tts_text" || reason?.includes("autoplay_blocked")
          ? "unavailable"
          : "completed");

  sections.push({
    title: "CASHIER RESPONSE",
    lines: [
      `- Final assistant response: ${resp.text ? JSON.stringify(resp.text) : "N/A"}`,
      `- TTS provider and language: ${ttsMetaStr}`,
      `- Playback status: ${playbackStatus}`,
    ],
  });

  if (c.error || reason === "voice_processing_error") {
    const err = c.error || {};
    sections.push({
      title: "FAILURE DETAILS",
      lines: [
        `- Turn status: Failed`,
        `- Frontend error: ${err.frontendError || "N/A"}`,
        `- HTTP status: ${err.httpStatus !== null && err.httpStatus !== undefined ? err.httpStatus : "N/A"}`,
        `- Backend error: ${err.backendError || "N/A"}`,
        `- Last successful stage: ${err.lastStage || (c.stages.length > 0 ? c.stages[c.stages.length - 1].stage : "N/A")}`,
        `- POS operation committed: ${err.posCommitted ? "Yes" : "No"}`,
        `- Dialogue memory persisted: ${err.dialogueMemoryPersisted ? "Yes" : "No"}`,
        `- Response delivered: ${err.responseDelivered ? "Yes" : "No"}`,
        `- Voice session recoverable: ${err.recoverable === null || err.recoverable === undefined ? "N/A" : err.recoverable ? "Yes" : "No"}`,
      ],
    });
  } else if (playbackStatus === "interrupted") {
    sections.push({
      title: "TURN STATUS",
      lines: [
        `- Status: Interrupted (${reason})`,
        `- Last completed stage: ${c.stages.length > 0 ? c.stages[c.stages.length - 1].stage : "N/A"}`,
        `- POS operation committed: ${c.posMutated ? "Yes" : "No"}`,
      ],
    });
  }

  const perfLines = _buildPerformanceLines(summary)
    .slice(1)
    .map((ln) => `- ${ln}`);
  sections.push({ title: "PERFORMANCE", lines: perfLines });

  return { modalityStr, sections, playbackStatus, dec, isFailed: Boolean(c.error || reason === "voice_processing_error") };
}

function _emitCashierTraceToConsole(summary, reason) {
  const { modalityStr, sections, dec, playbackStatus, isFailed } = _buildCashierSections(summary, reason);
  const tag = isFailed
    ? `FAILED (${summary.cashier?.error?.httpStatus || "error"})`
    : playbackStatus === "interrupted"
      ? `INTERRUPTED`
      : dec?.decision_type || summary.cashier?.intent || reason;
  const header = `[PRASADAM CASHIER] Turn: ${summary.interaction_id} (${modalityStr} • ${tag})`;

  if (typeof console.groupCollapsed === "function" && typeof console.groupEnd === "function") {
    console.groupCollapsed(header);
    for (const sec of sections) {
      console.log(`${sec.title}\n${sec.lines.join("\n")}`);
    }
    if (isPerfVerbose()) {
      console.log("[PERF_TRACE]", JSON.stringify(summary));
    }
    console.groupEnd();
  } else {
    const flat = [header, ...sections.map((sec) => `${sec.title}\n${sec.lines.join("\n")}`)].join("\n\n");
    console.log(flat);
    if (isPerfVerbose()) {
      console.log("[PERF_TRACE]", JSON.stringify(summary));
    }
  }
}

export function discardInteractionPerf(interactionId) {
  if (!interactionId) return false;
  return _activeTraces.delete(interactionId);
}

export function finalizeInteractionPerf(interactionId, reason = "completed") {
  if (!isPerfEnabled() || !interactionId) return null;
  const trace = _activeTraces.get(interactionId);
  if (!trace || trace.finalized) return null;
  if (reason !== "voice_processing_error" && !reason.includes("error") && !reason.includes("exception")) {
    recordCashierStage(interactionId, reason);
  }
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

  _emitCashierTraceToConsole(summary, reason);
  if (typeof summary.stages_ms?.total_time_to_audio_playback_start === "number" && summary.stages_ms.total_time_to_audio_playback_start > 3000) {
    const slow = summary.slowest_operation;
    console.warn(
      `[PERF_SLA_BREACH] interaction=${interactionId} first_audio_ms=${Math.round(summary.stages_ms.total_time_to_audio_playback_start)} target_ms=3000 slowest=${slow ? `${slow.stage}:${slow.operation}(${Math.round(slow.duration_ms)}ms)` : "unknown"}`
    );
  }
  _activeTraces.delete(interactionId);
  return summary;
}
