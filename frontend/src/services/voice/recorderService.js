/**
 * Unified 16-bit PCM WAV Recorder with AudioWorklet Off-Main-Thread Capture
 * & Rolling Pre-Roll Ring Buffer for Prasadam Multilingual Voice Input.
 *
 * Enhancements:
 * - Uses Web Audio AudioWorklet (`pcm-capture-processor.js`) when supported,
 *   cleanly falling back to ScriptProcessorNode in legacy/test environments.
 * - Publishes downsampled 16kHz PCM slices to subscribers (neural VAD) so capture
 *   and neural speech detection share one persistent microphone stream.
 * - Supports deferred playback capture + pre-roll flush so TTS echo reverb
 *   never bloats idle playback recordings or leaks across turns.
 */

import { setupAnalyser, getAudioContext, getAnalyserSource } from "./audioAnalyser";
import { VOICE_CALIBRATION, getVoiceRuntimeConfig } from "./voiceCalibrationConfig";
import { logVoiceEvent } from "./voiceLogger";

let preRollNode = null;
let preRollMode = "none"; // "worklet" | "script_processor" | "none"
let preRollSilentGain = null;
let preRollContext = null;
let preRollSource = null;
let preRollChunks = [];
let preRollTotalSamples = 0;

let isPcmRecording = false;
let deferredUntilSpeech = false;
let activePcmChunks = [];
let activeSampleRate = 44100;

let listening = false;
let currentOnComplete = null;
let currentOnError = null;
let stopResolvers = [];
let recordingTimer = null;
let partialTimer = null;
let partialIntervalTimer = null;
let currentOnPartialAudio = null;
let partialSeq = 0;
let currentPartialInitialDelayMs = 1200;
let currentPartialIntervalMs = 1000;
let recordingStartedPerf = null;
let firstSpeechPerf = null;

const pcm16kSubscribers = new Set();

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

export function downsampleFloat32(samples, fromRate, toRate = 16000) {
  if (!samples || !samples.length || !fromRate || !toRate || fromRate <= toRate) {
    return samples;
  }
  const ratio = fromRate / toRate;
  const outLength = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLength);
  if (Math.abs(ratio - Math.round(ratio)) < 1e-6) {
    const step = Math.round(ratio);
    for (let i = 0; i < outLength; i++) {
      const start = i * step;
      const end = Math.min(samples.length, start + step);
      let acc = 0;
      for (let j = start; j < end; j++) acc += samples[j];
      out[i] = acc / Math.max(1, end - start);
    }
    return out;
  }
  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    const s0 = samples[Math.min(idx, samples.length - 1)];
    const s1 = samples[Math.min(idx + 1, samples.length - 1)];
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

export function encodeWAV(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  return buffer;
}

export function subscribePcm16kFrames(callback) {
  if (typeof callback !== "function") return () => { };
  pcm16kSubscribers.add(callback);
  return () => {
    pcm16kSubscribers.delete(callback);
  };
}

function handleCapturedPcmChunk(inputSamples, targetPreRollSamples) {
  if (!inputSamples || inputSamples.length === 0) return;

  const chunk = new Float32Array(inputSamples);
  preRollChunks.push(chunk);
  preRollTotalSamples += chunk.length;

  while (
    preRollChunks.length > 0 &&
    preRollTotalSamples - preRollChunks[0].length >= targetPreRollSamples
  ) {
    const removed = preRollChunks.shift();
    preRollTotalSamples -= removed.length;
  }

  if (isPcmRecording && !deferredUntilSpeech) {
    activePcmChunks.push(chunk);
  }

  if (pcm16kSubscribers.size > 0) {
    const pcm16k =
      activeSampleRate > 16000
        ? downsampleFloat32(chunk, activeSampleRate, 16000)
        : chunk;
    for (const subscriber of pcm16kSubscribers) {
      try {
        subscriber(pcm16k);
      } catch {
        // Isolate subscriber errors from audio thread callbacks
      }
    }
  }
}

export function clearPreRollBuffer(reason = "manual_flush") {
  const flushedSamples = preRollTotalSamples;
  preRollChunks = [];
  preRollTotalSamples = 0;
  if (flushedSamples > 0) {
    logVoiceEvent("PRE_ROLL_BUFFER_FLUSHED", {
      samples: flushedSamples,
      durationMs: Math.round((flushedSamples / (activeSampleRate || 16000)) * 1000),
      reason,
    });
  }
}

export async function initPreRollBuffer() {
  const ctx = getAudioContext();
  const source = getAnalyserSource();
  if (!ctx || !source || ctx.state === "closed") return false;

  if (preRollNode && preRollContext === ctx && preRollSource === source) {
    return true;
  }

  teardownPreRoll();

  activeSampleRate = ctx.sampleRate || 44100;
  const targetSamples = Math.round(
    activeSampleRate * (VOICE_CALIBRATION.RECORDER.preRollTargetMs / 1000)
  );
  preRollChunks = [];
  preRollTotalSamples = 0;

  const runtimeCfg = getVoiceRuntimeConfig();
  const canTryWorklet =
    VOICE_CALIBRATION.PREPROCESSING.enableWorkletCapture &&
    ctx.audioWorklet &&
    typeof ctx.audioWorklet.addModule === "function" &&
    typeof AudioWorkletNode !== "undefined";

  if (canTryWorklet) {
    try {
      await ctx.audioWorklet.addModule(runtimeCfg.workletModulePath);
      const workletNode = new AudioWorkletNode(ctx, "prasadam-pcm-capture", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        channelCount: 1,
        processorOptions: {
          chunkSize: VOICE_CALIBRATION.PREPROCESSING.workletChunkSize,
        },
      });
      workletNode.port.onmessage = (event) => {
        if (event?.data?.type === "pcm" && event.data.samples) {
          handleCapturedPcmChunk(event.data.samples, targetSamples);
        }
      };

      const silentGain = ctx.createGain();
      silentGain.gain.value = 0;

      source.connect(workletNode);
      workletNode.connect(silentGain);
      silentGain.connect(ctx.destination);

      preRollNode = workletNode;
      preRollMode = "worklet";
      preRollSilentGain = silentGain;
      preRollContext = ctx;
      preRollSource = source;

      logVoiceEvent("CAPTURE_PIPELINE_INITIALIZED", {
        mode: "audio_worklet",
        sampleRate: activeSampleRate,
        chunkSize: VOICE_CALIBRATION.PREPROCESSING.workletChunkSize,
      });
      return true;
    } catch (workletErr) {
      logVoiceEvent("CAPTURE_WORKLET_FALLBACK", {
        reason: workletErr?.message || "worklet_init_failed",
        fallback: "script_processor",
      });
    }
  }

  if (typeof ctx.createScriptProcessor !== "function") {
    return false;
  }

  const processor = ctx.createScriptProcessor(VOICE_CALIBRATION.RECORDER.bufferSize, 1, 1);
  processor.onaudioprocess = (event) => {
    const input = event.inputBuffer?.getChannelData?.(0);
    handleCapturedPcmChunk(input, targetSamples);
  };

  const silentGain = ctx.createGain();
  silentGain.gain.value = 0;

  source.connect(processor);
  processor.connect(silentGain);
  silentGain.connect(ctx.destination);

  preRollNode = processor;
  preRollMode = "script_processor";
  preRollSilentGain = silentGain;
  preRollContext = ctx;
  preRollSource = source;

  logVoiceEvent("CAPTURE_PIPELINE_INITIALIZED", {
    mode: "script_processor",
    sampleRate: activeSampleRate,
    bufferSize: VOICE_CALIBRATION.RECORDER.bufferSize,
  });

  return true;
}

export function teardownPreRoll() {
  if (preRollNode) {
    if (preRollMode === "worklet" && preRollNode.port) {
      try {
        preRollNode.port.postMessage({ type: "stop" });
        preRollNode.port.onmessage = null;
      } catch {
        // Ignore worklet port shutdown errors
      }
    } else if ("onaudioprocess" in preRollNode) {
      preRollNode.onaudioprocess = null;
    }
    try {
      preRollNode.disconnect();
    } catch {
      // Ignore disconnect errors
    }
    preRollNode = null;
  }
  preRollMode = "none";
  if (preRollSilentGain) {
    try {
      preRollSilentGain.disconnect();
    } catch {
      // Ignore disconnect errors
    }
    preRollSilentGain = null;
  }
  preRollContext = null;
  preRollSource = null;
  preRollChunks = [];
  preRollTotalSamples = 0;
}

export function isRecording() {
  return listening || isPcmRecording;
}

export function getRecorderPerfSnapshot() {
  return {
    recordingStartedPerf,
    firstSpeechPerf,
    captureMode: preRollMode,
  };
}

function appendCurrentPreRollToActive(isBargeIn = false) {
  if (preRollChunks.length === 0) return;
  let prependedSamples = 0;
  for (const chunk of preRollChunks) {
    activePcmChunks.push(new Float32Array(chunk));
    prependedSamples += chunk.length;
  }
  if (isBargeIn && prependedSamples > 0) {
    logVoiceEvent("PRE_ROLL_BUFFER_PREPENDED", {
      samples: prependedSamples,
      durationMs: Math.round((prependedSamples / activeSampleRate) * 1000),
      sampleRate: activeSampleRate,
    });
  }
}

export async function startRecording({
  onComplete,
  onError,
  onPartialAudio = null,
  partialInitialDelayMs = 1200,
  partialIntervalMs = 1000,
  isBargeIn = false,
  deferCaptureUntilSpeech = false,
  enableSilenceTimeout = null,
} = {}) {
  if (listening || isPcmRecording) {
    return;
  }

  currentOnComplete = onComplete || null;
  currentOnError = onError || null;
  currentOnPartialAudio = typeof onPartialAudio === "function" ? onPartialAudio : null;
  currentPartialInitialDelayMs = Math.max(400, Number(partialInitialDelayMs) || 1200);
  currentPartialIntervalMs = Math.max(400, Number(partialIntervalMs) || 1000);
  partialSeq = 0;
  stopResolvers = [];
  recordingStartedPerf = typeof performance !== "undefined" ? performance.now() : null;
  firstSpeechPerf = null;

  try {
    await setupAnalyser();
    const initialized = await initPreRollBuffer();
    const ctx = getAudioContext();
    if (ctx) {
      activeSampleRate = ctx.sampleRate || 44100;
    }

    if (!initialized) {
      throw new Error("Web Audio PCM capture is unavailable in this browser.");
    }

    activePcmChunks = [];
    deferredUntilSpeech = Boolean(deferCaptureUntilSpeech);
    if (!deferredUntilSpeech) {
      appendCurrentPreRollToActive(isBargeIn);
    }

    isPcmRecording = true;
    listening = true;

    logVoiceEvent("RECORDING_STARTED", {
      format: "audio/wav",
      sampleRate: activeSampleRate,
      isBargeIn,
      deferredUntilSpeech,
      captureMode: preRollMode,
    });
    logVoiceEvent("RECORDER_STARTED", {
      format: "audio/wav",
      sampleRate: activeSampleRate,
      isBargeIn,
    });

    if (recordingTimer) {
      clearTimeout(recordingTimer);
    }
    const shouldArmSilenceTimeout =
      enableSilenceTimeout !== null ? Boolean(enableSilenceTimeout) : !deferredUntilSpeech;
    if (shouldArmSilenceTimeout) {
      recordingTimer = setTimeout(() => {
        if (isPcmRecording) {
          stopRecording("initial_silence_timeout");
        }
      }, VOICE_CALIBRATION.RECORDER.initialSilenceTimeoutMs);
    }
  } catch (error) {
    listening = false;
    isPcmRecording = false;
    deferredUntilSpeech = false;
    currentOnError?.(error);
    throw error;
  }
}

function clearPartialTimers({ clearCallback = false } = {}) {
  if (partialTimer) {
    clearTimeout(partialTimer);
    partialTimer = null;
  }
  if (partialIntervalTimer) {
    clearInterval(partialIntervalTimer);
    partialIntervalTimer = null;
  }
  if (clearCallback) {
    currentOnPartialAudio = null;
  }
}

export function notifySpeechStarted({ isBargeIn = false } = {}) {
  if (!isPcmRecording) return;

  if (deferredUntilSpeech) {
    deferredUntilSpeech = false;
    activePcmChunks = [];
    appendCurrentPreRollToActive(isBargeIn);
  }

  if (firstSpeechPerf === null && typeof performance !== "undefined") {
    firstSpeechPerf = performance.now();
  }

  if (recordingTimer) {
    clearTimeout(recordingTimer);
    recordingTimer = null;
  }

  logVoiceEvent("RECORDER_SPEECH_BEGAN", {
    maxDurationMs: VOICE_CALIBRATION.RECORDER.maxSpeechDurationMs,
    isBargeIn,
  });

  recordingTimer = setTimeout(() => {
    if (isPcmRecording) {
      stopRecording("max_speech_duration_timeout");
    }
  }, VOICE_CALIBRATION.RECORDER.maxSpeechDurationMs);

  clearPartialTimers();
  if (currentOnPartialAudio && !isBargeIn) {
    const emitPartialSnapshot = () => {
      if (!isPcmRecording || deferredUntilSpeech || !currentOnPartialAudio) return;
      let totalSamples = 0;
      for (const c of activePcmChunks) totalSamples += c.length;
      if (totalSamples < Math.round((activeSampleRate || 16000) * 0.6)) return;
      const flat = new Float32Array(totalSamples);
      let off = 0;
      for (const c of activePcmChunks) {
        flat.set(c, off);
        off += c.length;
      }
      const pcm16 = downsampleFloat32(flat, activeSampleRate, 16000);
      const wavBuf = encodeWAV(pcm16, 16000);
      const blob = new Blob([wavBuf], { type: "audio/wav" });
      const durationMs = Math.round((pcm16.length / 16000) * 1000);
      partialSeq += 1;
      try {
        currentOnPartialAudio({ blob, durationMs, sequence: partialSeq });
      } catch {
        // Isolate partial callback errors from capture
      }
    };
    partialTimer = setTimeout(() => {
      emitPartialSnapshot();
      partialIntervalTimer = setInterval(emitPartialSnapshot, currentPartialIntervalMs);
    }, currentPartialInitialDelayMs);
  }
}

export function stopRecording(reason = "manual_stop") {
  clearPartialTimers({ clearCallback: true });
  if (recordingTimer) {
    clearTimeout(recordingTimer);
    recordingTimer = null;
  }

  return new Promise((resolve) => {
    if (!listening && !isPcmRecording) {
      resolve({
        blob: null,
        mimeType: "",
        reason,
        durationMs: 0,
      });
      return;
    }

    stopResolvers.push(resolve);
    const wasDeferredOnly = deferredUntilSpeech;
    isPcmRecording = false;
    listening = false;
    deferredUntilSpeech = false;

    const skipEncoding =
      wasDeferredOnly ||
      reason === "playback_completed_rearm" ||
      reason === "stop_listening" ||
      reason === "tts_speaking" ||
      reason === "session_teardown" ||
      reason === "speak" ||
      reason === "mic_disconnected" ||
      reason === "speech_rejected";

    let totalSamples = 0;
    if (!skipEncoding) {
      for (const chunk of activePcmChunks) {
        totalSamples += chunk.length;
      }
    }

    let result;
    if (totalSamples === 0 || skipEncoding) {
      result = {
        blob: null,
        mimeType: "",
        reason,
        durationMs: 0,
      };
      logVoiceEvent("RECORDING_STOPPED", {
        bytes: 0,
        durationMs: 0,
        reason,
        discarded: skipEncoding,
      });
    } else {
      const flatSamples = new Float32Array(totalSamples);
      let offset = 0;
      for (const chunk of activePcmChunks) {
        flatSamples.set(chunk, offset);
        offset += chunk.length;
      }

      const targetRate = activeSampleRate > 16000 ? 16000 : activeSampleRate;
      const wavSamples =
        targetRate < activeSampleRate
          ? downsampleFloat32(flatSamples, activeSampleRate, targetRate)
          : flatSamples;
      const wavBuffer = encodeWAV(wavSamples, targetRate);
      const blob = new Blob([wavBuffer], { type: "audio/wav" });
      const durationMs = Math.round((totalSamples / activeSampleRate) * 1000);

      result = {
        blob,
        mimeType: "audio/wav",
        reason,
        durationMs,
      };

      logVoiceEvent("RECORDING_STOPPED", {
        bytes: blob.size,
        durationMs,
        sampleRate: targetRate,
        reason,
      });
      logVoiceEvent("CUSTOMER_UTTERANCE_CAPTURED", {
        bytes: blob.size,
        mimeType: "audio/wav",
        durationMs,
        sampleRate: targetRate,
        captureSampleRate: activeSampleRate,
        reason,
      });
    }

    activePcmChunks = [];
    const cb = currentOnComplete;
    currentOnComplete = null;
    currentOnError = null;
    cb?.(result);

    const resolvers = [...stopResolvers];
    stopResolvers = [];
    resolvers.forEach((r) => r(result));
  });
}

export function cleanupRecorder() {
  clearPartialTimers({ clearCallback: true });
  if (recordingTimer) {
    clearTimeout(recordingTimer);
    recordingTimer = null;
  }

  isPcmRecording = false;
  deferredUntilSpeech = false;
  listening = false;
  activePcmChunks = [];
  currentOnComplete = null;
  currentOnError = null;
  stopResolvers = [];
  recordingStartedPerf = null;
  firstSpeechPerf = null;
}
