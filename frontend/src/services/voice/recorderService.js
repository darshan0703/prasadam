/**
 * Unified 16-bit PCM WAV Recorder with Rolling 400ms Pre-Roll Ring Buffer
 * for Prasadam Multilingual Voice Input.
 *
 * Adapted from Third Wave Coffee's calibrated recorderService.js:
 * - Language-agnostic PCM capture; zero Chrome Web Speech kn-IN/en-IN forcing.
 * - Rolling 400ms pre-roll circular buffer preserves opening syllables.
 * - Encodes mono 16-bit PCM Little-Endian WAV (resampled to 16 kHz when source differs
 *   or native AudioContext sample rate) for fast backend multilingual Whisper STT.
 */

import { setupAnalyser, getAudioContext, getAnalyserSource } from "./audioAnalyser";
import { VOICE_CALIBRATION } from "./voiceCalibrationConfig";
import { logVoiceEvent } from "./voiceLogger";

let preRollProcessor = null;
let preRollSilentGain = null;
let preRollContext = null;
let preRollSource = null;
let preRollChunks = [];
let preRollTotalSamples = 0;

let isPcmRecording = false;
let activePcmChunks = [];
let activeSampleRate = 44100;

let listening = false;
let currentOnComplete = null;
let currentOnError = null;
let stopResolvers = [];
let recordingTimer = null;
let recordingStartedPerf = null;
let firstSpeechPerf = null;

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

/**
 * Downsamples mono Float32 PCM from capture sampleRate (typically 48 kHz) to targetRate (16 kHz)
 * cleanly in-browser so backend Whisper STT bypasses FFmpeg subprocess conversion.
 */
export function downsampleFloat32(samples, fromRate, toRate = 16000) {
  if (!samples || !samples.length || !fromRate || !toRate || fromRate <= toRate) {
    return samples;
  }
  const ratio = fromRate / toRate;
  const outLength = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLength);
  // Fast anti-aliased box-averaging step for integer decimation (e.g. 48kHz -> 16kHz = 3:1)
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
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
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

export async function initPreRollBuffer() {
  const ctx = getAudioContext();
  const source = getAnalyserSource();
  if (!ctx || !source || ctx.state === "closed") return false;

  if (preRollProcessor && preRollContext === ctx && preRollSource === source) {
    return true;
  }

  teardownPreRoll();

  if (typeof ctx.createScriptProcessor !== "function") {
    return false;
  }

  activeSampleRate = ctx.sampleRate || 44100;
  const targetSamples = Math.round(
    activeSampleRate * (VOICE_CALIBRATION.RECORDER.preRollTargetMs / 1000)
  );

  const processor = ctx.createScriptProcessor(VOICE_CALIBRATION.RECORDER.bufferSize, 1, 1);
  preRollChunks = [];
  preRollTotalSamples = 0;

  processor.onaudioprocess = (event) => {
    const input = event.inputBuffer?.getChannelData?.(0);
    if (!input || input.length === 0) return;

    const chunk = new Float32Array(input);
    preRollChunks.push(chunk);
    preRollTotalSamples += chunk.length;

    while (
      preRollChunks.length > 0 &&
      preRollTotalSamples - preRollChunks[0].length >= targetSamples
    ) {
      const removed = preRollChunks.shift();
      preRollTotalSamples -= removed.length;
    }

    if (isPcmRecording) {
      activePcmChunks.push(chunk);
    }
  };

  const silentGain = ctx.createGain();
  silentGain.gain.value = 0;

  source.connect(processor);
  processor.connect(silentGain);
  silentGain.connect(ctx.destination);

  preRollProcessor = processor;
  preRollSilentGain = silentGain;
  preRollContext = ctx;
  preRollSource = source;

  return true;
}

export function teardownPreRoll() {
  if (preRollProcessor) {
    preRollProcessor.onaudioprocess = null;
    try {
      preRollProcessor.disconnect();
    } catch {
      // Ignore disconnect errors
    }
    preRollProcessor = null;
  }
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
  };
}

export async function startRecording({
  onComplete,
  onError,
  isBargeIn = false,
} = {}) {
  if (listening || isPcmRecording) {
    return;
  }

  currentOnComplete = onComplete || null;
  currentOnError = onError || null;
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
    if (preRollChunks.length > 0) {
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

    isPcmRecording = true;
    listening = true;

    logVoiceEvent("RECORDER_STARTED", {
      format: "audio/wav",
      sampleRate: activeSampleRate,
      isBargeIn,
    });

    if (recordingTimer) {
      clearTimeout(recordingTimer);
    }
    recordingTimer = setTimeout(() => {
      if (isPcmRecording) {
        stopRecording("initial_silence_timeout");
      }
    }, VOICE_CALIBRATION.RECORDER.initialSilenceTimeoutMs);
  } catch (error) {
    listening = false;
    isPcmRecording = false;
    currentOnError?.(error);
    throw error;
  }
}

export function notifySpeechStarted() {
  if (!isPcmRecording) return;

  if (firstSpeechPerf === null && typeof performance !== "undefined") {
    firstSpeechPerf = performance.now();
  }

  if (recordingTimer) {
    clearTimeout(recordingTimer);
    recordingTimer = null;
  }

  logVoiceEvent("RECORDER_SPEECH_BEGAN", {
    maxDurationMs: VOICE_CALIBRATION.RECORDER.maxSpeechDurationMs,
  });

  recordingTimer = setTimeout(() => {
    if (isPcmRecording) {
      stopRecording("max_speech_duration_timeout");
    }
  }, VOICE_CALIBRATION.RECORDER.maxSpeechDurationMs);
}

export function stopRecording(reason = "manual_stop") {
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
    isPcmRecording = false;
    listening = false;

    let totalSamples = 0;
    for (const chunk of activePcmChunks) {
      totalSamples += chunk.length;
    }

    let result;
    if (totalSamples === 0) {
      result = {
        blob: null,
        mimeType: "",
        reason,
        durationMs: 0,
      };
      logVoiceEvent("CUSTOMER_UTTERANCE_CAPTURED", {
        bytes: 0,
        durationMs: 0,
        reason,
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
  if (recordingTimer) {
    clearTimeout(recordingTimer);
    recordingTimer = null;
  }

  isPcmRecording = false;
  listening = false;
  activePcmChunks = [];
  currentOnComplete = null;
  currentOnError = null;
  stopResolvers = [];
  recordingStartedPerf = null;
  firstSpeechPerf = null;
}
