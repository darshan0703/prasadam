/**
 * Unified Web Audio Analyser Service for Prasadam Kiosk.
 * Adapted from Third Wave Coffee's audioAnalyser.js:
 * Manages shared AudioContext, AnalyserNode (fftSize=2048), and RMS energy measurement.
 */

import { getMicrophone } from "./microphoneService";
import { logVoiceEvent } from "./voiceLogger";

let audioContext = null;
let analyser = null;
let analyserSource = null;
let boundStream = null;
let hasLoggedFirstData = false;

export async function setupAnalyser() {
  const stream = await getMicrophone();

  if (typeof window === "undefined") {
    throw new Error("Web Audio API requires a browser window.");
  }

  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) {
    throw new Error("Web Audio API AudioContext is unavailable in this browser.");
  }

  if (!audioContext || audioContext.state === "closed") {
    audioContext = new AudioContextClass();
    analyser = null;
    analyserSource = null;
    boundStream = null;
  }

  if (audioContext.state === "suspended" && typeof audioContext.resume === "function") {
    try {
      await audioContext.resume();
    } catch (err) {
      console.warn("[PRASADAM_VOICE] AudioContext resume warning:", err);
    }
  }

  if (!analyser) {
    analyser = audioContext.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.8;
  }

  if (!analyserSource || boundStream !== stream) {
    if (analyserSource) {
      try {
        analyserSource.disconnect();
      } catch {
        // Ignore disconnect errors on stale source
      }
      analyserSource = null;
    }
    analyserSource = audioContext.createMediaStreamSource(stream);
    analyserSource.connect(analyser);
    boundStream = stream;
  }

  logVoiceEvent("AUDIO_CONTEXT_RUNNING", {
    state: audioContext.state,
    sampleRate: audioContext.sampleRate,
  });

  return analyser;
}

export function getAudioContext() {
  return audioContext;
}

export function getAnalyserSource() {
  return analyserSource;
}

export function hasAnalyser() {
  return Boolean(analyser && audioContext && audioContext.state !== "closed");
}

export function getVolume() {
  if (!analyser) return 0;

  if (audioContext && audioContext.state === "suspended" && typeof audioContext.resume === "function") {
    audioContext.resume().catch(() => {});
  }

  const size = analyser.fftSize || 2048;
  const data = new Uint8Array(size);
  analyser.getByteTimeDomainData(data);

  let mean = 0;
  for (let i = 0; i < data.length; i++) {
    mean += data[i];
  }
  mean /= data.length;

  let sum = 0;
  for (let i = 0; i < data.length; i++) {
    const normalized = (data[i] - mean) / 128;
    sum += normalized * normalized;
  }

  const rms = Math.sqrt(sum / data.length);

  if (!hasLoggedFirstData && rms > 0) {
    hasLoggedFirstData = true;
    logVoiceEvent("AUDIO_ANALYSER_RECEIVING_DATA", {
      initialVolume: rms.toFixed(4),
      contextState: audioContext?.state,
    });
  }

  return rms;
}

export async function cleanupAnalyser() {
  hasLoggedFirstData = false;
  boundStream = null;

  if (analyserSource) {
    try {
      analyserSource.disconnect();
    } catch {
      // Ignore disconnect errors
    }
    analyserSource = null;
  }

  analyser = null;

  if (audioContext) {
    try {
      if (audioContext.state !== "closed" && typeof audioContext.close === "function") {
        await audioContext.close();
      }
    } catch {
      // Ignore close errors
    }
    audioContext = null;
  }
}
