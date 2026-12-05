/**
 * Unified Adaptive Voice Activity Detection (VAD) for Prasadam Kiosk.
 * Language-agnostic acoustic boundary detection ported from Third Wave Coffee:
 * - Percentile noise-floor calibration
 * - Continuous rate-limited ambient adaptation
 * - Hysteresis thresholds, sustained speech confirmation, silence hangover
 */

import { getVolume, hasAnalyser } from "./audioAnalyser";
import { logVoiceEvent } from "./voiceLogger";
import { VOICE_CALIBRATION } from "./voiceCalibrationConfig";

let noiseFloor = VOICE_CALIBRATION.NOISE_FLOOR.defaultNoiseFloor;
let calibrating = false;
let calibrationEpoch = 0;
let vadAnimationFrame = null;
const rollingAmbientSamples = [];

export function getNoiseFloor() {
  return noiseFloor;
}

export function getNormalSpeechThreshold() {
  const { normalSpeechMargin, normalMinThreshold, normalMaxThreshold } =
    VOICE_CALIBRATION.THRESHOLDS;
  const base = noiseFloor + normalSpeechMargin;
  return Math.min(Math.max(base, normalMinThreshold), normalMaxThreshold);
}

export function getSpeechStopThreshold() {
  const startThreshold = getNormalSpeechThreshold();
  return Math.max(
    noiseFloor + VOICE_CALIBRATION.THRESHOLDS.speechStopMinMargin,
    startThreshold * VOICE_CALIBRATION.THRESHOLDS.speechStopScale
  );
}

export function getInterruptionThreshold(playbackLevel = 0) {
  const {
    interruptionSpeechMargin,
    interruptionMinThreshold,
    interruptionMaxThreshold,
    ttsActiveVolumeMultiplier,
    ttsActiveMinThreshold,
    playbackEchoFactor = 0.45,
  } = VOICE_CALIBRATION.THRESHOLDS;
  const adaptiveBase = Math.max(
    noiseFloor + interruptionSpeechMargin,
    noiseFloor * ttsActiveVolumeMultiplier,
    ttsActiveMinThreshold,
    Math.max(0, Number(playbackLevel) || 0) * playbackEchoFactor
  );
  return Math.min(Math.max(adaptiveBase, interruptionMinThreshold), interruptionMaxThreshold);
}

export async function calibrateNoiseFloor() {
  if (!hasAnalyser() || calibrating) return noiseFloor;

  calibrating = true;
  const epoch = ++calibrationEpoch;
  const samples = [];
  const targetMs = VOICE_CALIBRATION.NOISE_FLOOR.initialCalibrationMs;

  logVoiceEvent("CALIBRATION_STARTED", {
    targetMs,
    initialNoiseFloor: noiseFloor.toFixed(4),
  });

  const start = performance.now();
  while (
    epoch === calibrationEpoch &&
    hasAnalyser() &&
    performance.now() - start < targetMs
  ) {
    samples.push(getVolume());
    await new Promise((resolve) => requestAnimationFrame(resolve));
  }

  if (epoch === calibrationEpoch && samples.length > 0) {
    const sorted = [...samples].sort((a, b) => a - b);
    const percentileIdx = Math.floor(sorted.length * VOICE_CALIBRATION.NOISE_FLOOR.percentile);
    const baseline = sorted[percentileIdx] ?? VOICE_CALIBRATION.NOISE_FLOOR.defaultNoiseFloor;
    const prev = noiseFloor;

    noiseFloor = Math.min(
      Math.max(baseline, VOICE_CALIBRATION.NOISE_FLOOR.minNoiseFloor),
      VOICE_CALIBRATION.NOISE_FLOOR.maxNoiseFloor
    );

    rollingAmbientSamples.length = 0;
    rollingAmbientSamples.push(...sorted.slice(0, VOICE_CALIBRATION.NOISE_FLOOR.rollingWindowSize));

    logVoiceEvent("NOISE_FLOOR_UPDATED", {
      previous: prev.toFixed(4),
      newNoiseFloor: noiseFloor.toFixed(4),
      reason: "initial_calibration",
      sampleCount: samples.length,
    });
  }

  if (epoch === calibrationEpoch) {
    calibrating = false;
  }
  return noiseFloor;
}

export function adaptNoiseFloor(volume) {
  const currentSpeechThreshold = getNormalSpeechThreshold();
  if (volume >= currentSpeechThreshold) {
    return;
  }

  const cfg = VOICE_CALIBRATION.NOISE_FLOOR;
  rollingAmbientSamples.push(volume);
  if (rollingAmbientSamples.length > cfg.rollingWindowSize) {
    rollingAmbientSamples.shift();
  }

  const sorted = [...rollingAmbientSamples].sort((a, b) => a - b);
  const pIdx = Math.floor(sorted.length * cfg.percentile);
  const candidate = sorted[pIdx] ?? volume;

  const delta = Math.max(
    -cfg.maxStepChange,
    Math.min(cfg.maxStepChange, (candidate - noiseFloor) * cfg.adaptationRate)
  );
  const newFloor = Math.min(Math.max(noiseFloor + delta, cfg.minNoiseFloor), cfg.maxNoiseFloor);

  if (Math.abs(newFloor - noiseFloor) >= 0.006) {
    const prev = noiseFloor;
    noiseFloor = newFloor;
    logVoiceEvent("NOISE_FLOOR_UPDATED", {
      previous: prev.toFixed(4),
      newNoiseFloor: noiseFloor.toFixed(4),
      reason: "ambient_drift",
    });
  } else {
    noiseFloor = newFloor;
  }
}

export function startVoiceDetection({
  shouldDetect,
  isPlaybackActive,
  getPlaybackLevel,
  onSpeechDetected,
  onSustainedBargeIn,
  onSpeechResumed,
  onSilence,
  silenceDelay = VOICE_CALIBRATION.VAD.silenceDelayMs,
  isBargeIn = false,
} = {}) {
  stopVoiceDetection();

  const normalConfirmMs = VOICE_CALIBRATION.VAD.speechConfirmationMs;
  const bargeInOnsetMs = VOICE_CALIBRATION.VAD.bargeInOnsetMs ?? 200;
  const bargeInSustainedMs = VOICE_CALIBRATION.VAD.bargeInSustainedMs ?? 520;
  const hangoverMs = VOICE_CALIBRATION.VAD.hangoverToleranceMs ?? 140;

  let speechStartTime = null;
  let lastAboveStartPerf = null;
  let cumulativePlaybackSpeechMs = 0;
  let lastFramePerf = null;
  let sustainedBargeInFired = false;
  let hasSpoken = Boolean(isBargeIn);
  let silenceStartTime = null;
  let active = true;

  const check = () => {
    if (!active) return;

    if (shouldDetect && !shouldDetect()) {
      speechStartTime = null;
      lastAboveStartPerf = null;
      lastFramePerf = null;
      vadAnimationFrame = requestAnimationFrame(check);
      return;
    }

    const now = performance.now();
    const frameDt = lastFramePerf !== null ? Math.min(120, Math.max(0, now - lastFramePerf)) : 16;
    lastFramePerf = now;

    const playbackActive = Boolean(isPlaybackActive?.());
    const volume = getVolume();
    // Freeze ambient floor drift while assistant speakers are outputting audio
    if (!playbackActive) {
      adaptNoiseFloor(volume);
    }

    const speechStartThreshold = playbackActive
      ? getInterruptionThreshold(getPlaybackLevel?.() ?? 0)
      : getNormalSpeechThreshold();
    const speechStopThreshold = playbackActive
      ? Math.max(getSpeechStopThreshold(), speechStartThreshold * 0.65)
      : getSpeechStopThreshold();
    const requiredConfirmMs = playbackActive ? bargeInOnsetMs : normalConfirmMs;

    if (volume > speechStartThreshold) {
      lastAboveStartPerf = now;
      if (silenceStartTime !== null && hasSpoken) {
        silenceStartTime = null;
        onSpeechResumed?.();
      }
      if (speechStartTime === null) {
        speechStartTime = now;
      }
      if (playbackActive) {
        cumulativePlaybackSpeechMs += frameDt;
      }
      if (!hasSpoken && now - speechStartTime >= requiredConfirmMs) {
        hasSpoken = true;
        logVoiceEvent("VAD_SPEECH_CONFIRMED", {
          volume: volume.toFixed(4),
          threshold: speechStartThreshold.toFixed(4),
          noiseFloor: noiseFloor.toFixed(4),
          playbackActive,
        });
        onSpeechDetected?.({ playbackActive });
      }
      if (
        hasSpoken &&
        playbackActive &&
        !sustainedBargeInFired &&
        cumulativePlaybackSpeechMs >= bargeInSustainedMs
      ) {
        sustainedBargeInFired = true;
        logVoiceEvent("VAD_SUSTAINED_BARGE_IN", {
          cumulativePlaybackSpeechMs: Math.round(cumulativePlaybackSpeechMs),
          volume: volume.toFixed(4),
          threshold: speechStartThreshold.toFixed(4),
        });
        onSustainedBargeIn?.();
      }
    } else if (volume < speechStopThreshold) {
      // Allow tiny inter-syllable dips before resetting onset confirmation
      if (lastAboveStartPerf === null || now - lastAboveStartPerf > hangoverMs) {
        speechStartTime = null;
      }
      if (hasSpoken) {
        if (silenceStartTime === null) {
          silenceStartTime = now;
        } else if (now - silenceStartTime >= silenceDelay) {
          const vadEndpointPerf = now;
          const vadEndpointDelayMs = vadEndpointPerf - silenceStartTime;
          logVoiceEvent("VAD_SILENCE_ENDED_TURN", {
            silenceDelay,
            vadEndpointDelayMs: Math.round(vadEndpointDelayMs),
            volume: volume.toFixed(4),
            threshold: speechStopThreshold.toFixed(4),
            playbackActive,
          });
          active = false;
          vadAnimationFrame = null;
          onSilence?.({
            actualSpeechEndPerf: silenceStartTime,
            vadEndpointPerf,
            vadEndpointDelayMs,
            activePlaybackMs: Math.round(cumulativePlaybackSpeechMs),
          });
          return;
        }
      } else if (!playbackActive && cumulativePlaybackSpeechMs > 0) {
        cumulativePlaybackSpeechMs = Math.max(0, cumulativePlaybackSpeechMs - frameDt * 0.5);
      }
    } else {
      // Inside hysteresis band: prevent premature cutoff during softer resumed speech
      if (hasSpoken && silenceStartTime !== null) {
        silenceStartTime = null;
        onSpeechResumed?.();
      }
      if (playbackActive && hasSpoken) {
        cumulativePlaybackSpeechMs += frameDt * 0.5;
      }
    }

    vadAnimationFrame = requestAnimationFrame(check);
  };

  vadAnimationFrame = requestAnimationFrame(check);
}

export function stopVoiceDetection() {
  if (vadAnimationFrame !== null) {
    cancelAnimationFrame(vadAnimationFrame);
    vadAnimationFrame = null;
  }
}

export function resetVAD() {
  calibrationEpoch++;
  calibrating = false;
  stopVoiceDetection();
  rollingAmbientSamples.length = 0;
  noiseFloor = VOICE_CALIBRATION.NOISE_FLOOR.defaultNoiseFloor;
}
