/**
 * Unified Neural + Adaptive Acoustic Voice Activity Detection (VAD) for Prasadam Kiosk.
 *
 * Implements a strict multi-stage speech qualification state machine:
 *   LISTENING -> SPEECH_CANDIDATE -> SPEECH_CONFIRMED / SPEECH_REJECTED
 *   PLAYBACK  -> BARGE_IN_CANDIDATE -> BARGE_IN_CONFIRMED / BARGE_IN_REJECTED
 *
 * Separates raw acoustic activity from qualified customer speech using:
 * 1. Selectable neural VAD provider ("silero" default or "cobra" when AccessKey supplied)
 * 2. 85Hz high-pass rumble-removed foreground prominence over adaptive ambient noise floor
 * 3. Noise-floor calibration & adaptation freeze during candidates, active speech, spikes & TTS playback
 * 4. Separate stricter neural + energy gates during TTS playback (anti-echo) & LLM processing
 */

import { getVolume, hasAnalyser, applyHighPassForVad } from "./audioAnalyser";
import { subscribePcm16kFrames } from "./recorderService";
import { acquireVadProvider, getActiveVadProvider, releaseVadProvider } from "./vadProviders";
import { VOICE_CALIBRATION, getVoiceRuntimeConfig } from "./voiceCalibrationConfig";
import { logVoiceEvent, logRawAudioActivityThrottled } from "./voiceLogger";

let noiseFloor = VOICE_CALIBRATION.NOISE_FLOOR.defaultNoiseFloor;
let calibrating = false;
let calibrationEpoch = 0;
let calibrationSamples = null;
let vadAnimationFrame = null;
const rollingAmbientSamples = [];

// Live neural PCM accumulator shared across active detection session
let unsubscribePcmFeed = null;
let pcmAccumulator = new Float32Array(0);
let hpFilterState = { prevIn: 0, prevOut: 0 };
let latestNeuralProb = 0;
let latestHighBandRatio = 1.0;
let lastPcmFramePerf = 0;
let activeVadProvider = null;
let utteranceCounter = 0;

function createUtteranceId() {
  utteranceCounter += 1;
  return `utt_${utteranceCounter}_${Date.now().toString(36)}`;
}

/**
 * Evaluates a completed candidate utterance's acoustic & neural VAD evidence before Whisper STT.
 * Prevents short ambient bursts, distant babble, and non-speech fragments from hitting STT,
 * while preserving valid short customer commands ("Coffee", "Two idlis", "1").
 */
export function qualifySpeechUtterance(vadMeta, { durationMs = null, isBargeIn = false } = {}) {
  const cfg = VOICE_CALIBRATION.UTTERANCE_QUALIFICATION || {};
  const q = vadMeta?.qualificationMetrics || vadMeta || {};
  const utteranceId = q.utteranceId || vadMeta?.utteranceId || createUtteranceId();

  const activeSpeechDurationMs =
    typeof q.activeSpeechDurationMs === "number" ? q.activeSpeechDurationMs : null;
  const elapsedActiveSpanMs =
    typeof q.elapsedActiveSpanMs === "number" ? q.elapsedActiveSpanMs : 0;
  const effectiveSpeechMs =
    activeSpeechDurationMs !== null
      ? Math.max(activeSpeechDurationMs, elapsedActiveSpanMs)
      : elapsedActiveSpanMs;

  const activeSpeechFrames = typeof q.activeSpeechFrames === "number" ? q.activeSpeechFrames : 0;
  const totalFrames = typeof q.totalCandidateToEndFrames === "number" ? q.totalCandidateToEndFrames : 0;
  const continuityRatio = typeof q.continuityRatio === "number" ? q.continuityRatio : 1;
  const hadNeural = Boolean(q.hadNeuralProvider);
  const peakNeuralProb = typeof q.peakNeuralProb === "number" ? q.peakNeuralProb : null;
  const meanNeuralProb = typeof q.meanNeuralProb === "number" ? q.meanNeuralProb : null;
  const peakSnrRatio = typeof q.peakSnrRatio === "number" ? q.peakSnrRatio : null;
  const meanSnrRatio = typeof q.meanSnrRatio === "number" ? q.meanSnrRatio : null;

  const reasons = [];
  const minActiveMs = isBargeIn
    ? (cfg.bargeInMinActiveSpeechMs ?? 160)
    : (cfg.minActiveSpeechMs ?? 160);

  if (activeSpeechDurationMs !== null && effectiveSpeechMs < minActiveMs) {
    reasons.push("insufficient_active_speech_duration");
  }
  if (totalFrames >= 6 && activeSpeechFrames < (cfg.minQualifiedFrames ?? 3)) {
    reasons.push("insufficient_qualified_frames");
  }
  if (totalFrames >= 8 && continuityRatio < (cfg.minContinuityRatio ?? 0.25)) {
    reasons.push("low_speech_continuity");
  }

  if (hadNeural && peakNeuralProb !== null) {
    const reqPeakProb = isBargeIn
      ? (cfg.bargeInMinPeakNeuralProb ?? 0.72)
      : (cfg.minPeakNeuralProb ?? 0.54);
    if (peakNeuralProb < reqPeakProb) {
      reasons.push("low_peak_neural_probability");
    }
    if (meanNeuralProb !== null && meanNeuralProb < (cfg.minMeanNeuralProb ?? 0.38)) {
      reasons.push("low_mean_neural_probability");
    }
  }

  if (peakSnrRatio !== null && peakSnrRatio < (cfg.minPeakSnrRatio ?? 1.4)) {
    reasons.push("low_peak_snr_ratio");
  }
  if (meanSnrRatio !== null && meanSnrRatio < (cfg.minMeanSnrRatio ?? 1.15)) {
    reasons.push("low_mean_snr_ratio");
  }

  if (typeof durationMs === "number" && durationMs > 0) {
    if (durationMs < (cfg.minCaptureAudioMs ?? 100)) {
      reasons.push("captured_wav_too_short");
    }
    if (durationMs > (cfg.maxCaptureAudioMs ?? 14500)) {
      reasons.push("captured_wav_exceeds_max");
    }
  }

  return {
    qualified: reasons.length === 0,
    utteranceId,
    reasons,
    metrics: {
      activeSpeechDurationMs: Math.round(effectiveSpeechMs),
      activeSpeechFrames,
      totalFrames,
      continuityRatio,
      hadNeuralProvider: hadNeural,
      peakNeuralProb,
      meanNeuralProb,
      peakRms: q.peakRms ?? null,
      meanRms: q.meanRms ?? null,
      noiseFloor: q.noiseFloor ?? null,
      peakSnrRatio,
      meanSnrRatio,
      captureDurationMs: durationMs,
      isBargeIn: Boolean(isBargeIn),
    },
  };
}

export function computePreEmphasisHighBandRatio(samples) {
  if (!samples || samples.length < 2) return 1.0;
  let totalSq = 0;
  let diffSq = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i];
    totalSq += x * x;
    if (i > 0) {
      const d = x - 0.85 * samples[i - 1];
      diffSq += d * d;
    }
  }
  const totalRms = Math.sqrt(totalSq / samples.length);
  if (totalRms < 1e-6) return 0;
  const diffRms = Math.sqrt(diffSq / (samples.length - 1));
  return Math.min(2.0, diffRms / totalRms);
}

function attachPcmNeuralFeed() {
  if (unsubscribePcmFeed) return;
  const frameLen = VOICE_CALIBRATION.VAD_PROVIDER.frameSamples;
  unsubscribePcmFeed = subscribePcm16kFrames((chunk16k) => {
    if (!chunk16k || chunk16k.length === 0) return;
    lastPcmFramePerf = typeof performance !== "undefined" ? performance.now() : Date.now();
    const merged = new Float32Array(pcmAccumulator.length + chunk16k.length);
    merged.set(pcmAccumulator, 0);
    merged.set(chunk16k, pcmAccumulator.length);

    let offset = 0;
    while (offset + frameLen <= merged.length) {
      const rawFrame = merged.subarray(offset, offset + frameLen);
      const filteredFrame = applyHighPassForVad(
        rawFrame,
        16000,
        VOICE_CALIBRATION.PREPROCESSING.highPassCutoffHz,
        hpFilterState
      );
      latestHighBandRatio = computePreEmphasisHighBandRatio(filteredFrame);

      const provider = activeVadProvider || getActiveVadProvider();
      if (provider && typeof provider.processFrame === "function") {
        provider
          .processFrame(filteredFrame, { noiseFloor })
          .then((res) => {
            if (typeof res?.probability === "number") {
              latestNeuralProb = res.probability;
            }
          })
          .catch(() => { });
      }
      offset += frameLen;
    }
    pcmAccumulator = merged.slice(offset);
  });
}

function detachPcmNeuralFeed() {
  if (unsubscribePcmFeed) {
    try {
      unsubscribePcmFeed();
    } catch {
      // Ignore unsubscribe error
    }
    unsubscribePcmFeed = null;
  }
  pcmAccumulator = new Float32Array(0);
  hpFilterState = { prevIn: 0, prevOut: 0 };
  latestNeuralProb = 0;
  latestHighBandRatio = 1.0;
  lastPcmFramePerf = 0;
}

export async function ensureVadProviderReady(options = {}) {
  activeVadProvider = await acquireVadProvider(options);
  return activeVadProvider;
}

export function getVadProviderStatus() {
  const provider = activeVadProvider || getActiveVadProvider();
  const runtimeCfg = getVoiceRuntimeConfig();
  return {
    requestedProvider: runtimeCfg.vadProvider,
    activeProvider: provider?.name || "uninitialized",
    backend: provider?.backend || "none",
    fallbackReason: provider?.fallbackReason || null,
    accessKeyConfigured: runtimeCfg.accessKeyConfigured,
    noiseFloor: Number(noiseFloor.toFixed(4)),
    latestNeuralProb: Number(latestNeuralProb.toFixed(4)),
  };
}

function _applyNoiseFloorSamples(samples, reason = "initial_calibration") {
  if (!samples || samples.length === 0) return noiseFloor;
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
    reason,
    sampleCount: samples.length,
  });
  return noiseFloor;
}

function finalizeCalibrationBeforeSpeech(onsetWindowMs = VOICE_CALIBRATION.VAD.speechConfirmationMs) {
  if (!calibrating) return;
  calibrationEpoch++;
  calibrating = false;
  const recorded = calibrationSamples || [];
  calibrationSamples = null;
  // Drop frames captured during speech-onset confirmation so speech never contaminates noiseFloor
  const dropCount = Math.min(recorded.length, Math.max(4, Math.ceil(onsetWindowMs / 16)));
  const cleanPreSpeech = recorded.slice(0, recorded.length - dropCount);
  if (cleanPreSpeech.length >= 6) {
    _applyNoiseFloorSamples(cleanPreSpeech, "pre_speech_calibration");
  }
}

export function seedNoiseFloor(samples, reason = "initial_calibration") {
  return _applyNoiseFloorSamples(samples, reason);
}

export function getNoiseFloor() {
  return noiseFloor;
}

export function getNormalSpeechThreshold() {
  const { normalSpeechMargin, normalMinThreshold, normalMaxThreshold } =
    VOICE_CALIBRATION.THRESHOLDS;
  const { minSnrRatio, noisyRoomFloorCutoff = 0.018, noisyRoomMinSnrRatio = 2.0 } =
    VOICE_CALIBRATION.SPEECH_QUALIFICATION;
  const activeSnr = noiseFloor >= noisyRoomFloorCutoff ? noisyRoomMinSnrRatio : minSnrRatio;
  const base = Math.max(noiseFloor + normalSpeechMargin, noiseFloor * activeSnr);
  return Math.min(Math.max(base, normalMinThreshold), normalMaxThreshold);
}

export function getSoftSpeechThreshold() {
  const { softSpeechSnrRatio, noisyRoomFloorCutoff = 0.018 } =
    VOICE_CALIBRATION.SPEECH_QUALIFICATION;
  if (noiseFloor >= noisyRoomFloorCutoff) {
    return getNormalSpeechThreshold();
  }
  return Math.min(
    Math.max(noiseFloor * softSpeechSnrRatio, 0.026),
    getNormalSpeechThreshold()
  );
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
    playbackEchoFactor = 0.55,
  } = VOICE_CALIBRATION.THRESHOLDS;
  const { bargeInPlaybackEchoMultiplier = 1.45 } = VOICE_CALIBRATION.SPEECH_QUALIFICATION;
  const pbLevel = Math.max(0, Number(playbackLevel) || 0);
  const adaptiveBase = Math.max(
    noiseFloor + interruptionSpeechMargin,
    noiseFloor * ttsActiveVolumeMultiplier,
    ttsActiveMinThreshold,
    pbLevel * Math.max(playbackEchoFactor, pbLevel > 0 ? bargeInPlaybackEchoMultiplier * 0.48 : 0)
  );
  return Math.min(Math.max(adaptiveBase, interruptionMinThreshold), interruptionMaxThreshold);
}

export function getProcessingWatchThreshold() {
  const { processingWatchMargin, processingWatchMinThreshold, normalMaxThreshold } =
    VOICE_CALIBRATION.THRESHOLDS;
  const minRms = VOICE_CALIBRATION.SPEECH_QUALIFICATION.processingWatchMinRms ?? processingWatchMinThreshold;
  return Math.min(
    Math.max(noiseFloor + processingWatchMargin, minRms, processingWatchMinThreshold),
    normalMaxThreshold
  );
}

export async function calibrateNoiseFloor(customDurationMs = null) {
  if (!hasAnalyser() || calibrating) return noiseFloor;

  calibrating = true;
  const epoch = ++calibrationEpoch;
  const samples = [];
  calibrationSamples = samples;
  const targetMs =
    typeof customDurationMs === "number" && customDurationMs >= 0
      ? customDurationMs
      : VOICE_CALIBRATION.NOISE_FLOOR.initialCalibrationMs;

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

  if (epoch === calibrationEpoch) {
    calibrationSamples = null;
    if (samples.length > 0) {
      _applyNoiseFloorSamples(samples, "initial_calibration");
    }
    calibrating = false;
  }
  return noiseFloor;
}

export function adaptNoiseFloor(volume, { freeze = false, neuralProb = 0 } = {}) {
  if (freeze) {
    return;
  }

  const cfg = VOICE_CALIBRATION.NOISE_FLOOR;
  const qualCfg = VOICE_CALIBRATION.SPEECH_QUALIFICATION;
  const currentSpeechThreshold = getNormalSpeechThreshold();

  // Never allow clear foreground speech candidates or high-energy bursts (music/spikes) into noise floor.
  // Stationary ambient babble/room frames below foreground onset track smoothly without overshoot.
  if (
    neuralProb >= qualCfg.candidateProb &&
    volume >= Math.min(currentSpeechThreshold, noiseFloor * 1.4)
  ) {
    return;
  }
  const maxAmbientIngest = Math.min(
    currentSpeechThreshold,
    Math.max(noiseFloor * cfg.spikeRejectionMultiplier, 0.034)
  );
  if (volume >= maxAmbientIngest) {
    return;
  }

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

  if (Math.abs(newFloor - noiseFloor) >= 0.004) {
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

/**
 * Pure deterministic speech qualification state machine shared between
 * browser live capture (`startVoiceDetection`) and automated WAV benchmark suites.
 */
export function createVadSessionProcessor({
  silenceDelay = VOICE_CALIBRATION.VAD.silenceDelayMs,
  confirmMs,
  speechMargin,
  minThreshold,
  isBargeIn = false,
  onSpeechDetected,
  onSustainedBargeIn,
  onSpeechResumed,
  onSilence,
} = {}) {
  const normalConfirmMs = confirmMs ?? VOICE_CALIBRATION.VAD.speechConfirmationMs;
  const softConfirmMs = VOICE_CALIBRATION.VAD.softSpeechConfirmationMs ?? 220;
  const bargeInOnsetMs = VOICE_CALIBRATION.VAD.bargeInOnsetMs ?? 220;
  const bargeInSustainedMs = VOICE_CALIBRATION.VAD.bargeInSustainedMs ?? 520;
  const hangoverMs = VOICE_CALIBRATION.VAD.hangoverToleranceMs ?? 160;
  const qual = VOICE_CALIBRATION.SPEECH_QUALIFICATION;

  let qualState = isBargeIn ? "SPEECH_CONFIRMED" : "LISTENING"; // LISTENING | SPEECH_CANDIDATE | SPEECH_CONFIRMED | BARGE_IN_CANDIDATE | BARGE_IN_CONFIRMED
  let currentUtteranceId = createUtteranceId();
  let speechStartTime = null;
  let lastAboveStartPerf = null;
  let cumulativePlaybackSpeechMs = 0;
  let lastFramePerf = null;
  let sustainedBargeInFired = false;
  let hasSpoken = Boolean(isBargeIn);
  let silenceStartTime = null;
  let candidateStartPerf = null;
  let candidateMode = "normal"; // "normal" | "soft" | "barge_in"
  let maxCandidateProb = 0;
  let maxCandidateRms = 0;
  let activeSpeechFrames = 0;
  let totalCandidateToEndFrames = 0;
  let activeSpeechDurationMs = 0;
  let neuralProbSum = 0;
  let neuralProbCount = 0;
  let rmsSum = 0;
  let rmsCount = 0;
  let peakUtteranceRms = 0;
  let peakUtteranceProb = 0;
  let hadNeuralProvider = false;
  let lastNoiseFloorSeen = noiseFloor;
  let confirmedPerf = null;
  let lastProviderNameSeen = "acoustic_fallback";
  let ended = false;

  const resetUtteranceAccumulators = () => {
    currentUtteranceId = createUtteranceId();
    candidateStartPerf = null;
    maxCandidateProb = 0;
    maxCandidateRms = 0;
    activeSpeechFrames = 0;
    totalCandidateToEndFrames = 0;
    activeSpeechDurationMs = 0;
    neuralProbSum = 0;
    neuralProbCount = 0;
    rmsSum = 0;
    rmsCount = 0;
    peakUtteranceRms = 0;
    peakUtteranceProb = 0;
    hadNeuralProvider = false;
    lastNoiseFloorSeen = noiseFloor;
    confirmedPerf = null;
  };

  const getCustomBaseThreshold = () => {
    if (speechMargin === undefined && minThreshold === undefined) {
      return getNormalSpeechThreshold();
    }
    const margin = speechMargin ?? VOICE_CALIBRATION.THRESHOLDS.normalSpeechMargin;
    const minT = minThreshold ?? VOICE_CALIBRATION.THRESHOLDS.normalMinThreshold;
    return Math.min(
      Math.max(noiseFloor + margin, noiseFloor * qual.minSnrRatio, minT),
      VOICE_CALIBRATION.THRESHOLDS.normalMaxThreshold
    );
  };

  return {
    getState() {
      return qualState;
    },
    step({
      now,
      volume,
      playbackActive = false,
      playbackLevel = 0,
      neuralProb = null,
      highBandRatio = 1.0,
      providerName = "acoustic_fallback",
    }) {
      if (ended) return qualState;

      const frameDt = lastFramePerf !== null ? Math.min(120, Math.max(0, now - lastFramePerf)) : 16;
      lastFramePerf = now;

      const hasNeural = typeof neuralProb === "number" && Number.isFinite(neuralProb);
      const effectiveProb = hasNeural ? neuralProb : 1.0;

      const normalThreshold = getCustomBaseThreshold();
      const softThreshold =
        speechMargin === undefined && minThreshold === undefined
          ? getSoftSpeechThreshold()
          : normalThreshold;
      const speechStartThreshold = playbackActive
        ? getInterruptionThreshold(playbackLevel)
        : normalThreshold;
      const speechStopThreshold = playbackActive
        ? Math.max(getSpeechStopThreshold(), speechStartThreshold * 0.6)
        : getSpeechStopThreshold();

      const inActiveSpeechOrCandidate =
        hasSpoken ||
        qualState === "SPEECH_CANDIDATE" ||
        qualState === "BARGE_IN_CANDIDATE" ||
        qualState === "SPEECH_CONFIRMED" ||
        qualState === "BARGE_IN_CONFIRMED";

      // Strict noise-floor isolation: never adapt during playback, candidate speech, active speech, or spikes
      if (!playbackActive && !inActiveSpeechOrCandidate) {
        adaptNoiseFloor(volume, { freeze: false, neuralProb: hasNeural ? effectiveProb : 0 });
      }

      if (volume > noiseFloor * 1.15 || (hasNeural && effectiveProb >= qual.candidateProb)) {
        logRawAudioActivityThrottled(
          {
            rms: Number(volume.toFixed(4)),
            noiseFloor: Number(noiseFloor.toFixed(4)),
            neuralProb: hasNeural ? Number(effectiveProb.toFixed(3)) : null,
            provider: providerName,
            playbackActive,
            state: qualState,
          },
          VOICE_CALIBRATION.VAD.rawActivityLogThrottleMs
        );
      }

      // Compute candidate/confirm eligibility separately for playback vs listening
      let isCandidateFrame = false;
      let isConfirmEligibleFrame = false;
      let requiredConfirmMs = normalConfirmMs;

      if (playbackActive) {
        const probOkCand = hasNeural ? effectiveProb >= qual.bargeInCandidateProb : true;
        const probOkConf = hasNeural ? effectiveProb >= qual.bargeInConfirmProb : true;
        // Require foreground voice clearly above ambient threshold & dynamic playback echo envelope
        const foregroundOverEcho = volume > speechStartThreshold;
        isCandidateFrame = probOkCand && foregroundOverEcho;
        isConfirmEligibleFrame = probOkConf && foregroundOverEcho;
        requiredConfirmMs = bargeInOnsetMs;
      } else {
        const normalEnergyOk = volume > normalThreshold;
        const normalProbCand = hasNeural ? effectiveProb >= qual.candidateProb : true;
        const normalProbConf = hasNeural ? effectiveProb >= qual.confirmProb : true;

        // Soft near-field speech allowed when wideband consonant articulation present (quiet/moderate room)
        const quietEnoughForSoft = noiseFloor < (qual.noisyRoomFloorCutoff ?? 0.018);
        const softArticulationOk =
          highBandRatio >= qual.distantMuffledHighBandRatioMin || volume >= normalThreshold;
        const softEnergyOk = quietEnoughForSoft && volume >= softThreshold && softArticulationOk;
        const softProbOk = hasNeural ? effectiveProb >= qual.softSpeechConfirmProb : false;

        if (normalEnergyOk && normalProbConf) {
          isCandidateFrame = true;
          isConfirmEligibleFrame = true;
          requiredConfirmMs = normalConfirmMs;
          candidateMode = "normal";
        } else if (!hasSpoken && softEnergyOk && softProbOk) {
          isCandidateFrame = true;
          isConfirmEligibleFrame = true;
          requiredConfirmMs = softConfirmMs;
          candidateMode = "soft";
        } else if (normalEnergyOk && normalProbCand) {
          isCandidateFrame = true;
          isConfirmEligibleFrame = false;
          requiredConfirmMs = normalConfirmMs;
          candidateMode = "normal";
        }
      }

      // Evaluate speech continuation / hysteresis when already speaking
      const neuralHoldsContinuation =
        !hasNeural ||
        effectiveProb >= (playbackActive ? qual.bargeInCandidateProb : qual.continuationProb);
      const isContinuingSpeech =
        hasSpoken && volume >= speechStopThreshold && neuralHoldsContinuation;

      if (isCandidateFrame || isContinuingSpeech) {
        lastAboveStartPerf = now;
        if (silenceStartTime !== null && hasSpoken) {
          silenceStartTime = null;
          onSpeechResumed?.();
        }

        if (!hasSpoken && candidateStartPerf === null && isCandidateFrame) {
          resetUtteranceAccumulators();
          candidateStartPerf = now;
          speechStartTime = now;
          maxCandidateProb = hasNeural ? effectiveProb : 0;
          maxCandidateRms = volume;
          qualState = playbackActive ? "BARGE_IN_CANDIDATE" : "SPEECH_CANDIDATE";
          logVoiceEvent("SPEECH_QUALIFICATION_STARTED", {
            utteranceId: currentUtteranceId,
            rms: Number(volume.toFixed(4)),
            threshold: Number(speechStartThreshold.toFixed(4)),
            noiseFloor: Number(noiseFloor.toFixed(4)),
            snrRatio: Number((volume / Math.max(noiseFloor, 0.008)).toFixed(3)),
            neuralProb: hasNeural ? Number(effectiveProb.toFixed(3)) : null,
            mode: playbackActive ? "barge_in" : candidateMode,
            provider: providerName,
          });
          logVoiceEvent(playbackActive ? "BARGE_IN_CANDIDATE" : "SPEECH_CANDIDATE", {
            utteranceId: currentUtteranceId,
            rms: volume.toFixed(4),
            threshold: speechStartThreshold.toFixed(4),
            noiseFloor: noiseFloor.toFixed(4),
            neuralProb: hasNeural ? effectiveProb.toFixed(3) : null,
            mode: playbackActive ? "barge_in" : candidateMode,
            provider: providerName,
          });
        } else if (!hasSpoken && candidateStartPerf !== null) {
          maxCandidateProb = Math.max(maxCandidateProb, hasNeural ? effectiveProb : 0);
          maxCandidateRms = Math.max(maxCandidateRms, volume);
        }

        if (candidateStartPerf !== null || hasSpoken) {
          totalCandidateToEndFrames += 1;
          activeSpeechFrames += 1;
          activeSpeechDurationMs += frameDt;
          rmsSum += volume;
          rmsCount += 1;
          peakUtteranceRms = Math.max(peakUtteranceRms, volume);
          lastNoiseFloorSeen = noiseFloor;
          lastProviderNameSeen = providerName;
          if (hasNeural) {
            hadNeuralProvider = true;
            peakUtteranceProb = Math.max(peakUtteranceProb, effectiveProb);
            neuralProbSum += effectiveProb;
            neuralProbCount += 1;
          }
        }

        if (playbackActive && (isCandidateFrame || isContinuingSpeech)) {
          cumulativePlaybackSpeechMs += frameDt;
        }

        if (
          !hasSpoken &&
          speechStartTime !== null &&
          isConfirmEligibleFrame &&
          now - speechStartTime >= requiredConfirmMs
        ) {
          hasSpoken = true;
          confirmedPerf = now;
          qualState = playbackActive ? "BARGE_IN_CONFIRMED" : "SPEECH_CONFIRMED";
          if (!playbackActive) {
            finalizeCalibrationBeforeSpeech(requiredConfirmMs);
          }
          logVoiceEvent(playbackActive ? "BARGE_IN_CONFIRMED" : "SPEECH_CONFIRMED", {
            utteranceId: currentUtteranceId,
            volume: volume.toFixed(4),
            threshold: speechStartThreshold.toFixed(4),
            noiseFloor: noiseFloor.toFixed(4),
            neuralProb: hasNeural ? effectiveProb.toFixed(3) : null,
            confirmLatencyMs: Math.round(now - speechStartTime),
            softSpeechMode: candidateMode === "soft",
            playbackActive,
            provider: providerName,
          });
          logVoiceEvent("SPEECH_DETECTED", {
            utteranceId: currentUtteranceId,
            rms: volume.toFixed(4),
            threshold: speechStartThreshold.toFixed(4),
            noiseFloor: noiseFloor.toFixed(4),
            neuralProb: hasNeural ? effectiveProb.toFixed(3) : null,
            playbackActive,
            provider: providerName,
          });
          // Backward compatibility alias for existing diagnostic consumers
          logVoiceEvent("VAD_SPEECH_CONFIRMED", {
            utteranceId: currentUtteranceId,
            volume: volume.toFixed(4),
            threshold: speechStartThreshold.toFixed(4),
            noiseFloor: noiseFloor.toFixed(4),
            playbackActive,
          });
          onSpeechDetected?.({
            utteranceId: currentUtteranceId,
            playbackActive,
            neuralProb: hasNeural ? effectiveProb : null,
            provider: providerName,
            softSpeechMode: candidateMode === "soft",
          });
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
      } else {
        // Below candidate/continuation gates
        if (!hasSpoken && candidateStartPerf !== null) {
          totalCandidateToEndFrames += 1;
          if (lastAboveStartPerf === null || now - lastAboveStartPerf > hangoverMs) {
            const droppedMs = Math.round(now - candidateStartPerf);
            const dropReason =
              hasNeural && effectiveProb < (playbackActive ? qual.bargeInConfirmProb : qual.softSpeechConfirmProb)
                ? "insufficient_neural_confidence"
                : "insufficient_duration_or_energy";
            logVoiceEvent(playbackActive ? "BARGE_IN_REJECTED" : "SPEECH_REJECTED", {
              utteranceId: currentUtteranceId,
              reason: dropReason,
              durationMs: droppedMs,
              maxNeuralProb: maxCandidateProb.toFixed(3),
              maxRms: maxCandidateRms.toFixed(4),
              noiseFloor: noiseFloor.toFixed(4),
              provider: providerName,
            });
            logVoiceEvent("SPEECH_QUALIFICATION_REJECTED", {
              utteranceId: currentUtteranceId,
              stage: "vad_candidate",
              reasons: [dropReason],
              activeSpeechDurationMs: Math.round(activeSpeechDurationMs),
              activeSpeechFrames,
              maxNeuralProb: Number(maxCandidateProb.toFixed(3)),
              peakSnrRatio: Number((maxCandidateRms / Math.max(noiseFloor, 0.008)).toFixed(3)),
              noiseFloor: Number(noiseFloor.toFixed(4)),
              provider: providerName,
            });
            resetUtteranceAccumulators();
            speechStartTime = null;
            qualState = "LISTENING";
          }
        } else if (!hasSpoken) {
          if (lastAboveStartPerf === null || now - lastAboveStartPerf > hangoverMs) {
            speechStartTime = null;
          }
          if (!playbackActive && cumulativePlaybackSpeechMs > 0) {
            cumulativePlaybackSpeechMs = Math.max(0, cumulativePlaybackSpeechMs - frameDt * 0.5);
          }
        }

        if (hasSpoken) {
          totalCandidateToEndFrames += 1;
          if (silenceStartTime === null) {
            silenceStartTime = now;
          } else if (now - silenceStartTime >= silenceDelay) {
            const vadEndpointPerf = now;
            const vadEndpointDelayMs = vadEndpointPerf - silenceStartTime;
            const elapsedActiveSpanMs =
              lastAboveStartPerf !== null && candidateStartPerf !== null
                ? Math.max(0, lastAboveStartPerf - candidateStartPerf)
                : 0;
            const qualificationMetrics = {
              utteranceId: currentUtteranceId,
              candidateStartPerf,
              confirmedPerf,
              elapsedActiveSpanMs: Math.round(elapsedActiveSpanMs),
              activeSpeechDurationMs: Math.round(activeSpeechDurationMs),
              activeSpeechFrames,
              totalCandidateToEndFrames,
              continuityRatio: Number(
                (activeSpeechFrames / Math.max(1, totalCandidateToEndFrames)).toFixed(3)
              ),
              hadNeuralProvider,
              providerName: lastProviderNameSeen,
              peakNeuralProb: hadNeuralProvider ? Number(peakUtteranceProb.toFixed(3)) : null,
              meanNeuralProb:
                neuralProbCount > 0 ? Number((neuralProbSum / neuralProbCount).toFixed(3)) : null,
              peakRms: Number(peakUtteranceRms.toFixed(4)),
              meanRms: rmsCount > 0 ? Number((rmsSum / rmsCount).toFixed(4)) : 0,
              noiseFloor: Number(lastNoiseFloorSeen.toFixed(4)),
              peakSnrRatio: Number(
                (peakUtteranceRms / Math.max(lastNoiseFloorSeen, 0.008)).toFixed(3)
              ),
              meanSnrRatio: Number(
                ((rmsCount > 0 ? rmsSum / rmsCount : 0) / Math.max(lastNoiseFloorSeen, 0.008)).toFixed(3)
              ),
              isBargeIn: Boolean(playbackActive || sustainedBargeInFired || qualState === "BARGE_IN_CONFIRMED"),
            };
            logVoiceEvent("VAD_SILENCE_ENDED_TURN", {
              utteranceId: currentUtteranceId,
              silenceDelay,
              vadEndpointDelayMs: Math.round(vadEndpointDelayMs),
              volume: volume.toFixed(4),
              threshold: speechStopThreshold.toFixed(4),
              playbackActive,
            });
            ended = true;
            qualState = "LISTENING";
            onSilence?.({
              utteranceId: currentUtteranceId,
              actualSpeechEndPerf: silenceStartTime,
              vadEndpointPerf,
              vadEndpointDelayMs,
              activePlaybackMs: Math.round(cumulativePlaybackSpeechMs),
              qualificationMetrics,
            });
          }
        }
      }

      return qualState;
    },
  };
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
  confirmMs,
  speechMargin,
  minThreshold,
  isBargeIn = false,
} = {}) {
  stopVoiceDetection();
  attachPcmNeuralFeed();

  // Reset neural VAD LSTM state so Turn 1 tail activation cannot carry into Turn 2
  const currentProvider = activeVadProvider || getActiveVadProvider();
  currentProvider?.reset?.();
  if (!currentProvider) {
    ensureVadProviderReady().catch(() => { });
  }

  logVoiceEvent("VAD_READY", {
    provider: currentProvider?.name || "pending_init",
    backend: currentProvider?.backend || "initializing",
    noiseFloor: Number(noiseFloor.toFixed(4)),
    silenceDelay,
    isBargeIn,
  });

  let active = true;
  const processor = createVadSessionProcessor({
    silenceDelay,
    confirmMs,
    speechMargin,
    minThreshold,
    isBargeIn,
    onSpeechDetected,
    onSustainedBargeIn,
    onSpeechResumed,
    onSilence: (meta) => {
      active = false;
      vadAnimationFrame = null;
      onSilence?.(meta);
    },
  });

  const check = () => {
    if (!active) return;

    if (shouldDetect && !shouldDetect()) {
      vadAnimationFrame = requestAnimationFrame(check);
      return;
    }

    const now = performance.now();
    const playbackActive = Boolean(isPlaybackActive?.());
    const volume = getVolume();
    const provider = activeVadProvider || getActiveVadProvider();
    const hasLivePcmNeural =
      provider &&
      provider.backend === "neural_wasm" &&
      now - lastPcmFramePerf <= 200;

    processor.step({
      now,
      volume,
      playbackActive,
      playbackLevel: getPlaybackLevel?.() ?? 0,
      neuralProb: hasLivePcmNeural ? latestNeuralProb : null,
      highBandRatio: hasLivePcmNeural ? latestHighBandRatio : 1.0,
      providerName: hasLivePcmNeural ? provider.name : "acoustic_fallback",
    });

    if (active) {
      vadAnimationFrame = requestAnimationFrame(check);
    }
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
  calibrationSamples = null;
  stopVoiceDetection();
  detachPcmNeuralFeed();
  rollingAmbientSamples.length = 0;
  noiseFloor = VOICE_CALIBRATION.NOISE_FLOOR.defaultNoiseFloor;
  const provider = activeVadProvider || getActiveVadProvider();
  provider?.reset?.();
}

export async function destroyVAD() {
  resetVAD();
  activeVadProvider = null;
  await releaseVadProvider();
}
