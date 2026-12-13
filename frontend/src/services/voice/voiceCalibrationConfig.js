/**
 * Centralized Voice Activity Detection, Preprocessing & PCM Capture Configuration
 * for Prasadam Unified Multilingual Voice Pipeline.
 *
 * Single source of truth for:
 * - Selectable neural VAD provider ("silero" | "cobra") & local asset paths
 * - WebRTC audio preprocessing & VAD high-pass filtering
 * - Ambient noise floor estimation & calibration freeze rules
 * - Multi-stage speech qualification & barge-in state machine thresholds
 * - AudioWorklet / WAV capture parameters
 */

const VALID_PROVIDERS = new Set(["silero", "cobra"]);

function readEnvString(key) {
  try {
    if (typeof import.meta !== "undefined" && import.meta.env && import.meta.env[key]) {
      return String(import.meta.env[key]).trim();
    }
  } catch {
    // Ignore restricted env reads
  }
  return "";
}

function readWindowOverrides() {
  if (typeof window === "undefined") return {};
  const cfg = window.__PRASADAM_VOICE_CONFIG__;
  return cfg && typeof cfg === "object" ? cfg : {};
}

export const VOICE_CALIBRATION = {
  VAD_PROVIDER: {
    defaultProvider: "silero",
    availableProviders: ["silero", "cobra"],
    modelAssetPath: "/vad/silero_vad_v5.onnx",
    wasmBasePath: "/vad/",
    workletModulePath: "/vad/pcm-capture-processor.js",
    frameSamples: 512, // 32ms @ 16kHz (required by both Silero v5 & Picovoice Cobra)
    targetSampleRate: 16000,
    fallbackToSileroOnError: true,
    requireExplicitAccessKeyForCobra: true,
  },
  PREPROCESSING: {
    micConstraints: Object.freeze({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    }),
    highPassEnabled: true,
    highPassCutoffHz: 85,
    highPassQ: 0.707,
    applyHighPassToRecorder: false, // Keep browser-APM capture unattenuated for Whisper STT
    enableWorkletCapture: true,
    workletChunkSize: 256,
  },
  NOISE_FLOOR: {
    initialCalibrationMs: 1200,
    defaultNoiseFloor: 0.015,
    minNoiseFloor: 0.008,
    maxNoiseFloor: 0.09,
    percentile: 0.45,
    rollingWindowSize: 55,
    adaptationRate: 0.035,
    maxStepChange: 0.005,
    spikeRejectionMultiplier: 2.1, // Ignore sudden transient spikes from noise floor
    freezeDuringCandidate: true,
    freezeDuringSpeech: true,
    freezeDuringPlayback: true,
  },
  SPEECH_QUALIFICATION: {
    // Neural VAD probability gates
    candidateProb: 0.40,
    confirmProb: 0.54,
    softSpeechConfirmProb: 0.44,
    continuationProb: 0.30,
    // Near-field vs distant/babble foreground prominence gates
    minSnrRatio: 1.5, // Foreground RMS >= max(noiseFloor + margin, noiseFloor * minSnrRatio)
    noisyRoomFloorCutoff: 0.018, // When ambient bed >= 0.018 (busy cafe/babble), require higher peak-to-floor contrast
    noisyRoomMinSnrRatio: 2.35,
    softSpeechSnrRatio: 1.45,
    distantMuffledHighBandRatioMin: 0.06, // Mild guard against heavily muffled far-field noise when borderline
    // Playback barge-in gates (stricter than normal turn listening)
    bargeInCandidateProb: 0.62,
    bargeInConfirmProb: 0.74,
    bargeInPlaybackEchoMultiplier: 1.45,
    // Processing speech-watch gates (during LLM thinking)
    processingWatchConfirmProb: 0.68,
    processingWatchMinRms: 0.032,
    processingWatchConfirmMs: 360,
    // Post-TTS acoustic echo guard
    postTtsCooldownMs: 220,
    minValidUtteranceMs: 220,
  },
  THRESHOLDS: {
    normalSpeechMargin: 0.020,
    normalMinThreshold: 0.024,
    normalMaxThreshold: 0.12,
    speechStopMinMargin: 0.012,
    speechStopScale: 0.65,
    interruptionSpeechMargin: 0.032,
    interruptionMinThreshold: 0.052,
    interruptionMaxThreshold: 0.22,
    processingWatchMargin: 0.030,
    processingWatchMinThreshold: 0.042,
    ttsActiveVolumeMultiplier: 1.25,
    ttsActiveMinThreshold: 0.042,
    playbackEchoFactor: 0.55,
  },
  VAD: {
    speechConfirmationMs: 160,
    softSpeechConfirmationMs: 220,
    processingWatchConfirmMs: 360,
    bargeInOnsetMs: 200,
    bargeInSustainedMs: 520,
    silenceDelayMs: 650,
    continuationSilenceDelayMs: 900,
    hangoverToleranceMs: 160,
    cooldownMs: 300,
    rawActivityLogThrottleMs: 500,
  },
  RECORDER: {
    initialSilenceTimeoutMs: 10000,
    maxSpeechDurationMs: 14000,
    preRollTargetMs: 450,
    bufferSize: 2048,
    minAudioBytes: 44, // WAV RIFF header size (0 audio samples)
    minPayloadBytes: 3200, // 100ms @ 16kHz 16-bit mono minimum speech payload for STT
  },
  UTTERANCE_QUALIFICATION: {
    // Phase 2 pre-STT customer speech gate (preserves valid short 1-word commands like "Coffee" or "2")
    minActiveSpeechMs: 160,
    bargeInMinActiveSpeechMs: 160,
    minQualifiedFrames: 3,
    minContinuityRatio: 0.25,
    minPeakNeuralProb: 0.54,
    minMeanNeuralProb: 0.38,
    bargeInMinPeakNeuralProb: 0.72,
    minPeakSnrRatio: 1.4,
    minMeanSnrRatio: 1.15,
    minCaptureAudioMs: 100,
    maxCaptureAudioMs: 14500,
  },
  TRANSCRIPT_VALIDATION: {
    // Phase 3 pre-LLM validation gate (no word-count minimums, no menu keyword locks)
    minAvgLogprob: -1.15,
    hardRejectAvgLogprob: -1.65,
    maxNoSpeechProb: 0.65,
    hardMaxNoSpeechProb: 0.82,
    bargeInMaxNoSpeechProb: 0.55,
    uncertainLowLogprob: -0.95,
  },
};

export function getActiveVadProviderName(explicitProvider) {
  const overrides = readWindowOverrides();
  const requested = String(
    explicitProvider ||
      overrides.vadProvider ||
      readEnvString("VITE_VAD_PROVIDER") ||
      VOICE_CALIBRATION.VAD_PROVIDER.defaultProvider
  )
    .toLowerCase()
    .trim();
  return VALID_PROVIDERS.has(requested) ? requested : VOICE_CALIBRATION.VAD_PROVIDER.defaultProvider;
}

export function getPicovoiceAccessKey(explicitKey) {
  if (typeof explicitKey === "string" && explicitKey.trim()) {
    return explicitKey.trim();
  }
  const overrides = readWindowOverrides();
  if (typeof overrides.picovoiceAccessKey === "string" && overrides.picovoiceAccessKey.trim()) {
    return overrides.picovoiceAccessKey.trim();
  }
  return readEnvString("VITE_PICOVOICE_ACCESS_KEY");
}

export function getVoiceRuntimeConfig(overrides = {}) {
  const win = readWindowOverrides();
  const vadProvider = getActiveVadProviderName(overrides.vadProvider);
  const accessKeyConfigured = Boolean(getPicovoiceAccessKey(overrides.picovoiceAccessKey));
  return {
    vadProvider,
    accessKeyConfigured,
    modelAssetPath:
      overrides.modelAssetPath ||
      win.modelAssetPath ||
      VOICE_CALIBRATION.VAD_PROVIDER.modelAssetPath,
    wasmBasePath:
      overrides.wasmBasePath ||
      win.wasmBasePath ||
      VOICE_CALIBRATION.VAD_PROVIDER.wasmBasePath,
    workletModulePath:
      overrides.workletModulePath ||
      win.workletModulePath ||
      VOICE_CALIBRATION.VAD_PROVIDER.workletModulePath,
    highPassEnabled:
      overrides.highPassEnabled ??
      win.highPassEnabled ??
      VOICE_CALIBRATION.PREPROCESSING.highPassEnabled,
    highPassCutoffHz:
      overrides.highPassCutoffHz ??
      win.highPassCutoffHz ??
      VOICE_CALIBRATION.PREPROCESSING.highPassCutoffHz,
    fallbackToSileroOnError:
      overrides.fallbackToSileroOnError ??
      win.fallbackToSileroOnError ??
      VOICE_CALIBRATION.VAD_PROVIDER.fallbackToSileroOnError,
  };
}
