/**
 * Centralized Voice Activity Detection & PCM Capture Configuration
 * for Prasadam Unified Multilingual Voice Pipeline.
 * Derived directly from Third Wave Coffee Kiosk's calibrated production thresholds.
 */

export const VOICE_CALIBRATION = {
  NOISE_FLOOR: {
    initialCalibrationMs: 1200,
    defaultNoiseFloor: 0.015,
    minNoiseFloor: 0.008,
    maxNoiseFloor: 0.090,
    percentile: 0.30,
    rollingWindowSize: 60,
    adaptationRate: 0.025,
    maxStepChange: 0.004,
  },
  THRESHOLDS: {
    normalSpeechMargin: 0.022,
    normalMinThreshold: 0.025,
    normalMaxThreshold: 0.120,
    speechStopMinMargin: 0.012,
    speechStopScale: 0.65,
    interruptionSpeechMargin: 0.026,
    interruptionMinThreshold: 0.038,
    interruptionMaxThreshold: 0.190,
    ttsActiveVolumeMultiplier: 1.25,
    ttsActiveMinThreshold: 0.038,
    playbackEchoFactor: 0.45,
  },
  VAD: {
    speechConfirmationMs: 160,
    bargeInOnsetMs: 200,
    bargeInSustainedMs: 520,
    silenceDelayMs: 650,
    continuationSilenceDelayMs: 900,
    hangoverToleranceMs: 140,
    cooldownMs: 300,
  },
  RECORDER: {
    initialSilenceTimeoutMs: 10000,
    maxSpeechDurationMs: 14000,
    preRollTargetMs: 450,
    bufferSize: 2048,
    minAudioBytes: 44, // WAV RIFF header size (0 audio samples)
  },
};
