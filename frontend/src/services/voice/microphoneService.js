/**
 * Unified Persistent Singleton Microphone Service for Prasadam Kiosk.
 * Adapted from Third Wave Coffee's microphoneService.js:
 * - One shared live MediaStream reused across all utterances and languages.
 * - Hardware acoustic echo cancellation, noise suppression, AGC, mono channel.
 */

import { logVoiceEvent } from "./voiceLogger";
import { VOICE_CALIBRATION } from "./voiceCalibrationConfig";

let mediaStream = null;
let pendingStreamPromise = null;
let micDisconnectedHandler = null;
let lastTrackDiagnostics = null;
const trackEndedCleanupFns = [];

export function setMicDisconnectedHandler(handler) {
  micDisconnectedHandler = typeof handler === "function" ? handler : null;
}

function clearTrackEndedListeners() {
  while (trackEndedCleanupFns.length > 0) {
    const cleanup = trackEndedCleanupFns.pop();
    try {
      cleanup();
    } catch {
      // Ignore cleanup errors
    }
  }
}

function attachTrackEndedListeners(stream) {
  clearTrackEndedListeners();
  if (!stream) return;
  const tracks =
    typeof stream.getAudioTracks === "function"
      ? stream.getAudioTracks()
      : stream.getTracks?.() || [];
  for (const track of tracks) {
    if (!track || typeof track.addEventListener !== "function") continue;
    const onEnded = () => {
      if (mediaStream !== stream) return;
      logVoiceEvent("MIC_TRACK_ENDED", {
        label: track.label || "Microphone",
      });
      // Release stale reference so next getMicrophone() re-acquires cleanly
      clearTrackEndedListeners();
      mediaStream = null;
      micDisconnectedHandler?.(
        new Error("Microphone was disconnected. Please reconnect it or tap Retry.")
      );
    };
    track.addEventListener("ended", onEnded);
    trackEndedCleanupFns.push(() => {
      track.removeEventListener?.("ended", onEnded);
    });
  }
}

export const MIC_AUDIO_CONSTRAINTS = VOICE_CALIBRATION.PREPROCESSING.micConstraints;

export function getMicTrackDiagnostics() {
  return lastTrackDiagnostics ? { ...lastTrackDiagnostics } : null;
}

function inspectAndLogTrackSettings(track) {
  const requested = { ...MIC_AUDIO_CONSTRAINTS.audio };
  let actual = {};
  let capabilities = {};
  try {
    actual = typeof track?.getSettings === "function" ? track.getSettings() || {} : {};
  } catch {
    actual = {};
  }
  try {
    capabilities = typeof track?.getCapabilities === "function" ? track.getCapabilities() || {} : {};
  } catch {
    capabilities = {};
  }

  const normalizedActual = {
    echoCancellation: actual.echoCancellation ?? null,
    noiseSuppression: actual.noiseSuppression ?? null,
    autoGainControl: actual.autoGainControl ?? null,
    channelCount: actual.channelCount ?? null,
    sampleRate: actual.sampleRate ?? null,
    sampleSize: actual.sampleSize ?? null,
  };

  const maxCapChannels =
    typeof capabilities?.channelCount?.max === "number" ? capabilities.channelCount.max : null;
  const multiChannelAvailable = Boolean(
    (typeof normalizedActual.channelCount === "number" && normalizedActual.channelCount > 1) ||
      (maxCapChannels !== null && maxCapChannels > 1)
  );
  // Standard WebRTC MediaStreamTrack exposes no DOA/AoA or microphone-array beamforming vector metadata.
  const spatialMetadataAvailable = false;

  lastTrackDiagnostics = {
    label: track?.label || "Microphone",
    requested,
    actual: normalizedActual,
    capabilitiesPresent: Object.keys(capabilities).length > 0,
    echoCancellationActive: normalizedActual.echoCancellation === true,
    noiseSuppressionActive: normalizedActual.noiseSuppression === true,
    autoGainControlActive: normalizedActual.autoGainControl === true,
    multiChannelAvailable,
    maxCapabilityChannels: maxCapChannels,
    spatialMetadataAvailable,
    directionalityAssessment: multiChannelAvailable
      ? "multi_channel_without_browser_doa_metadata"
      : "single_channel_no_directionality",
  };

  logVoiceEvent("MIC_STREAM_SETTINGS", {
    label: lastTrackDiagnostics.label,
    requested,
    actual: normalizedActual,
    multiChannelAvailable,
    spatialMetadataAvailable,
    directionalityAssessment: lastTrackDiagnostics.directionalityAssessment,
  });

  if (normalizedActual.echoCancellation === false || normalizedActual.noiseSuppression === false) {
    logVoiceEvent("VOICE_PREPROCESSING_DEGRADED", {
      echoCancellation: normalizedActual.echoCancellation,
      noiseSuppression: normalizedActual.noiseSuppression,
      autoGainControl: normalizedActual.autoGainControl,
    });
  }

  return lastTrackDiagnostics;
}

export function hasMicrophone() {
  if (!mediaStream) return false;
  const audioTracks =
    typeof mediaStream.getAudioTracks === "function"
      ? mediaStream.getAudioTracks()
      : typeof mediaStream.getTracks === "function"
        ? mediaStream.getTracks()
        : [];
  if (audioTracks.length > 0) {
    return audioTracks.some(
      (track) =>
        (track.readyState === undefined || track.readyState === "live") &&
        track.enabled !== false
    );
  }
  return Boolean(mediaStream.active);
}

export const isMicrophoneActive = hasMicrophone;

function formatMicrophoneError(error) {
  if (error?.name === "NotAllowedError" || error?.name === "PermissionDeniedError") {
    return new Error(
      "Microphone permission was denied. Please allow microphone access in your browser or macOS System Settings."
    );
  }
  if (error?.name === "NotFoundError" || error?.name === "DevicesNotFoundError") {
    return new Error("No microphone device was found on this computer.");
  }
  if (error?.name === "NotReadableError" || error?.name === "TrackStartError") {
    return new Error(
      "Microphone is currently in use by another application or blocked by OS permissions."
    );
  }
  if (error?.name === "OverconstrainedError") {
    return new Error("Microphone does not support the requested audio constraints.");
  }
  return error;
}

export async function getMicrophone() {
  if (hasMicrophone()) {
    const existingTracks =
      typeof mediaStream.getAudioTracks === "function"
        ? mediaStream.getAudioTracks()
        : mediaStream.getTracks?.() || [];
    const primaryExisting = existingTracks[0];
    logVoiceEvent("MICROPHONE_TRACK_STATE", {
      reused: true,
      trackCount: existingTracks.length,
      label: primaryExisting?.label || "Microphone",
      readyState: primaryExisting?.readyState || "live",
      enabled: primaryExisting?.enabled ?? true,
      muted: primaryExisting?.muted ?? false,
    });
    return mediaStream;
  }

  if (mediaStream) {
    releaseMicrophone();
  }

  if (pendingStreamPromise) {
    return pendingStreamPromise;
  }

  if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
    throw new Error("Microphone capture is not supported in this browser environment.");
  }

  pendingStreamPromise = navigator.mediaDevices
    .getUserMedia(MIC_AUDIO_CONSTRAINTS)
    .then((stream) => {
      mediaStream = stream;
      if (!hasMicrophone()) {
        releaseMicrophone();
        throw new Error("No active microphone track is available.");
      }
      attachTrackEndedListeners(stream);
      const tracks =
        typeof stream.getAudioTracks === "function"
          ? stream.getAudioTracks()
          : stream.getTracks?.() || [];
      const primary = tracks[0];
      logVoiceEvent("MIC_STREAM_ACTIVE", {
        trackCount: tracks.length,
        label: primary?.label || "Microphone",
        enabled: primary?.enabled ?? true,
        readyState: primary?.readyState || "live",
      });
      logVoiceEvent("MICROPHONE_TRACK_STATE", {
        reused: false,
        trackCount: tracks.length,
        label: primary?.label || "Microphone",
        readyState: primary?.readyState || "live",
        enabled: primary?.enabled ?? true,
        muted: primary?.muted ?? false,
      });
      inspectAndLogTrackSettings(primary);
      return stream;
    })
    .catch((err) => {
      mediaStream = null;
      throw formatMicrophoneError(err);
    })
    .finally(() => {
      pendingStreamPromise = null;
    });

  return pendingStreamPromise;
}

export function releaseMicrophone() {
  pendingStreamPromise = null;
  clearTrackEndedListeners();
  if (!mediaStream) return;

  try {
    const tracks = mediaStream.getTracks?.() || [];
    tracks.forEach((track) => {
      try {
        track.stop();
      } catch {
        // Ignore track cleanup errors
      }
    });
  } finally {
    mediaStream = null;
    lastTrackDiagnostics = null;
    logVoiceEvent("MIC_STREAM_RELEASED");
  }
}
