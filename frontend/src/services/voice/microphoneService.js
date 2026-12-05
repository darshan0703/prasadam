/**
 * Unified Persistent Singleton Microphone Service for Prasadam Kiosk.
 * Adapted from Third Wave Coffee's microphoneService.js:
 * - One shared live MediaStream reused across all utterances and languages.
 * - Hardware acoustic echo cancellation, noise suppression, AGC, mono channel.
 */

import { logVoiceEvent } from "./voiceLogger";

let mediaStream = null;
let pendingStreamPromise = null;

export const MIC_AUDIO_CONSTRAINTS = Object.freeze({
  audio: {
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
    channelCount: 1,
  },
});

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

export const requestMicrophone = getMicrophone;

export function releaseMicrophone() {
  pendingStreamPromise = null;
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
    logVoiceEvent("MIC_STREAM_RELEASED");
  }
}
