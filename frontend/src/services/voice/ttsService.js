/**
 * Text-to-Speech (TTS) Service for Prasadam Kiosk
 * Handles backend WAV speech synthesis, HTML5 audio playback, and interruption controls.
 */

import {
  getActiveInteractionId,
  markPerf,
  recordBackendPerf,
  finalizeInteractionPerf,
  recordCashierResponse,
  recordCashierStage,
} from "../../utils/perfTracker";
import { isVoiceDebugEnabled, logVoiceEvent } from "./voiceLogger";

let currentAudio = null;
let currentAudioUrl = null;
let isSpeakingState = false;
let isGreetingSpeakingState = false;
let audioContext = null;
let isUnlocked = false;
let speechStartListeners = new Set();
let cooldownTimer = null;
let activeSpeechRequestId = 0;
let activeAbortController = null;
let activeStreamQueueCleanup = null;
let activePlaybackControls = null;
let isDuckedState = false;
let currentPlaybackLevel = 0;
let activeFullText = "";
let activePlayedChunks = [];
let activeCurrentChunkText = "";
let lastInterruptedSnapshot = null;

export const CANONICAL_ENGLISH_GREETING =
  "Hello! Welcome to Prasadam. What would you like today?";

export const CANONICAL_KANNADA_GREETING =
  "ನಮಸ್ಕಾರ! ಪ್ರಸಾದಂಗೆ ಸ್ವಾಗತ. ನಿಮಗೆ ಏನು ಬೇಕು?";

let preloadedGreetingBlob = null;
let preloadedGreetingAudio = null;
let preloadingGreetingPromise = null;

function _estimateRmsFromWavArrayBuffer(buf) {
  try {
    if (!buf || buf.byteLength <= 44) return 0.08;
    const view = new DataView(buf);
    // Verify PCM RIFF header minimally
    const step = Math.max(2, Math.floor((buf.byteLength - 44) / 200) & ~1);
    let sumSq = 0;
    let count = 0;
    for (let off = 44; off + 1 < buf.byteLength; off += step) {
      const sample = view.getInt16(off, true) / 32768;
      sumSq += sample * sample;
      count += 1;
    }
    return count > 0 ? Math.min(1, Math.sqrt(sumSq / count)) : 0.08;
  } catch {
    return 0.08;
  }
}

async function _updatePlaybackLevelFromBlob(blob) {
  if (!blob || typeof blob.arrayBuffer !== "function") {
    currentPlaybackLevel = 0.08;
    return;
  }
  const buf = await blob.arrayBuffer().catch(() => null);
  currentPlaybackLevel = _estimateRmsFromWavArrayBuffer(buf);
}

function _slicePrefixByAudioProgress(chunkText, audioObj) {
  const clean = (chunkText || "").trim();
  if (!clean) return "";
  const dur = Number(audioObj?.duration);
  const cur = Number(audioObj?.currentTime);
  if (!Number.isFinite(dur) || dur <= 0.05 || !Number.isFinite(cur) || cur <= 0) {
    return "";
  }
  const ratio = Math.max(0, Math.min(1, cur / dur));
  if (ratio >= 0.96) return clean;
  const words = clean.split(/\s+/);
  const keepCount = Math.max(0, Math.round(words.length * ratio));
  return keepCount > 0 ? words.slice(0, keepCount).join(" ") : "";
}

export function getCurrentPlaybackLevel() {
  if (!isSpeakingState) return 0;
  return isDuckedState ? currentPlaybackLevel * 0.2 : currentPlaybackLevel;
}

export function setPlaybackDucking(ducked) {
  isDuckedState = Boolean(ducked);
  if (currentAudio) {
    try {
      currentAudio.volume = isDuckedState ? 0.15 : 1.0;
    } catch {
      // Ignore read-only volume in mocks
    }
  }
}

export function getPlayedSpeechSnapshot() {
  const parts = [...activePlayedChunks];
  const partial = _slicePrefixByAudioProgress(activeCurrentChunkText, currentAudio);
  if (partial) parts.push(partial);
  const spokenText = parts.join(" ").replace(/\s+/g, " ").trim();
  return {
    spokenText,
    fullText: activeFullText || spokenText,
    wasInterrupted: Boolean(isSpeakingState && (activeFullText || activeCurrentChunkText || spokenText)),
  };
}

export function consumeLastInterruptedSpeech() {
  const snap = lastInterruptedSnapshot;
  lastInterruptedSnapshot = null;
  return snap;
}

export function pausePlaybackForVerification() {
  if (!isSpeakingState || !currentAudio) return false;
  if (activePlaybackControls?.pauseForCheck) {
    return activePlaybackControls.pauseForCheck();
  }
  try {
    currentAudio.pause();
    return true;
  } catch {
    return false;
  }
}

export function resumePausedPlayback() {
  setPlaybackDucking(false);
  if (!isSpeakingState) return false;
  if (activePlaybackControls?.resumeAfterCheck) {
    return activePlaybackControls.resumeAfterCheck();
  }
  if (currentAudio) {
    try {
      const p = currentAudio.play();
      if (p && typeof p.catch === "function") p.catch(() => {});
      return true;
    } catch {
      return false;
    }
  }
  return false;
}

/**
 * Pre-fetches and caches the welcome greeting audio in browser memory
 * before the customer taps "Touch to Start", eliminating network delay.
 */
export async function preloadGreetingAudio(text = CANONICAL_ENGLISH_GREETING) {
  if (preloadedGreetingBlob && preloadedGreetingAudio) {
    return Promise.resolve(preloadedGreetingAudio);
  }
  if (preloadingGreetingPromise) {
    return preloadingGreetingPromise;
  }

  preloadingGreetingPromise = (async () => {
    try {
      const response = await fetch("/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!response.ok) {
        const errText = await response.text().catch(() => "");
        console.error(`[TTS ERROR] Greeting preload failed (HTTP ${response.status}): ${errText}`);
        return null;
      }
      const blob = await response.blob();
      if (blob.size === 0) {
        console.error("[TTS ERROR] Greeting preload received empty audio stream.");
        return null;
      }

      preloadedGreetingBlob = blob;
      const url = URL.createObjectURL(blob);
      const audio = new Audio();
      audio.preload = "auto";
      audio.src = url;
      audio._objectUrl = url;
      audio.load();
      preloadedGreetingAudio = audio;
      if (isVoiceDebugEnabled()) {
        console.log(`[TTS] Welcome greeting preloaded into browser memory (${blob.size} bytes).`);
      }
      return audio;
    } catch (e) {
      console.warn("[TTS] Background greeting preloading notice:", e);
      return null;
    } finally {
      preloadingGreetingPromise = null;
    }
  })();

  return preloadingGreetingPromise;
}

export function isGreetingPreloaded() {
  return Boolean(preloadedGreetingBlob && preloadedGreetingAudio);
}

export function registerSpeechStartListener(fn) {
  if (typeof fn === "function") {
    speechStartListeners.add(fn);
    return () => speechStartListeners.delete(fn);
  }
  return () => { };
}

function notifySpeechStart() {
  speechStartListeners.forEach((fn) => {
    try {
      fn();
    } catch (e) {
      console.warn("Error in speech start listener:", e);
    }
  });
}

/**
 * Unlocks audio playback within a direct user gesture (tap/click).
 * Essential for Chrome and Safari autoplay policies.
 */
export function unlockAudio() {
  if (typeof window === "undefined") return;

  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      if (!audioContext) {
        audioContext = new AudioCtx();
      }
      if (audioContext.state === "suspended") {
        audioContext.resume();
      }
    }

    // Play a silent 1-sample WAV to prime HTML5 Audio element permissions
    const silentAudio = new Audio(
      "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA"
    );
    silentAudio.volume = 0.01;
    const playPromise = silentAudio.play();
    if (playPromise !== undefined) {
      playPromise
        .then(() => {
          isUnlocked = true;
        })
        .catch(() => {
          // Will be unlocked on subsequent user tap
        });
    }
  } catch (e) {
    console.warn("Audio unlock notice:", e);
  }
}

export function isSpeaking() {
  return isSpeakingState;
}

export function isGreetingSpeaking() {
  return isGreetingSpeakingState;
}

/**
 * Replays an HTML5 Audio element previously blocked by browser autoplay policy.
 * Call synchronously inside a user gesture (pointerdown/touchstart/click/keydown).
 */
export function resumeBlockedAudio(audio, { onStart, onComplete, onError, isGreeting = false } = {}) {
  if (!audio) {
    onComplete?.();
    return false;
  }

  unlockAudio();
  const requestId = ++activeSpeechRequestId;

  if (currentAudio && currentAudio !== audio) {
    currentAudio.onended = null;
    currentAudio.onerror = null;
    try {
      currentAudio.pause();
      currentAudio.currentTime = 0;
    } catch (e) {
      // Ignore
    }
  }
  if (currentAudioUrl && currentAudioUrl !== audio._objectUrl) {
    try {
      URL.revokeObjectURL(currentAudioUrl);
    } catch (e) {
      // Ignore
    }
  }

  currentAudio = audio;
  currentAudioUrl = audio._objectUrl || null;
  activeFullText = audio._speechText || "";
  activePlayedChunks = [];
  activeCurrentChunkText = activeFullText;
  lastInterruptedSnapshot = null;
  setPlaybackDucking(false);
  isGreetingSpeakingState = Boolean(isGreeting || audio._isGreeting);
  isSpeakingState = true;
  notifySpeechStart();

  const completeWithCooldown = (cb) => {
    isSpeakingState = true;
    if (cooldownTimer) clearTimeout(cooldownTimer);
    cooldownTimer = setTimeout(() => {
      if (requestId === activeSpeechRequestId) {
        isSpeakingState = false;
        isGreetingSpeakingState = false;
        logVoiceEvent("TTS_PLAYBACK_COMPLETED", {
          mode: "single",
          interactionId: iid,
          isGreeting: Boolean(isGreeting),
          isSpeaking: false,
        });
        cb?.();
      }
    }, 350);
  };

  const iid = audio._interactionId || getActiveInteractionId();
  audio.onplay = () => {
    if (requestId === activeSpeechRequestId) {
      markPerf(iid, "audio_playback_start", { resumed_after_autoplay_block: true });
      onStart?.();
    }
  };

  audio.onended = () => {
    if (requestId === activeSpeechRequestId) {
      markPerf(iid, "audio_playback_end");
      if (iid) finalizeInteractionPerf(iid, "resumed_playback_ended");
      if (currentAudio === audio) {
        currentAudio = null;
      }
      completeWithCooldown(onComplete);
    }
  };

  audio.onerror = (err) => {
    if (requestId !== activeSpeechRequestId) return;
    console.error("[TTS ERROR] Resumed audio playback error:", err);
    stopSpeaking();
    onError?.(err);
  };

  try {
    audio.currentTime = 0;
    const playPromise = audio.play();
    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch((err) => {
        if (requestId !== activeSpeechRequestId) return;
        console.error("[TTS ERROR] Resumed audio.play() failed:", err);
        stopSpeaking();
        onError?.(err);
      });
    }
    return true;
  } catch (err) {
    console.error("[TTS ERROR] Synchronous resumed audio.play() failed:", err);
    stopSpeaking();
    onError?.(err);
    return false;
  }
}

export function stopSpeaking() {
  if (isSpeakingState && (activeFullText || activeCurrentChunkText || activePlayedChunks.length > 0)) {
    lastInterruptedSnapshot = getPlayedSpeechSnapshot();
  }
  activePlaybackControls = null;
  isDuckedState = false;
  currentPlaybackLevel = 0;
  activeFullText = "";
  activePlayedChunks = [];
  activeCurrentChunkText = "";

  if (activeStreamQueueCleanup) {
    try {
      activeStreamQueueCleanup();
    } catch {
      // Ignore queue cleanup errors
    }
    activeStreamQueueCleanup = null;
  }

  // Abort any in-flight /tts fetch request immediately
  if (activeAbortController) {
    try {
      activeAbortController.abort();
    } catch (e) {
      // Ignore abort errors
    }
    activeAbortController = null;
  }

  if (cooldownTimer) {
    clearTimeout(cooldownTimer);
    cooldownTimer = null;
  }

  if (currentAudio) {
    currentAudio.onended = null;
    currentAudio.onerror = null;
    try {
      currentAudio.pause();
      currentAudio.currentTime = 0;
    } catch (e) {
      console.warn("Error pausing TTS audio:", e);
    }
    currentAudio = null;
  }

  if (currentAudioUrl) {
    try {
      URL.revokeObjectURL(currentAudioUrl);
    } catch (e) {
      // Ignore
    }
    currentAudioUrl = null;
  }

  if (typeof window !== "undefined" && window.speechSynthesis) {
    try {
      window.speechSynthesis.cancel();
    } catch (e) {
      // Ignore
    }
  }

  isSpeakingState = false;
  isGreetingSpeakingState = false;
}

export async function speakText(
  text,
  { onStart, onComplete, onError, onAutoplayBlocked, interactionId = null, isGreeting = false } = {}
) {
  const clean = (text || "").trim();
  const iid = isGreeting ? interactionId : (interactionId || getActiveInteractionId());
  if (!clean) {
    if (iid) finalizeInteractionPerf(iid, "empty_tts_text");
    onComplete?.();
    return;
  }

  // Increment request ID and abort any previous in-flight /tts request or playing audio
  const requestId = ++activeSpeechRequestId;
  stopSpeaking();
  activeFullText = clean;
  activePlayedChunks = [];
  activeCurrentChunkText = clean;
  lastInterruptedSnapshot = null;
  isGreetingSpeakingState = Boolean(isGreeting);
  isSpeakingState = true;
  notifySpeechStart();

  const abortController = new AbortController();
  activeAbortController = abortController;
  const signal = abortController.signal;

  const completeWithCooldown = (cb) => {
    // Keep isSpeakingState true during acoustic cooldown so microphone cannot capture room reverb / echo
    isSpeakingState = true;
    if (cooldownTimer) clearTimeout(cooldownTimer);
    cooldownTimer = setTimeout(() => {
      if (requestId === activeSpeechRequestId) {
        isSpeakingState = false;
        isGreetingSpeakingState = false;
        logVoiceEvent("TTS_PLAYBACK_COMPLETED", {
          mode: "single",
          interactionId: iid,
          isGreeting: Boolean(isGreeting),
          isSpeaking: false,
        });
        cb?.();
      }
    }, 350);
  };

  try {
    let audio = null;
    let preloadedToPlay = null;

    // Fast-path: If preloaded greeting audio is ready, use it immediately with zero network latency
    if (
      (clean === CANONICAL_ENGLISH_GREETING || clean === CANONICAL_KANNADA_GREETING) &&
      preloadedGreetingAudio
    ) {
      markPerf(iid, "tts_request_start", { preloaded: true });
      preloadedToPlay = preloadedGreetingAudio;
      preloadedGreetingAudio = null;
      // Pre-fetch next instance for subsequent customer session in background
      setTimeout(() => preloadGreetingAudio(clean), 300);
    } else if (
      (clean === CANONICAL_ENGLISH_GREETING || clean === CANONICAL_KANNADA_GREETING) &&
      preloadingGreetingPromise
    ) {
      markPerf(iid, "tts_request_start", { preloaded: "inflight" });
      preloadedToPlay = await preloadingGreetingPromise;
      if (preloadedToPlay) {
        preloadedGreetingAudio = null;
        setTimeout(() => preloadGreetingAudio(clean), 300);
      }
    }

    if (requestId !== activeSpeechRequestId || signal.aborted) {
      return;
    }

    if (preloadedToPlay) {
      audio = preloadedToPlay;
      audio._speechText = clean;
      audio._isGreeting = Boolean(isGreeting);
      currentAudio = audio;
      currentPlaybackLevel = 0.08;
      markPerf(iid, "tts_response_start", { preloaded: true });
      markPerf(iid, "tts_audio_received", { preloaded: true });
    } else {
      let audioBlob =
        (clean === CANONICAL_ENGLISH_GREETING || clean === CANONICAL_KANNADA_GREETING) &&
        preloadedGreetingBlob
          ? preloadedGreetingBlob
          : null;

      if (!audioBlob) {
        markPerf(iid, "tts_request_start", { preloaded: false, text_chars: clean.length });
        const headers = { "Content-Type": "application/json" };
        if (iid) {
          headers["X-Interaction-ID"] = iid;
        }
        const response = await fetch("/tts", {
          method: "POST",
          headers,
          body: JSON.stringify({ text: clean }),
          signal,
        });
        markPerf(iid, "tts_response_start", { http_status: response.status });

        // Check if this request was superseded while awaiting network response
        if (requestId !== activeSpeechRequestId || signal.aborted) {
          if (iid) {
            recordCashierResponse(iid, { playbackStatus: "interrupted" });
            finalizeInteractionPerf(iid, "tts_superseded");
          }
          return;
        }

        if (!response.ok) {
          const errText = await response.text().catch(() => "");
          console.error(`[TTS ERROR] Server responded with HTTP ${response.status}: ${errText}`);
          if (iid) {
            recordCashierResponse(iid, { text: clean, playbackStatus: "failed" });
            finalizeInteractionPerf(iid, `tts_http_${response.status}`);
          }
          if (requestId !== activeSpeechRequestId || signal.aborted) return;
          stopSpeaking();
          onError?.(new Error(`TTS server responded with ${response.status}: ${errText}`));
          return;
        }

        recordBackendPerf(iid, "tts", response.headers?.get?.("X-Perf-Backend"));
        recordCashierResponse(iid, {
          text: clean,
          ttsProvider: response.headers?.get?.("X-TTS-Engine"),
          ttsLanguage: response.headers?.get?.("X-TTS-Language"),
        });
        audioBlob = await response.blob();
        if (requestId !== activeSpeechRequestId || signal.aborted) {
          if (iid) {
            recordCashierResponse(iid, { playbackStatus: "interrupted" });
            finalizeInteractionPerf(iid, "tts_superseded_after_blob");
          }
          return;
        }

        if (audioBlob.size === 0) {
          throw new Error("Received empty audio stream from TTS");
        }

        // Diagnostic runtime audit logging (debug-gated to keep turn console focused)
        if (isVoiceDebugEnabled()) {
          console.log(
            `[TTS DIAGNOSTIC] Engine: ${response.headers?.get?.("X-TTS-Engine") || "unknown"}, Voice: ${response.headers?.get?.("X-TTS-Voice") || "default"}, Fallback: ${response.headers?.get?.("X-TTS-Fallback") || "false"}, Size: ${audioBlob.size} bytes`
          );
        }
      }

      currentAudioUrl = URL.createObjectURL(audioBlob);
      audio = new Audio();
      audio.preload = "auto";
      audio.src = currentAudioUrl;
      audio._objectUrl = currentAudioUrl;
      audio._interactionId = iid;
      audio._speechText = clean;
      audio._isGreeting = Boolean(isGreeting);
      currentAudio = audio;
      _updatePlaybackLevelFromBlob(audioBlob);
      markPerf(iid, "tts_audio_received", { audio_bytes: audioBlob.size });
    }

    if (audio._objectUrl && !currentAudioUrl) {
      currentAudioUrl = audio._objectUrl;
    }

    audio.onplay = () => {
      if (requestId === activeSpeechRequestId) {
        try {
          audio.volume = isDuckedState ? 0.15 : 1.0;
        } catch {
          // Ignore mock
        }
        markPerf(iid, "audio_playback_start");
        recordCashierStage(iid, "tts_playback_started");
        logVoiceEvent("TTS_PLAYBACK_STARTED", {
          mode: "single",
          interactionId: iid,
          isGreeting: Boolean(isGreeting),
        });
        onStart?.();
      }
    };

    audio.onended = () => {
      if (requestId === activeSpeechRequestId) {
        activePlayedChunks.push(clean);
        activeCurrentChunkText = "";
        activeFullText = "";
        currentPlaybackLevel = 0;
        markPerf(iid, "audio_playback_end");
        if (iid) {
          recordCashierResponse(iid, { playbackStatus: "completed" });
          finalizeInteractionPerf(iid, "playback_ended");
        }
        if (currentAudio === audio) {
          currentAudio = null;
        }
        completeWithCooldown(onComplete);
      }
    };

    audio.onerror = (err) => {
      if (requestId !== activeSpeechRequestId || signal.aborted) return;
      if (iid) {
        recordCashierResponse(iid, { playbackStatus: "failed" });
        finalizeInteractionPerf(iid, "audio_playback_error");
      }
      console.error("[TTS ERROR] HTML5 audio playback error:", err);
      stopSpeaking();
      onError?.(err);
    };

    try {
      await audio.play();
    } catch (playErr) {
      if (requestId !== activeSpeechRequestId || signal.aborted) {
        if (iid) {
          recordCashierResponse(iid, { playbackStatus: "interrupted" });
          finalizeInteractionPerf(iid, "tts_play_aborted");
        }
        return;
      }
      if (playErr.name === "AbortError") {
        // Intentionally interrupted or cancelled
        if (iid) {
          recordCashierResponse(iid, { playbackStatus: "interrupted" });
          finalizeInteractionPerf(iid, "audio_play_aborted");
        }
        return;
      }
      if (playErr.name === "NotAllowedError") {
        markPerf(iid, "audio_autoplay_blocked");
        if (iid) {
          recordCashierResponse(iid, { playbackStatus: "unavailable" });
          finalizeInteractionPerf(iid, "audio_autoplay_blocked");
        }
        console.warn("[TTS] Autoplay blocked by browser policy; preserving audio for first-touch playback:", playErr);
        // Preserve audio handlers and blob URL so first customer touch can replay synchronously
        if (currentAudio === audio) {
          currentAudio = null;
        }
        if (currentAudioUrl && currentAudioUrl === audio._objectUrl) {
          currentAudioUrl = null;
        }
        if (activeAbortController === abortController) {
          activeAbortController = null;
        }
        isSpeakingState = false;
        isGreetingSpeakingState = false;
        onAutoplayBlocked?.(audio);
        return;
      }
      console.error("[TTS ERROR] audio.play() prevented:", playErr);
      if (iid) finalizeInteractionPerf(iid, "audio_play_rejected");
      stopSpeaking();
      onError?.(playErr);
    }
  } catch (err) {
    if (requestId !== activeSpeechRequestId || err.name === "AbortError" || signal.aborted) {
      // Request was superseded or aborted
      if (iid) finalizeInteractionPerf(iid, "tts_aborted");
      return;
    }
    if (iid) finalizeInteractionPerf(iid, "tts_exception");
    console.error("[TTS ERROR] Speech synthesis request failed:", err);
    stopSpeaking();
    onError?.(err);
  }
}

function base64ToAudioBlob(audioB64, mimeType = "audio/wav") {
  const binStr = atob(audioB64);
  const len = binStr.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  return new Blob([bytes], { type: mimeType || "audio/wav" });
}

/**
 * Progressive multi-chunk WAV audio player for /message/stream.
 * Starts playing chunk #1 immediately while subsequent TTS clauses arrive.
 */
export function createStreamAudioPlayer({
  interactionId = null,
  onStart,
  onChunkText,
  onComplete,
  onError,
  onAutoplayBlocked,
} = {}) {
  const iid = interactionId || getActiveInteractionId();
  const requestId = ++activeSpeechRequestId;
  stopSpeaking();
  isSpeakingState = true;
  notifySpeechStart();

  const queue = [];
  let streamEnded = false;
  let playing = false;
  let cancelled = false;
  let startedOnce = false;
  let startedMeaningfulOnce = false;
  let receivedChunkCount = 0;
  let receivedMeaningfulCount = 0;
  let currentPlayingAudio = null;
  let currentPlayingUrl = null;
  let currentPlayingIsWaitingAck = false;
  let pausedForVerification = false;

  const cleanupCurrentAudio = () => {
    currentPlayingIsWaitingAck = false;
    activeCurrentChunkText = "";
    currentPlaybackLevel = 0;
    if (currentPlayingAudio) {
      currentPlayingAudio.onplay = null;
      currentPlayingAudio.onended = null;
      currentPlayingAudio.onerror = null;
      try {
        currentPlayingAudio.pause();
        currentPlayingAudio.currentTime = 0;
      } catch {
        // Ignore
      }
      currentPlayingAudio = null;
    }
    if (currentPlayingUrl) {
      try {
        URL.revokeObjectURL(currentPlayingUrl);
      } catch {
        // Ignore
      }
      currentPlayingUrl = null;
    }
  };

  activeStreamQueueCleanup = () => {
    if (!cancelled && iid) {
      finalizeInteractionPerf(iid, "stream_playback_interrupted");
    }
    cancelled = true;
    queue.length = 0;
    pausedForVerification = false;
    cleanupCurrentAudio();
  };

  activePlaybackControls = {
    pauseForCheck: () => {
      if (cancelled || !currentPlayingAudio) return false;
      pausedForVerification = true;
      try {
        currentPlayingAudio.pause();
        return true;
      } catch {
        return false;
      }
    },
    resumeAfterCheck: () => {
      if (cancelled) return false;
      pausedForVerification = false;
      if (currentPlayingAudio) {
        try {
          currentPlayingAudio.volume = isDuckedState ? 0.15 : 1.0;
          const p = currentPlayingAudio.play();
          if (p && typeof p.catch === "function") p.catch(() => {});
          return true;
        } catch {
          return false;
        }
      }
      if (!playing && queue.length > 0) {
        playNext();
        return true;
      }
      return false;
    },
  };

  const finishAllIfDone = () => {
    if (cancelled || requestId !== activeSpeechRequestId) return;
    if (streamEnded && !playing && queue.length === 0) {
      activeStreamQueueCleanup = null;
      activePlaybackControls = null;
      activePlayedChunks = [];
      activeCurrentChunkText = "";
      activeFullText = "";
      currentPlaybackLevel = 0;
      if (receivedChunkCount > 0) {
        markPerf(iid, "audio_playback_end");
        if (iid) {
          recordCashierResponse(iid, { playbackStatus: "completed" });
          finalizeInteractionPerf(iid, "stream_playback_ended");
        }
      }
      if (cooldownTimer) clearTimeout(cooldownTimer);
      cooldownTimer = setTimeout(() => {
        if (requestId === activeSpeechRequestId) {
          isSpeakingState = false;
          logVoiceEvent("TTS_PLAYBACK_COMPLETED", {
            mode: "stream",
            interactionId: iid,
            receivedChunkCount,
            isSpeaking: false,
          });
          onComplete?.();
        }
      }, 300);
    }
  };

  const playNext = async () => {
    if (cancelled || pausedForVerification || requestId !== activeSpeechRequestId || playing) return;
    const item = queue.shift();
    if (!item) {
      finishAllIfDone();
      return;
    }

    const isWaitingAck = Boolean(item.isWaitingAck || (item.chunk_index !== undefined && item.chunk_index < 0));
    playing = true;
    currentPlayingIsWaitingAck = isWaitingAck;
    if (item.text) {
      if (!isWaitingAck) {
        activeCurrentChunkText = item.text;
        activeFullText = activeFullText ? `${activeFullText} ${item.text}` : item.text;
        markPerf(iid, "first_meaningful_text");
      }
      onChunkText?.(item.text, { isWaitingAck });
    }

    try {
      const blob = base64ToAudioBlob(item.audio_b64, item.content_type || "audio/wav");
      const url = URL.createObjectURL(blob);
      const audio = new Audio();
      audio.preload = "auto";
      audio.src = url;
      audio._objectUrl = url;
      audio._interactionId = iid;
      currentPlayingAudio = audio;
      currentPlayingUrl = url;
      currentAudio = audio;
      currentAudioUrl = url;
      _updatePlaybackLevelFromBlob(blob);

      if (isWaitingAck) {
        markPerf(iid, "waiting_ack_audio_received", { audio_bytes: blob.size });
      } else if (!startedMeaningfulOnce) {
        markPerf(iid, "tts_audio_received", { audio_bytes: blob.size, streamed_chunk: true });
      }

      audio.onplay = () => {
        if (cancelled || requestId !== activeSpeechRequestId) return;
        try {
          audio.volume = isDuckedState ? 0.15 : 1.0;
        } catch {
          // Ignore mock
        }
        if (isWaitingAck) {
          markPerf(iid, "waiting_ack_playback_start", { streamed_chunk: true });
        } else if (!startedMeaningfulOnce) {
          startedMeaningfulOnce = true;
          markPerf(iid, "audio_playback_start", { streamed_chunk: true, meaningful: true });
          recordCashierStage(iid, "tts_playback_started");
        }
        if (!startedOnce) {
          startedOnce = true;
          logVoiceEvent("TTS_PLAYBACK_STARTED", {
            mode: "stream",
            interactionId: iid,
            chunkIndex: item.chunk_index ?? 0,
            isWaitingAck,
          });
          onStart?.();
        }
      };

      audio.onended = () => {
        if (!isWaitingAck && item.text) {
          activePlayedChunks.push(item.text);
        }
        cleanupCurrentAudio();
        if (currentAudio === audio) currentAudio = null;
        if (currentAudioUrl === url) currentAudioUrl = null;
        playing = false;
        playNext();
      };

      audio.onerror = (err) => {
        cleanupCurrentAudio();
        if (currentAudio === audio) currentAudio = null;
        if (currentAudioUrl === url) currentAudioUrl = null;
        playing = false;
        if (!cancelled && requestId === activeSpeechRequestId) {
          onError?.(err);
          playNext();
        }
      };

      await audio.play();
    } catch (err) {
      playing = false;
      if (cancelled || requestId !== activeSpeechRequestId) return;
      if (err?.name === "NotAllowedError") {
        markPerf(iid, "audio_autoplay_blocked");
        if (iid) {
          recordCashierResponse(iid, { playbackStatus: "unavailable" });
          finalizeInteractionPerf(iid, "stream_autoplay_blocked");
        }
        isSpeakingState = false;
        onAutoplayBlocked?.(currentPlayingAudio);
        return;
      }
      cleanupCurrentAudio();
      playNext();
    }
  };

  return {
    enqueueAudioChunk(chunk) {
      if (cancelled || !chunk?.audio_b64) return;
      const isWaitingAck = Boolean(chunk.isWaitingAck || (chunk.chunk_index !== undefined && chunk.chunk_index < 0));
      receivedChunkCount += 1;
      if (!isWaitingAck) {
        receivedMeaningfulCount += 1;
        if (receivedMeaningfulCount === 1) {
          markPerf(iid, "tts_first_audio", { chunk_index: chunk.chunk_index ?? 0, engine: chunk.engine });
          recordCashierResponse(iid, {
            ttsProvider: chunk.engine || null,
            ttsLanguage: chunk.lang || null,
          });
        }
        // Preempt any queued or currently playing neutral waiting filler immediately
        // so real response audio plays without waiting up to ~1.8s behind filler playback.
        for (let qi = queue.length - 1; qi >= 0; qi -= 1) {
          const qItem = queue[qi];
          if (qItem?.isWaitingAck || (qItem?.chunk_index !== undefined && qItem.chunk_index < 0)) {
            queue.splice(qi, 1);
          }
        }
        if (playing && currentPlayingIsWaitingAck) {
          cleanupCurrentAudio();
          playing = false;
        }
      } else {
        // Drop late waiting_ack if real response already started arriving
        if (receivedMeaningfulCount > 0) return;
        markPerf(iid, "waiting_ack_received");
      }
      queue.push(chunk);
      if (!playing) {
        playNext();
      }
    },
    resetQueue() {
      queue.length = 0;
      cleanupCurrentAudio();
      playing = false;
    },
    markStreamEnded() {
      streamEnded = true;
      finishAllIfDone();
    },
    hasAudioChunks() {
      return receivedChunkCount > 0;
    },
    cancel() {
      if (isSpeakingState && (activeFullText || activeCurrentChunkText || activePlayedChunks.length > 0)) {
        lastInterruptedSnapshot = getPlayedSpeechSnapshot();
      }
      if (!cancelled && iid) {
        recordCashierResponse(iid, { playbackStatus: "interrupted" });
        finalizeInteractionPerf(iid, "stream_playback_cancelled");
      }
      cancelled = true;
      pausedForVerification = false;
      queue.length = 0;
      cleanupCurrentAudio();
      if (activeStreamQueueCleanup) activeStreamQueueCleanup = null;
      if (activePlaybackControls) activePlaybackControls = null;
      activePlayedChunks = [];
      activeFullText = "";
      isDuckedState = false;
      isSpeakingState = false;
    },
  };
}
