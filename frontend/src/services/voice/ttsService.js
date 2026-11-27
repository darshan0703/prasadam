/**
 * Text-to-Speech (TTS) Service for Prasadam Kiosk
 * Handles backend WAV speech synthesis, HTML5 audio playback, and interruption controls.
 */

import {
  getActiveInteractionId,
  markPerf,
  recordBackendPerf,
  finalizeInteractionPerf,
} from "../../utils/perfTracker";

let currentAudio = null;
let currentAudioUrl = null;
let isSpeakingState = false;
let audioContext = null;
let isUnlocked = false;
let speechStartListeners = new Set();
let cooldownTimer = null;
let activeSpeechRequestId = 0;
let activeAbortController = null;

export const CANONICAL_KANNADA_GREETING =
  "ನಮಸ್ಕಾರ! ಪ್ರಸಾದಂಗೆ ಸ್ವಾಗತ. ನಿಮಗೆ ಏನು ಬೇಕು?";

let preloadedGreetingBlob = null;
let preloadedGreetingAudio = null;
let preloadingGreetingPromise = null;

/**
 * Pre-fetches and caches the welcome greeting audio in browser memory
 * before the customer taps "Touch to Start", eliminating network delay.
 */
export async function preloadGreetingAudio(text = CANONICAL_KANNADA_GREETING) {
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
      console.log(`[TTS] Welcome greeting preloaded into browser memory (${blob.size} bytes).`);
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

/**
 * Replays an HTML5 Audio element previously blocked by browser autoplay policy.
 * Call synchronously inside a user gesture (pointerdown/touchstart/click/keydown).
 */
export function resumeBlockedAudio(audio, { onStart, onComplete, onError } = {}) {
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
  isSpeakingState = true;
  notifySpeechStart();

  const completeWithCooldown = (cb) => {
    isSpeakingState = true;
    if (cooldownTimer) clearTimeout(cooldownTimer);
    cooldownTimer = setTimeout(() => {
      if (requestId === activeSpeechRequestId) {
        isSpeakingState = false;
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
}

export async function speakText(
  text,
  { onStart, onComplete, onError, onAutoplayBlocked, interactionId = null } = {}
) {
  const clean = (text || "").trim();
  const iid = interactionId || getActiveInteractionId();
  if (!clean) {
    if (iid) finalizeInteractionPerf(iid, "empty_tts_text");
    onComplete?.();
    return;
  }

  // Increment request ID and abort any previous in-flight /tts request or playing audio
  const requestId = ++activeSpeechRequestId;
  stopSpeaking();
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
        cb?.();
      }
    }, 350);
  };

  try {
    let audio = null;
    let preloadedToPlay = null;

    // Fast-path: If preloaded greeting audio is ready, use it immediately with zero network latency
    if (clean === CANONICAL_KANNADA_GREETING && preloadedGreetingAudio) {
      markPerf(iid, "tts_request_start", { preloaded: true });
      preloadedToPlay = preloadedGreetingAudio;
      preloadedGreetingAudio = null;
      // Pre-fetch next instance for subsequent customer session in background
      setTimeout(() => preloadGreetingAudio(CANONICAL_KANNADA_GREETING), 300);
    } else if (clean === CANONICAL_KANNADA_GREETING && preloadingGreetingPromise) {
      markPerf(iid, "tts_request_start", { preloaded: "inflight" });
      preloadedToPlay = await preloadingGreetingPromise;
      if (preloadedToPlay) {
        preloadedGreetingAudio = null;
        setTimeout(() => preloadGreetingAudio(CANONICAL_KANNADA_GREETING), 300);
      }
    }

    if (requestId !== activeSpeechRequestId || signal.aborted) {
      return;
    }

    if (preloadedToPlay) {
      audio = preloadedToPlay;
      currentAudio = audio;
      markPerf(iid, "tts_response_start", { preloaded: true });
      markPerf(iid, "tts_audio_received", { preloaded: true });
    } else {
      let audioBlob = (clean === CANONICAL_KANNADA_GREETING && preloadedGreetingBlob)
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
          return;
        }

        if (!response.ok) {
          const errText = await response.text().catch(() => "");
          console.error(`[TTS ERROR] Server responded with HTTP ${response.status}: ${errText}`);
          if (requestId !== activeSpeechRequestId || signal.aborted) return;
          if (iid) finalizeInteractionPerf(iid, `tts_http_${response.status}`);
          stopSpeaking();
          onError?.(new Error(`TTS server responded with ${response.status}: ${errText}`));
          return;
        }

        recordBackendPerf(iid, "tts", response.headers?.get?.("X-Perf-Backend"));
        audioBlob = await response.blob();
        if (requestId !== activeSpeechRequestId || signal.aborted) {
          return;
        }

        if (audioBlob.size === 0) {
          throw new Error("Received empty audio stream from TTS");
        }

        // Diagnostic runtime audit logging: Report active TTS engine, voice, and audio size
        console.log(
          `[TTS DIAGNOSTIC] Engine: ${response.headers?.get?.("X-TTS-Engine") || "unknown"}, Voice: ${response.headers?.get?.("X-TTS-Voice") || "default"}, Fallback: ${response.headers?.get?.("X-TTS-Fallback") || "false"}, Size: ${audioBlob.size} bytes`
        );
      }

      currentAudioUrl = URL.createObjectURL(audioBlob);
      audio = new Audio();
      audio.preload = "auto";
      audio.src = currentAudioUrl;
      audio._objectUrl = currentAudioUrl;
      audio._interactionId = iid;
      currentAudio = audio;
      markPerf(iid, "tts_audio_received", { audio_bytes: audioBlob.size });
    }

    if (audio._objectUrl && !currentAudioUrl) {
      currentAudioUrl = audio._objectUrl;
    }

    audio.onplay = () => {
      if (requestId === activeSpeechRequestId) {
        markPerf(iid, "audio_playback_start");
        onStart?.();
      }
    };

    audio.onended = () => {
      if (requestId === activeSpeechRequestId) {
        markPerf(iid, "audio_playback_end");
        if (iid) {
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
      if (iid) finalizeInteractionPerf(iid, "audio_playback_error");
      console.error("[TTS ERROR] HTML5 audio playback error:", err);
      stopSpeaking();
      onError?.(err);
    };

    try {
      await audio.play();
    } catch (playErr) {
      if (requestId !== activeSpeechRequestId || signal.aborted) {
        return;
      }
      if (playErr.name === "AbortError") {
        // Intentionally interrupted or cancelled
        return;
      }
      if (playErr.name === "NotAllowedError") {
        markPerf(iid, "audio_autoplay_blocked");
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
      // Request was superseded or aborted; discard silently
      return;
    }
    if (iid) finalizeInteractionPerf(iid, "tts_exception");
    console.error("[TTS ERROR] Speech synthesis request failed:", err);
    stopSpeaking();
    onError?.(err);
  }
}

function fallbackBrowserSpeech(text, { onStart, onComplete, onError } = {}) {
  if (typeof window === "undefined" || !window.speechSynthesis) {
    onError?.(new Error("Text-to-speech is not supported"));
    onComplete?.();
    return;
  }

  try {
    window.speechSynthesis.cancel();
    window.speechSynthesis.resume();

    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    const isKannada = /[\u0C80-\u0CFF]/.test(text);
    utterance.lang = isKannada ? "kn-IN" : "en-IN";

    // Pick best available voice (prefer kn-IN for Kannada, en-IN for English)
    const voices = window.speechSynthesis.getVoices();
    if (voices && voices.length > 0) {
      let preferredVoice = null;
      if (isKannada) {
        preferredVoice =
          voices.find((v) => v.lang === "kn-IN" || v.lang.startsWith("kn")) ||
          voices.find((v) => v.name.toLowerCase().includes("soumya") || v.name.toLowerCase().includes("kannada"));
      }
      if (!preferredVoice) {
        preferredVoice =
          voices.find((v) => v.lang === "en-IN") ||
          voices.find((v) => v.lang.startsWith("en") && (v.name.includes("Samantha") || v.name.includes("Karen") || v.name.includes("Natural") || v.name.includes("Google"))) ||
          voices.find((v) => v.lang.startsWith("en"));
      }
      if (preferredVoice) {
        utterance.voice = preferredVoice;
      }
    }

    utterance.onstart = () => {
      isSpeakingState = true;
      onStart?.();
    };

    utterance.onend = () => {
      isSpeakingState = false;
      onComplete?.();
    };

    utterance.onerror = (e) => {
      isSpeakingState = false;
      onError?.(e);
      onComplete?.();
    };

    window.speechSynthesis.speak(utterance);
  } catch (e) {
    isSpeakingState = false;
    onError?.(e);
    onComplete?.();
  }
}
