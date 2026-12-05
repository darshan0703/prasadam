/**
 * Authoritative Single English Intelligent Voice Coordinator for Prasadam Kiosk.
 * Coordinates:
 * 1. Persistent singleton microphone stream (AEC / NS / AGC / mono)
 * 2. Continuous Web Audio AnalyserNode + echo-aware adaptive VAD (listening, processing, playback)
 * 3. Rolling 450ms pre-roll + 16-bit PCM mono 16kHz WAV capture
 * 4. Explicit English Whisper STT (/stt?language=en) with AbortController cancellation
 * 5. Two-stage intelligent barge-in (soft-duck -> sustained barge-in or backchannel check -> resume/commit)
 */

import {
  getMicrophone,
  releaseMicrophone,
  hasMicrophone,
  isMicrophoneActive,
} from "./microphoneService";
import { setupAnalyser, cleanupAnalyser } from "./audioAnalyser";
import {
  calibrateNoiseFloor,
  startVoiceDetection,
  stopVoiceDetection,
  resetVAD,
} from "./vadService";
import {
  initPreRollBuffer,
  teardownPreRoll,
  startRecording,
  stopRecording,
  isRecording,
  notifySpeechStarted,
  cleanupRecorder,
  getRecorderPerfSnapshot,
} from "./recorderService";
import { sendAudioToWhisper } from "./whisperService";
import { isValidTranscript } from "./transcriptFilter";
import * as ttsService from "./ttsService";
import { classifyBargeIn } from "./conversationService";
import { VOICE_CALIBRATION } from "./voiceCalibrationConfig";
import { logVoiceEvent } from "./voiceLogger";
import {
  createInteractionId,
  setActiveInteractionId,
  isPerfEnabled,
  recordAuxPerfCall,
  setPerfMarkAt,
} from "../../utils/perfTracker";

const {
  speakText,
  stopSpeaking,
  isSpeaking,
  unlockAudio,
  resumeBlockedAudio,
  registerSpeechStartListener,
  preloadGreetingAudio,
  isGreetingPreloaded,
} = ttsService;

const optTtsCall = (name, ...args) =>
  Object.prototype.hasOwnProperty.call(ttsService, name) && typeof ttsService[name] === "function"
    ? ttsService[name](...args)
    : undefined;

let stopping = false;
let sessionActive = false;
let startingLoop = false;
let listeningActive = false;
let speechTriggered = false;
let processingTurn = false;
let listeningEpoch = 0;
let restartTimer = null;
let activeSttController = null;

let transcriptCallback = null;
let errorCallback = null;
let interruptionHandler = null;
let processingResumeHandler = null;
let silenceCallback = null;
let activeLanguagePreference = "en";
let lastVadTiming = null;

// Keep continuous playback-aware VAD monitoring active for conversation replies,
// while keeping microphone strictly off during the initial startup greeting
registerSpeechStartListener?.(() => {
  if (optTtsCall("isGreetingSpeaking")) {
    stopListening("greeting_speaking");
    return;
  }
  if (!stopping && sessionActive && transcriptCallback) {
    startPlaybackMonitoring();
  }
});

function resolveExplicitSttOverride(preference) {
  if (typeof preference === "string") {
    const norm = preference.trim().toLowerCase();
    if (norm === "en" || norm === "en-in" || norm === "en-us") return "en";
  }
  return "en";
}

function clearRestartTimer() {
  if (restartTimer !== null) {
    clearTimeout(restartTimer);
    restartTimer = null;
  }
}

export function abortActiveStt() {
  if (activeSttController) {
    try {
      activeSttController.abort();
    } catch {
      // Ignore abort errors
    }
    activeSttController = null;
  }
}

function scheduleRearm(delayMs = 200, expectedEpoch = listeningEpoch, options = {}) {
  clearRestartTimer();
  restartTimer = setTimeout(() => {
    restartTimer = null;
    if (
      stopping ||
      !sessionActive ||
      processingTurn ||
      isListening() ||
      expectedEpoch !== listeningEpoch ||
      !transcriptCallback
    ) {
      return;
    }
    if (isSpeaking()) {
      startPlaybackMonitoring();
      return;
    }
    startListening(transcriptCallback, errorCallback, {
      lang: activeLanguagePreference,
      onSilence: silenceCallback,
      ...options,
    }).catch(() => { });
  }, delayMs);
}

export function setInterruptionHandler(handler) {
  interruptionHandler = handler;
}

export function getInterruptionHandler() {
  return interruptionHandler;
}

export function setProcessingResumeHandler(handler) {
  processingResumeHandler = handler;
}

export function isListening() {
  return listeningActive || isRecording();
}

export function isSpeechActive() {
  return speechTriggered;
}

export async function prepareVoiceInput() {
  unlockAudio();
  await getMicrophone();
  await setupAnalyser();
  await initPreRollBuffer().catch(() => false);
  if (!isSpeaking() && !optTtsCall("isGreetingSpeaking")) {
    calibrateNoiseFloor().catch((err) => {
      console.warn("[PRASADAM_VOICE] Noise floor calibration warning:", err);
    });
  }
}

async function _runCaptureLoop({ allowDuringPlayback = false, isBargeIn = false, silenceDelay } = {}) {
  if (isListening() || startingLoop) return;
  if (!allowDuringPlayback && (isSpeaking() || processingTurn)) {
    return;
  }

  stopping = false;
  sessionActive = true;
  startingLoop = true;
  speechTriggered = Boolean(isBargeIn);
  const epoch = ++listeningEpoch;
  clearRestartTimer();

  let bargeInCommitted = false;
  let capturedInterruptedContext = null;

  try {
    await getMicrophone();
    if (stopping || epoch !== listeningEpoch || (!allowDuringPlayback && isSpeaking())) {
      listeningActive = false;
      return;
    }

    await setupAnalyser();
    if (stopping || epoch !== listeningEpoch || (!allowDuringPlayback && isSpeaking())) {
      listeningActive = false;
      return;
    }

    await initPreRollBuffer().catch(() => false);
    if (stopping || epoch !== listeningEpoch || (!allowDuringPlayback && isSpeaking())) {
      listeningActive = false;
      return;
    }

    if (!isSpeaking()) {
      calibrateNoiseFloor().catch(() => { });
    }

    await startRecording({
      isBargeIn,
      onComplete: async ({ blob, mimeType, reason, durationMs }) => {
        stopVoiceDetection();
        listeningActive = false;
        optTtsCall("setPlaybackDucking", false);

        if (stopping || epoch !== listeningEpoch) {
          return;
        }

        if (
          reason === "stop_listening" ||
          reason === "tts_speaking" ||
          reason === "session_teardown" ||
          reason === "speak"
        ) {
          return;
        }

        if (reason === "initial_silence_timeout" && !speechTriggered) {
          if (isSpeaking()) {
            scheduleRearm(60, epoch);
            return;
          }
          silenceCallback?.();
          scheduleRearm(200, epoch);
          return;
        }

        const interactionId = isPerfEnabled() ? createInteractionId("vx") : null;
        if (interactionId) {
          setActiveInteractionId(interactionId);
        }
        const callbackNow = typeof performance !== "undefined" ? performance.now() : null;
        const vadMeta = lastVadTiming;
        lastVadTiming = null;
        const speechEndPerf = vadMeta?.actualSpeechEndPerf ?? callbackNow;
        const vadEndpointPerf = vadMeta?.vadEndpointPerf ?? callbackNow;
        const recSnapshot = getRecorderPerfSnapshot();

        const wasUncommittedPlaybackBurst = allowDuringPlayback && !bargeInCommitted && isSpeaking();
        let preCheckPlayedSnapshot = null;
        if (wasUncommittedPlaybackBurst) {
          preCheckPlayedSnapshot = optTtsCall("getPlayedSpeechSnapshot") || { spokenText: "", fullText: "" };
          optTtsCall("pausePlaybackForVerification");
        }

        processingTurn = true;
        abortActiveStt();
        const sttController = new AbortController();
        activeSttController = sttController;

        try {
          if (!blob || blob.size <= VOICE_CALIBRATION.RECORDER.minAudioBytes) {
            processingTurn = false;
            if (wasUncommittedPlaybackBurst) {
              optTtsCall("resumePausedPlayback");
              scheduleRearm(60, epoch);
              return;
            }
            silenceCallback?.();
            scheduleRearm(250, epoch);
            return;
          }

          const languageOverride = resolveExplicitSttOverride(activeLanguagePreference);
          const sttResult = await sendAudioToWhisper(blob, {
            language: languageOverride,
            interactionId,
            signal: sttController.signal,
          });

          if (activeSttController === sttController) {
            activeSttController = null;
          }

          if (stopping || sttResult.cancelled || epoch !== listeningEpoch) {
            processingTurn = false;
            return;
          }

          const resolvedTranscript = (sttResult.text || "").trim();
          const transcriptReadyPerf =
            typeof performance !== "undefined" ? performance.now() : null;

          if (!sttResult.success && sttResult.error) {
            processingTurn = false;
            if (wasUncommittedPlaybackBurst) {
              optTtsCall("resumePausedPlayback");
              scheduleRearm(100, epoch);
              return;
            }
            errorCallback?.(sttResult.error);
            return;
          }

          if (!sttResult.success && sttResult.message && !resolvedTranscript) {
            processingTurn = false;
            if (wasUncommittedPlaybackBurst) {
              optTtsCall("resumePausedPlayback");
              scheduleRearm(100, epoch);
              return;
            }
            errorCallback?.(new Error(sttResult.message));
            return;
          }

          const lowConfNoise = Boolean(
            sttResult.uncertain &&
            typeof sttResult.no_speech_prob === "number" &&
            sttResult.no_speech_prob > 0.6
          );
          if (!isValidTranscript(resolvedTranscript) || (wasUncommittedPlaybackBurst && lowConfNoise)) {
            logVoiceEvent("TRANSCRIPT_IGNORED_NON_SPEECH", {
              reason,
              chars: resolvedTranscript.length,
              wasUncommittedPlaybackBurst,
            });
            processingTurn = false;
            if (wasUncommittedPlaybackBurst) {
              optTtsCall("resumePausedPlayback");
              scheduleRearm(80, epoch);
              return;
            }
            silenceCallback?.({
              emptyOrUncertain: true,
              uncertain: Boolean(sttResult.uncertain),
              transcript: resolvedTranscript,
            });
            scheduleRearm(250, epoch);
            return;
          }

          if (wasUncommittedPlaybackBurst) {
            const bargeCheck = await classifyBargeIn(
              resolvedTranscript,
              preCheckPlayedSnapshot?.spokenText || "",
              { signal: sttController.signal }
            );
            if (stopping || epoch !== listeningEpoch) {
              processingTurn = false;
              return;
            }
            if (bargeCheck?.decision === "BACKCHANNEL") {
              logVoiceEvent("BACKCHANNEL_SUPPRESSED", {
                transcript: resolvedTranscript,
              });
              processingTurn = false;
              optTtsCall("resumePausedPlayback");
              scheduleRearm(80, epoch);
              return;
            }
            stopSpeaking();
            capturedInterruptedContext =
              optTtsCall("consumeLastInterruptedSpeech") || preCheckPlayedSnapshot;
            bargeInCommitted = true;
            interruptionHandler?.({
              type: "confirmed_short_barge_in",
              transcript: resolvedTranscript,
              interruptedContext: capturedInterruptedContext,
            });
          }

          if (interactionId && speechEndPerf !== null && transcriptReadyPerf !== null) {
            const recStartPerf = recSnapshot?.recordingStartedPerf ?? speechEndPerf;
            const firstSpeechPerf = recSnapshot?.firstSpeechPerf ?? speechEndPerf;
            setPerfMarkAt(interactionId, "recording_start", recStartPerf, {
              modality: "voice",
              pipeline: "english_unified",
            });
            setPerfMarkAt(interactionId, "speech_end", speechEndPerf, {
              vad_endpoint_delay_ms:
                vadEndpointPerf !== null && speechEndPerf !== null
                  ? Number(Math.max(0, vadEndpointPerf - speechEndPerf).toFixed(3))
                  : null,
            });
            if (vadEndpointPerf !== null) {
              setPerfMarkAt(interactionId, "vad_silence_fired", vadEndpointPerf);
            }
            setPerfMarkAt(interactionId, "transcript_ready", transcriptReadyPerf, {
              used_backend_whisper: true,
              detected_language: sttResult.detected_language,
            });
            recordAuxPerfCall(
              "voice_recognition_capture",
              transcriptReadyPerf - firstSpeechPerf,
              {
                recording_to_speech_end_ms: Number(
                  Math.max(0, speechEndPerf - recStartPerf).toFixed(3)
                ),
                speech_end_to_transcript_ms: Number(
                  Math.max(0, transcriptReadyPerf - speechEndPerf).toFixed(3)
                ),
                used_backend_whisper: true,
                detected_language: sttResult.detected_language,
                stt_model: sttResult.model,
              },
              interactionId
            );
          }

          const sttMetadata = {
            model: sttResult.model,
            detected_language: sttResult.detected_language,
            language_probability: sttResult.language_probability,
            language_detection_method: sttResult.language_detection_method,
            uncertain: sttResult.uncertain,
            avg_logprob: sttResult.avg_logprob,
            no_speech_prob: sttResult.no_speech_prob,
            stt_latency_ms: sttResult.stt_latency_ms,
          };

          processingTurn = false;
          logVoiceEvent("FINAL_TRANSCRIPT_READY", {
            durationMs,
            detectedLanguage: sttResult.detected_language,
            uncertain: sttResult.uncertain,
            model: sttResult.model,
            bargeInCommitted,
          });

          transcriptCallback?.(resolvedTranscript, {
            interactionId,
            detectedLanguage: sttResult.detected_language,
            sttMetadata,
            usedBackendStt: true,
            mimeType,
            durationMs,
            reason,
            interruptedAssistantContext: capturedInterruptedContext,
            recordingStartedPerf: recSnapshot?.recordingStartedPerf ?? null,
            firstTranscriptPerf: recSnapshot?.firstSpeechPerf ?? null,
            speechEndPerf,
            transcriptReadyPerf,
          });
        } catch (err) {
          processingTurn = false;
          if (err?.name === "AbortError") {
            return;
          }
          if (wasUncommittedPlaybackBurst) {
            optTtsCall("resumePausedPlayback");
            scheduleRearm(100, epoch);
            return;
          }
          if (!stopping && epoch === listeningEpoch) {
            errorCallback?.(err);
          }
        }
      },
      onError: (err) => {
        stopVoiceDetection();
        listeningActive = false;
        processingTurn = false;
        if (!stopping && epoch === listeningEpoch) {
          errorCallback?.(err);
        }
      },
    });

    if (stopping || epoch !== listeningEpoch || (!allowDuringPlayback && isSpeaking())) {
      await stopRecording("session_teardown");
      return;
    }

    startVoiceDetection({
      isBargeIn,
      silenceDelay: silenceDelay ?? VOICE_CALIBRATION.VAD.silenceDelayMs,
      isPlaybackActive: () => isSpeaking(),
      getPlaybackLevel: () => optTtsCall("getCurrentPlaybackLevel") ?? 0,
      shouldDetect: () =>
        !stopping && epoch === listeningEpoch && isRecording() && (allowDuringPlayback || !isSpeaking()),
      onSpeechDetected: ({ playbackActive } = {}) => {
        if (stopping || epoch !== listeningEpoch) return;
        speechTriggered = true;
        notifySpeechStarted();
        if (playbackActive) {
          optTtsCall("setPlaybackDucking", true);
        }
      },
      onSustainedBargeIn: () => {
        if (stopping || epoch !== listeningEpoch || bargeInCommitted) return;
        bargeInCommitted = true;
        stopSpeaking();
        capturedInterruptedContext = optTtsCall("consumeLastInterruptedSpeech") || null;
        interruptionHandler?.({
          type: "hard_barge_in",
          interruptedContext: capturedInterruptedContext,
        });
      },
      onSilence: (vadTiming = null) => {
        if (stopping || epoch !== listeningEpoch) return;
        lastVadTiming = vadTiming || null;
        stopRecording("energy_vad_silence");
      },
    });

    listeningActive = true;
    logVoiceEvent("UNIFIED_LISTENING_STARTED", {
      epoch,
      preference: activeLanguagePreference,
      hasMic: hasMicrophone(),
      allowDuringPlayback,
    });
  } catch (err) {
    stopVoiceDetection();
    cleanupRecorder();
    listeningActive = false;
    processingTurn = false;
    if (!stopping && epoch === listeningEpoch) {
      errorCallback?.(err);
    }
  } finally {
    startingLoop = false;
  }
}

export async function startListening(callback, onError, options = {}) {
  if (isListening() || isSpeaking() || processingTurn) {
    return;
  }

  if (callback) {
    transcriptCallback = callback;
  }
  if (onError) {
    errorCallback = onError;
  }

  const requestedPref =
    typeof options === "string"
      ? options
      : options?.lang ?? options?.languagePreference;
  if (requestedPref !== undefined) {
    activeLanguagePreference = requestedPref || "en";
  }

  if (options?.onSilence !== undefined) {
    silenceCallback = options.onSilence ?? null;
  }
  const silenceDelay = options?.silenceDelay ?? VOICE_CALIBRATION.VAD.silenceDelayMs;
  const isBargeIn = Boolean(options?.isBargeIn);

  return _runCaptureLoop({ allowDuringPlayback: false, isBargeIn, silenceDelay });
}

export async function startPlaybackMonitoring() {
  if (stopping || !sessionActive || !transcriptCallback || optTtsCall("isGreetingSpeaking")) return;
  stopVoiceDetection();
  if (processingTurn) {
    processingTurn = false;
  }
  if (isListening()) {
    return;
  }
  return _runCaptureLoop({
    allowDuringPlayback: true,
    isBargeIn: false,
    silenceDelay: VOICE_CALIBRATION.VAD.silenceDelayMs,
  });
}

export function startProcessingSpeechWatch(onResumeSpeech) {
  if (onResumeSpeech) {
    processingResumeHandler = onResumeSpeech;
  }
  if (stopping || !sessionActive || isSpeaking() || isListening()) return;
  const watchEpoch = listeningEpoch;
  startVoiceDetection({
    isBargeIn: false,
    isPlaybackActive: () => false,
    shouldDetect: () =>
      !stopping && sessionActive && !isSpeaking() && !isListening() && watchEpoch === listeningEpoch,
    onSpeechDetected: () => {
      if (stopping || watchEpoch !== listeningEpoch) return;
      stopVoiceDetection();
      abortActiveStt();
      processingResumeHandler?.();
    },
  });
}

/**
 * Updates language preference cleanly while keeping the shared capture stream intact.
 */
export function updateListeningLanguage(languagePreference) {
  activeLanguagePreference = languagePreference || "en";
  logVoiceEvent("LANGUAGE_PREFERENCE_UPDATED", {
    preference: activeLanguagePreference,
    listening: isListening(),
  });
  return isListening();
}

export function stopListening(reason = "stop_listening") {
  listeningEpoch++;
  clearRestartTimer();
  abortActiveStt();
  startingLoop = false;
  listeningActive = false;
  speechTriggered = false;
  processingTurn = false;
  stopVoiceDetection();
  stopRecording(reason).catch(() => { });
  cleanupRecorder();
}

export function speak(text, onComplete, options = {}) {
  stopListening("speak");

  speakText(text, {
    interactionId: options.interactionId,
    isGreeting: Boolean(options.isGreeting),
    onStart: () => {
      options.onStart?.();
    },
    onComplete: () => {
      if (onComplete) onComplete();
    },
    onError: (err) => {
      options.onError?.(err);
      if (onComplete) onComplete();
    },
    onAutoplayBlocked: options.onAutoplayBlocked,
  });
}

export function stopVoiceSession() {
  stopping = true;
  sessionActive = false;
  listeningEpoch++;
  clearRestartTimer();
  abortActiveStt();
  startingLoop = false;
  listeningActive = false;
  speechTriggered = false;
  processingTurn = false;

  stopVoiceDetection();
  stopRecording("session_teardown").catch(() => { });
  cleanupRecorder();
  teardownPreRoll();
  resetVAD();
  cleanupAnalyser().catch(() => { });
  stopSpeaking();
  releaseMicrophone();

  transcriptCallback = null;
  errorCallback = null;
  silenceCallback = null;
  interruptionHandler = null;
  processingResumeHandler = null;
  activeLanguagePreference = "en";

  logVoiceEvent("UNIFIED_SESSION_STOPPED");
}

export {
  stopSpeaking,
  isSpeaking,
  unlockAudio,
  resumeBlockedAudio,
  isMicrophoneActive,
  hasMicrophone,
  preloadGreetingAudio,
  isGreetingPreloaded,
};
