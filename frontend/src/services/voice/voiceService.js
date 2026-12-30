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
  setMicDisconnectedHandler,
} from "./microphoneService";
import { setupAnalyser, cleanupAnalyser, getAudioPipelineDiagnostics } from "./audioAnalyser";
import {
  calibrateNoiseFloor,
  startVoiceDetection,
  stopVoiceDetection,
  resetVAD,
  destroyVAD,
  ensureVadProviderReady,
  getVadProviderStatus,
  qualifySpeechUtterance,
} from "./vadService";
import {
  initPreRollBuffer,
  teardownPreRoll,
  clearPreRollBuffer,
  startRecording,
  stopRecording,
  isRecording,
  notifySpeechStarted,
  cleanupRecorder,
  getRecorderPerfSnapshot,
} from "./recorderService";
import { sendAudioToWhisper, sendPartialAudioToWhisper } from "./whisperService";
import { validateWhisperTranscript } from "./transcriptFilter";
import * as ttsService from "./ttsService";
import { classifyBargeIn } from "./conversationService";
import { VOICE_CALIBRATION } from "./voiceCalibrationConfig";
import { isVoiceDebugEnabled, logVoiceEvent } from "./voiceLogger";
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
let captureAllowDuringPlayback = false;
let processingWatchActive = false;
let speechTriggered = false;
let processingTurn = false;
let listeningEpoch = 0;
let restartTimer = null;
let activeSttController = null;
let micRecoveryInFlight = false;
let playbackRearmInFlight = false;

let transcriptCallback = null;
let errorCallback = null;
let interruptionHandler = null;
let processingResumeHandler = null;
let silenceCallback = null;
let activeLanguagePreference = "en";
let lastVadTiming = null;
let sttSubmissionInFlight = false;
let pendingRearmRequest = null;
const submittedUtteranceIds = new Set();

function recordSubmittedUtteranceId(utteranceId) {
  if (!utteranceId) return;
  submittedUtteranceIds.add(utteranceId);
  if (submittedUtteranceIds.size > 50) {
    const first = submittedUtteranceIds.values().next().value;
    submittedUtteranceIds.delete(first);
  }
}

function markPostTtsEchoWindow(reason = "tts_ended") {
  clearPreRollBuffer(reason);
}

// Keep continuous playback-aware VAD monitoring active throughout all assistant speech,
// including the initial startup greeting, so customers can barge in immediately.
registerSpeechStartListener?.(() => {
  if (!stopping && sessionActive && transcriptCallback) {
    startPlaybackMonitoring();
  }
});

setMicDisconnectedHandler?.(async (disconnectErr) => {
  if (stopping || !sessionActive || micRecoveryInFlight) {
    return;
  }
  micRecoveryInFlight = true;
  const activeTranscriptCb = transcriptCallback;
  const activeErrCb = errorCallback;
  const activeSilenceCb = silenceCallback;
  const activePref = activeLanguagePreference;

  stopListening("mic_disconnected");
  try {
    await getMicrophone();
    if (stopping || !sessionActive || !hasMicrophone()) {
      throw disconnectErr || new Error("Microphone was disconnected.");
    }
    await setupAnalyser();
    await initPreRollBuffer().catch(() => false);
    if (!stopping && sessionActive && activeTranscriptCb && !isSpeaking() && !processingTurn) {
      logVoiceEvent("VOICE_STATE_RECOVERED", {
        reason: "mic_reconnected",
        listeningEpoch,
      });
      startListening(activeTranscriptCb, activeErrCb, {
        lang: activePref,
        onSilence: activeSilenceCb,
      }).catch((err) => activeErrCb?.(err));
    }
  } catch (err) {
    if (!stopping && sessionActive) {
      activeErrCb?.(err || disconnectErr);
    }
  } finally {
    micRecoveryInFlight = false;
  }
});

function resolveExplicitSttOverride(preference) {
  if (preference === null) return null;
  if (typeof preference === "string") {
    const norm = preference.trim().toLowerCase();
    if (norm === "kn" || norm === "kn-in" || norm === "kannada") return "kn";
    if (norm === "auto" || norm === "multilingual") return null;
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

let activePartialSttController = null;

export function abortActivePartialStt() {
  if (activePartialSttController) {
    try {
      activePartialSttController.abort();
    } catch {
      // Ignore abort errors
    }
    activePartialSttController = null;
  }
}

export function abortActiveStt() {
  abortActivePartialStt();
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
    }).catch((err) => {
      logVoiceEvent("LISTENING_REARM_FAILED", {
        epoch: expectedEpoch,
        reason: "schedule_rearm_start_error",
        error: err?.message || String(err),
      });
    });
  }, delayMs);
}

export function setInterruptionHandler(handler) {
  interruptionHandler = handler;
}

export function isListening() {
  return listeningActive || isRecording();
}

export async function prepareVoiceInput(options = {}) {
  unlockAudio();
  await getMicrophone();
  await setupAnalyser();
  await initPreRollBuffer().catch(() => false);
  ensureVadProviderReady(options).catch(() => { });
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
  captureAllowDuringPlayback = Boolean(allowDuringPlayback);
  processingWatchActive = false;
  speechTriggered = Boolean(isBargeIn);
  const epoch = ++listeningEpoch;
  clearRestartTimer();
  pendingRearmRequest = null;

  logVoiceEvent("LISTENING_REARM_STARTED", {
    epoch,
    allowDuringPlayback: Boolean(allowDuringPlayback),
    isBargeIn: Boolean(isBargeIn),
    silenceDelay: silenceDelay ?? VOICE_CALIBRATION.VAD.silenceDelayMs,
  });

  let bargeInCommitted = false;
  let capturedInterruptedContext = null;
  let postStartSpeechConfirmed = Boolean(isBargeIn);

  try {
    await getMicrophone();
    if (!hasMicrophone()) {
      throw new Error("No active microphone track is available.");
    }
    if (stopping || epoch !== listeningEpoch || (!allowDuringPlayback && isSpeaking())) {
      listeningActive = false;
      captureAllowDuringPlayback = false;
      return;
    }
    if (allowDuringPlayback && !isSpeaking()) {
      listeningActive = false;
      captureAllowDuringPlayback = false;
      startingLoop = false;
      if (sessionActive && transcriptCallback && !processingTurn) {
        scheduleRearm(20, listeningEpoch);
      }
      return;
    }

    await setupAnalyser();
    if (stopping || epoch !== listeningEpoch || (!allowDuringPlayback && isSpeaking())) {
      listeningActive = false;
      captureAllowDuringPlayback = false;
      return;
    }
    if (allowDuringPlayback && !isSpeaking()) {
      listeningActive = false;
      captureAllowDuringPlayback = false;
      startingLoop = false;
      if (sessionActive && transcriptCallback && !processingTurn) {
        scheduleRearm(20, listeningEpoch);
      }
      return;
    }

    await initPreRollBuffer().catch(() => false);
    if (stopping || epoch !== listeningEpoch || (!allowDuringPlayback && isSpeaking())) {
      listeningActive = false;
      captureAllowDuringPlayback = false;
      return;
    }
    if (allowDuringPlayback && !isSpeaking()) {
      listeningActive = false;
      captureAllowDuringPlayback = false;
      startingLoop = false;
      if (sessionActive && transcriptCallback && !processingTurn) {
        scheduleRearm(20, listeningEpoch);
      }
      return;
    }

    if (!isSpeaking()) {
      calibrateNoiseFloor().catch(() => { });
    }

    // Never allow a lingering previous recorder instance to block Turn 2 startRecording()
    if (isRecording()) {
      await stopRecording("superseded_rearm").catch(() => { });
      cleanupRecorder();
    }

    const captureUtteranceId = `utt_cap_${epoch}_${Date.now().toString(36)}`;

    await startRecording({
      isBargeIn,
      deferCaptureUntilSpeech: !isBargeIn,
      enableSilenceTimeout: !allowDuringPlayback && !isBargeIn,
      onPartialAudio: !isBargeIn && !allowDuringPlayback
        ? ({ blob, sequence }) => {
          if (stopping || epoch !== listeningEpoch || sttSubmissionInFlight) return;
          abortActivePartialStt();
          const partialCtrl = new AbortController();
          activePartialSttController = partialCtrl;
          const languageOverride = resolveExplicitSttOverride(activeLanguagePreference);
          sendPartialAudioToWhisper(blob, {
            language: languageOverride,
            utteranceId: captureUtteranceId,
            transcriptVersion: sequence,
            signal: partialCtrl.signal,
          }).catch(() => { });
        }
        : null,
      onComplete: async ({ blob, mimeType, reason, durationMs }) => {
        abortActivePartialStt();
        stopVoiceDetection();
        listeningActive = false;
        captureAllowDuringPlayback = false;
        optTtsCall("setPlaybackDucking", false);

        if (stopping || epoch !== listeningEpoch) {
          return;
        }

        if (
          reason === "stop_listening" ||
          reason === "tts_speaking" ||
          reason === "session_teardown" ||
          reason === "speak" ||
          reason === "playback_completed_rearm" ||
          reason === "mic_disconnected"
        ) {
          return;
        }

        if (reason === "initial_silence_timeout" && (!speechTriggered || !postStartSpeechConfirmed)) {
          if (isSpeaking()) {
            scheduleRearm(60, epoch);
            return;
          }
          silenceCallback?.();
          scheduleRearm(200, epoch);
          return;
        }

        if (sttSubmissionInFlight) {
          logVoiceEvent("STT_DUPLICATE_SUBMISSION_PREVENTED", {
            epoch,
            reason,
          });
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
        const isTurnBargeIn = Boolean(wasUncommittedPlaybackBurst || bargeInCommitted);

        // Phase 2: Pre-STT Customer Speech Qualification Gate
        const qualification = qualifySpeechUtterance(vadMeta, {
          durationMs,
          isBargeIn: isTurnBargeIn,
        });
        const utteranceId = qualification.utteranceId;

        if (submittedUtteranceIds.has(utteranceId)) {
          logVoiceEvent("STT_DUPLICATE_SUBMISSION_PREVENTED", {
            utteranceId,
            epoch,
            reason: "duplicate_utterance_id",
          });
          return;
        }

        if (!qualification.qualified) {
          logVoiceEvent("SPEECH_QUALIFICATION_REJECTED", {
            utteranceId,
            stage: "pre_stt_gate",
            reasons: qualification.reasons,
            ...qualification.metrics,
            wasUncommittedPlaybackBurst,
          });
          if (wasUncommittedPlaybackBurst) {
            logVoiceEvent("BARGE_IN_REJECTED", {
              utteranceId,
              reason: "speech_qualification_rejected",
              reasons: qualification.reasons,
            });
            scheduleRearm(60, epoch);
            return;
          }
          silenceCallback?.({
            emptyOrUncertain: true,
            qualificationRejected: true,
            rejectionReasons: qualification.reasons,
          });
          scheduleRearm(180, epoch);
          return;
        }

        logVoiceEvent("UTTERANCE_QUALIFIED", {
          utteranceId,
          epoch,
          ...qualification.metrics,
        });
        logVoiceEvent("SPEECH_QUALIFICATION_PASSED", {
          utteranceId,
          ...qualification.metrics,
        });

        let preCheckPlayedSnapshot = null;
        if (wasUncommittedPlaybackBurst) {
          preCheckPlayedSnapshot = optTtsCall("getPlayedSpeechSnapshot") || { spokenText: "", fullText: "" };
          optTtsCall("pausePlaybackForVerification");
        }

        processingTurn = true;
        sttSubmissionInFlight = true;
        recordSubmittedUtteranceId(utteranceId);
        abortActiveStt();
        const sttController = new AbortController();
        activeSttController = sttController;

        try {
          if (!blob || blob.size <= VOICE_CALIBRATION.RECORDER.minAudioBytes) {
            processingTurn = false;
            sttSubmissionInFlight = false;
            logVoiceEvent("SPEECH_QUALIFICATION_REJECTED", {
              utteranceId,
              stage: "empty_wav_payload",
              reasons: ["empty_or_short_audio"],
              bytes: blob?.size || 0,
            });
            if (wasUncommittedPlaybackBurst) {
              logVoiceEvent("BARGE_IN_REJECTED", {
                utteranceId,
                reason: "empty_or_short_audio",
                bytes: blob?.size || 0,
              });
              optTtsCall("resumePausedPlayback");
              scheduleRearm(60, epoch);
              return;
            }
            silenceCallback?.();
            scheduleRearm(250, epoch);
            return;
          }

          const languageOverride = resolveExplicitSttOverride(activeLanguagePreference);
          logVoiceEvent("STT_STARTED", {
            utteranceId,
            epoch,
            bytes: blob.size,
            durationMs,
            language: languageOverride || "auto",
            isBargeIn: wasUncommittedPlaybackBurst,
            interactionId,
          });
          logVoiceEvent("STT_SUBMITTED", {
            utteranceId,
            bytes: blob.size,
            durationMs,
            language: languageOverride || "auto",
            isBargeIn: wasUncommittedPlaybackBurst,
            interactionId,
          });
          const sttResult = await sendAudioToWhisper(blob, {
            language: languageOverride,
            interactionId,
            utteranceId: captureUtteranceId,
            signal: sttController.signal,
          });

          logVoiceEvent("STT_COMPLETED", {
            utteranceId,
            epoch,
            success: Boolean(sttResult?.success),
            cancelled: Boolean(sttResult?.cancelled),
            chars: (sttResult?.text || "").trim().length,
            detectedLanguage: sttResult?.detected_language || null,
            avgLogprob: sttResult?.avg_logprob ?? null,
            noSpeechProb: sttResult?.no_speech_prob ?? null,
            sttLatencyMs: sttResult?.stt_latency_ms ?? null,
          });

          if (activeSttController === sttController) {
            activeSttController = null;
          }
          sttSubmissionInFlight = false;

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

          // Phase 3: Pre-LLM Transcript Validation Gate (confidence, completeness, non-speech)
          const validation = validateWhisperTranscript(sttResult, {
            durationMs,
            isBargeIn: isTurnBargeIn,
            qualification,
          });

          if (!validation.valid) {
            logVoiceEvent("TRANSCRIPT_VALIDATION_REJECTED", {
              utteranceId,
              reasons: validation.reasons,
              ...validation.metrics,
              wasUncommittedPlaybackBurst,
            });
            logVoiceEvent("TRANSCRIPT_IGNORED_NON_SPEECH", {
              reason,
              chars: resolvedTranscript.length,
              wasUncommittedPlaybackBurst,
              validationReasons: validation.reasons,
            });
            processingTurn = false;
            if (wasUncommittedPlaybackBurst) {
              logVoiceEvent("BARGE_IN_REJECTED", {
                utteranceId,
                reason: validation.reasons.join(",") || "invalid_or_empty_transcript",
                chars: resolvedTranscript.length,
              });
              optTtsCall("resumePausedPlayback");
              scheduleRearm(80, epoch);
              return;
            }
            silenceCallback?.({
              emptyOrUncertain: true,
              uncertain: Boolean(sttResult.uncertain),
              transcript: resolvedTranscript,
              rejectionReasons: validation.reasons,
            });
            scheduleRearm(250, epoch);
            return;
          }

          logVoiceEvent("TRANSCRIPT_VALIDATION_PASSED", {
            utteranceId,
            ...validation.metrics,
            detectedLanguage: sttResult.detected_language,
            model: sttResult.model,
          });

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
              logVoiceEvent("BARGE_IN_REJECTED", {
                reason: "backchannel_only",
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
            utterance_id: utteranceId,
            utterance_qualified: true,
            transcript_validated: true,
            qualification_metrics: qualification.metrics,
          };

          logVoiceEvent("FINAL_TRANSCRIPT_READY", {
            utteranceId,
            durationMs,
            detectedLanguage: sttResult.detected_language,
            uncertain: sttResult.uncertain,
            model: sttResult.model,
            bargeInCommitted,
          });
          logVoiceEvent("TRANSCRIPT_SUBMITTED", {
            utteranceId,
            interactionId,
            epoch,
            chars: resolvedTranscript.length,
            detectedLanguage: sttResult.detected_language,
            bargeInCommitted,
          });

          // Hold processingTurn across async callback handoff so concurrent chatter cannot enter before executeAgentTurn locks
          try {
            await Promise.resolve(
              transcriptCallback?.(resolvedTranscript, {
                interactionId,
                utteranceId,
                utteranceQualified: true,
                transcriptValidated: true,
                qualificationMetrics: qualification.metrics,
                detectedLanguage: sttResult.detected_language,
                sttMetadata,
                usedBackendStt: true,
                mimeType,
                durationMs,
                reason,
                bargeInCommitted: Boolean(bargeInCommitted),
                interruptedAssistantContext: capturedInterruptedContext,
                recordingStartedPerf: recSnapshot?.recordingStartedPerf ?? null,
                firstTranscriptPerf: recSnapshot?.firstSpeechPerf ?? null,
                speechEndPerf,
                transcriptReadyPerf,
              })
            );
          } finally {
            processingTurn = false;
            if (
              pendingRearmRequest &&
              !stopping &&
              sessionActive &&
              !isSpeaking() &&
              !isListening() &&
              !startingLoop
            ) {
              const deferred = pendingRearmRequest;
              pendingRearmRequest = null;
              scheduleRearm(20, listeningEpoch, deferred);
            }
          }
        } catch (err) {
          processingTurn = false;
          sttSubmissionInFlight = false;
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
      captureAllowDuringPlayback = false;
      await stopRecording("session_teardown");
      return;
    }

    if (isBargeIn) {
      notifySpeechStarted({ isBargeIn: true });
    }

    ensureVadProviderReady().catch(() => { });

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
        postStartSpeechConfirmed = true;
        notifySpeechStarted({ isBargeIn: Boolean(playbackActive) });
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

    if (!hasMicrophone()) {
      throw new Error("No active microphone track is available.");
    }

    listeningActive = true;
    logVoiceEvent("UNIFIED_LISTENING_STARTED", {
      epoch,
      preference: activeLanguagePreference,
      hasMic: true,
      allowDuringPlayback,
    });
  } catch (err) {
    stopVoiceDetection();
    cleanupRecorder();
    listeningActive = false;
    captureAllowDuringPlayback = false;
    processingTurn = false;
    logVoiceEvent("LISTENING_REARM_FAILED", {
      epoch,
      allowDuringPlayback: Boolean(allowDuringPlayback),
      error: err?.message || String(err),
    });
    if (!stopping && epoch === listeningEpoch) {
      errorCallback?.(err);
    }
  } finally {
    startingLoop = false;
  }
}

export async function startListening(callback, onError, options = {}) {
  if (callback) {
    transcriptCallback = callback;
  }
  if (onError) {
    errorCallback = onError;
  }
  if (typeof options?.onInterruption === "function") {
    interruptionHandler = options.onInterruption;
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

  if (isSpeaking()) {
    logVoiceEvent("LISTENING_REARM_FAILED", {
      epoch: listeningEpoch,
      reason: "blocked_tts_still_speaking",
    });
    return;
  }

  if (processingTurn) {
    pendingRearmRequest = { silenceDelay, isBargeIn };
    logVoiceEvent("LISTENING_REARM_REQUESTED", {
      epoch: listeningEpoch,
      deferred: true,
      reason: "processing_turn_active",
    });
    return;
  }

  if (isListening() || startingLoop) {
    // Transition ANY playback-monitoring session (including cases where echo/noise set
    // speechTriggered or playback monitor was mid-startup) cleanly into normal listening.
    if (captureAllowDuringPlayback && !playbackRearmInFlight) {
      playbackRearmInFlight = true;
      try {
        listeningEpoch++;
        clearRestartTimer();
        stopVoiceDetection();
        startingLoop = false;
        listeningActive = false;
        captureAllowDuringPlayback = false;
        speechTriggered = false;
        await stopRecording("playback_completed_rearm").catch(() => { });
        cleanupRecorder();
        markPostTtsEchoWindow("post_tts_echo_flush");
      } finally {
        playbackRearmInFlight = false;
      }
      if (stopping || isSpeaking() || processingTurn || isListening() || startingLoop) {
        logVoiceEvent("LISTENING_REARM_FAILED", {
          epoch: listeningEpoch,
          reason: "blocked_after_playback_teardown",
          stopping,
          isSpeaking: isSpeaking(),
          processingTurn,
          isListening: isListening(),
          startingLoop,
        });
        return;
      }
    } else {
      return;
    }
  }

  return _runCaptureLoop({ allowDuringPlayback: false, isBargeIn, silenceDelay });
}

export function primeListeningSession(callback, onError, options = {}) {
  if (callback) {
    transcriptCallback = callback;
  }
  if (onError) {
    errorCallback = onError;
  }
  if (typeof options?.onInterruption === "function") {
    interruptionHandler = options.onInterruption;
  }
  if (options?.onSilence !== undefined) {
    silenceCallback = options.onSilence ?? null;
  }
  const requestedPref =
    typeof options === "string"
      ? options
      : options?.lang ?? options?.languagePreference;
  if (requestedPref !== undefined) {
    activeLanguagePreference = requestedPref || "en";
  }
  stopping = false;
  sessionActive = true;
}

export async function startPlaybackMonitoring() {
  if (stopping || !sessionActive || !transcriptCallback) return;
  processingWatchActive = false;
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
  processingWatchActive = true;
  const watchEpoch = listeningEpoch;
  startVoiceDetection({
    isBargeIn: false,
    confirmMs: VOICE_CALIBRATION.VAD.processingWatchConfirmMs,
    speechMargin: VOICE_CALIBRATION.THRESHOLDS.processingWatchMargin,
    minThreshold: VOICE_CALIBRATION.THRESHOLDS.processingWatchMinThreshold,
    isPlaybackActive: () => false,
    shouldDetect: () =>
      processingWatchActive &&
      !stopping &&
      sessionActive &&
      !isSpeaking() &&
      !isListening() &&
      watchEpoch === listeningEpoch,
    onSpeechDetected: () => {
      if (!processingWatchActive || stopping || watchEpoch !== listeningEpoch) return;
      processingWatchActive = false;
      stopVoiceDetection();
      abortActiveStt();
      processingResumeHandler?.();
    },
  });
}

export function stopProcessingSpeechWatch() {
  processingWatchActive = false;
  if (!isListening()) {
    stopVoiceDetection();
  }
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
  captureAllowDuringPlayback = false;
  processingWatchActive = false;
  speechTriggered = false;
  processingTurn = false;
  sttSubmissionInFlight = false;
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
      markPostTtsEchoWindow("post_tts_speak_end");
      if (onComplete) onComplete();
    },
    onError: (err) => {
      markPostTtsEchoWindow("post_tts_speak_error");
      options.onError?.(err);
      if (onComplete) onComplete();
    },
    onAutoplayBlocked: options.onAutoplayBlocked,
  });
}

const _EXPECTED_TEARDOWN_REASONS = new Set([
  "home_screen_mount_reset",
  "touch_to_start_reset",
  "provider_unmount_cleanup",
  "stop_voice_conversation",
  "reset_conversation_session",
  "unspecified_session_teardown",
]);

export function stopVoiceSession(diagnostics = {}) {
  const diag =
    typeof diagnostics === "string"
      ? { reason: diagnostics }
      : diagnostics && typeof diagnostics === "object"
        ? diagnostics
        : {};
  const reason = diag.reason || "unspecified_session_teardown";
  const debugEnabled = isVoiceDebugEnabled();
  const isFailureTeardown = Boolean(
    diag.isError ||
    diag.error ||
    (!_EXPECTED_TEARDOWN_REASONS.has(reason) && /fail|error|disconnect|lost/i.test(String(reason)))
  );
  const stackTrace =
    debugEnabled || isFailureTeardown
      ? typeof diag.stack === "string" && diag.stack.trim()
        ? diag.stack
        : new Error("stopVoiceSession caller stack").stack || ""
      : undefined;
  const currentRoute =
    diag.route ??
    (typeof window !== "undefined" && window.location
      ? `${window.location.pathname}${window.location.search}`
      : null);
  const teardownDiagnostics = {
    caller: diag.caller || "voiceService.stopVoiceSession(direct)",
    reason,
    ...(stackTrace ? { stack: stackTrace } : {}),
    sessionEpoch: diag.sessionEpoch ?? null,
    listeningEpoch,
    voiceState: diag.voiceState ?? null,
    turnPhase: diag.turnPhase ?? null,
    processingTurn: Boolean(processingTurn),
    isSpeaking: Boolean(isSpeaking()),
    isListening: Boolean(isListening()),
    pendingRearmRequest: pendingRearmRequest ? { ...pendingRearmRequest } : null,
    voiceEnabledRef: diag.voiceEnabledRef ?? null,
    sessionActive: Boolean(sessionActive),
    isMounted: diag.isMounted ?? null,
    route: currentRoute,
    stoppingBeforeCall: Boolean(stopping),
    startingLoop: Boolean(startingLoop),
    captureAllowDuringPlayback: Boolean(captureAllowDuringPlayback),
    sttSubmissionInFlight: Boolean(sttSubmissionInFlight),
  };
  logVoiceEvent("SESSION_TEARDOWN_DIAGNOSTIC", teardownDiagnostics);
  if (isFailureTeardown) {
    console.warn("[PRASADAM_VOICE] Voice session stopped due to error:", teardownDiagnostics);
  }

  stopping = true;
  sessionActive = false;
  listeningEpoch++;
  clearRestartTimer();
  abortActiveStt();
  startingLoop = false;
  listeningActive = false;
  captureAllowDuringPlayback = false;
  processingWatchActive = false;
  speechTriggered = false;
  processingTurn = false;
  sttSubmissionInFlight = false;
  pendingRearmRequest = null;
  submittedUtteranceIds.clear();
  micRecoveryInFlight = false;

  stopVoiceDetection();
  stopRecording("session_teardown").catch(() => { });
  cleanupRecorder();
  teardownPreRoll();
  resetVAD();
  destroyVAD().catch(() => { });
  cleanupAnalyser().catch(() => { });
  stopSpeaking();
  releaseMicrophone();

  transcriptCallback = null;
  errorCallback = null;
  silenceCallback = null;
  // Preserve provider-level interruptionHandler across Touch-to-Start resets;
  // it is explicitly unbound on provider unmount via setInterruptionHandler(null).
  processingResumeHandler = null;
  activeLanguagePreference = "en";

  logVoiceEvent("UNIFIED_SESSION_STOPPED", {
    caller: teardownDiagnostics.caller,
    reason: teardownDiagnostics.reason,
    sessionEpoch: teardownDiagnostics.sessionEpoch,
    listeningEpochBeforeStop: teardownDiagnostics.listeningEpoch,
    listeningEpochAfterStop: listeningEpoch,
    route: teardownDiagnostics.route,
  });
}

export async function setVadProvider(providerName, options = {}) {
  return ensureVadProviderReady({
    ...options,
    vadProvider: providerName,
    forceRecreate: true,
  });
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
  ensureVadProviderReady,
  getVadProviderStatus,
  getAudioPipelineDiagnostics,
};
