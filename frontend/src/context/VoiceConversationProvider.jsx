import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import { useNavigate, useLocation } from "react-router-dom";
import { useCart } from "./CartContext";
import { useUIAction } from "./UIActionContext";
import * as voiceService from "../services/voice/voiceService";
import {
  sendCustomerMessage,
  resolveUiScreenAndContext,
} from "../services/voice/conversationService";
import { applyTurnResponseState, createTurnDispatcherFactory } from "./voiceTurnHelpers";
import {
  armMenuDiscoveryWait,
  completeDiscoveryGateIfUnmounted,
  isSectionDiscoveryMounted,
} from "../hooks/useMenuDiscoveryScroll";
import { clearStoredSessionId, getStoredSessionId } from "../services/sessionStorage";
import * as ttsService from "../services/voice/ttsService";
import { VOICE_CALIBRATION } from "../services/voice/voiceCalibrationConfig";
import { isValidTranscript } from "../services/voice/transcriptFilter";
import { isVoiceDebugEnabled, logVoiceEvent } from "../services/voice/voiceLogger";
import {
  createInteractionId,
  setActiveInteractionId,
  finalizeInteractionPerf,
  discardInteractionPerf,
  recordCashierInput,
  recordCashierStage,
  recordCashierResponse,
  recordCashierFailure,
} from "../utils/perfTracker";

export const CANONICAL_ENGLISH_GREETING =
  "Hello! Welcome to Prasadam. What would you like today?";

// Kept exported for compatibility without invoking Kannada audio in English-only mode
export const CANONICAL_KANNADA_GREETING =
  "ನಮಸ್ಕಾರ! ಪ್ರಸಾದಂಗೆ ಸ್ವಾಗತ. ನಿಮಗೆ ಏನು ಬೇಕು?";

const optCall = (mod, name, ...args) =>
  Object.prototype.hasOwnProperty.call(mod, name) && typeof mod[name] === "function"
    ? mod[name](...args)
    : undefined;

function resolveDiscoveryTargetSection(screen, payload, currentUiContext = {}) {
  if (screen !== "menu_items") return null;
  const secId = payload?.section_id || payload?.data?.section_id || null;
  if (!secId) return null;
  const curScreen = currentUiContext?.current_screen || currentUiContext?.screen;
  const curSec = currentUiContext?.section_id;
  if (curScreen === "menu_items" && curSec === secId) {
    return null;
  }
  return String(secId);
}

const VoiceConversationContext = createContext(null);

export function VoiceConversationProvider({ children }) {
  const navigate = useNavigate();
  const location = useLocation();
  const locationRef = useRef(location);
  locationRef.current = location;

  const { syncCart, schedulePostFeedbackNavigation } = useCart();
  const { executeUIAction } = useUIAction();

  const routeCommitWaitersRef = useRef(new Set());

  useEffect(() => {
    const currentFull = `${location.pathname || ""}${location.search || ""}`;
    for (const waiter of Array.from(routeCommitWaitersRef.current)) {
      if (waiter.matches(currentFull, location)) {
        routeCommitWaitersRef.current.delete(waiter);
        waiter.resolve("completed");
      }
    }
  }, [location, location.pathname, location.search]);

  const waitForRouteCommit = useCallback((targetDest, baselineFull, signal = null) => {
    if (!targetDest) return Promise.resolve("completed");
    const currentNow = `${locationRef.current?.pathname || ""}${locationRef.current?.search || ""}`;
    if (targetDest !== -1 && currentNow === targetDest) {
      return Promise.resolve("completed");
    }
    if (signal?.aborted) {
      return Promise.resolve("cancelled");
    }
    return new Promise((resolve) => {
      let settled = false;
      const cleanup = () => {
        if (onAbort && signal) {
          signal.removeEventListener("abort", onAbort);
        }
      };
      const done = (outcome) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(outcome);
      };
      const onAbort = () => {
        routeCommitWaitersRef.current.delete(waiter);
        done("cancelled");
      };
      const waiter = {
        matches: (nextFull) => {
          if (targetDest === -1) {
            return nextFull !== baselineFull;
          }
          if (
            typeof targetDest === "string" &&
            targetDest.startsWith("/Categories?group=") &&
            nextFull.startsWith("/menu-items?section=")
          ) {
            return true;
          }
          return nextFull === targetDest;
        },
        resolve: done,
      };
      if (signal) {
        signal.addEventListener("abort", onAbort, { once: true });
      }
      routeCommitWaitersRef.current.add(waiter);
    });
  }, []);

  const [voiceEnabled, setVoiceEnabled] = useState(false);
  const [voiceState, setVoiceState] = useState("idle"); // idle, listening, processing, speaking, error
  const voiceStateRef = useRef("idle");
  voiceStateRef.current = voiceState;
  const [lastTranscript, setLastTranscript] = useState("");
  const [speakingMessage, setSpeakingMessage] = useState("");
  const [errorMessage, setErrorMessage] = useState("");
  const [pendingAudio, setPendingAudio] = useState(null);
  const [languagePreference, setLanguagePreference] = useState("en");
  const [activeClarification, setActiveClarification] = useState(null);

  const syncClarificationFromResponse = useCallback((data) => {
    if (!data) return;
    if (data?.screen === "clarification" && data?.data?.clarification) {
      setActiveClarification(data.data.clarification);
      return;
    }
    const stateClar = data?.conversation_state?.clarification;
    if (stateClar?.active) {
      setActiveClarification(stateClar);
      return;
    }
    const isExplicitClear =
      data?.data?.clarification === null ||
      stateClar === null ||
      data?.intent === "cancel_clarification" ||
      data?.data?.clarification_active === false;

    if (data?.isPartialStreamState) {
      if (isExplicitClear) {
        setActiveClarification(null);
      }
      return;
    }

    if (isExplicitClear || (data?.screen && data.screen !== "clarification")) {
      setActiveClarification(null);
    }
  }, []);

  const voiceEnabledRef = useRef(false);
  const isStartingRef = useRef(false);
  const processingRef = useRef(false);
  const languagePreferenceRef = useRef("en");
  const greetedSessionIdRef = useRef(null);
  const startupGreetingHandledRef = useRef(false);
  const startupGreetingInFlightRef = useRef(false);
  const pendingPlaybackRef = useRef(null);
  const isMountedRef = useRef(true);

  // Authoritative turn & session generation / cancellation state
  const activeSessionEpochRef = useRef(0);
  const welcomeGreetingTokenRef = useRef(0);
  const activeTurnIdRef = useRef(0);
  const activeTurnControllerRef = useRef(null);
  const activeStreamPlayerRef = useRef(null);
  const pendingInterruptedCtxRef = useRef(null);
  const pendingContinuationRef = useRef(null);
  const processedVoiceUtteranceIdsRef = useRef(new Set());
  const turnPhaseRef = useRef("idle"); // idle | listening | requesting | speaking | cancelled | error
  const micInitErrorRef = useRef(null);
  const handleVoiceInterruptionRef = useRef(null);

  const clearPendingContinuation = useCallback(() => {
    const pending = pendingContinuationRef.current;
    if (pending?.timer) {
      clearTimeout(pending.timer);
    }
    pendingContinuationRef.current = null;
  }, []);

  const buildShutdownDiagnostics = useCallback((caller, reason, extra = {}) => {
    const loc = locationRef.current;
    const route =
      extra.route ??
      (loc
        ? `${loc.pathname || ""}${loc.search || ""}`
        : typeof window !== "undefined" && window.location
          ? `${window.location.pathname}${window.location.search}`
          : null);
    const shouldCaptureStack = isVoiceDebugEnabled() || Boolean(extra.isError || extra.error);
    return {
      caller,
      reason,
      ...(shouldCaptureStack
        ? { stack: extra.stack || new Error(`Voice shutdown (${caller}: ${reason})`).stack || "" }
        : {}),
      ...(extra.isError ? { isError: true } : {}),
      sessionEpoch: activeSessionEpochRef.current,
      voiceState: voiceStateRef.current,
      turnPhase: turnPhaseRef.current,
      voiceEnabledRef:
        extra.voiceEnabledRef !== undefined
          ? Boolean(extra.voiceEnabledRef)
          : Boolean(voiceEnabledRef.current),
      isMounted:
        extra.isMounted !== undefined
          ? Boolean(extra.isMounted)
          : Boolean(isMountedRef.current),
      route,
    };
  }, []);

  const cancelInFlightTurn = useCallback(
    ({ preserveAudio = false, clearContinuation = false, interruptedContext = null } = {}) => {
      activeTurnIdRef.current += 1;

      if (activeTurnControllerRef.current) {
        try {
          activeTurnControllerRef.current.abort();
        } catch {
          // Ignore abort errors
        }
        activeTurnControllerRef.current = null;
      }

      optCall(voiceService, "stopProcessingSpeechWatch");
      optCall(voiceService, "abortActiveStt");

      if (!preserveAudio) {
        if (activeStreamPlayerRef.current) {
          try {
            activeStreamPlayerRef.current.cancel?.();
          } catch {
            // Ignore stream player cancel errors
          }
          activeStreamPlayerRef.current = null;
        }
        optCall(voiceService, "stopSpeaking");
        setSpeakingMessage("");
      }

      const snap = interruptedContext || optCall(ttsService, "consumeLastInterruptedSpeech") || null;
      if (snap && (snap.spokenText || snap.fullText)) {
        pendingInterruptedCtxRef.current = snap;
      }

      if (clearContinuation) {
        clearPendingContinuation();
      }
      turnPhaseRef.current = "cancelled";
      processingRef.current = false;
    },
    [clearPendingContinuation]
  );

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      const wasVoiceEnabled = Boolean(voiceEnabledRef.current);
      const unmountDiagnostics = buildShutdownDiagnostics(
        "VoiceConversationProvider.unmountCleanup",
        "provider_unmount_cleanup",
        {
          isMounted: false,
          voiceEnabledRef: wasVoiceEnabled,
        }
      );
      isMountedRef.current = false;
      cancelInFlightTurn({ clearContinuation: true });
      if (wasVoiceEnabled) {
        voiceEnabledRef.current = false;
        voiceService.stopVoiceSession(unmountDiagnostics);
      }
    };
  }, [buildShutdownDiagnostics, cancelInFlightTurn]);

  const getActiveSessionId = useCallback(() => {
    return getStoredSessionId("default-kiosk-session");
  }, []);

  const markGreetingPlayed = useCallback(
    (sessionIdOverride) => {
      const sid = sessionIdOverride || getActiveSessionId();
      startupGreetingHandledRef.current = true;
      greetedSessionIdRef.current = sid;
      if (typeof window !== "undefined" && sid && sid !== "default-kiosk-session") {
        sessionStorage.setItem(`kiosk_greeting_played_${sid}`, "true");
      }
    },
    [getActiveSessionId]
  );

  const syncGreetingToSession = useCallback((sessionId) => {
    if (!sessionId) return;
    if (
      startupGreetingHandledRef.current ||
      startupGreetingInFlightRef.current ||
      voiceService.isSpeaking()
    ) {
      greetedSessionIdRef.current = sessionId;
      if (typeof window !== "undefined") {
        sessionStorage.setItem(`kiosk_greeting_played_${sessionId}`, "true");
      }
    }
  }, []);

  const resetGreetingState = useCallback(() => {
    startupGreetingHandledRef.current = false;
    startupGreetingInFlightRef.current = false;
    greetedSessionIdRef.current = null;
    pendingPlaybackRef.current = null;
    setPendingAudio(null);
  }, []);

  const updateLanguagePreference = useCallback((pref) => {
    const raw = typeof pref === "string" ? pref.trim().toLowerCase() : "";
    const normalized =
      raw === "kn" || raw === "kn-in" || raw === "kannada"
        ? "kn"
        : raw === "auto" || raw === "multilingual"
          ? "auto"
          : "en";
    languagePreferenceRef.current = normalized;
    setLanguagePreference(normalized);
    if (voiceEnabledRef.current) {
      voiceService.updateListeningLanguage?.(normalized);
    }
  }, []);

  const executeAgentTurnRef = useRef(null);
  const listenForCustomerRef = useRef(null);

  // ====================================================
  // AUTHORITATIVE SINGLE TURN EXECUTOR (VOICE & TEXT)
  // ====================================================
  const executeAgentTurn = useCallback(
    async (
      rawText,
      {
        inputModality = "voice",
        speechMeta = null,
        listenAfterTurn = true,
        sessionIdOverride = null,
        sessionEpoch = null,
      } = {}
    ) => {
      const text = (rawText || "").trim();
      const utteranceId = speechMeta?.utteranceId || null;

      if (inputModality === "voice") {
        let blockReason = null;
        if (!text || !isValidTranscript(text)) {
          blockReason = "invalid_or_empty_voice_transcript";
        } else if (speechMeta?.utteranceQualified === false) {
          blockReason = "utterance_not_qualified";
        } else if (speechMeta?.transcriptValidated === false) {
          blockReason = "transcript_not_validated";
        } else if (
          utteranceId &&
          !speechMeta?.allowUtteranceMerge &&
          processedVoiceUtteranceIdsRef.current.has(utteranceId)
        ) {
          blockReason = "duplicate_utterance_id";
        }

        if (blockReason) {
          if (speechMeta?.interactionId) {
            discardInteractionPerf(speechMeta.interactionId);
          }
          logVoiceEvent("LLM_SUBMISSION_BLOCKED", {
            reason: blockReason,
            utteranceId,
            chars: text.length,
            avgLogprob: speechMeta?.sttMetadata?.avg_logprob ?? null,
            noSpeechProb: speechMeta?.sttMetadata?.no_speech_prob ?? null,
          });
          return null;
        }
      } else if (!text) {
        return null;
      }

      const turnSessionEpoch = sessionEpoch ?? activeSessionEpochRef.current;
      if (turnSessionEpoch !== activeSessionEpochRef.current) {
        if (speechMeta?.interactionId) {
          discardInteractionPerf(speechMeta.interactionId);
        }
        if (inputModality === "voice") {
          logVoiceEvent("LLM_SUBMISSION_BLOCKED", {
            reason: "stale_session_epoch",
            utteranceId,
          });
        }
        return null;
      }

      if (inputModality === "voice") {
        if (utteranceId) {
          processedVoiceUtteranceIdsRef.current.add(utteranceId);
          if (processedVoiceUtteranceIdsRef.current.size > 50) {
            const oldest = processedVoiceUtteranceIdsRef.current.values().next().value;
            processedVoiceUtteranceIdsRef.current.delete(oldest);
          }
        }
        logVoiceEvent("LLM_SUBMISSION_ALLOWED", {
          utteranceId,
          interactionId: speechMeta?.interactionId || null,
          chars: text.length,
          detectedLanguage: speechMeta?.detectedLanguage || languagePreferenceRef.current || "en",
          avgLogprob: speechMeta?.sttMetadata?.avg_logprob ?? null,
          noSpeechProb: speechMeta?.sttMetadata?.no_speech_prob ?? null,
          bargeInCommitted: Boolean(speechMeta?.bargeInCommitted),
          qualification: speechMeta?.qualificationMetrics || null,
        });
      }

      // Supersede any older in-flight turn or active audio cleanly
      cancelInFlightTurn({
        preserveAudio: Boolean(speechMeta?.interruptedAssistantContext),
        clearContinuation: true,
        interruptedContext: speechMeta?.interruptedAssistantContext || null,
      });

      const turnId = ++activeTurnIdRef.current;
      const controller = new AbortController();
      activeTurnControllerRef.current = controller;

      const interactionId = speechMeta?.interactionId || createInteractionId(inputModality === "voice" ? "vx" : "tx");
      setActiveInteractionId(interactionId);
      recordCashierInput(interactionId, {
        modality: inputModality,
        transcript: text,
        detectedLanguage: speechMeta?.detectedLanguage || languagePreferenceRef.current || "en",
        sttMetadata: speechMeta?.sttMetadata || null,
      });
      recordCashierStage(interactionId, "customer_input_received");

      turnPhaseRef.current = "requesting";
      processingRef.current = true;
      setVoiceState("processing");
      setLastTranscript(text);
      setErrorMessage("");
      logVoiceEvent("TURN_PROCESSING_STARTED", {
        turnId,
        utteranceId,
        interactionId,
        inputModality,
        sessionEpoch: turnSessionEpoch,
      });

      const sessionId = sessionIdOverride || getActiveSessionId();
      const { screen: canonicalScreen, uiContext } = resolveUiScreenAndContext(locationRef.current);
      const interruptedCtx = pendingInterruptedCtxRef.current;
      pendingInterruptedCtxRef.current = null;

      let posCommittedForTurn = false;
      const createTurnDispatchers = createTurnDispatcherFactory(navigate, executeUIAction);
      const canStreamPlayer =
        Object.prototype.hasOwnProperty.call(ttsService, "createStreamAudioPlayer") &&
        typeof ttsService.createStreamAudioPlayer === "function";
      let streamPlayer = null;
      let streamPlayerCompleted = false;
      let navGatePromise = null;
      let navGateSettled = false;
      let navGateCancelled = false;
      let navGateFailed = false;
      const deferredAudioChunks = [];
      let deferredStreamEnded = false;
      let deferredStreamMessage = "";

      const flushDeferredStreamAudio = () => {
        if (
          !navGateSettled ||
          navGateCancelled ||
          navGateFailed ||
          turnSessionEpoch !== activeSessionEpochRef.current ||
          turnId !== activeTurnIdRef.current ||
          controller.signal.aborted
        ) {
          return;
        }
        if (deferredAudioChunks.length > 0) {
          const player = ensureStreamPlayer();
          if (player) {
            const pending = deferredAudioChunks.splice(0, deferredAudioChunks.length);
            for (const ch of pending) {
              player.enqueueAudioChunk?.(ch);
            }
          }
        }
        if (deferredStreamEnded && streamPlayer && streamPlayer.hasAudioChunks()) {
          if (deferredStreamMessage) {
            setSpeakingMessage(deferredStreamMessage);
          }
          if (!streamPlayerCompleted) {
            turnPhaseRef.current = "speaking";
            setVoiceState("speaking");
          }
          streamPlayer.markStreamEnded();
        }
      };

      const armNavigationGateIfNeeded = (navOutcome, payload, preNavLocationFull) => {
        if (navOutcome?.failed) {
          navGateFailed = true;
          navGateCancelled = true;
          navGateSettled = true;
          deferredAudioChunks.length = 0;
          streamPlayer?.cancel?.();
          logVoiceEvent("VOICE_NAV_FAILED_SUPPRESSED_TTS", {
            turnId,
            interactionId,
            reasons: navOutcome.failureReasons || [],
          });
          return;
        }
        if (!navOutcome?.applied || navOutcome?.alreadyOnTarget || navOutcome?.shouldReturnToCategories) {
          return;
        }
        if (navGatePromise) return;
        const targetScreen = navOutcome.screen || payload?.screen;
        const targetSec = resolveDiscoveryTargetSection(targetScreen, payload, uiContext);
        const discPromise = targetSec
          ? armMenuDiscoveryWait(targetSec, controller.signal)
          : null;
        const routePromise = waitForRouteCommit(
          navOutcome.destination,
          preNavLocationFull,
          controller.signal
        );
        navGatePromise = routePromise
          .then(async (routeOutcome) => {
            if (routeOutcome === "cancelled" || controller.signal.aborted) {
              return "cancelled";
            }
            if (targetSec && discPromise) {
              await new Promise((resolveTick) => setTimeout(resolveTick, 0));
              if (!isSectionDiscoveryMounted(targetSec)) {
                completeDiscoveryGateIfUnmounted(targetSec);
              }
              return discPromise;
            }
            return "completed";
          })
          .then((outcome) => {
            navGateSettled = true;
            if (outcome === "cancelled") {
              navGateCancelled = true;
              deferredAudioChunks.length = 0;
              if (
                turnSessionEpoch === activeSessionEpochRef.current &&
                turnId === activeTurnIdRef.current &&
                !controller.signal.aborted
              ) {
                setSpeakingMessage("");
                turnPhaseRef.current = "idle";
                processingRef.current = false;
                setVoiceState("idle");
                if (listenAfterTurn && voiceEnabledRef.current) {
                  listenForCustomerRef.current?.rearm({ source: "discovery_navigation_cancelled", turnId });
                }
              }
              return outcome;
            }
            flushDeferredStreamAudio();
            return outcome;
          });
      };

      // Monitor VAD while awaiting response before TTS plays so resumed pauses abort cleanly & merge
      optCall(voiceService, "startProcessingSpeechWatch", () => {
        if (
          turnSessionEpoch !== activeSessionEpochRef.current ||
          turnId !== activeTurnIdRef.current ||
          !voiceEnabledRef.current
        ) {
          return;
        }
        const canMergePending = !posCommittedForTurn;
        cancelInFlightTurn({ clearContinuation: false });
        if (canMergePending) {
          pendingContinuationRef.current = {
            text,
            sttMetadata: speechMeta?.sttMetadata || null,
            timer: null,
            sessionEpoch: turnSessionEpoch,
            sessionId,
          };
        }
        setVoiceState("listening");
        voiceService.startListening(
          listenForCustomerRef.current?.onTranscript,
          listenForCustomerRef.current?.onError,
          {
            lang: languagePreferenceRef.current || "en",
            isBargeIn: true,
            silenceDelay: VOICE_CALIBRATION.VAD.continuationSilenceDelayMs,
          }
        );
      });

      const ensureStreamPlayer = () => {
        if (
          turnSessionEpoch !== activeSessionEpochRef.current ||
          turnId !== activeTurnIdRef.current ||
          controller.signal.aborted
        ) {
          return null;
        }
        if (streamPlayer || !canStreamPlayer) return streamPlayer;
        streamPlayer = ttsService.createStreamAudioPlayer({
          interactionId,
          onStart: () => {
            if (
              turnSessionEpoch !== activeSessionEpochRef.current ||
              turnId !== activeTurnIdRef.current ||
              !voiceEnabledRef.current
            ) {
              return;
            }
            turnPhaseRef.current = "speaking";
            setVoiceState("speaking");
          },
          onChunkText: (chunkText, meta = {}) => {
            if (
              turnSessionEpoch !== activeSessionEpochRef.current ||
              turnId !== activeTurnIdRef.current ||
              !voiceEnabledRef.current
            ) {
              return;
            }
            if (chunkText && !meta?.isWaitingAck) {
              setSpeakingMessage((prev) => (prev ? `${prev} ${chunkText}` : chunkText));
            }
          },
          onComplete: () => {
            streamPlayerCompleted = true;
            if (activeStreamPlayerRef.current === streamPlayer) {
              activeStreamPlayerRef.current = null;
            }
            if (turnSessionEpoch !== activeSessionEpochRef.current || turnId !== activeTurnIdRef.current) return;
            setSpeakingMessage("");
            turnPhaseRef.current = "idle";
            processingRef.current = false;
            setVoiceState("idle");
            logVoiceEvent("TURN_PROCESSING_COMPLETED", {
              turnId,
              utteranceId,
              interactionId,
              status: "stream_playback_completed",
            });
            if (listenAfterTurn && voiceEnabledRef.current) {
              listenForCustomerRef.current?.rearm({ source: "stream_playback_completed", turnId });
            }
          },
          onAutoplayBlocked: (audioObj) => {
            streamPlayerCompleted = true;
            if (turnSessionEpoch !== activeSessionEpochRef.current || turnId !== activeTurnIdRef.current) return;
            setSpeakingMessage("");
            pendingPlaybackRef.current = {
              audio: audioObj,
              text: "",
              isGreeting: false,
              sessionId,
              sessionEpoch: turnSessionEpoch,
              startListeningOnEnd: listenAfterTurn && voiceEnabledRef.current,
            };
            setPendingAudio(audioObj);
            turnPhaseRef.current = "idle";
            processingRef.current = false;
            setVoiceState("idle");
          },
        });
        activeStreamPlayerRef.current = streamPlayer;
        return streamPlayer;
      };

      try {
        const data = await sendCustomerMessage(
          text,
          sessionId,
          canonicalScreen,
          "en",
          {
            inputModality,
            uiContext,
            interactionId,
            detectedLanguage: "en",
            sttMetadata: speechMeta?.sttMetadata || undefined,
            interruptedAssistantContext: interruptedCtx || undefined,
            signal: controller.signal,
            stream: canStreamPlayer,
            onPosState: (ev) => {
              if (
                turnSessionEpoch !== activeSessionEpochRef.current ||
                turnId !== activeTurnIdRef.current ||
                controller.signal.aborted
              ) {
                return;
              }
              posCommittedForTurn = true;
              const preNavFull = `${locationRef.current?.pathname || ""}${locationRef.current?.search || ""}`;
              const navOutcome = applyTurnResponseState(
                {
                  screen: ev?.screen,
                  intent: ev?.intent,
                  actions: ev?.actions || [],
                  data: ev,
                  isPartialStreamState: true,
                },
                {
                  syncCart,
                  syncClarification: syncClarificationFromResponse,
                  createTurnDispatchers,
                  location: locationRef.current,
                  interactionId,
                  schedulePostFeedbackNavigation,
                }
              );
              armNavigationGateIfNeeded(navOutcome, ev, preNavFull);
            },
            onWaitingAck: (ackEv) => {
              if (
                turnSessionEpoch !== activeSessionEpochRef.current ||
                turnId !== activeTurnIdRef.current ||
                controller.signal.aborted
              ) {
                return;
              }
              if (navGateFailed || navGateCancelled) return;
              if (navGatePromise && !navGateSettled) return;
              if (!ackEv?.audio_b64) return;
              const player = ensureStreamPlayer();
              if (player && !player.hasAudioChunks()) {
                player.enqueueAudioChunk({
                  audio_b64: ackEv.audio_b64,
                  content_type: ackEv.content_type || "audio/wav",
                  text: ackEv.text || "",
                  chunk_index: -1,
                  isWaitingAck: true,
                });
              }
            },
            onTtsReset: () => {
              if (
                turnSessionEpoch !== activeSessionEpochRef.current ||
                turnId !== activeTurnIdRef.current ||
                controller.signal.aborted
              ) {
                return;
              }
              deferredAudioChunks.length = 0;
              streamPlayer?.resetQueue?.();
              setSpeakingMessage("");
            },
            onAudioChunk: (chunkEv) => {
              if (
                turnSessionEpoch !== activeSessionEpochRef.current ||
                turnId !== activeTurnIdRef.current ||
                controller.signal.aborted
              ) {
                return;
              }
              if (navGateCancelled || navGateFailed) return;
              if (navGatePromise && !navGateSettled) {
                deferredAudioChunks.push(chunkEv);
                return;
              }
              const player = ensureStreamPlayer();
              player?.enqueueAudioChunk?.(chunkEv);
            },
          }
        );

        if (activeTurnControllerRef.current === controller) {
          activeTurnControllerRef.current = null;
        }

        // Discard any late response from an aborted, superseded, or retired-session turn
        if (
          turnSessionEpoch !== activeSessionEpochRef.current ||
          turnId !== activeTurnIdRef.current ||
          controller.signal.aborted
        ) {
          streamPlayer?.cancel?.();
          finalizeInteractionPerf(interactionId, "turn_superseded");
          return null;
        }

        if (inputModality === "voice" && !voiceEnabledRef.current) {
          streamPlayer?.cancel?.();
          turnPhaseRef.current = "idle";
          processingRef.current = false;
          setVoiceState("idle");
          finalizeInteractionPerf(interactionId, "voice_disabled_mid_turn");
          return null;
        }

        const preNavFullPost = `${locationRef.current?.pathname || ""}${locationRef.current?.search || ""}`;
        const postNavOutcome = applyTurnResponseState(data, {
          syncCart,
          syncClarification: syncClarificationFromResponse,
          createTurnDispatchers,
          location: locationRef.current,
          interactionId,
          schedulePostFeedbackNavigation,
        });
        armNavigationGateIfNeeded(postNavOutcome, data, preNavFullPost);

        if (navGateFailed) {
          streamPlayer?.cancel?.();
          deferredAudioChunks.length = 0;
          setSpeakingMessage("");
          turnPhaseRef.current = "idle";
          processingRef.current = false;
          setVoiceState("idle");
          finalizeInteractionPerf(interactionId, "navigation_failed_suppressed_tts");
          if (listenAfterTurn && voiceEnabledRef.current) {
            listenForCustomerRef.current?.rearm({ source: "navigation_failed_suppressed_tts", turnId });
          }
          return data;
        }

        if (navGatePromise && !navGateSettled) {
          deferredStreamEnded = true;
          deferredStreamMessage = data?.message || "";
          if (deferredAudioChunks.length > 0 || (streamPlayer && streamPlayer.hasAudioChunks())) {
            await navGatePromise;
            return data;
          }
        }

        if (navGateCancelled) {
          return data;
        }

        if (streamPlayer && streamPlayer.hasAudioChunks()) {
          if (data?.message) {
            setSpeakingMessage(data.message);
          }
          if (!streamPlayerCompleted) {
            turnPhaseRef.current = "speaking";
            setVoiceState("speaking");
          }
          streamPlayer.markStreamEnded();
        } else if (data?.message) {
          if (navGatePromise && !navGateSettled) {
            const outcome = await navGatePromise;
            if (
              outcome === "cancelled" ||
              navGateFailed ||
              turnSessionEpoch !== activeSessionEpochRef.current ||
              turnId !== activeTurnIdRef.current ||
              controller.signal.aborted
            ) {
              return data;
            }
          }
          turnPhaseRef.current = "speaking";
          setVoiceState("speaking");
          setSpeakingMessage(data.message);
          voiceService.speak(
            data.message,
            () => {
              if (turnSessionEpoch !== activeSessionEpochRef.current || turnId !== activeTurnIdRef.current) return;
              setSpeakingMessage("");
              turnPhaseRef.current = "idle";
              processingRef.current = false;
              setVoiceState("idle");
              logVoiceEvent("TURN_PROCESSING_COMPLETED", {
                turnId,
                utteranceId,
                interactionId,
                status: "speak_playback_completed",
              });
              if (listenAfterTurn && voiceEnabledRef.current) {
                listenForCustomerRef.current?.rearm({ source: "speak_playback_completed", turnId });
              }
            },
            {
              interactionId,
              onAutoplayBlocked: (audioObj) => {
                if (turnSessionEpoch !== activeSessionEpochRef.current || turnId !== activeTurnIdRef.current) return;
                setSpeakingMessage("");
                pendingPlaybackRef.current = {
                  audio: audioObj,
                  text: data.message,
                  isGreeting: false,
                  sessionId,
                  sessionEpoch: turnSessionEpoch,
                  startListeningOnEnd: listenAfterTurn && voiceEnabledRef.current,
                };
                setPendingAudio(audioObj);
                turnPhaseRef.current = "idle";
                processingRef.current = false;
                setVoiceState("idle");
              },
            }
          );
        } else {
          recordCashierResponse(interactionId, {
            text: data?.message || "",
            playbackStatus: "unavailable",
          });
          finalizeInteractionPerf(interactionId, "no_tts_message");
          turnPhaseRef.current = "idle";
          processingRef.current = false;
          setVoiceState("idle");
          logVoiceEvent("TURN_PROCESSING_COMPLETED", {
            turnId,
            utteranceId,
            interactionId,
            status: "no_tts_message",
          });
          if (listenAfterTurn && voiceEnabledRef.current) {
            listenForCustomerRef.current?.rearm({ source: "no_tts_message", turnId });
          }
        }
        return data;
      } catch (error) {
        if (activeTurnControllerRef.current === controller) {
          activeTurnControllerRef.current = null;
        }
        if (activeStreamPlayerRef.current === streamPlayer) {
          activeStreamPlayerRef.current = null;
        }
        streamPlayer?.cancel?.();
        optCall(voiceService, "stopProcessingSpeechWatch");

        if (
          error?.name === "AbortError" ||
          turnSessionEpoch !== activeSessionEpochRef.current ||
          turnId !== activeTurnIdRef.current ||
          controller.signal.aborted
        ) {
          finalizeInteractionPerf(interactionId, "turn_aborted");
          return null;
        }

        recordCashierResponse(interactionId, {
          playbackStatus: streamPlayer?.hasAudioChunks?.() ? "interrupted" : "failed",
        });
        recordCashierFailure(interactionId, {
          frontendError: error?.message || String(error),
          httpStatus: error?.httpStatus ?? null,
          backendError: error?.backendError ?? null,
          errorDetails: error?.errorDetails ?? null,
          recoverable: Boolean(voiceEnabledRef.current),
        });
        finalizeInteractionPerf(interactionId, "voice_processing_error");
        console.error("VOICE PROCESSING ERROR:", error);
        optCall(voiceService, "stopSpeaking");
        pendingInterruptedCtxRef.current = null;
        setSpeakingMessage("");
        turnPhaseRef.current = "error";
        processingRef.current = false;
        setVoiceState("error");
        setErrorMessage("Sorry, I hit a server issue processing that request. Please try again.");
        logVoiceEvent("TURN_PROCESSING_COMPLETED", {
          turnId,
          utteranceId,
          interactionId,
          status: "error",
          error: error?.message || String(error),
        });

        if (voiceEnabledRef.current) {
          setTimeout(() => {
            if (
              turnSessionEpoch === activeSessionEpochRef.current &&
              voiceEnabledRef.current &&
              turnId === activeTurnIdRef.current
            ) {
              listenForCustomerRef.current?.rearm({
                source: "turn_error_recovery",
                turnId,
                preserveError: true,
              });
            }
          }, 1500);
        }
        return null;
      }
    },
    [
      cancelInFlightTurn,
      executeUIAction,
      getActiveSessionId,
      navigate,
      schedulePostFeedbackNavigation,
      syncCart,
      syncClarificationFromResponse,
      waitForRouteCommit,
    ]
  );
  executeAgentTurnRef.current = executeAgentTurn;

  // ====================================================
  // SHARED VOICE CALLBACK REGISTRATION (GREETING + TURNS)
  // ====================================================
  const buildListeningHandlers = useCallback(
    (listenOptions = {}) => {
      const listenerSessionEpoch = activeSessionEpochRef.current;
      const capturedSessionId = getActiveSessionId();

      if (typeof handleVoiceInterruptionRef.current === "function") {
        optCall(voiceService, "setInterruptionHandler", handleVoiceInterruptionRef.current);
      }

      const handleTranscript = async (transcript, speechMeta = {}) => {
        if (
          listenerSessionEpoch !== activeSessionEpochRef.current ||
          !voiceEnabledRef.current
        ) {
          return;
        }

        if (
          !isValidTranscript(transcript) ||
          speechMeta?.utteranceQualified === false ||
          speechMeta?.transcriptValidated === false
        ) {
          logVoiceEvent("LLM_SUBMISSION_BLOCKED", {
            reason: !isValidTranscript(transcript)
              ? "invalid_transcript_at_provider"
              : "unqualified_or_unvalidated_voice_payload",
            utteranceId: speechMeta?.utteranceId || null,
            chars: (transcript || "").trim().length,
          });
          if (speechMeta?.interactionId) {
            discardInteractionPerf(speechMeta.interactionId);
          }
          if (!voiceService.isSpeaking() && !processingRef.current) {
            listenForCustomerRef.current?.rearm();
          }
          return;
        }

        if (processingRef.current) {
          const hasActiveRequest = Boolean(activeTurnControllerRef.current);
          if (speechMeta?.bargeInCommitted && !hasActiveRequest) {
            cancelInFlightTurn({
              preserveAudio: true,
              clearContinuation: true,
              interruptedContext: speechMeta?.interruptedAssistantContext || null,
            });
          } else {
            return;
          }
        }

        const pendingCont = pendingContinuationRef.current;
        if (pendingCont) {
          clearPendingContinuation();
          if (pendingCont.interactionId && pendingCont.interactionId !== speechMeta?.interactionId) {
            discardInteractionPerf(pendingCont.interactionId);
          }
          if (pendingCont.sessionEpoch !== activeSessionEpochRef.current) {
            if (speechMeta?.interactionId) {
              discardInteractionPerf(speechMeta.interactionId);
            }
            return;
          }
          const combined = `${pendingCont.text} ${transcript}`.replace(/\s+/g, " ").trim();
          await executeAgentTurnRef.current?.(combined, {
            inputModality: "voice",
            speechMeta: {
              ...speechMeta,
              allowUtteranceMerge: true,
            },
            listenAfterTurn: true,
            sessionIdOverride: pendingCont.sessionId || capturedSessionId,
            sessionEpoch: listenerSessionEpoch,
          });
          return;
        }

        await executeAgentTurnRef.current?.(transcript, {
          inputModality: "voice",
          speechMeta,
          listenAfterTurn: true,
          sessionIdOverride: capturedSessionId,
          sessionEpoch: listenerSessionEpoch,
        });
      };

      const handleMicError = (error) => {
        if (listenerSessionEpoch !== activeSessionEpochRef.current || !voiceEnabledRef.current) {
          return;
        }
        console.warn("Microphone listener error:", error);
        processingRef.current = false;
        turnPhaseRef.current = "error";
        setSpeakingMessage("");
        setVoiceState("error");
        setErrorMessage(error?.message || "Microphone input unavailable.");
      };

      const handleSilence = (info) => {
        if (listenerSessionEpoch !== activeSessionEpochRef.current || !voiceEnabledRef.current) {
          return;
        }
        if (info?.emptyOrUncertain && info?.uncertain && !info?.transcript) {
          setErrorMessage("Didn't catch that clearly — please speak again.");
        }
      };

      listenForCustomerRef.current = {
        onTranscript: handleTranscript,
        onError: handleMicError,
        rearm: (opts) => {
          if (listenerSessionEpoch !== activeSessionEpochRef.current) return;
          listenForCustomerRef.current?.start?.(opts);
        },
        start: listenForCustomerRef.current?.start,
      };

      return {
        listenerSessionEpoch,
        handleTranscript,
        handleMicError,
        options: {
          lang: languagePreferenceRef.current || "en",
          silenceDelay: listenOptions.silenceDelay ?? VOICE_CALIBRATION.VAD.silenceDelayMs,
          isBargeIn: Boolean(listenOptions.isBargeIn),
          onInterruption: handleVoiceInterruptionRef.current,
          onSilence: handleSilence,
        },
      };
    },
    [clearPendingContinuation, getActiveSessionId]
  );

  // ====================================================
  // LISTEN FOR CUSTOMER (SINGLE ENTRY POINT)
  // ====================================================
  const listenForCustomer = useCallback(
    (listenOptions = {}) => {
      if (!voiceEnabledRef.current || processingRef.current || voiceService.isSpeaking()) {
        logVoiceEvent("LISTENING_REARM_FAILED", {
          reason: !voiceEnabledRef.current
            ? "voice_disabled"
            : processingRef.current
              ? "processing_ref_busy"
              : "tts_still_speaking",
          source: listenOptions?.source || "direct",
          turnId: listenOptions?.turnId ?? activeTurnIdRef.current,
          sessionEpoch: activeSessionEpochRef.current,
        });
        return;
      }

      const {
        listenerSessionEpoch,
        handleTranscript,
        handleMicError,
        options: listenerOpts,
      } = buildListeningHandlers(listenOptions);

      logVoiceEvent("LISTENING_REARM_REQUESTED", {
        source: listenOptions?.source || "direct",
        turnId: listenOptions?.turnId ?? activeTurnIdRef.current,
        sessionEpoch: listenerSessionEpoch,
        isBargeIn: Boolean(listenOptions?.isBargeIn),
      });

      turnPhaseRef.current = "listening";
      setVoiceState("listening");
      if (!listenOptions.preserveError) {
        setErrorMessage("");
      }

      listenForCustomerRef.current = {
        ...listenForCustomerRef.current,
        rearm: (opts) => {
          if (listenerSessionEpoch !== activeSessionEpochRef.current) return;
          listenForCustomer(opts);
        },
        start: listenForCustomer,
      };

      const startPromise = voiceService.startListening(handleTranscript, handleMicError, listenerOpts);
      if (startPromise && typeof startPromise.catch === "function") {
        startPromise.catch((err) => {
          logVoiceEvent("LISTENING_REARM_FAILED", {
            reason: "start_listening_promise_rejected",
            source: listenOptions?.source || "direct",
            sessionEpoch: listenerSessionEpoch,
            error: err?.message || String(err),
          });
          handleMicError(err);
        });
      }
    },
    [buildListeningHandlers]
  );

  useEffect(() => {
    listenForCustomerRef.current = {
      ...(listenForCustomerRef.current || {}),
      rearm: (opts) => listenForCustomer(opts),
      start: listenForCustomer,
    };
  }, [listenForCustomer]);

  // ====================================================
  // BARGE-IN / INTERRUPTION HANDLER
  // ====================================================
  const handleVoiceInterruption = useCallback(
    (info = {}) => {
      if (!voiceEnabledRef.current) return;
      isStartingRef.current = false;
      startupGreetingInFlightRef.current = false;
      const isShortConfirmed = info?.type === "confirmed_short_barge_in";
      cancelInFlightTurn({
        preserveAudio: isShortConfirmed,
        clearContinuation: true,
        interruptedContext: info?.interruptedContext || null,
      });
      turnPhaseRef.current = "listening";
      setVoiceState("listening");
      if (!isShortConfirmed && !voiceService.isListening()) {
        listenForCustomer({ isBargeIn: true });
      }
    },
    [cancelInFlightTurn, listenForCustomer]
  );
  handleVoiceInterruptionRef.current = handleVoiceInterruption;

  useEffect(() => {
    voiceService.setInterruptionHandler(handleVoiceInterruption);

    return () => {
      voiceService.setInterruptionHandler(null);
    };
  }, [handleVoiceInterruption]);

  // ====================================================
  // FIRST-TOUCH AUTOPLAY UNLOCK & PENDING AUDIO REPLAY
  // ====================================================
  const flushPendingAudio = useCallback(() => {
    const pending = pendingPlaybackRef.current;
    if (!pending || !pending.audio) {
      return false;
    }

    const activeSid = getActiveSessionId();
    if (
      (pending.sessionEpoch != null && pending.sessionEpoch !== activeSessionEpochRef.current) ||
      (pending.greetingToken != null && pending.greetingToken !== welcomeGreetingTokenRef.current) ||
      (pending.sessionId &&
        pending.sessionId !== "default-kiosk-session" &&
        pending.sessionId !== activeSid)
    ) {
      pendingPlaybackRef.current = null;
      setPendingAudio(null);
      return false;
    }

    pendingPlaybackRef.current = null;
    setPendingAudio(null);

    const replayEpoch = activeSessionEpochRef.current;
    const replayGreetingToken = welcomeGreetingTokenRef.current;

    if (pending.isGreeting) {
      markGreetingPlayed(activeSid);
    }

    setVoiceState("speaking");
    setSpeakingMessage(pending.text || "");

    const hasResumeFn = Object.prototype.hasOwnProperty.call(ttsService, "resumeBlockedAudio");
    const replayFn =
      hasResumeFn && typeof ttsService.resumeBlockedAudio === "function"
        ? ttsService.resumeBlockedAudio
        : (audio, { onStart, onComplete, onError } = {}) => {
          try {
            audio.onplay = () => onStart?.();
            audio.onended = () => onComplete?.();
            audio.onerror = (e) => onError?.(e);
            const p = audio.play();
            if (p && typeof p.catch === "function") p.catch((e) => onError?.(e));
            return true;
          } catch (e) {
            onError?.(e);
            return false;
          }
        };

    return replayFn(pending.audio, {
      isGreeting: Boolean(pending.isGreeting),
      onStart: () => {
        if (pending.isGreeting) {
          if (replayGreetingToken !== welcomeGreetingTokenRef.current) return;
          markGreetingPlayed(getActiveSessionId());
        } else if (replayEpoch !== activeSessionEpochRef.current) {
          return;
        }
      },
      onComplete: () => {
        if (pending.isGreeting && replayGreetingToken !== welcomeGreetingTokenRef.current) return;
        if (!pending.isGreeting && replayEpoch !== activeSessionEpochRef.current) return;
        isStartingRef.current = false;
        processingRef.current = false;
        setSpeakingMessage("");
        setVoiceState("idle");
        if ((pending.startListeningOnEnd || voiceEnabledRef.current) && voiceEnabledRef.current) {
          listenForCustomer();
        }
      },
      onError: (err) => {
        if (pending.isGreeting && replayGreetingToken !== welcomeGreetingTokenRef.current) return;
        if (!pending.isGreeting && replayEpoch !== activeSessionEpochRef.current) return;
        console.error("[TTS] Failed to play pending greeting audio after unlock:", err);
        isStartingRef.current = false;
        processingRef.current = false;
        if (pending.isGreeting) {
          startupGreetingHandledRef.current = false;
        }
        setSpeakingMessage("");
        setVoiceState("idle");
        if (voiceEnabledRef.current) {
          listenForCustomer();
        }
      },
    });
  }, [getActiveSessionId, listenForCustomer, markGreetingPlayed]);

  useEffect(() => {
    if (!pendingAudio || typeof document === "undefined") return;

    const handleFirstUserGesture = () => {
      flushPendingAudio();
    };

    const opts = { capture: true };
    document.addEventListener("pointerdown", handleFirstUserGesture, opts);
    document.addEventListener("touchstart", handleFirstUserGesture, opts);
    document.addEventListener("click", handleFirstUserGesture, opts);
    document.addEventListener("keydown", handleFirstUserGesture, opts);

    return () => {
      document.removeEventListener("pointerdown", handleFirstUserGesture, opts);
      document.removeEventListener("touchstart", handleFirstUserGesture, opts);
      document.removeEventListener("click", handleFirstUserGesture, opts);
      document.removeEventListener("keydown", handleFirstUserGesture, opts);
    };
  }, [pendingAudio, flushPendingAudio]);

  // ====================================================
  // STARTUP ENGLISH GREETING (ON KIOSK LAUNCH)
  // ====================================================
  const playStartupGreeting = useCallback(() => {
    const sid = getActiveSessionId();
    if (!sid || sid === "default-kiosk-session") {
      return;
    }
    const sessionAlreadyGreeted =
      (sid &&
        sid !== "default-kiosk-session" &&
        typeof window !== "undefined" &&
        sessionStorage.getItem(`kiosk_greeting_played_${sid}`) === "true") ||
      (sid && sid !== "default-kiosk-session" && greetedSessionIdRef.current === sid);

    if (
      sessionAlreadyGreeted ||
      startupGreetingHandledRef.current ||
      startupGreetingInFlightRef.current ||
      pendingPlaybackRef.current ||
      voiceService.isSpeaking()
    ) {
      return;
    }

    const greetingToken = ++welcomeGreetingTokenRef.current;
    const greetingEpoch = activeSessionEpochRef.current;

    startupGreetingInFlightRef.current = true;
    setVoiceState("speaking");
    setSpeakingMessage(CANONICAL_ENGLISH_GREETING);

    voiceService.speak(
      CANONICAL_ENGLISH_GREETING,
      () => {
        if (greetingToken !== welcomeGreetingTokenRef.current) return;
        startupGreetingInFlightRef.current = false;
        startupGreetingHandledRef.current = true;
        setSpeakingMessage("");
        setVoiceState("idle");
        if (voiceEnabledRef.current) {
          listenForCustomer();
        }
      },
      {
        isGreeting: true,
        onStart: () => {
          if (greetingToken !== welcomeGreetingTokenRef.current) return;
          markGreetingPlayed(getActiveSessionId());
        },
        onAutoplayBlocked: (audioObj) => {
          if (greetingToken !== welcomeGreetingTokenRef.current) return;
          startupGreetingInFlightRef.current = false;
          startupGreetingHandledRef.current = false;
          setSpeakingMessage("");
          setVoiceState("idle");
          pendingPlaybackRef.current = {
            audio: audioObj,
            text: CANONICAL_ENGLISH_GREETING,
            isGreeting: true,
            sessionId: sid,
            sessionEpoch: greetingEpoch,
            greetingToken,
            startListeningOnEnd: voiceEnabledRef.current,
          };
          setPendingAudio(audioObj);
          if (voiceEnabledRef.current) {
            listenForCustomer();
          }
        },
        onError: (err) => {
          if (greetingToken !== welcomeGreetingTokenRef.current) return;
          console.error("[TTS] Startup greeting synthesis/playback failed:", err);
          startupGreetingInFlightRef.current = false;
          startupGreetingHandledRef.current = false;
          setSpeakingMessage("");
          setVoiceState("idle");
        },
      }
    );
  }, [getActiveSessionId, listenForCustomer, markGreetingPlayed]);

  // ====================================================
  // START VOICE CONVERSATION
  // ====================================================
  const startVoiceConversation = useCallback(
    async (customGreeting) => {
      const sessionId = getActiveSessionId();

      if (voiceEnabledRef.current || isStartingRef.current) return;
      isStartingRef.current = true;

      languagePreferenceRef.current = "en";
      setLanguagePreference("en");

      ttsService.unlockAudio?.();
      if (pendingPlaybackRef.current) {
        flushPendingAudio();
      }

      const alreadyGreeted =
        !customGreeting &&
        (greetedSessionIdRef.current === sessionId ||
          startupGreetingHandledRef.current ||
          startupGreetingInFlightRef.current ||
          (typeof window !== "undefined" &&
            sessionStorage.getItem(`kiosk_greeting_played_${sessionId}`) === "true"));

      voiceEnabledRef.current = true;
      processingRef.current = false;
      turnPhaseRef.current = "idle";
      micInitErrorRef.current = null;
      optCall(voiceService, "setInterruptionHandler", handleVoiceInterruptionRef.current);
      setVoiceEnabled(true);
      if (!voiceService.isSpeaking()) {
        setVoiceState("idle");
      }
      setErrorMessage("");

      try {
        const startSessionEpoch = activeSessionEpochRef.current;

        // Acquire microphone, analyser, pre-roll buffer, and VAD before greeting TTS plays.
        let micInitFailed = null;
        try {
          await Promise.resolve(voiceService.prepareVoiceInput());
        } catch (err) {
          console.warn("Ambient microphone preparation notice:", err);
          micInitFailed = err;
          micInitErrorRef.current = err;
        }

        if (
          startSessionEpoch !== activeSessionEpochRef.current ||
          !voiceEnabledRef.current ||
          !isMountedRef.current
        ) {
          isStartingRef.current = false;
          return;
        }

        if (!micInitFailed) {
          // Prime callbacks and mark session active right before greeting playback
          // so playback-aware VAD monitoring starts immediately when the greeting begins.
          const {
            handleTranscript,
            handleMicError,
            options: listenerOpts,
          } = buildListeningHandlers();
          optCall(voiceService, "primeListeningSession", handleTranscript, handleMicError, listenerOpts);
        }

        if (alreadyGreeted || voiceService.isSpeaking()) {
          if (alreadyGreeted && sessionId && sessionId !== "default-kiosk-session" && typeof window !== "undefined") {
            sessionStorage.setItem(`kiosk_greeting_played_${sessionId}`, "true");
          }
          isStartingRef.current = false;
          if (micInitFailed) {
            if (!voiceService.isSpeaking() && !startupGreetingInFlightRef.current) {
              processingRef.current = false;
              turnPhaseRef.current = "error";
              setVoiceState("error");
              setErrorMessage(micInitFailed?.message || "Microphone input unavailable.");
            }
            return;
          }
          if (!voiceService.isSpeaking() && !startupGreetingInFlightRef.current) {
            listenForCustomer();
          }
          return;
        }

        markGreetingPlayed(sessionId);

        const greetingText = customGreeting || CANONICAL_ENGLISH_GREETING;

        setVoiceState("speaking");
        setSpeakingMessage(greetingText);
        voiceService.speak(
          greetingText,
          () => {
            if (startSessionEpoch !== activeSessionEpochRef.current) return;
            isStartingRef.current = false;
            if (!isMountedRef.current) return;
            setVoiceState("idle");
            setSpeakingMessage("");
            if (voiceEnabledRef.current) {
              if (micInitErrorRef.current) {
                processingRef.current = false;
                turnPhaseRef.current = "error";
                setVoiceState("error");
                setErrorMessage(micInitErrorRef.current?.message || "Microphone input unavailable.");
              } else {
                listenForCustomer();
              }
            }
          },
          {
            isGreeting: !customGreeting,
            onStart: () => {
              if (startSessionEpoch !== activeSessionEpochRef.current) return;
              markGreetingPlayed(sessionId);
            },
            onAutoplayBlocked: (audioObj) => {
              if (startSessionEpoch !== activeSessionEpochRef.current) return;
              isStartingRef.current = false;
              if (!customGreeting) {
                startupGreetingHandledRef.current = false;
                greetedSessionIdRef.current = null;
                if (typeof window !== "undefined") {
                  sessionStorage.removeItem(`kiosk_greeting_played_${sessionId}`);
                }
              }
              setSpeakingMessage("");
              pendingPlaybackRef.current = {
                audio: audioObj,
                text: greetingText,
                isGreeting: !customGreeting,
                sessionId,
                sessionEpoch: startSessionEpoch,
                startListeningOnEnd: true,
              };
              setPendingAudio(audioObj);
              setVoiceState("idle");
            },
            onError: (err) => {
              if (startSessionEpoch !== activeSessionEpochRef.current) return;
              console.error("[TTS] Initial voice greeting failed cleanly (continuing to listen):", err);
              isStartingRef.current = false;
              setSpeakingMessage("");
              setVoiceState("idle");
              if (!customGreeting) {
                startupGreetingHandledRef.current = false;
              }
            },
          }
        );
      } catch (error) {
        isStartingRef.current = false;
        console.warn("Could not start ambient voice input:", error);
        setVoiceState("error");
        setErrorMessage(error?.message || "Microphone access needed for voice.");
      }
    },
    [buildListeningHandlers, flushPendingAudio, getActiveSessionId, listenForCustomer, markGreetingPlayed]
  );

  // ====================================================
  // STOP VOICE CONVERSATION
  // ====================================================
  const stopVoiceConversation = useCallback(
    (diagnostics = {}) => {
      const diagInput =
        typeof diagnostics === "string"
          ? { reason: diagnostics }
          : diagnostics && typeof diagnostics === "object"
            ? diagnostics
            : {};
      const shutdownDiagnostics = buildShutdownDiagnostics(
        diagInput.caller || "VoiceConversationProvider.stopVoiceConversation",
        diagInput.reason || "stop_voice_conversation",
        diagInput
      );
      voiceEnabledRef.current = false;
      isStartingRef.current = false;
      cancelInFlightTurn({ clearContinuation: true });
      voiceService.stopVoiceSession(shutdownDiagnostics);
      setSpeakingMessage("");
      setVoiceEnabled(false);
      setVoiceState("idle");
    },
    [buildShutdownDiagnostics, cancelInFlightTurn]
  );

  // ====================================================
  // RESET CONVERSATION SESSION (NEW CUSTOMER ISOLATION)
  // ====================================================
  const resetConversationSession = useCallback(
    (options = {}) => {
      const {
        preserveActiveGreeting = false,
        caller = "VoiceConversationProvider.resetConversationSession",
        reason = "reset_conversation_session",
        stack = "",
      } = options || {};
      activeSessionEpochRef.current += 1;

      const pending = pendingPlaybackRef.current;
      const canPreserveGreeting = Boolean(
        preserveActiveGreeting &&
        !voiceEnabledRef.current &&
        (startupGreetingInFlightRef.current ||
          startupGreetingHandledRef.current ||
          (pending && pending.isGreeting) ||
          voiceService.isSpeaking())
      );

      if (!canPreserveGreeting) {
        welcomeGreetingTokenRef.current += 1;
        stopVoiceConversation({
          caller,
          reason,
          ...(stack
            ? { stack }
            : isVoiceDebugEnabled()
              ? { stack: new Error(`Voice reset (${caller}: ${reason})`).stack || "" }
              : {}),
        });
        resetGreetingState();
      } else {
        isStartingRef.current = false;
        cancelInFlightTurn({ preserveAudio: true, clearContinuation: true });
        voiceEnabledRef.current = false;
        setVoiceEnabled(false);
        if (!startupGreetingInFlightRef.current && !voiceService.isSpeaking()) {
          setVoiceState("idle");
          setSpeakingMessage("");
        }
      }

      // Wipe any interrupted-assistant context AFTER cancelInFlightTurn drains TTS snapshot
      pendingInterruptedCtxRef.current = null;
      processedVoiceUtteranceIdsRef.current.clear();
      setLastTranscript("");
      setErrorMessage("");
      setActiveClarification(null);
      languagePreferenceRef.current = "en";
      setLanguagePreference("en");
      if (!canPreserveGreeting) {
        setSpeakingMessage("");
      }

      clearStoredSessionId({ clearGreetingMarker: true });
    },
    [cancelInFlightTurn, resetGreetingState, stopVoiceConversation]
  );

  // ====================================================
  // UNIFIED MESSAGE DISPATCH (SHARES TURN CONTROLLER)
  // ====================================================
  const dispatchMessage = useCallback(
    async (text) => {
      if (!text || !text.trim()) return null;
      ttsService.unlockAudio?.();
      return executeAgentTurn(text, {
        inputModality: "text",
        listenAfterTurn: voiceEnabledRef.current,
      });
    },
    [executeAgentTurn]
  );

  return (
    <VoiceConversationContext.Provider
      value={{
        voiceActive: voiceEnabled,
        voiceState,
        lastTranscript,
        speakingMessage,
        errorMessage,
        pendingAudio,
        languagePreference,
        activeClarification,
        setActiveClarification,
        setLanguagePreference: updateLanguagePreference,
        playStartupGreeting,
        flushPendingAudio,
        syncGreetingToSession,
        resetGreetingState,
        resetConversationSession,
        startVoiceConversation,
        stopVoiceConversation,
        listenForCustomer,
        dispatchMessage,
      }}
    >
      {children}
    </VoiceConversationContext.Provider>
  );
}

const defaultVoiceContext = {
  voiceActive: false,
  voiceState: "idle",
  lastTranscript: "",
  speakingMessage: "",
  errorMessage: "",
  pendingAudio: null,
  languagePreference: "en",
  activeClarification: null,
  setActiveClarification: () => { },
  setLanguagePreference: () => { },
  playStartupGreeting: () => { },
  flushPendingAudio: () => false,
  syncGreetingToSession: () => { },
  resetGreetingState: () => { },
  resetConversationSession: () => { },
  startVoiceConversation: () => { },
  stopVoiceConversation: () => { },
  listenForCustomer: () => { },
  dispatchMessage: () => { },
};

export function useVoiceConversation() {
  const context = useContext(VoiceConversationContext);
  return context || defaultVoiceContext;
}
