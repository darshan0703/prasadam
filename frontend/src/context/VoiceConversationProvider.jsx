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
  checkTurnCompleteness,
} from "../services/voice/conversationService";
import { handleKioskResponse } from "../services/responseHandler";
import * as ttsService from "../services/voice/ttsService";
import { VOICE_CALIBRATION } from "../services/voice/voiceCalibrationConfig";
import {
  createInteractionId,
  setActiveInteractionId,
  finalizeInteractionPerf,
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

const VoiceConversationContext = createContext(null);

export function VoiceConversationProvider({ children }) {
  const navigate = useNavigate();
  const location = useLocation();
  const locationRef = useRef(location);
  locationRef.current = location;

  const { syncCart } = useCart();
  const { executeUIAction } = useUIAction();

  const [voiceEnabled, setVoiceEnabled] = useState(false);
  const [voiceState, setVoiceState] = useState("idle"); // idle, listening, processing, speaking, error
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
    if (
      data?.data?.clarification === null ||
      stateClar === null ||
      data?.intent === "cancel_clarification" ||
      (data?.screen && data.screen !== "clarification")
    ) {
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

  const clearPendingContinuation = useCallback(() => {
    const pending = pendingContinuationRef.current;
    if (pending?.timer) {
      clearTimeout(pending.timer);
    }
    pendingContinuationRef.current = null;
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
      processingRef.current = false;
    },
    [clearPendingContinuation]
  );

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      cancelInFlightTurn({ clearContinuation: true });
      if (voiceEnabledRef.current) {
        voiceEnabledRef.current = false;
        voiceService.stopVoiceSession();
      }
    };
  }, [cancelInFlightTurn]);

  const getActiveSessionId = useCallback(() => {
    if (typeof window === "undefined") return "default-kiosk-session";
    return (
      sessionStorage.getItem("session_id") ||
      localStorage.getItem("session_id") ||
      "default-kiosk-session"
    );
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

  const updateLanguagePreference = useCallback((_pref) => {
    languagePreferenceRef.current = "en";
    setLanguagePreference("en");
    if (voiceEnabledRef.current) {
      voiceService.updateListeningLanguage?.("en");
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
      if (!text) return null;

      const turnSessionEpoch = sessionEpoch ?? activeSessionEpochRef.current;
      if (turnSessionEpoch !== activeSessionEpochRef.current) {
        return null;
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

      processingRef.current = true;
      setVoiceState("processing");
      setLastTranscript(text);
      setErrorMessage("");

      const sessionId = sessionIdOverride || getActiveSessionId();
      const { screen: canonicalScreen, uiContext } = resolveUiScreenAndContext(locationRef.current);
      const interruptedCtx = pendingInterruptedCtxRef.current;
      pendingInterruptedCtxRef.current = null;

      let posCommittedForTurn = false;
      const appliedStreamedNavTargets = new Set();
      const appliedStreamedUiActions = new Set();

      const buildNavSignature = (dest, navOpts) => {
        if (dest === -1) return "BACK";
        const clar = navOpts?.state?.clarification;
        const clarKey = clar
          ? `${clar.display_mode || clar.mode || ""}|${clar.query || ""}|${clar.discovery_query || ""}|${(clar.options || []).map((o) => o.id).join(",")}`
          : "";
        return `${String(dest)}|${clarKey}`;
      };

      const buildUiActionSignature = (action, value) => {
        try {
          return JSON.stringify([action, value ?? null]);
        } catch {
          return `${String(action)}:${String(value)}`;
        }
      };

      const createTurnDispatchers = () => ({
        navigate: (dest, navOpts) => {
          const sig = buildNavSignature(dest, navOpts);
          if (appliedStreamedNavTargets.has(sig)) {
            return;
          }
          appliedStreamedNavTargets.add(sig);
          navigate?.(dest, navOpts);
        },
        executeUIAction: (action, value, extra) => {
          const sig = buildUiActionSignature(action, value);
          if (appliedStreamedUiActions.has(sig)) {
            return;
          }
          appliedStreamedUiActions.add(sig);
          executeUIAction?.(action, value, extra);
        },
      });
      const canStreamPlayer =
        Object.prototype.hasOwnProperty.call(ttsService, "createStreamAudioPlayer") &&
        typeof ttsService.createStreamAudioPlayer === "function";
      let streamPlayer = null;
      let streamPlayerCompleted = false;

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
            lang: "en",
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
            processingRef.current = false;
            setVoiceState("idle");
            if (listenAfterTurn && voiceEnabledRef.current) {
              listenForCustomerRef.current?.rearm();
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
              if (Array.isArray(ev?.cart)) {
                syncCart(ev);
              }
              syncClarificationFromResponse({ screen: ev?.screen, data: ev });
              const turnDispatchers = createTurnDispatchers();
              handleKioskResponse(
                {
                  screen: ev?.screen,
                  intent: ev?.intent,
                  actions: ev?.actions || [],
                  data: ev,
                },
                {
                  navigate: turnDispatchers.navigate,
                  location: locationRef.current,
                  executeUIAction: turnDispatchers.executeUIAction,
                  interactionId,
                }
              );
            },
            onWaitingAck: (ackEv) => {
              if (
                turnSessionEpoch !== activeSessionEpochRef.current ||
                turnId !== activeTurnIdRef.current ||
                controller.signal.aborted
              ) {
                return;
              }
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
          processingRef.current = false;
          setVoiceState("idle");
          finalizeInteractionPerf(interactionId, "voice_disabled_mid_turn");
          return null;
        }

        if (data?.data?.cart && Array.isArray(data.data.cart)) {
          syncCart(data.data);
        } else if (data?.cart && Array.isArray(data.cart)) {
          syncCart(data);
        }
        syncClarificationFromResponse(data);

        const finalDispatchers = createTurnDispatchers();
        handleKioskResponse(data, {
          navigate: finalDispatchers.navigate,
          location: locationRef.current,
          executeUIAction: finalDispatchers.executeUIAction,
          interactionId,
        });

        if (streamPlayer && streamPlayer.hasAudioChunks()) {
          if (data?.message) {
            setSpeakingMessage(data.message);
          }
          if (!streamPlayerCompleted) {
            setVoiceState("speaking");
          }
          streamPlayer.markStreamEnded();
        } else if (data?.message) {
          setVoiceState("speaking");
          setSpeakingMessage(data.message);
          voiceService.speak(
            data.message,
            () => {
              if (turnSessionEpoch !== activeSessionEpochRef.current || turnId !== activeTurnIdRef.current) return;
              setSpeakingMessage("");
              processingRef.current = false;
              setVoiceState("idle");
              if (listenAfterTurn && voiceEnabledRef.current) {
                listenForCustomerRef.current?.rearm();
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
                processingRef.current = false;
                setVoiceState("idle");
              },
            }
          );
        } else {
          finalizeInteractionPerf(interactionId, "no_tts_message");
          processingRef.current = false;
          setVoiceState("idle");
          if (listenAfterTurn && voiceEnabledRef.current) {
            listenForCustomerRef.current?.rearm();
          }
        }
        return data;
      } catch (error) {
        if (activeTurnControllerRef.current === controller) {
          activeTurnControllerRef.current = null;
        }
        streamPlayer?.cancel?.();

        if (
          error?.name === "AbortError" ||
          turnSessionEpoch !== activeSessionEpochRef.current ||
          turnId !== activeTurnIdRef.current ||
          controller.signal.aborted
        ) {
          finalizeInteractionPerf(interactionId, "turn_aborted");
          return null;
        }

        finalizeInteractionPerf(interactionId, "voice_processing_error");
        console.error("VOICE PROCESSING ERROR:", error);
        processingRef.current = false;
        setVoiceState("error");
        setErrorMessage("Could not process voice request.");

        if (voiceEnabledRef.current) {
          setTimeout(() => {
            if (
              turnSessionEpoch === activeSessionEpochRef.current &&
              voiceEnabledRef.current &&
              turnId === activeTurnIdRef.current
            ) {
              listenForCustomerRef.current?.rearm();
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
      syncCart,
      syncClarificationFromResponse,
    ]
  );
  executeAgentTurnRef.current = executeAgentTurn;

  // ====================================================
  // LISTEN FOR CUSTOMER (SINGLE ENTRY POINT)
  // ====================================================
  const listenForCustomer = useCallback(
    (listenOptions = {}) => {
      if (!voiceEnabledRef.current || processingRef.current || voiceService.isSpeaking()) {
        return;
      }

      const listenerSessionEpoch = activeSessionEpochRef.current;
      const capturedSessionId = getActiveSessionId();

      setVoiceState("listening");
      if (!listenOptions.preserveError) {
        setErrorMessage("");
      }

      const handleTranscript = async (transcript, speechMeta = {}) => {
        if (
          listenerSessionEpoch !== activeSessionEpochRef.current ||
          !voiceEnabledRef.current ||
          processingRef.current
        ) {
          return;
        }

        const pendingCont = pendingContinuationRef.current;
        if (pendingCont) {
          clearPendingContinuation();
          if (pendingCont.sessionEpoch !== activeSessionEpochRef.current) {
            return;
          }
          const combined = `${pendingCont.text} ${transcript}`.replace(/\s+/g, " ").trim();
          await executeAgentTurnRef.current?.(combined, {
            inputModality: "voice",
            speechMeta,
            listenAfterTurn: true,
            sessionIdOverride: pendingCont.sessionId || capturedSessionId,
            sessionEpoch: listenerSessionEpoch,
          });
          return;
        }

        // Semantic endpoint check: avoid premature cutoff on incomplete pauses
        if (speechMeta?.reason !== "confirmed_short_barge_in") {
          const epCheck = await checkTurnCompleteness(transcript);
          if (
            listenerSessionEpoch !== activeSessionEpochRef.current ||
            !voiceEnabledRef.current ||
            processingRef.current
          ) {
            return;
          }
          if (epCheck?.status === "INCOMPLETE") {
            const heldTimer = setTimeout(() => {
              const held = pendingContinuationRef.current;
              if (
                !held ||
                held.sessionEpoch !== activeSessionEpochRef.current ||
                !voiceEnabledRef.current ||
                processingRef.current
              ) {
                return;
              }
              clearPendingContinuation();
              voiceService.stopListening("continuation_commit");
              executeAgentTurnRef.current?.(held.text, {
                inputModality: "voice",
                speechMeta: {
                  ...speechMeta,
                  sttMetadata: held.sttMetadata || speechMeta?.sttMetadata,
                },
                listenAfterTurn: true,
                sessionIdOverride: held.sessionId || capturedSessionId,
                sessionEpoch: held.sessionEpoch,
              });
            }, 1800);

            pendingContinuationRef.current = {
              text: transcript,
              sttMetadata: speechMeta?.sttMetadata,
              timer: heldTimer,
              sessionEpoch: listenerSessionEpoch,
              sessionId: capturedSessionId,
            };
            setLastTranscript(`${transcript}...`);
            setVoiceState("listening");
            voiceService.startListening(handleTranscript, handleMicError, {
              lang: "en",
              silenceDelay: VOICE_CALIBRATION.VAD.continuationSilenceDelayMs,
              onSilence: () => {},
            });
            return;
          }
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
        setVoiceState("error");
        setErrorMessage(error?.message || "Microphone input unavailable.");
      };

      listenForCustomerRef.current = {
        onTranscript: handleTranscript,
        onError: handleMicError,
        rearm: (opts) => {
          if (listenerSessionEpoch !== activeSessionEpochRef.current) return;
          listenForCustomer(opts);
        },
      };

      voiceService.startListening(handleTranscript, handleMicError, {
        lang: "en",
        silenceDelay: listenOptions.silenceDelay ?? VOICE_CALIBRATION.VAD.silenceDelayMs,
        isBargeIn: Boolean(listenOptions.isBargeIn),
        onSilence: (info) => {
          if (listenerSessionEpoch !== activeSessionEpochRef.current || !voiceEnabledRef.current) {
            return;
          }
          if (info?.emptyOrUncertain && info?.uncertain && !info?.transcript) {
            setErrorMessage("Didn't catch that clearly — please speak again.");
          }
        },
      });
    },
    [clearPendingContinuation, getActiveSessionId]
  );

  useEffect(() => {
    listenForCustomerRef.current = {
      ...(listenForCustomerRef.current || {}),
      rearm: (opts) => listenForCustomer(opts),
    };
  }, [listenForCustomer]);

  // ====================================================
  // BARGE-IN / INTERRUPTION HANDLER
  // ====================================================
  useEffect(() => {
    voiceService.setInterruptionHandler((info = {}) => {
      if (!voiceEnabledRef.current) return;
      const isShortConfirmed = info?.type === "confirmed_short_barge_in";
      cancelInFlightTurn({
        preserveAudio: isShortConfirmed,
        clearContinuation: true,
        interruptedContext: info?.interruptedContext || null,
      });
      setVoiceState("listening");
      if (!isShortConfirmed && !voiceService.isListening()) {
        listenForCustomer({ isBargeIn: true });
      }
    });

    return () => {
      voiceService.setInterruptionHandler(null);
    };
  }, [cancelInFlightTurn, listenForCustomer]);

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
      setVoiceEnabled(true);
      if (!voiceService.isSpeaking()) {
        setVoiceState("idle");
      }
      setErrorMessage("");

      try {
        voiceService.prepareVoiceInput().catch((err) => {
          console.warn("Ambient microphone preparation notice:", err);
        });

        if (alreadyGreeted || voiceService.isSpeaking()) {
          if (alreadyGreeted && sessionId && sessionId !== "default-kiosk-session" && typeof window !== "undefined") {
            sessionStorage.setItem(`kiosk_greeting_played_${sessionId}`, "true");
          }
          isStartingRef.current = false;
          if (!voiceService.isSpeaking() && !startupGreetingInFlightRef.current) {
            listenForCustomer();
          }
          return;
        }

        markGreetingPlayed(sessionId);

        const greetingText = customGreeting || CANONICAL_ENGLISH_GREETING;
        const startSessionEpoch = activeSessionEpochRef.current;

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
              listenForCustomer();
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
    [flushPendingAudio, getActiveSessionId, listenForCustomer, markGreetingPlayed]
  );

  // ====================================================
  // STOP VOICE CONVERSATION
  // ====================================================
  const stopVoiceConversation = useCallback(() => {
    voiceEnabledRef.current = false;
    isStartingRef.current = false;
    cancelInFlightTurn({ clearContinuation: true });
    voiceService.stopVoiceSession();
    setSpeakingMessage("");
    setVoiceEnabled(false);
    setVoiceState("idle");
  }, [cancelInFlightTurn]);

  // ====================================================
  // RESET CONVERSATION SESSION (NEW CUSTOMER ISOLATION)
  // ====================================================
  const resetConversationSession = useCallback(
    ({ preserveActiveGreeting = false } = {}) => {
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
        stopVoiceConversation();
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
      setLastTranscript("");
      setErrorMessage("");
      setActiveClarification(null);
      languagePreferenceRef.current = "en";
      setLanguagePreference("en");
      if (!canPreserveGreeting) {
        setSpeakingMessage("");
      }

      if (typeof window !== "undefined") {
        const oldSessionId =
          sessionStorage.getItem("session_id") || localStorage.getItem("session_id");
        if (oldSessionId && oldSessionId !== "default-kiosk-session") {
          sessionStorage.removeItem(`kiosk_greeting_played_${oldSessionId}`);
        }
        sessionStorage.removeItem("session_id");
        localStorage.removeItem("session_id");
      }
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
