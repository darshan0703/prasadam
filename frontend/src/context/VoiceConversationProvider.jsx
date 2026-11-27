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
import {
  startListening,
  stopListening,
  speak,
  stopSpeaking,
  prepareVoiceInput,
  setInterruptionHandler,
  stopVoiceSession,
  isSpeaking,
} from "../services/voice/voiceService";
import { sendCustomerMessage, resolveUiScreenAndContext } from "../services/voice/conversationService";
import { handleKioskResponse } from "../services/responseHandler";
import * as ttsService from "../services/voice/ttsService";
import {
  createInteractionId,
  setActiveInteractionId,
  finalizeInteractionPerf,
} from "../utils/perfTracker";

export const CANONICAL_KANNADA_GREETING =
  "ನಮಸ್ಕಾರ! ಪ್ರಸಾದಂಗೆ ಸ್ವಾಗತ. ನಿಮಗೆ ಏನು ಬೇಕು?";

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
  const [languagePreference, setLanguagePreference] = useState("AUTO"); // AUTO, kn, en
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
  const languagePreferenceRef = useRef("AUTO");
  const greetedSessionIdRef = useRef(null);
  const startupGreetingHandledRef = useRef(false);
  const startupGreetingInFlightRef = useRef(false);
  const pendingPlaybackRef = useRef(null);
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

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

  const syncGreetingToSession = useCallback(
    (sessionId) => {
      if (!sessionId) return;
      if (
        startupGreetingHandledRef.current ||
        startupGreetingInFlightRef.current ||
        isSpeaking()
      ) {
        greetedSessionIdRef.current = sessionId;
        if (typeof window !== "undefined") {
          sessionStorage.setItem(`kiosk_greeting_played_${sessionId}`, "true");
        }
      }
    },
    []
  );

  const resetGreetingState = useCallback(() => {
    startupGreetingHandledRef.current = false;
    startupGreetingInFlightRef.current = false;
    greetedSessionIdRef.current = null;
    pendingPlaybackRef.current = null;
    setPendingAudio(null);
  }, []);

  const updateLanguagePreference = useCallback((pref) => {
    languagePreferenceRef.current = pref;
    setLanguagePreference(pref);
    console.log("VOICE LANGUAGE PREFERENCE UPDATED:", pref);
  }, []);

  // ====================================================
  // LISTEN FOR CUSTOMER
  // ====================================================
  const listenForCustomer = useCallback(() => {
    if (!voiceEnabledRef.current || processingRef.current || isSpeaking()) {
      return;
    }

    console.log("STARTING CUSTOMER LISTENING LOOP");
    setVoiceState("listening");
    setErrorMessage("");

    startListening(
      async (transcript, speechMeta = {}) => {
        if (!voiceEnabledRef.current || processingRef.current || isSpeaking()) {
          return;
        }

        const interactionId = speechMeta?.interactionId || createInteractionId("vx");
        setActiveInteractionId(interactionId);

        processingRef.current = true;
        setVoiceState("processing");
        setLastTranscript(transcript);

        try {
          const sessionId =
            (typeof window !== "undefined" &&
              (sessionStorage.getItem("session_id") ||
                localStorage.getItem("session_id"))) ||
            "default-kiosk-session";

          const { screen: canonicalScreen, uiContext } = resolveUiScreenAndContext(locationRef.current);
          console.log("SENDING CUSTOMER MESSAGE:", transcript, "LANG:", languagePreferenceRef.current);
          const data = await sendCustomerMessage(
            transcript,
            sessionId,
            canonicalScreen,
            languagePreferenceRef.current,
            {
              inputModality: "voice",
              uiContext,
              interactionId,
            }
          );

          if (!voiceEnabledRef.current) {
            processingRef.current = false;
            setVoiceState("idle");
            finalizeInteractionPerf(interactionId, "voice_disabled_mid_turn");
            return;
          }

          console.log("VOICE BACKEND RESPONSE:", data);

          // 1. Authoritative Cart & Clarification Synchronization
          if (data?.data?.cart && Array.isArray(data.data.cart)) {
            syncCart(data.data);
          } else if (data?.cart && Array.isArray(data.cart)) {
            syncCart(data);
          }
          syncClarificationFromResponse(data);

          // 2. Execute Navigation and UI Actions
          handleKioskResponse(data, {
            navigate,
            location: locationRef.current,
            executeUIAction,
            interactionId,
          });

          // 3. Spoken Audio Response with loop return
          if (data?.message) {
            setVoiceState("speaking");
            setSpeakingMessage(data.message);
            speak(
              data.message,
              () => {
                setSpeakingMessage("");
                processingRef.current = false;
                setVoiceState("idle");
                if (voiceEnabledRef.current) {
                  listenForCustomer();
                }
              },
              {
                interactionId,
                onAutoplayBlocked: (audioObj) => {
                  setSpeakingMessage("");
                  pendingPlaybackRef.current = {
                    audio: audioObj,
                    text: data.message,
                    isGreeting: false,
                    startListeningOnEnd: true,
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
            if (voiceEnabledRef.current) {
              listenForCustomer();
            }
          }
        } catch (error) {
          finalizeInteractionPerf(interactionId, "voice_processing_error");
          console.error("VOICE PROCESSING ERROR:", error);
          processingRef.current = false;
          setVoiceState("error");
          setErrorMessage("Could not process voice request.");

          if (voiceEnabledRef.current) {
            setTimeout(listenForCustomer, 1500);
          }
        }
      },
      (error) => {
        console.warn("Microphone listener error:", error);
        setVoiceState("error");
        setErrorMessage(error?.message || "Microphone input unavailable.");
      }
    );
  }, [navigate, syncCart, executeUIAction]);

  // ====================================================
  // BARGE-IN / INTERRUPTION
  // ====================================================
  useEffect(() => {
    setInterruptionHandler(() => {
      if (!voiceEnabledRef.current) return;
      console.log("CUSTOMER TOOK THE TURN (INTERRUPTION)");
      processingRef.current = false;
      listenForCustomer();
    });

    return () => {
      setInterruptionHandler(null);
    };
  }, [listenForCustomer]);

  // ====================================================
  // FIRST-TOUCH AUTOPLAY UNLOCK & PENDING AUDIO REPLAY
  // ====================================================
  const flushPendingAudio = useCallback(() => {
    const pending = pendingPlaybackRef.current;
    if (!pending || !pending.audio) {
      return false;
    }

    pendingPlaybackRef.current = null;
    setPendingAudio(null);

    if (pending.isGreeting) {
      markGreetingPlayed(getActiveSessionId());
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
      onStart: () => {
        if (pending.isGreeting) {
          markGreetingPlayed(getActiveSessionId());
        }
      },
      onComplete: () => {
        isStartingRef.current = false;
        processingRef.current = false;
        setSpeakingMessage("");
        setVoiceState("idle");
        if (pending.startListeningOnEnd || voiceEnabledRef.current) {
          listenForCustomer();
        }
      },
      onError: (err) => {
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
  // STARTUP KANNADA GREETING (ON KIOSK LAUNCH)
  // ====================================================
  const playStartupGreeting = useCallback(() => {
    const sid = getActiveSessionId();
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
      isSpeaking()
    ) {
      return;
    }

    startupGreetingInFlightRef.current = true;
    setVoiceState("speaking");
    setSpeakingMessage(CANONICAL_KANNADA_GREETING);

    speak(
      CANONICAL_KANNADA_GREETING,
      () => {
        startupGreetingInFlightRef.current = false;
        startupGreetingHandledRef.current = true;
        setSpeakingMessage("");
        setVoiceState("idle");
        if (voiceEnabledRef.current) {
          listenForCustomer();
        }
      },
      {
        onStart: () => {
          markGreetingPlayed(getActiveSessionId());
        },
        onAutoplayBlocked: (audioObj) => {
          startupGreetingInFlightRef.current = false;
          startupGreetingHandledRef.current = false;
          setSpeakingMessage("");
          setVoiceState("idle");
          pendingPlaybackRef.current = {
            audio: audioObj,
            text: CANONICAL_KANNADA_GREETING,
            isGreeting: true,
            startListeningOnEnd: false,
          };
          setPendingAudio(audioObj);
        },
        onError: (err) => {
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

      // Reset language mode to AUTO for fresh session
      languagePreferenceRef.current = "AUTO";
      setLanguagePreference("AUTO");

      ttsService.unlockAudio?.();
      // If a startup greeting was queued behind autoplay policy, play it immediately inside this gesture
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
      if (!isSpeaking()) {
        setVoiceState("idle");
      }
      setErrorMessage("");

      console.log("VOICE INTERFACE ENABLED");

      try {
        // Concurrently prepare microphone input in background without delaying greeting playback
        prepareVoiceInput().catch((err) => {
          console.warn("Ambient microphone preparation notice:", err);
        });

        // If this session has already received the initial greeting (or startup greeting is actively playing),
        // proceed cleanly without duplicate audio playback
        if (alreadyGreeted || isSpeaking()) {
          if (alreadyGreeted && sessionId && sessionId !== "default-kiosk-session" && typeof window !== "undefined") {
            sessionStorage.setItem(`kiosk_greeting_played_${sessionId}`, "true");
          }
          isStartingRef.current = false;
          if (!isSpeaking() && !startupGreetingInFlightRef.current) {
            listenForCustomer();
          }
          return;
        }

        // Atomically record that the initial greeting has been triggered for this customer session
        markGreetingPlayed(sessionId);

        const greetingText = customGreeting || CANONICAL_KANNADA_GREETING;

        // Initial Kannada Greeting: exact greeting spoken via Google Cloud TTS kn-IN-Chirp3-HD-Despina
        setVoiceState("speaking");
        setSpeakingMessage(greetingText);
        speak(
          greetingText,
          () => {
            isStartingRef.current = false;
            if (!isMountedRef.current) return;
            setVoiceState("idle");
            setSpeakingMessage("");
            if (voiceEnabledRef.current) {
              listenForCustomer();
            }
          },
          {
            onStart: () => {
              markGreetingPlayed(getActiveSessionId());
            },
            onAutoplayBlocked: (audioObj) => {
              isStartingRef.current = false;
              // Do not mark session as greeted until audio actually unlocks and plays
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
                startListeningOnEnd: true,
              };
              setPendingAudio(audioObj);
              setVoiceState("idle");
            },
            onError: (err) => {
              console.error("[TTS] Initial voice greeting failed:", err);
              isStartingRef.current = false;
              if (!customGreeting) {
                startupGreetingHandledRef.current = false;
              }
            },
          }
        );
      } catch (error) {
        isStartingRef.current = false;
        console.warn("Could not start ambient voice input:", error);
        // Still enable voice interface so typed/modal remains active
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
    processingRef.current = false;
    stopSpeaking();
    stopVoiceSession();
    setSpeakingMessage("");
    setVoiceEnabled(false);
    setVoiceState("idle");
    console.log("VOICE INTERFACE DISABLED");
  }, []);

  // ====================================================
  // DISPATCH TYPED / MODAL MESSAGE
  // ====================================================
  const dispatchMessage = useCallback(
    async (text) => {
      if (!text || !text.trim()) return;

      const interactionId = createInteractionId("tx");
      setActiveInteractionId(interactionId);
      ttsService.unlockAudio?.();
      processingRef.current = true;
      setVoiceState("processing");
      setLastTranscript(text.trim());

      try {
        const sessionId =
          (typeof window !== "undefined" &&
            (sessionStorage.getItem("session_id") ||
              localStorage.getItem("session_id"))) ||
          "default-kiosk-session";

        const { screen: canonicalScreen, uiContext } = resolveUiScreenAndContext(locationRef.current);
        const data = await sendCustomerMessage(
          text.trim(),
          sessionId,
          canonicalScreen,
          languagePreferenceRef.current,
          {
            inputModality: "text",
            uiContext,
            interactionId,
          }
        );

        if (data?.data?.cart && Array.isArray(data.data.cart)) {
          syncCart(data.data);
        } else if (data?.cart && Array.isArray(data.cart)) {
          syncCart(data);
        }
        syncClarificationFromResponse(data);

        handleKioskResponse(data, {
          navigate,
          location: locationRef.current,
          executeUIAction,
          interactionId,
        });

        if (data?.message) {
          setVoiceState("speaking");
          setSpeakingMessage(data.message);
          speak(
            data.message,
            () => {
              setSpeakingMessage("");
              processingRef.current = false;
              setVoiceState("idle");
              if (voiceEnabledRef.current) {
                listenForCustomer();
              }
            },
            {
              interactionId,
              onAutoplayBlocked: (audioObj) => {
                setSpeakingMessage("");
                pendingPlaybackRef.current = {
                  audio: audioObj,
                  text: data.message,
                  isGreeting: false,
                  startListeningOnEnd: true,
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
        }
      } catch (err) {
        finalizeInteractionPerf(interactionId, "dispatch_error");
        console.error("Dispatch message error:", err);
        processingRef.current = false;
        setVoiceState("error");
        setErrorMessage("Could not connect to conversation service.");
      }
    },
    [navigate, syncCart, executeUIAction, listenForCustomer]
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
  languagePreference: "AUTO",
  activeClarification: null,
  setActiveClarification: () => { },
  setLanguagePreference: () => { },
  playStartupGreeting: () => { },
  flushPendingAudio: () => false,
  syncGreetingToSession: () => { },
  resetGreetingState: () => { },
  startVoiceConversation: () => { },
  stopVoiceConversation: () => { },
  listenForCustomer: () => { },
  dispatchMessage: () => { },
};

export function useVoiceConversation() {
  const context = useContext(VoiceConversationContext);
  return context || defaultVoiceContext;
}
