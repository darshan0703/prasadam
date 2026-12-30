import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act, waitFor } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import {
  VoiceConversationProvider,
  useVoiceConversation,
  CANONICAL_ENGLISH_GREETING,
} from "../../context/VoiceConversationProvider";
import CompactHeader from "../../components/CompactHeader";
import Home from "../../Pages/Home";
import * as api from "../api";
import * as conversationApi from "./conversationService";
import * as ttsService from "./ttsService";
import {
  isListening,
  stopVoiceSession,
} from "./voiceService";
import {
  getNoiseFloor,
  getInterruptionThreshold,
  adaptNoiseFloor,
  resetVAD,
} from "./vadService";
import { isValidTranscript } from "./transcriptFilter";

const mockClearCart = vi.fn();
vi.mock("../../context/CartContext", () => ({
  useCart: () => ({
    syncCart: vi.fn(),
    clearCart: mockClearCart,
    cart: [],
    itemCount: 0,
    total: 0,
  }),
}));

vi.mock("../../context/UIActionContext", () => ({
  useUIAction: () => ({
    executeUIAction: vi.fn(),
  }),
}));

import { useEffect } from "react";

function RouteObserver({ history }) {
  const location = useLocation();
  useEffect(() => {
    history.push(`${location.pathname}${location.search}`);
  }, [location, history]);
  return <div data-testid="current-route">{`${location.pathname}${location.search}`}</div>;
}

function TestHarness({ message = "Actually make it iced" } = {}) {
  const {
    startVoiceConversation,
    stopVoiceConversation,
    dispatchMessage,
    voiceActive,
    voiceState,
    speakingMessage,
    lastTranscript,
    activeClarification,
    pendingAudio,
    setActiveClarification,
  } = useVoiceConversation();

  return (
    <div>
      <CompactHeader />
      <button data-testid="start-voice" onClick={() => startVoiceConversation()}>
        Start
      </button>
      <button data-testid="stop-voice" onClick={() => stopVoiceSession() || stopVoiceConversation()}>
        Stop
      </button>
      <button data-testid="send-text" onClick={() => dispatchMessage(message)}>
        Send Text
      </button>
      <button
        data-testid="seed-clarification"
        onClick={() =>
          setActiveClarification({
            active: true,
            query: "Dosa",
            options: [{ id: "ghee_plain_dosa", name: "Ghee Plain Dosa", price: 70 }],
          })
        }
      >
        Seed Clarification
      </button>
      <div data-testid="voice-active">{String(voiceActive)}</div>
      <div data-testid="voice-state">{voiceState}</div>
      <div data-testid="speaking-message">{speakingMessage}</div>
      <div data-testid="last-transcript">{lastTranscript}</div>
      <div data-testid="has-clarification">{String(Boolean(activeClarification?.active))}</div>
      <div data-testid="has-pending-audio">{String(Boolean(pendingAudio))}</div>
    </div>
  );
}

describe("Single English Intelligent Voice Pipeline — Barge-In, Pause Recovery & Cancellation", () => {
  let tracks;
  let scriptProcessor;
  let audioLevel;
  let rafCallbacks;
  let rafIdCounter;
  let fakeNowMs;
  let perfNowSpy;
  let originalAudioContext;
  let originalAudio;
  let originalRaf;
  let originalCancelRaf;
  let originalCreateObjectURL;
  let originalRevokeObjectURL;
  let audioInstances;

  function emitAudioFrame(amplitude = 0.14, length = 2048) {
    if (!scriptProcessor?.onaudioprocess) return;
    const samples = new Float32Array(length).fill(amplitude);
    scriptProcessor.onaudioprocess({
      inputBuffer: {
        getChannelData: () => samples,
      },
    });
  }

  function stepRafAndTime(deltaMs, stepSize = 20) {
    const steps = Math.max(1, Math.ceil(deltaMs / stepSize));
    const perStep = deltaMs / steps;
    for (let i = 0; i < steps; i++) {
      fakeNowMs += perStep;
      const pending = [...rafCallbacks.values()];
      rafCallbacks.clear();
      for (const cb of pending) {
        cb(fakeNowMs);
      }
    }
  }

  beforeEach(() => {
    vi.restoreAllMocks();
    resetVAD();
    sessionStorage.clear();
    localStorage.clear();
    tracks = [];
    audioInstances = [];
    scriptProcessor = null;
    audioLevel = 0.0;
    rafCallbacks = new Map();
    rafIdCounter = 0;
    fakeNowMs = 1000;

    perfNowSpy = vi.spyOn(performance, "now").mockImplementation(() => fakeNowMs);
    originalRaf = globalThis.requestAnimationFrame;
    originalCancelRaf = globalThis.cancelAnimationFrame;
    globalThis.requestAnimationFrame = vi.fn((cb) => {
      const id = ++rafIdCounter;
      rafCallbacks.set(id, cb);
      return id;
    });
    globalThis.cancelAnimationFrame = vi.fn((id) => {
      rafCallbacks.delete(id);
    });

    originalCreateObjectURL = global.URL.createObjectURL;
    originalRevokeObjectURL = global.URL.revokeObjectURL;
    global.URL.createObjectURL = vi.fn(() => `blob:mock-${audioInstances.length}`);
    global.URL.revokeObjectURL = vi.fn();

    originalAudio = global.Audio;
    global.Audio = vi.fn().mockImplementation(function () {
      const inst = {
        play: vi.fn().mockImplementation(() => {
          inst.onplay?.();
          return Promise.resolve();
        }),
        pause: vi.fn(),
        load: vi.fn(),
        src: "",
        preload: "",
        volume: 1,
        duration: 4.0,
        currentTime: 0,
        onplay: null,
        onended: null,
        onerror: null,
      };
      audioInstances.push(inst);
      return inst;
    });

    originalAudioContext = window.AudioContext;
    window.AudioContext = class MockAudioContext {
      constructor() {
        this.state = "running";
        this.sampleRate = 16000;
        this.destination = {};
      }
      resume = vi.fn().mockResolvedValue(undefined);
      close = vi.fn().mockResolvedValue(undefined);
      createAnalyser = vi.fn(() => ({
        fftSize: 2048,
        smoothingTimeConstant: 0.8,
        getByteTimeDomainData: vi.fn((arr) => {
          const delta = Math.min(127, Math.round(audioLevel * 128));
          for (let i = 0; i < arr.length; i++) {
            arr[i] = i % 2 === 0 ? 128 + delta : 128 - delta;
          }
        }),
      }));
      createMediaStreamSource = vi.fn(() => ({
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
      createScriptProcessor = vi.fn(() => {
        scriptProcessor = {
          connect: vi.fn(),
          disconnect: vi.fn(),
          onaudioprocess: null,
        };
        return scriptProcessor;
      });
      createGain = vi.fn(() => ({
        gain: { value: 1 },
        connect: vi.fn(),
        disconnect: vi.fn(),
      }));
    };

    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockImplementation(async () => {
          const track = { stop: vi.fn(), readyState: "live", enabled: true };
          tracks.push(track);
          return {
            active: true,
            getTracks: () => [track],
            getAudioTracks: () => [track],
          };
        }),
      },
    });
  });

  afterEach(() => {
    ttsService.stopSpeaking();
    stopVoiceSession();
    window.AudioContext = originalAudioContext;
    global.Audio = originalAudio;
    global.URL.createObjectURL = originalCreateObjectURL;
    global.URL.revokeObjectURL = originalRevokeObjectURL;
    globalThis.requestAnimationFrame = originalRaf;
    globalThis.cancelAnimationFrame = originalCancelRaf;
    perfNowSpy?.mockRestore();
  });

  it("preserves short English menu/clarification utterances while rejecting acoustic non-speech tags", () => {
    expect(isValidTranscript("2")).toBe(true);
    expect(isValidTranscript("No")).toBe(true);
    expect(isValidTranscript("Yes")).toBe(true);
    expect(isValidTranscript("Tea")).toBe(true);
    expect(isValidTranscript("[cough]")).toBe(false);
    expect(isValidTranscript("coughing")).toBe(false);
    expect(isValidTranscript(".")).toBe(false);
    expect(isValidTranscript("[BLANK_AUDIO]")).toBe(false);
  });

  it("raises interruption threshold proportionally to active playback level and ignores brief noise bursts", () => {
    const idleFloor = getNoiseFloor();
    const quietThreshold = getInterruptionThreshold(0);
    const loudThreshold = getInterruptionThreshold(0.25);
    expect(loudThreshold).toBeGreaterThan(quietThreshold);

    // adaptNoiseFloor increases floor normally, and threshold remains clamped safely
    for (let i = 0; i < 10; i++) adaptNoiseFloor(0.03);
    expect(getNoiseFloor()).toBeGreaterThan(idleFloor);
  });

  it("recovers seamlessly when customer pauses briefly (<650ms) and resumes speaking softly inside hysteresis band", async () => {
    sessionStorage.setItem("session_id", "pause-recovery-session");
    sessionStorage.setItem("kiosk_greeting_played_pause-recovery-session", "true");

    vi.spyOn(conversationApi, "sendAudioForTranscription").mockResolvedValueOnce({
      success: true,
      text: "Give me one Masala Dosa and one Black Coffee.",
      detected_language: "en",
      language_probability: 1.0,
      model: "small.en",
      stt_latency_ms: 420,
    });
    vi.spyOn(conversationApi, "checkTurnCompleteness").mockResolvedValueOnce({ status: "COMPLETE" });
    const msgSpy = vi.spyOn(conversationApi, "sendCustomerMessage").mockResolvedValueOnce({
      message: "Added one Masala Dosa and one Black Coffee.",
      intent: "add_to_cart",
      screen: "menu_items",
      actions: [],
      data: { cart: [] },
    });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));

    // Part 1: speak "Give me one Masala Dosa"
    audioLevel = 0.14;
    stepRafAndTime(220);
    emitAudioFrame(0.14);

    // Natural 450ms pause (< 650ms silenceDelayMs) -> must NOT submit early!
    audioLevel = 0.0;
    stepRafAndTime(450);
    expect(conversationApi.sendAudioForTranscription).not.toHaveBeenCalled();

    // Resume softly inside hysteresis band (above speechStopThreshold, below speechStartThreshold)
    audioLevel = 0.03;
    stepRafAndTime(120);
    emitAudioFrame(0.08);
    expect(conversationApi.sendAudioForTranscription).not.toHaveBeenCalled();

    // Speak Part 2 cleanly then silence >= 650ms
    audioLevel = 0.14;
    stepRafAndTime(240);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(conversationApi.sendAudioForTranscription).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(msgSpy).toHaveBeenCalledTimes(1));
    expect(conversationApi.checkTurnCompleteness).not.toHaveBeenCalled();
    expect(msgSpy.mock.calls[0][0]).toBe("Give me one Masala Dosa and one Black Coffee.");
  });

  it("does not call /voice/endpoint-check and merges continued speech via startProcessingSpeechWatch before POS commit", async () => {
    sessionStorage.setItem("session_id", "incomplete-hold-session");
    sessionStorage.setItem("kiosk_greeting_played_incomplete-hold-session", "true");

    vi.spyOn(conversationApi, "sendAudioForTranscription")
      .mockResolvedValueOnce({
        success: true,
        text: "Can I get two dosas and",
        detected_language: "en",
        language_probability: 1.0,
        model: "small.en",
      })
      .mockResolvedValueOnce({
        success: true,
        text: "one black coffee please.",
        detected_language: "en",
        language_probability: 1.0,
        model: "small.en",
      });
    const epSpy = vi.spyOn(conversationApi, "checkTurnCompleteness").mockResolvedValue({ status: "COMPLETE" });
    let firstTurnSignal;
    let resolveFirstTurn;
    const msgSpy = vi
      .spyOn(conversationApi, "sendCustomerMessage")
      .mockImplementationOnce(
        (_msg, _sid, _scr, _lang, opts) =>
          new Promise((resolve, reject) => {
            firstTurnSignal = opts?.signal;
            resolveFirstTurn = resolve;
            opts?.signal?.addEventListener?.(
              "abort",
              () => {
                const err = new Error("Aborted");
                err.name = "AbortError";
                reject(err);
              },
              { once: true }
            );
          })
      )
      .mockResolvedValueOnce({
        message: "Added 2x Masala Dosa and 1x Black Coffee.",
        intent: "add_to_cart",
        screen: "menu_items",
        actions: [],
        data: { cart: [] },
      });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));

    const speakTurn = (speechMs = 340, silenceMs = 720) => {
      audioLevel = 0.14;
      stepRafAndTime(speechMs);
      emitAudioFrame(0.14);
      audioLevel = 0.0;
      stepRafAndTime(silenceMs);
    };

    // First paused fragment starts request WITHOUT blocking on /voice/endpoint-check
    speakTurn(340, 720);
    await waitFor(() => expect(msgSpy).toHaveBeenCalledTimes(1));
    expect(epSpy).not.toHaveBeenCalled();
    expect(firstTurnSignal?.aborted).toBe(false);

    // Customer resumes speaking before POS commits -> startProcessingSpeechWatch aborts turn 1 & captures remainder
    await waitFor(() => expect(rafCallbacks.size).toBeGreaterThan(0));
    audioLevel = 0.14;
    stepRafAndTime(400);
    await waitFor(() => expect(firstTurnSignal?.aborted).toBe(true));
    audioLevel = 0.0;
    await waitFor(() => expect(isListening()).toBe(true));

    // Late aborted resolution from Turn 1 cannot commit POS state
    await act(async () => {
      resolveFirstTurn?.({
        message: "Stale unmerged response",
        intent: "add_to_cart",
        screen: "menu_items",
        actions: [{ type: "add_to_cart", payload: { id: "ghee_roast_masala_dosa", quantity: 2 } }],
        data: { cart: [] },
      });
    });

    // Finish Turn 2 continuation -> merged into ONE agent request!
    // Re-armed continuation capture uses barge-in/strict speech confirm (~360ms) + 900ms silence hold.
    audioLevel = 0.14;
    stepRafAndTime(420);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(980);

    await waitFor(() => expect(msgSpy).toHaveBeenCalledTimes(2));
    expect(epSpy).not.toHaveBeenCalled();
    expect(msgSpy.mock.calls[1][0]).toBe("Can I get two dosas and one black coffee please.");
  });

  it("supports continuous barge-in during playback: ducks audio, cancels TTS, preserves played prefix, and recognizes new utterance", async () => {
    sessionStorage.setItem("session_id", "barge-in-session");
    sessionStorage.setItem("kiosk_greeting_played_barge-in-session", "true");

    vi.spyOn(conversationApi, "sendAudioForTranscription")
      .mockResolvedValueOnce({
        success: true,
        text: "Tell me about dosas.",
        detected_language: "en",
        language_probability: 1.0,
        model: "small.en",
      })
      .mockResolvedValueOnce({
        success: true,
        text: "Actually give me a Black Coffee instead.",
        detected_language: "en",
        language_probability: 1.0,
        model: "small.en",
      });
    vi.spyOn(conversationApi, "checkTurnCompleteness").mockResolvedValue({ status: "COMPLETE" });

    // First turn returns long 2-chunk spoken reply
    const fakeB64 = btoa("RIFF0000WAVEfmt ");
    const msgSpy = vi
      .spyOn(conversationApi, "sendCustomerMessage")
      .mockImplementationOnce(async (_msg, _sid, _scr, _lang, opts) => {
        opts?.onAudioChunk?.({
          chunk_index: 0,
          text: "We have Masala Dosa and Ghee Roast Masala Dosa.",
          audio_b64: fakeB64,
        });
        opts?.onAudioChunk?.({
          chunk_index: 1,
          text: "We also serve Set Dosa and Rava Dosa all day.",
          audio_b64: fakeB64,
        });
        return {
          message: "We have Masala Dosa and Ghee Roast Masala Dosa. We also serve Set Dosa and Rava Dosa all day.",
          intent: "menu_query",
          screen: "menu_items",
          actions: [],
          data: { cart: [] },
        };
      })
      .mockResolvedValueOnce({
        message: "Added one Black Coffee.",
        intent: "add_to_cart",
        screen: "menu_items",
        actions: [],
        data: { cart: [] },
      });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));

    // Turn 1 spoken
    audioLevel = 0.14;
    stepRafAndTime(220);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(screen.getByTestId("voice-state").textContent).toBe("speaking"));
    const ttsAudios = audioInstances.filter((a) => String(a.src || "").startsWith("blob:"));
    expect(ttsAudios.length).toBeGreaterThanOrEqual(1);
    const activeAudio = ttsAudios[ttsAudios.length - 1];
    activeAudio.currentTime = 2.0; // Halfway through chunk 0

    // Wait a tick for playback VAD rAF hook to register cleanly while assistant speaks
    await waitFor(() => expect(isListening()).toBe(true));
    await waitFor(() => expect(rafCallbacks.size).toBeGreaterThan(0));

    // Customer barges in loudly during playback -> ducks on onset (~200ms) -> hard-stops at >= 520ms!
    audioLevel = 0.18;
    stepRafAndTime(260);
    emitAudioFrame(0.18);
    expect(activeAudio.volume).toBeCloseTo(0.15, 2);

    stepRafAndTime(340); // total ~600ms >= 520ms sustained barge-in
    emitAudioFrame(0.18);

    await waitFor(() => expect(activeAudio.pause).toHaveBeenCalled());
    expect(ttsService.isSpeaking()).toBe(false);

    // Customer finishes their interrupting sentence
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(msgSpy).toHaveBeenCalledTimes(2));
    expect(msgSpy.mock.calls[1][0]).toBe("Actually give me a Black Coffee instead.");
    // Context passed to backend reflects ONLY the chunk being played when interrupted
    expect(msgSpy.mock.calls[1][4].interruptedAssistantContext).toMatchObject({
      spokenText: expect.stringContaining("We have Masala Dosa"),
      wasInterrupted: true,
    });
  });

  it("suppresses short passive backchannel ('mm-hm') during playback and resumes assistant audio without dropping turn", async () => {
    sessionStorage.setItem("session_id", "backchannel-session");
    sessionStorage.setItem("kiosk_greeting_played_backchannel-session", "true");

    vi.spyOn(conversationApi, "sendAudioForTranscription")
      .mockResolvedValueOnce({
        success: true,
        text: "What dosas do you serve?",
        detected_language: "en",
        language_probability: 1.0,
        model: "small.en",
      })
      .mockResolvedValueOnce({
        success: true,
        text: "mm-hm",
        detected_language: "en",
        language_probability: 0.95,
        model: "small.en",
      });
    vi.spyOn(conversationApi, "checkTurnCompleteness").mockResolvedValue({ status: "COMPLETE" });
    const bargeSpy = vi.spyOn(conversationApi, "classifyBargeIn").mockResolvedValueOnce({
      decision: "BACKCHANNEL",
    });

    const fakeB64 = btoa("RIFF0000WAVEfmt ");
    const msgSpy = vi
      .spyOn(conversationApi, "sendCustomerMessage")
      .mockImplementationOnce(async (_m, _s, _sc, _l, opts) => {
        opts?.onAudioChunk?.({
          chunk_index: 0,
          text: "We serve Masala Dosa, Plain Dosa, and Set Dosa.",
          audio_b64: fakeB64,
        });
        return {
          message: "We serve Masala Dosa, Plain Dosa, and Set Dosa.",
          intent: "menu_query",
          screen: "menu_items",
          actions: [],
          data: { cart: [] },
        };
      });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));

    audioLevel = 0.14;
    stepRafAndTime(220);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(screen.getByTestId("voice-state").textContent).toBe("speaking"));
    await waitFor(() => expect(isListening()).toBe(true));
    await waitFor(() => expect(rafCallbacks.size).toBeGreaterThan(0));
    const ttsAudios = audioInstances.filter((a) => String(a.src || "").startsWith("blob:"));
    expect(ttsAudios.length).toBeGreaterThanOrEqual(1);
    const playingAudio = ttsAudios[ttsAudios.length - 1];
    const initialPlayCalls = playingAudio.play.mock.calls.length;

    // Customer utters brief 260ms "mm-hm" (<520ms) then goes silent
    audioLevel = 0.15;
    stepRafAndTime(260);
    emitAudioFrame(0.15);
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(bargeSpy).toHaveBeenCalledTimes(1));
    // Playback paused for check then resumed cleanly!
    expect(playingAudio.pause).toHaveBeenCalled();
    await waitFor(() => expect(playingAudio.play.mock.calls.length).toBeGreaterThan(initialPlayCalls));
    expect(ttsService.isSpeaking()).toBe(true);
    // Backchannel did NOT trigger a spurious agent turn!
    expect(msgSpy).toHaveBeenCalledTimes(1);
  });

  it("discards late response from a superseded/interrupted turn so older turn cannot overwrite current state", async () => {
    sessionStorage.setItem("session_id", "stale-turn-session");
    sessionStorage.setItem("kiosk_greeting_played_stale-turn-session", "true");

    let resolveTurn1;
    const msgSpy = vi
      .spyOn(conversationApi, "sendCustomerMessage")
      .mockImplementationOnce((_m, _s, _sc, _l, opts) => {
        return new Promise((resolve) => {
          resolveTurn1 = { resolve, signal: opts?.signal };
        });
      })
      .mockResolvedValueOnce({
        message: "Sure, iced black coffee added.",
        intent: "add_to_cart",
        screen: "menu_items",
        actions: [],
        data: { cart: [] },
      });

    vi.spyOn(global, "fetch").mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn().mockReturnValue("kokoro") },
    });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // Fire Turn 1 (slow)
    let turn1Promise;
    await act(async () => {
      turn1Promise = screen.getByTestId("send-text").click();
    });
    expect(msgSpy).toHaveBeenCalledTimes(1);

    // Fire Turn 2 immediately -> aborts Turn 1's AbortSignal and supersedes turn ID
    await act(async () => {
      screen.getByTestId("send-text").click();
    });
    expect(resolveTurn1.signal.aborted).toBe(true);
    await waitFor(() => expect(msgSpy).toHaveBeenCalledTimes(2));
    await waitFor(() =>
      expect(screen.getByTestId("speaking-message").textContent).toBe("Sure, iced black coffee added.")
    );

    // Late resolution of Turn 1 arrives AFTER Turn 2 -> must NOT overwrite Turn 2's state!
    await act(async () => {
      resolveTurn1.resolve({
        message: "STALE TURN ONE MESSAGE",
        intent: "menu_query",
        screen: "categories",
        actions: [],
        data: {},
      });
      await turn1Promise;
    });

    expect(screen.getByTestId("speaking-message").textContent).toBe("Sure, iced black coffee added.");
  });

  it("keeps playback-aware mic monitoring active during startup greeting without echo false-triggers, then continues normal listening", async () => {
    sessionStorage.setItem("session_id", "greeting-mic-monitor-session");

    const sttSpy = vi.spyOn(conversationApi, "sendAudioForTranscription");
    vi.spyOn(global, "fetch").mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-kokoro-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn((k) => (k === "X-TTS-Engine" ? "kokoro" : k === "X-TTS-Voice" ? "af_heart" : "false")) },
    });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });

    await waitFor(() => expect(screen.getByTestId("voice-state").textContent).toBe("speaking"));
    expect(ttsService.isGreetingSpeaking()).toBe(true);
    // Playback-aware microphone monitoring MUST remain active during initial greeting
    await waitFor(() => expect(isListening()).toBe(true));
    await waitFor(() => expect(rafCallbacks.size).toBeGreaterThan(0));

    // Low-level speaker echo below interruption threshold MUST NOT trigger barge-in or /stt
    audioLevel = 0.03;
    stepRafAndTime(500);
    emitAudioFrame(0.03);
    audioLevel = 0.0;
    stepRafAndTime(800);
    expect(sttSpy).not.toHaveBeenCalled();
    expect(ttsService.isGreetingSpeaking()).toBe(true);

    // Finish greeting playback -> after 350ms acoustic cooldown, normal listening continues cleanly
    const ttsAudios = audioInstances.filter((a) => String(a.src || "").startsWith("blob:"));
    const greetingAudio = ttsAudios[ttsAudios.length - 1];
    await act(async () => {
      greetingAudio.onended?.();
    });
    await new Promise((r) => setTimeout(r, 400));

    await waitFor(() => expect(isListening()).toBe(true));
    expect(ttsService.isGreetingSpeaking()).toBe(false);
    expect(sttSpy).not.toHaveBeenCalled();
  });

  it("allows sustained barge-in during initial greeting: ducks, cancels greeting, preserves initial words, submits once with no duplicate turns", async () => {
    sessionStorage.setItem("session_id", "greeting-barge-in-session");

    const sttSpy = vi
      .spyOn(conversationApi, "sendAudioForTranscription")
      .mockResolvedValueOnce({
        success: true,
        text: "Two masala dosas please.",
        detected_language: "en",
        language_probability: 1.0,
        model: "small.en",
      });
    const msgSpy = vi
      .spyOn(conversationApi, "sendCustomerMessage")
      .mockResolvedValueOnce({
        message: "Added two Masala Dosas.",
        intent: "add_to_cart",
        screen: "menu_items",
        actions: [],
        data: { cart: [] },
      });
    vi.spyOn(global, "fetch").mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-kokoro-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn((k) => (k === "X-TTS-Engine" ? "kokoro" : k === "X-TTS-Voice" ? "af_heart" : "false")) },
    });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });

    await waitFor(() => expect(screen.getByTestId("voice-state").textContent).toBe("speaking"));
    await waitFor(() => expect(isListening()).toBe(true));
    await waitFor(() => expect(rafCallbacks.size).toBeGreaterThan(0));

    const ttsAudios = audioInstances.filter((a) => String(a.src || "").startsWith("blob:"));
    expect(ttsAudios.length).toBeGreaterThanOrEqual(1);
    const greetingAudio = ttsAudios[ttsAudios.length - 1];
    greetingAudio.currentTime = 1.2;
    greetingAudio.duration = 3.0;

    // Seed pre-roll PCM representing initial spoken words right before onset confirmation
    emitAudioFrame(0.16);

    // Onset (~200ms) ducks greeting audio immediately
    audioLevel = 0.18;
    stepRafAndTime(260);
    emitAudioFrame(0.18);
    expect(greetingAudio.volume).toBeCloseTo(0.15, 2);

    // Sustained interruption (>= 520ms) cancels greeting playback
    stepRafAndTime(340);
    emitAudioFrame(0.18);
    await waitFor(() => expect(greetingAudio.pause).toHaveBeenCalled());
    expect(ttsService.isSpeaking()).toBe(false);
    expect(ttsService.isGreetingSpeaking()).toBe(false);

    // Customer finishes speaking -> WAV (with pre-roll + initial words) sent to Whisper once
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(sttSpy).toHaveBeenCalledTimes(1));
    const submittedBlob = sttSpy.mock.calls[0][0];
    expect(submittedBlob).toBeTruthy();
    expect(submittedBlob.size).toBeGreaterThan(3200);

    await waitFor(() => expect(msgSpy).toHaveBeenCalledTimes(1));
    expect(msgSpy.mock.calls[0][0]).toBe("Two masala dosas please.");
    expect(msgSpy.mock.calls[0][4].interruptedAssistantContext).toMatchObject({
      fullText: CANONICAL_ENGLISH_GREETING,
      wasInterrupted: true,
    });
  });

  it("resumes initial greeting when customer gives a short passive backchannel ('mm-hm')", async () => {
    sessionStorage.setItem("session_id", "greeting-backchannel-session");

    vi.spyOn(conversationApi, "sendAudioForTranscription").mockResolvedValueOnce({
      success: true,
      text: "mm-hm",
      detected_language: "en",
      language_probability: 0.95,
      model: "small.en",
    });
    const bargeSpy = vi.spyOn(conversationApi, "classifyBargeIn").mockResolvedValueOnce({
      decision: "BACKCHANNEL",
    });
    const msgSpy = vi.spyOn(conversationApi, "sendCustomerMessage");
    vi.spyOn(global, "fetch").mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-kokoro-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn((k) => (k === "X-TTS-Engine" ? "kokoro" : k === "X-TTS-Voice" ? "af_heart" : "false")) },
    });

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });

    await waitFor(() => expect(screen.getByTestId("voice-state").textContent).toBe("speaking"));
    await waitFor(() => expect(isListening()).toBe(true));
    await waitFor(() => expect(rafCallbacks.size).toBeGreaterThan(0));

    const ttsAudios = audioInstances.filter((a) => String(a.src || "").startsWith("blob:"));
    const greetingAudio = ttsAudios[ttsAudios.length - 1];
    const initialPlayCalls = greetingAudio.play.mock.calls.length;

    // Brief 260ms backchannel (< 520ms) then silence
    audioLevel = 0.16;
    stepRafAndTime(260);
    emitAudioFrame(0.16);
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(bargeSpy).toHaveBeenCalledTimes(1));
    expect(greetingAudio.pause).toHaveBeenCalled();
    await waitFor(() => expect(greetingAudio.play.mock.calls.length).toBeGreaterThan(initialPlayCalls));
    expect(greetingAudio.volume).toBeCloseTo(1.0, 2);
    expect(ttsService.isSpeaking()).toBe(true);
    expect(ttsService.isGreetingSpeaking()).toBe(true);
    expect(msgSpy).not.toHaveBeenCalled();
  });

  it("executes final complete navigation when an earlier pos_state had no navigation action", async () => {
    sessionStorage.setItem("session_id", "stream-empty-pos-nav-session");
    sessionStorage.setItem("kiosk_greeting_played_stream-empty-pos-nav-session", "true");

    const routeHistory = [];
    const navAction = {
      type: "navigate",
      payload: {
        screen: "menu_items",
        section_id: "hot_beverages",
        category_id: "beverages_and_sweets",
      },
    };

    vi.spyOn(conversationApi, "sendCustomerMessage").mockImplementationOnce(
      async (_msg, _sid, _scr, _lang, opts) => {
        opts?.onPosState?.({
          cart: [],
          cart_count: 0,
          cart_total: 0,
          actions: [],
          screen: "categories",
          intent: "menu_query",
        });
        return {
          message: "Showing Hot Beverages.",
          screen: "menu_items",
          intent: "show_section",
          actions: [navAction],
          data: {
            cart: [],
            section_id: "hot_beverages",
            category_id: "beverages_and_sweets",
          },
        };
      }
    );

    vi.spyOn(global, "fetch").mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn().mockReturnValue("kokoro") },
    });

    render(
      <MemoryRouter initialEntries={["/Categories"]}>
        <VoiceConversationProvider>
          <RouteObserver history={routeHistory} />
          <TestHarness message="Show me the beverages." />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("send-text").click();
    });

    await waitFor(() =>
      expect(screen.getByTestId("current-route").textContent).toBe("/menu-items?section=hot_beverages")
    );
    expect(routeHistory.filter((r) => r === "/menu-items?section=hot_beverages")).toHaveLength(1);
  });

  it("does not duplicate navigation when pos_state already applied the same navigation action", async () => {
    sessionStorage.setItem("session_id", "stream-dedup-pos-nav-session");
    sessionStorage.setItem("kiosk_greeting_played_stream-dedup-pos-nav-session", "true");

    const routeHistory = [];
    const navAction = {
      type: "navigate",
      payload: {
        screen: "menu_items",
        section_id: "hot_beverages",
        category_id: "beverages_and_sweets",
      },
    };

    vi.spyOn(conversationApi, "sendCustomerMessage").mockImplementationOnce(
      async (_msg, _sid, _scr, _lang, opts) => {
        opts?.onPosState?.({
          cart: [],
          cart_count: 0,
          cart_total: 0,
          actions: [navAction],
          screen: "menu_items",
          intent: "show_section",
          section_id: "hot_beverages",
          category_id: "beverages_and_sweets",
        });
        return {
          message: "Showing Hot Beverages.",
          screen: "menu_items",
          intent: "show_section",
          actions: [navAction],
          data: {
            cart: [],
            section_id: "hot_beverages",
            category_id: "beverages_and_sweets",
          },
        };
      }
    );

    vi.spyOn(global, "fetch").mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn().mockReturnValue("kokoro") },
    });

    render(
      <MemoryRouter initialEntries={["/Categories"]}>
        <VoiceConversationProvider>
          <RouteObserver history={routeHistory} />
          <TestHarness message="Show me the beverages." />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("send-text").click();
    });

    await waitFor(() =>
      expect(screen.getByTestId("current-route").textContent).toBe("/menu-items?section=hot_beverages")
    );
    await waitFor(() =>
      expect(screen.getByTestId("speaking-message").textContent).toBe("Showing Hot Beverages.")
    );
    expect(routeHistory.filter((r) => r === "/menu-items?section=hot_beverages")).toHaveLength(1);
  });

  it("resets Customer A transcript, clarification, continuation timer, and in-flight turn on Touch to Start while blocking stale callbacks from using Customer B session ID", async () => {
    const customerASession = "session-customer-A";
    const customerBSession = "session-customer-B";
    sessionStorage.setItem("session_id", customerASession);
    localStorage.setItem("session_id", customerASession);
    sessionStorage.setItem(`kiosk_greeting_played_${customerASession}`, "true");

    let resolveInFlightA;
    const msgSpy = vi
      .spyOn(conversationApi, "sendCustomerMessage")
      .mockResolvedValueOnce({
        message: "We have Masala Dosa and Ghee Plain Dosa.",
        intent: "clarify_item",
        screen: "clarification",
        actions: [],
        data: {
          cart: [],
          clarification: {
            active: true,
            query: "Dosa",
            options: [{ id: "ghee_plain_dosa", name: "Ghee Plain Dosa", price: 70 }],
          },
        },
      })
      .mockImplementationOnce((_msg, _sid, _scr, _lang, opts) => {
        return new Promise((resolve) => {
          resolveInFlightA = { resolve, signal: opts?.signal };
        });
      });

    vi.spyOn(conversationApi, "sendAudioForTranscription").mockResolvedValueOnce({
      success: true,
      text: "My name is Alex and",
      detected_language: "en",
      language_probability: 0.99,
      model: "small.en",
    });

    vi.spyOn(conversationApi, "checkTurnCompleteness").mockResolvedValueOnce({
      status: "INCOMPLETE",
    });

    vi.spyOn(api, "startSession").mockResolvedValueOnce({
      success: true,
      session_id: customerBSession,
      message: "Welcome to Prasadam",
    });

    const ttsFetchCalls = [];
    vi.spyOn(global, "fetch").mockImplementation(async (url, opts) => {
      if (String(url).includes("/tts") && opts?.body) {
        try {
          ttsFetchCalls.push(JSON.parse(opts.body).text);
        } catch {
          ttsFetchCalls.push(String(url));
        }
      }
      return {
        ok: true,
        blob: () => Promise.resolve(new Blob(["mock-kokoro-wav"], { type: "audio/wav" })),
        headers: { get: vi.fn((k) => (k === "X-TTS-Engine" ? "kokoro" : k === "X-TTS-Voice" ? "af_heart" : "false")) },
      };
    });

    // Mount Home + TestHarness inside the same VoiceConversationProvider to test Touch to Start reset directly
    render(
      <MemoryRouter initialEntries={["/Categories"]}>
        <VoiceConversationProvider>
          <Home />
          <TestHarness message="My name is Alex." />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // Home welcome screen is idle on mount: no greeting or audio plays before Touch to Start
    expect(audioInstances.length).toBe(0);
    expect(ttsFetchCalls.length).toBe(0);

    // Seed Customer A active voice session
    sessionStorage.setItem("session_id", customerASession);
    localStorage.setItem("session_id", customerASession);
    sessionStorage.setItem(`kiosk_greeting_played_${customerASession}`, "true");

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));

    // Customer A Turn 1 completes -> populates lastTranscript & activeClarification
    await act(async () => {
      screen.getByTestId("send-text").click();
    });
    await waitFor(() => expect(screen.getByTestId("has-clarification").textContent).toBe("true"));
    expect(screen.getByTestId("last-transcript").textContent).toBe("My name is Alex.");

    // Customer A speaks and starts continuation via processing speech watch
    audioLevel = 0.14;
    stepRafAndTime(340);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(720);
    await waitFor(() => expect(msgSpy).toHaveBeenCalledTimes(2));
    expect(msgSpy.mock.calls[1][1]).toBe(customerASession);
    expect(resolveInFlightA.signal.aborted).toBe(false);

    // Customer A resumes speaking before response resolves -> aborts Turn 2 & populates pendingContinuationRef
    await waitFor(() => expect(rafCallbacks.size).toBeGreaterThan(0));
    audioLevel = 0.14;
    stepRafAndTime(400);
    await waitFor(() => expect(resolveInFlightA.signal.aborted).toBe(true));
    expect(screen.getByTestId("last-transcript").textContent).toBe("My name is Alex and");

    // Customer B arrives and clicks Touch to Start
    await act(async () => {
      screen.getByRole("button", { name: /touch to start/i }).click();
    });

    await waitFor(() =>
      expect(sessionStorage.getItem("session_id")).toBe(customerBSession)
    );
    expect(localStorage.getItem("session_id")).toBe(customerBSession);
    expect(mockClearCart).toHaveBeenCalled();

    // Prior Customer A state and in-flight request are immediately cleared/aborted
    expect(resolveInFlightA.signal.aborted).toBe(true);
    expect(screen.getByTestId("last-transcript").textContent).toBe("");
    expect(screen.getByTestId("has-clarification").textContent).toBe("false");
    expect(sessionStorage.getItem(`kiosk_greeting_played_${customerASession}`)).toBeNull();

    // Even if Customer A's late response resolves OR continuation timer window (1800ms) elapses,
    // no Customer A text is ever submitted under Customer B's session ID or overwrites state!
    await act(async () => {
      resolveInFlightA.resolve({
        message: "STALE CUSTOMER A RESPONSE",
        intent: "menu_query",
        screen: "clarification",
        actions: [],
        data: { cart: [] },
      });
    });
    await new Promise((r) => setTimeout(r, 1900));

    expect(msgSpy).toHaveBeenCalledTimes(2);
    expect(msgSpy.mock.calls.some((c) => c[1] === customerBSession)).toBe(false);
    expect(screen.getByTestId("last-transcript").textContent).toBe("");
    expect(screen.getByTestId("has-clarification").textContent).toBe("false");

    // New Customer B session receives fresh canonical greeting and active voice state
    await waitFor(() =>
      expect(ttsFetchCalls).toContain(CANONICAL_ENGLISH_GREETING)
    );
    expect(screen.getByTestId("voice-active").textContent).toBe("true");
  });

  it("preserves interruptionHandler across Touch-to-Start stopVoiceSession reset so Turn 2 barge-in never deadlocks", async () => {
    vi.spyOn(conversationApi, "sendAudioForTranscription")
      .mockResolvedValueOnce({
        success: true,
        text: "Show me burgers.",
        detected_language: "en",
        language_probability: 1.0,
        model: "small.en",
      })
      .mockResolvedValueOnce({
        success: true,
        text: "Show me drinks.",
        detected_language: "en",
        language_probability: 1.0,
        model: "small.en",
      });
    vi.spyOn(conversationApi, "checkTurnCompleteness").mockResolvedValue({ status: "COMPLETE" });

    const fakeB64 = btoa("RIFF0000WAVEfmt ");
    vi.spyOn(api, "startSession").mockResolvedValueOnce({
      success: true,
      session_id: "touch-start-bargein-session",
      message: "Welcome to Prasadam",
    });
    vi.spyOn(global, "fetch").mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-kokoro-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn((k) => (k === "X-TTS-Engine" ? "kokoro" : k === "X-TTS-Voice" ? "af_heart" : "false")) },
    });

    const msgSpy = vi
      .spyOn(conversationApi, "sendCustomerMessage")
      .mockImplementationOnce(async (_msg, _sid, _scr, _lang, opts) => {
        opts?.onAudioChunk?.({
          chunk_index: 0,
          text: "We have Veg Burger and Paneer Burger.",
          audio_b64: fakeB64,
        });
        return {
          message: "We have Veg Burger and Paneer Burger.",
          intent: "menu_query",
          screen: "clarification",
          actions: [],
          data: { cart: [] },
        };
      })
      .mockResolvedValueOnce({
        message: "Here are our drinks.",
        intent: "menu_query",
        screen: "categories",
        actions: [],
        data: { cart: [] },
      });

    render(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // Click Touch to Start -> executes resetConversationSession() -> stopVoiceSession()
    await act(async () => {
      screen.getByRole("button", { name: /touch to start/i }).click();
    });

    // Complete greeting blob audio playback so listening begins
    await waitFor(() =>
      expect(audioInstances.some((a) => String(a.src || "").startsWith("blob:"))).toBe(true)
    );
    const greetingAudio = audioInstances.find((a) => String(a.src || "").startsWith("blob:"));
    await act(async () => {
      greetingAudio.onended?.();
      await new Promise((r) => setTimeout(r, 380));
    });
    await waitFor(() => expect(isListening()).toBe(true));

    // Turn 1 spoken -> enters speaking state with playback VAD active
    audioLevel = 0.14;
    stepRafAndTime(220);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(screen.getByTestId("voice-state").textContent).toBe("speaking"));
    await waitFor(() => expect(isListening()).toBe(true));

    // Sustained barge-in during playback -> must NOT deadlock in speaking or drop Turn 2
    audioLevel = 0.18;
    stepRafAndTime(260);
    emitAudioFrame(0.18);
    stepRafAndTime(340);
    emitAudioFrame(0.18);

    await waitFor(() => expect(ttsService.isSpeaking()).toBe(false));
    expect(screen.getByTestId("voice-state").textContent).not.toBe("speaking");

    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(msgSpy).toHaveBeenCalledTimes(2));
    expect(msgSpy.mock.calls[1][0]).toBe("Show me drinks.");
  });

  it("ignores brief ambient noise spikes while an LLM request is active", async () => {
    sessionStorage.setItem("session_id", "noise-watch-session");
    sessionStorage.setItem("kiosk_greeting_played_noise-watch-session", "true");

    vi.spyOn(conversationApi, "sendAudioForTranscription").mockResolvedValueOnce({
      success: true,
      text: "Show me drinks.",
      detected_language: "en",
      language_probability: 1.0,
      model: "small.en",
    });
    vi.spyOn(conversationApi, "checkTurnCompleteness").mockResolvedValue({ status: "COMPLETE" });

    let capturedSignal;
    let resolveMsg;
    vi.spyOn(conversationApi, "sendCustomerMessage").mockImplementationOnce(
      (_msg, _sid, _scr, _lang, opts) =>
        new Promise((resolve) => {
          capturedSignal = opts?.signal;
          resolveMsg = resolve;
        })
    );

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("start-voice").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));

    // Finish Turn 1 speech -> enters processing with active LLM request
    audioLevel = 0.14;
    stepRafAndTime(220);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(720);

    await waitFor(() => expect(capturedSignal).toBeDefined());
    expect(capturedSignal.aborted).toBe(false);

    // Emit a brief 220ms ambient ripple slightly above old 0.037 threshold (below 380ms watch confirm)
    audioLevel = 0.045;
    stepRafAndTime(220);
    audioLevel = 0.0;
    stepRafAndTime(100);

    expect(capturedSignal.aborted).toBe(false);

    await act(async () => {
      resolveMsg({
        message: "Here are our drinks.",
        intent: "menu_query",
        screen: "categories",
        actions: [],
        data: { cart: [] },
      });
    });
  });

  it("excludes customer speech onset from initial noise-floor calibration and clears Listening on mic disconnect", async () => {
    const trackListeners = {};
    navigator.mediaDevices.getUserMedia = vi
      .fn()
      .mockImplementationOnce(async () => {
        const track = {
          stop: vi.fn(),
          readyState: "live",
          enabled: true,
          label: "USB Mic",
          addEventListener: (ev, fn) => {
            trackListeners[ev] = fn;
          },
          removeEventListener: (ev) => {
            delete trackListeners[ev];
          },
        };
        tracks.push(track);
        return {
          active: true,
          getTracks: () => [track],
          getAudioTracks: () => [track],
        };
      })
      .mockRejectedValueOnce(new DOMException("Device removed", "NotFoundError"));

    sessionStorage.setItem("session_id", "mic-disconnect-session");
    sessionStorage.setItem("kiosk_greeting_played_mic-disconnect-session", "true");

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <TestHarness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    // Baseline ambient frames before early speech confirmation
    audioLevel = 0.012;
    await act(async () => {
      screen.getByTestId("start-voice").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));

    stepRafAndTime(320); // ~16 ambient frames @ 0.012
    audioLevel = 0.22; // Loud customer speech starts early during calibration window
    stepRafAndTime(220);
    // Floor must stay near pre-speech ambient (~0.012), NOT jump to 0.09 maxNoiseFloor
    expect(getNoiseFloor()).toBeLessThanOrEqual(0.02);

    // Trigger hardware track disconnection where re-acquire fails -> UI must leave Listening and enter error
    await act(async () => {
      tracks[0].readyState = "ended";
      trackListeners.ended?.();
    });

    await waitFor(() => expect(screen.getByTestId("voice-state").textContent).toBe("error"));
    expect(isListening()).toBe(false);
  });
});
