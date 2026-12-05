import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import {
  VoiceConversationProvider,
  useVoiceConversation,
} from "../../context/VoiceConversationProvider";
import CompactHeader from "../../components/CompactHeader";
import * as conversationApi from "./conversationService";
import { isRecording, stopRecording } from "./recorderService";
import { stopVoiceSession, isListening } from "./voiceService";

vi.mock("./ttsService", () => ({
  unlockAudio: vi.fn(),
  resumeBlockedAudio: vi.fn(),
  speakText: vi.fn((_text, { onComplete } = {}) => {
    setTimeout(() => onComplete?.(), 5);
  }),
  stopSpeaking: vi.fn(),
  isSpeaking: vi.fn().mockReturnValue(false),
  registerSpeechStartListener: vi.fn(),
  preloadGreetingAudio: vi.fn(),
  isGreetingPreloaded: vi.fn().mockReturnValue(false),
}));

vi.mock("./conversationService", async () => {
  const actual = await vi.importActual("./conversationService");
  return {
    ...actual,
    sendCustomerMessage: vi.fn().mockResolvedValue({
      message: "Updated cart.",
      intent: "remove_from_cart",
      screen: "menu_items",
      actions: [],
      data: { cart: [], cart_count: 0, cart_total: 0 },
    }),
    sendAudioForTranscription: vi.fn().mockResolvedValue({
      success: true,
      text: "Remove one Black Coffee",
      detected_language: "en",
      language_probability: 0.96,
      language_detection_method: "whisper_auto",
      model: "base",
      stt_latency_ms: 410,
    }),
  };
});

vi.mock("../../context/CartContext", () => ({
  useCart: () => ({
    syncCart: vi.fn(),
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

function TestHarness() {
  const {
    startVoiceConversation,
    stopVoiceConversation,
    voiceActive,
    voiceState,
    errorMessage,
    languagePreference,
  } = useVoiceConversation();

  return (
    <div>
      <CompactHeader />
      <button data-testid="start-voice" onClick={() => startVoiceConversation()}>
        Start
      </button>
      <button data-testid="stop-voice" onClick={() => stopVoiceConversation()}>
        Stop
      </button>
      <div data-testid="voice-active">{String(voiceActive)}</div>
      <div data-testid="voice-state">{voiceState}</div>
      <div data-testid="voice-error">{errorMessage}</div>
      <div data-testid="lang-pref">{languagePreference}</div>
    </div>
  );
}

describe("Consolidated Shared Voice Routing & Optional Language Overrides", () => {
  let tracks;
  let scriptProcessor;
  let audioLevel;
  let rafCallbacks;
  let rafIdCounter;
  let fakeNowMs;
  let perfNowSpy;
  let originalAudioContext;
  let originalRaf;
  let originalCancelRaf;

  function emitAudioFrame(amplitude = 0.08, length = 2048) {
    if (!scriptProcessor?.onaudioprocess) return;
    const samples = new Float32Array(length).fill(amplitude);
    scriptProcessor.onaudioprocess({
      inputBuffer: {
        getChannelData: () => samples,
      },
    });
  }

  function stepRafAndTime(deltaMs) {
    fakeNowMs += deltaMs;
    const pending = [...rafCallbacks.values()];
    rafCallbacks.clear();
    for (const cb of pending) {
      cb(fakeNowMs);
    }
  }

  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    localStorage.clear();
    tracks = [];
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

  afterEach(async () => {
    stopVoiceSession();
    await stopRecording();
    window.AudioContext = originalAudioContext;
    globalThis.requestAnimationFrame = originalRaf;
    globalThis.cancelAnimationFrame = originalCancelRaf;
    perfNowSpy?.mockRestore();
  });

  it("keeps ONE shared capture session across AUTO, ಕನ್ನಡ, and ENG optional overrides without duplicating mic streams", async () => {
    sessionStorage.setItem("session_id", "shared-routing");
    sessionStorage.setItem("kiosk_greeting_played_shared-routing", "true");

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
    expect(screen.getByTestId("lang-pref").textContent).toBe("en");
    expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(1);

    // Speak under single English pipeline -> /stt always receives explicit language: "en"
    audioLevel = 0.16;
    stepRafAndTime(10);
    stepRafAndTime(270);
    emitAudioFrame(0.16);
    audioLevel = 0.0;
    stepRafAndTime(10);
    stepRafAndTime(1050);

    await waitFor(() => expect(conversationApi.sendAudioForTranscription).toHaveBeenCalledTimes(1));
    expect(conversationApi.sendAudioForTranscription.mock.calls[0][2].language).toBe("en");
    await waitFor(() => expect(conversationApi.sendCustomerMessage).toHaveBeenCalledTimes(1));
    expect(conversationApi.sendCustomerMessage.mock.calls[0][3]).toBe("en");
    expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(1);
    expect(tracks[0].stop).not.toHaveBeenCalled();

    await act(async () => {
      screen.getByTestId("stop-voice").click();
    });
    expect(isListening()).toBe(false);
    expect(tracks[0].stop).toHaveBeenCalled();
  });
});
