import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import {
  VoiceConversationProvider,
  useVoiceConversation,
} from "../../context/VoiceConversationProvider";
import CompactHeader from "../../components/CompactHeader";
import * as conversationApi from "./conversationService";
import {
  getMicrophone,
  releaseMicrophone,
  hasMicrophone,
  MIC_AUDIO_CONSTRAINTS,
} from "./microphoneService";
import { setupAnalyser, getVolume, cleanupAnalyser } from "./audioAnalyser";
import {
  getNoiseFloor,
  getNormalSpeechThreshold,
  getSpeechStopThreshold,
  adaptNoiseFloor,
  resetVAD,
} from "./vadService";
import { encodeWAV } from "./recorderService";
import {
  startListening,
  stopListening,
  stopVoiceSession,
  isListening,
} from "./voiceService";
import { getVoiceEvents, clearVoiceEvents } from "./voiceLogger";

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
      message: "Updated your order.",
      intent: "add_to_cart",
      screen: "menu_items",
      actions: [],
      data: { cart: [], cart_count: 1, cart_total: 60 },
    }),
    sendAudioForTranscription: vi.fn().mockResolvedValue({
      success: true,
      text: "Give me two masala dosas.",
      detected_language: "en",
      language_probability: 0.96,
      language_detection_method: "whisper_auto",
      uncertain: false,
      model: "base",
      stt_latency_ms: 420,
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
    lastTranscript,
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
      <div data-testid="last-transcript">{lastTranscript}</div>
    </div>
  );
}

describe("Unified Multilingual Voice Pipeline (Shared TWC Audio + Auto Language Detection)", () => {
  let tracks;
  let scriptProcessor;
  let audioLevel;
  let closeCalls;
  let originalAudioContext;
  let originalRaf;
  let originalCancelRaf;
  let rafCallbacks;
  let rafIdCounter;
  let fakeNowMs;
  let perfNowSpy;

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
    clearVoiceEvents();

    tracks = [];
    scriptProcessor = null;
    audioLevel = 0.0;
    closeCalls = 0;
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
    window.AudioContext = class MockWebAudioContext {
      constructor() {
        this.state = "running";
        this.sampleRate = 16000;
        this.destination = {};
      }
      resume = vi.fn().mockResolvedValue(undefined);
      close = vi.fn(async () => {
        closeCalls += 1;
        this.state = "closed";
      });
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
          const track = {
            stop: vi.fn(function () {
              this.readyState = "ended";
            }),
            readyState: "live",
            enabled: true,
            label: "Built-in Mic",
          };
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
    vi.useRealTimers();
    stopVoiceSession();
    await cleanupAnalyser();
    releaseMicrophone();
    resetVAD();
    window.AudioContext = originalAudioContext;
    globalThis.requestAnimationFrame = originalRaf;
    globalThis.cancelAnimationFrame = originalCancelRaf;
    perfNowSpy?.mockRestore();
  });

  it("acquires a single persistent microphone with AEC, noise suppression, AGC, and mono channel", async () => {
    const s1 = await getMicrophone();
    const s2 = await getMicrophone();
    expect(s1).toBe(s2);
    expect(hasMicrophone()).toBe(true);
    expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(1);
    expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledWith(MIC_AUDIO_CONSTRAINTS);
    expect(MIC_AUDIO_CONSTRAINTS.audio).toEqual({
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    });
  });

  it("calibrates noise floor, applies hysteresis VAD, and encodes valid 16-bit mono WAV", async () => {
    await setupAnalyser();
    audioLevel = 0.012;
    expect(getVolume()).toBeGreaterThan(0.005);

    const initialFloor = getNoiseFloor();
    for (let i = 0; i < 15; i++) adaptNoiseFloor(0.032);
    expect(getNoiseFloor()).toBeGreaterThan(initialFloor);
    expect(getSpeechStopThreshold()).toBeLessThanOrEqual(getNormalSpeechThreshold());

    const samples = new Float32Array([0, 0.25, -0.25, 0.5]);
    const wav = encodeWAV(samples, 16000);
    const view = new DataView(wav);
    expect(String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3))).toBe("RIFF");
    expect(view.getUint16(20, true)).toBe(1);
    expect(view.getUint16(22, true)).toBe(1);
    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint16(34, true)).toBe(16);
  });

  it("routes English speech explicitly with language='en', preserves pre-roll, filters hallucinations, and delivers transcript + STT metadata", async () => {
    const delivered = [];
    await startListening(
      (text, meta) => delivered.push({ text, meta }),
      vi.fn(),
      { lang: "en" }
    );
    expect(isListening()).toBe(true);

    // Pre-roll frames + transient spike (<160ms) ignored
    emitAudioFrame(0.02);
    audioLevel = 0.14;
    stepRafAndTime(90);
    audioLevel = 0.0;
    stepRafAndTime(1100);
    expect(delivered.length).toBe(0);

    // Sustained speech >= 160ms then 650ms+ silence
    audioLevel = 0.16;
    stepRafAndTime(20);
    stepRafAndTime(270);
    emitAudioFrame(0.16);
    audioLevel = 0.0;
    stepRafAndTime(20);
    stepRafAndTime(1050);

    await waitFor(() => expect(delivered.length).toBe(1));
    expect(conversationApi.sendAudioForTranscription).toHaveBeenCalledTimes(1);
    const [blobArg, mimeArg, optsArg] = conversationApi.sendAudioForTranscription.mock.calls[0];
    expect(mimeArg).toBe("audio/wav");
    expect(blobArg.size).toBeGreaterThan(44);
    expect(optsArg.language).toBe("en");
    expect(delivered[0].text).toBe("Give me two masala dosas.");
    expect(delivered[0].meta.detectedLanguage).toBe("en");
    expect(delivered[0].meta.sttMetadata).toMatchObject({
      model: "base",
      detected_language: "en",
      language_detection_method: "whisper_auto",
    });
    expect(getVoiceEvents().some((e) => e.event === "FINAL_TRANSCRIPT_READY")).toBe(true);
  });

  it("handles consecutive English voice turns cleanly using one persistent mic stream", async () => {
    sessionStorage.setItem("session_id", "english-single-stream-session");
    sessionStorage.setItem("kiosk_greeting_played_english-single-stream-session", "true");

    conversationApi.sendAudioForTranscription
      .mockResolvedValueOnce({
        success: true,
        text: "Two masala dosas please.",
        detected_language: "en",
        language_probability: 1.0,
        language_detection_method: "english_only_model",
        uncertain: false,
        model: "small.en",
        stt_latency_ms: 480,
      })
      .mockResolvedValueOnce({
        success: true,
        text: "Remove one Black Coffee.",
        detected_language: "en",
        language_probability: 1.0,
        language_detection_method: "english_only_model",
        uncertain: false,
        model: "small.en",
        stt_latency_ms: 420,
      })
      .mockResolvedValueOnce({
        success: true,
        text: "2",
        detected_language: "en",
        language_probability: 1.0,
        language_detection_method: "english_only_model",
        uncertain: false,
        model: "small.en",
        stt_latency_ms: 350,
      });

    const { unmount } = render(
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

    const speakUtterance = () => {
      audioLevel = 0.16;
      stepRafAndTime(10);
      stepRafAndTime(270);
      emitAudioFrame(0.16);
      audioLevel = 0.0;
      stepRafAndTime(10);
      stepRafAndTime(1050);
    };

    speakUtterance();
    await waitFor(() => expect(conversationApi.sendCustomerMessage).toHaveBeenCalledTimes(1));
    expect(conversationApi.sendCustomerMessage.mock.calls[0][0]).toBe("Two masala dosas please.");
    expect(conversationApi.sendCustomerMessage.mock.calls[0][3]).toBe("en");

    await waitFor(() => expect(isListening()).toBe(true));

    speakUtterance();
    await waitFor(() => expect(conversationApi.sendCustomerMessage).toHaveBeenCalledTimes(2));
    expect(conversationApi.sendCustomerMessage.mock.calls[1][0]).toBe("Remove one Black Coffee.");

    await waitFor(() => expect(isListening()).toBe(true));

    // Short numeric clarification utterance ("2") preserved!
    speakUtterance();
    await waitFor(() => expect(conversationApi.sendCustomerMessage).toHaveBeenCalledTimes(3));
    expect(conversationApi.sendCustomerMessage.mock.calls[2][0]).toBe("2");

    // Zero extra mic streams acquired across 3 turns!
    expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(1);
    expect(tracks[0].stop).not.toHaveBeenCalled();

    // Unmount cleans hardware stream and AudioContext
    unmount();
    expect(isListening()).toBe(false);
    expect(tracks[0].stop).toHaveBeenCalledTimes(1);
    expect(closeCalls).toBeGreaterThanOrEqual(1);
  });

  it("ignores [BLANK_AUDIO] hallucinations cleanly and surfaces mic errors without hanging on Listening", async () => {
    conversationApi.sendAudioForTranscription.mockResolvedValueOnce({
      success: true,
      text: "[BLANK_AUDIO]",
      detected_language: "en",
      language_probability: 0.5,
      model: "base",
      stt_latency_ms: 210,
    });

    const delivered = [];
    const silenceCalls = [];
    await startListening((t) => delivered.push(t), vi.fn(), {
      lang: "AUTO",
      onSilence: () => silenceCalls.push(true),
    });

    audioLevel = 0.14;
    stepRafAndTime(10);
    stepRafAndTime(270);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(10);
    stepRafAndTime(1050);

    await waitFor(() => expect(silenceCalls.length).toBe(1));
    expect(delivered.length).toBe(0);
    stopVoiceSession(); // Release persistent singleton mic before testing getUserMedia denial

    // Permission error surfaces cleanly
    navigator.mediaDevices.getUserMedia.mockRejectedValueOnce(
      Object.assign(new Error("Permission denied"), { name: "NotAllowedError" })
    );
    const errors = [];
    await startListening(vi.fn(), (e) => errors.push(e));
    expect(errors.length).toBe(1);
    expect(errors[0].message).toContain("Microphone permission was denied");
    expect(isListening()).toBe(false);
  });
});
