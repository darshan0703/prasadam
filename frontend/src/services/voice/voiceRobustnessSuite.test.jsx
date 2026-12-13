import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import Home from "../../Pages/Home";
import {
  VoiceConversationProvider,
  useVoiceConversation,
} from "../../context/VoiceConversationProvider";
import * as api from "../api";
import * as conversationApi from "./conversationService";
import {
  getMicrophone,
  releaseMicrophone,
  getMicTrackDiagnostics,
  MIC_AUDIO_CONSTRAINTS,
} from "./microphoneService";
import { setupAnalyser, cleanupAnalyser, applyHighPassForVad, getAudioPipelineDiagnostics } from "./audioAnalyser";
import {
  createVadSessionProcessor,
  getNoiseFloor,
  seedNoiseFloor,
  resetVAD,
  destroyVAD,
} from "./vadService";
import { createVadProvider, acquireVadProvider, getActiveVadProvider, releaseVadProvider } from "./vadProviders";
import {
  VOICE_CALIBRATION,
  getVoiceRuntimeConfig,
  getActiveVadProviderName,
} from "./voiceCalibrationConfig";
import {
  startRecording,
  notifySpeechStarted,
  stopRecording,
  clearPreRollBuffer,
  initPreRollBuffer,
  teardownPreRoll,
  getRecorderPerfSnapshot,
} from "./recorderService";
import {
  startListening,
  stopVoiceSession,
  isListening,
  setVadProvider,
  getVadProviderStatus,
} from "./voiceService";
import { getVoiceEvents, clearVoiceEvents } from "./voiceLogger";

vi.mock("@picovoice/cobra-web/dist/esm/index.js", () => ({
  Cobra: {
    create: vi.fn(async (accessKey, probCb) => {
      if (!accessKey || accessKey === "INVALID_KEY") {
        throw new Error("Invalid Picovoice AccessKey");
      }
      return {
        version: "3.0.1-mock",
        frameLength: 512,
        sampleRate: 16000,
        process: vi.fn(async (int16Frame) => {
          let sum = 0;
          for (let i = 0; i < int16Frame.length; i++) {
            const v = int16Frame[i] / 32768;
            sum += v * v;
          }
          const rms = Math.sqrt(sum / int16Frame.length);
          probCb(rms > 0.05 ? 0.88 : 0.06);
        }),
        release: vi.fn().mockResolvedValue(undefined),
      };
    }),
  },
}));

vi.mock("./ttsService", () => ({
  unlockAudio: vi.fn(),
  resumeBlockedAudio: vi.fn(),
  speakText: vi.fn((_text, { onStart, onComplete } = {}) => {
    onStart?.();
    setTimeout(() => onComplete?.(), 5);
  }),
  stopSpeaking: vi.fn(),
  isSpeaking: vi.fn().mockReturnValue(false),
  isGreetingSpeaking: vi.fn().mockReturnValue(false),
  getCurrentPlaybackLevel: vi.fn().mockReturnValue(0.18),
  setPlaybackDucking: vi.fn(),
  pausePlaybackForVerification: vi.fn(),
  resumePausedPlayback: vi.fn(),
  getPlayedSpeechSnapshot: vi.fn().mockReturnValue({ spokenText: "Welcome", fullText: "Welcome to Prasadam" }),
  consumeLastInterruptedSpeech: vi.fn().mockReturnValue({ spokenText: "Welcome", fullText: "Welcome to Prasadam" }),
  registerSpeechStartListener: vi.fn(),
  preloadGreetingAudio: vi.fn(),
  isGreetingPreloaded: vi.fn().mockReturnValue(false),
}));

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

import * as ttsService from "./ttsService";

function Harness() {
  const {
    startVoiceConversation,
    stopVoiceConversation,
    dispatchMessage,
    setLanguagePreference,
    voiceActive,
    voiceState,
    errorMessage,
    lastTranscript,
    languagePreference,
  } = useVoiceConversation();

  return (
    <div>
      <button data-testid="btn-start" onClick={() => startVoiceConversation()}>StartVoice</button>
      <button data-testid="btn-stop" onClick={() => stopVoiceConversation()}>StopVoice</button>
      <button data-testid="btn-lang-kn" onClick={() => setLanguagePreference("kn")}>SetKN</button>
      <button data-testid="btn-lang-auto" onClick={() => setLanguagePreference("auto")}>SetAUTO</button>
      <button data-testid="btn-send-typed" onClick={() => dispatchMessage("Add two idlis")}>SendTyped</button>
      <div data-testid="val-active">{String(voiceActive)}</div>
      <div data-testid="val-state">{voiceState}</div>
      <div data-testid="val-error">{errorMessage}</div>
      <div data-testid="val-transcript">{lastTranscript}</div>
      <div data-testid="val-lang">{languagePreference}</div>
    </div>
  );
}

describe("PRASADAM Voice Reliability & Noise Robustness Regression Suite (20 Scenarios)", () => {
  let tracks;
  let scriptProcessor;
  let audioLevel;
  let fakeNowMs;
  let rafCallbacks;
  let rafCounter;
  let biquadCreated;

  function emitAudioFrame(amplitude = 0.12, length = 2048) {
    if (!scriptProcessor?.onaudioprocess) return;
    const samples = new Float32Array(length).fill(amplitude);
    scriptProcessor.onaudioprocess({
      inputBuffer: { getChannelData: () => samples },
    });
  }

  function stepRafAndTime(deltaMs) {
    fakeNowMs += deltaMs;
    const pending = [...rafCallbacks.values()];
    rafCallbacks.clear();
    for (const cb of pending) cb(fakeNowMs);
  }

  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    localStorage.clear();
    clearVoiceEvents();
    delete window.__PRASADAM_VOICE_CONFIG__;

    tracks = [];
    scriptProcessor = null;
    audioLevel = 0.0;
    fakeNowMs = 1000;
    rafCallbacks = new Map();
    rafCounter = 0;
    biquadCreated = false;

    vi.spyOn(performance, "now").mockImplementation(() => fakeNowMs);
    globalThis.requestAnimationFrame = vi.fn((cb) => {
      const id = ++rafCounter;
      rafCallbacks.set(id, cb);
      return id;
    });
    globalThis.cancelAnimationFrame = vi.fn((id) => rafCallbacks.delete(id));

    window.AudioContext = class MockAudioCtx {
      constructor() {
        this.state = "running";
        this.sampleRate = 16000;
        this.destination = {};
      }
      resume = vi.fn().mockResolvedValue(undefined);
      close = vi.fn().mockResolvedValue(undefined);
      createBiquadFilter = vi.fn(() => {
        biquadCreated = true;
        return {
          type: "lowpass",
          frequency: { value: 0 },
          Q: { value: 0 },
          connect: vi.fn(),
          disconnect: vi.fn(),
        };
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
      createMediaStreamSource = vi.fn(() => ({ connect: vi.fn(), disconnect: vi.fn() }));
      createScriptProcessor = vi.fn(() => {
        scriptProcessor = { connect: vi.fn(), disconnect: vi.fn(), onaudioprocess: null };
        return scriptProcessor;
      });
      createGain = vi.fn(() => ({ gain: { value: 1 }, connect: vi.fn(), disconnect: vi.fn() }));
    };

    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn().mockImplementation(async () => {
          const listeners = {};
          const track = {
            kind: "audio",
            label: "Kiosk Cardioid USB Mic",
            readyState: "live",
            enabled: true,
            getSettings: () => ({
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
              channelCount: 1,
              sampleRate: 48000,
            }),
            getCapabilities: () => ({
              echoCancellation: [true, false],
              noiseSuppression: [true, false],
              autoGainControl: [true, false],
            }),
            addEventListener: (ev, cb) => {
              listeners[ev] = listeners[ev] || [];
              listeners[ev].push(cb);
            },
            removeEventListener: vi.fn(),
            dispatchEnded: () => {
              track.readyState = "ended";
              (listeners.ended || []).forEach((cb) => cb());
            },
            stop: vi.fn(() => {
              track.readyState = "ended";
            }),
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

    vi.spyOn(conversationApi, "sendAudioForTranscription").mockResolvedValue({
      success: true,
      text: "One masala dosa.",
      detected_language: "en",
      language_probability: 0.99,
      model: "small.en",
      stt_latency_ms: 95,
    });
    vi.spyOn(conversationApi, "checkTurnCompleteness").mockResolvedValue({ status: "COMPLETE" });
    vi.spyOn(conversationApi, "sendCustomerMessage").mockResolvedValue({
      message: "Added masala dosa.",
      intent: "add_to_cart",
      screen: "menu_items",
      actions: [],
      data: { cart: [{ item_id: "masala_dosa", quantity: 1 }], cart_count: 1, cart_total: 90 },
    });
  });

  afterEach(async () => {
    await releaseVadProvider();
    stopVoiceSession();
    teardownPreRoll();
    await cleanupAnalyser();
    releaseMicrophone();
    resetVAD();
    vi.restoreAllMocks();
  });

  it("1 & 18. Touch to Start gate blocks mic, VAD, AudioContext, STT, and TTS prior to activation", async () => {
    const startSessionSpy = vi.spyOn(api, "startSession").mockResolvedValue({ success: true, session_id: "tts-gate-s1" });
    render(
      <MemoryRouter initialEntries={["/"]}>
        <VoiceConversationProvider>
          <Home />
          <Harness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    expect(navigator.mediaDevices.getUserMedia).not.toHaveBeenCalled();
    expect(isListening()).toBe(false);
    expect(ttsService.speakText).not.toHaveBeenCalled();
    expect(conversationApi.sendAudioForTranscription).not.toHaveBeenCalled();
    expect(startSessionSpy).not.toHaveBeenCalled();
  });

  it("2, 3, 4 & 19. Handles 5 consecutive voice turns with single persistent mic and isolated pre-roll across TTS", async () => {
    sessionStorage.setItem("session_id", "multi-turn-5");
    sessionStorage.setItem("kiosk_greeting_played_multi-turn-5", "true");

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <Harness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("btn-start").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));
    expect(biquadCreated).toBe(true);

    const trackDiag = getMicTrackDiagnostics();
    expect(trackDiag.requested.echoCancellation).toBe(true);
    expect(trackDiag.actual.echoCancellation).toBe(true);
    expect(trackDiag.actual.noiseSuppression).toBe(true);
    expect(trackDiag.actual.autoGainControl).toBe(true);
    expect(getAudioPipelineDiagnostics().highPassActive).toBe(true);

    for (let turn = 1; turn <= 5; turn++) {
      await waitFor(() => expect(isListening()).toBe(true));
      audioLevel = 0.16;
      stepRafAndTime(10);
      stepRafAndTime(220);
      emitAudioFrame(0.16);
      audioLevel = 0.0;
      stepRafAndTime(10);
      stepRafAndTime(750);

      await waitFor(() => expect(conversationApi.sendCustomerMessage).toHaveBeenCalledTimes(turn));
      await waitFor(() => expect(isListening()).toBe(true));
    }

    expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(1);
    const events = getVoiceEvents().map((e) => e.event);
    expect(events).toContain("MIC_STREAM_SETTINGS");
    expect(events).toContain("SPEECH_CANDIDATE");
    expect(events).toContain("SPEECH_CONFIRMED");
    expect(events).toContain("RECORDING_STARTED");
    expect(events).toContain("RECORDING_STOPPED");
    expect(events).toContain("STT_SUBMITTED");
    expect(events).toContain("PRE_ROLL_BUFFER_FLUSHED");
  });

  it("5 & 6. Detects both normal English and soft English speech (~0.045 RMS / prob 0.48) without forcing shouting", async () => {
    resetVAD();
    seedNoiseFloor([0.008, 0.009, 0.01, 0.009, 0.008, 0.009]);

    const confirmed = [];
    const p = createVadSessionProcessor({
      onSpeechDetected: (meta) => confirmed.push(meta),
    });

    // Normal speech (-16 dBFS -> 0.15 RMS, prob 0.85)
    for (let t = 0; t <= 220; t += 32) {
      p.step({ now: 1000 + t, volume: 0.15, neuralProb: 0.85, highBandRatio: 0.45, providerName: "silero" });
    }
    expect(confirmed).toHaveLength(1);
    expect(confirmed[0].softSpeechMode).toBe(false);

    // Soft speech (-27.5 dBFS -> 0.042 RMS, prob 0.47, wideband consonants present)
    const softConfirmed = [];
    const pSoft = createVadSessionProcessor({
      onSpeechDetected: (meta) => softConfirmed.push(meta),
    });
    for (let t = 0; t <= 280; t += 32) {
      pSoft.step({ now: 2000 + t, volume: 0.042, neuralProb: 0.47, highBandRatio: 0.45, providerName: "silero" });
    }
    expect(softConfirmed).toHaveLength(1);
    expect(softConfirmed[0].softSpeechMode).toBe(true);
  });

  it("7 & 15. Supports Kannada soft speech & 'kn'/'auto' routing alongside default 'en'", async () => {
    sessionStorage.setItem("session_id", "lang-kn-en");
    sessionStorage.setItem("kiosk_greeting_played_lang-kn-en", "true");

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <Harness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("btn-start").click();
    });
    await waitFor(() => expect(isListening()).toBe(true));

    await act(async () => {
      screen.getByTestId("btn-lang-kn").click();
    });
    expect(screen.getByTestId("val-lang").textContent).toBe("kn");

    audioLevel = 0.06;
    stepRafAndTime(10);
    stepRafAndTime(220);
    emitAudioFrame(0.06);
    audioLevel = 0.0;
    stepRafAndTime(10);
    stepRafAndTime(720);

    await waitFor(() => expect(conversationApi.sendAudioForTranscription).toHaveBeenCalledTimes(1));
    expect(conversationApi.sendAudioForTranscription.mock.calls[0][2].language).toBe("kn");

    await waitFor(() => expect(isListening()).toBe(true));
    await act(async () => {
      screen.getByTestId("btn-lang-auto").click();
    });

    audioLevel = 0.14;
    stepRafAndTime(10);
    stepRafAndTime(220);
    emitAudioFrame(0.14);
    audioLevel = 0.0;
    stepRafAndTime(10);
    stepRafAndTime(720);

    await waitFor(() => expect(conversationApi.sendAudioForTranscription).toHaveBeenCalledTimes(2));
    expect(conversationApi.sendAudioForTranscription.mock.calls[1][2].language).toBeNull();
  });

  it("8, 9, 10 & 11. Rejects restaurant ambience, crowd babble, music, nearby chatter below floor, and short impact spikes cleanly", () => {
    resetVAD();
    // Simulate busy restaurant babble calibration bed (~0.045 RMS)
    seedNoiseFloor(new Array(24).fill(0.045));
    const initialFloor = getNoiseFloor();
    expect(initialFloor).toBeGreaterThanOrEqual(0.044);

    let confirmedCount = 0;
    const proc = createVadSessionProcessor({
      onSpeechDetected: () => { confirmedCount++; },
    });

    // Scenario 9 & 8: Moderate crowd babble / distant table talkers (~0.055-0.075 < 0.045*2.35=0.106) even with voice prob
    for (let t = 0; t < 2000; t += 32) {
      proc.step({ now: 1000 + t, volume: 0.072, neuralProb: 0.78, highBandRatio: 0.25, providerName: "silero" });
    }
    expect(confirmedCount).toBe(0);

    // Scenario 10: Music (high energy 0.11 RMS, low neural speech prob 0.22)
    for (let t = 2000; t < 4000; t += 32) {
      proc.step({ now: 1000 + t, volume: 0.11, neuralProb: 0.22, highBandRatio: 0.30, providerName: "silero" });
    }
    expect(confirmedCount).toBe(0);

    // Scenario 11: Sharp impact clatter spike (120ms high energy 0.28, low neural prob 0.03)
    for (let t = 4000; t < 4120; t += 32) {
      proc.step({ now: 1000 + t, volume: 0.28, neuralProb: 0.03, highBandRatio: 0.70, providerName: "silero" });
    }
    expect(confirmedCount).toBe(0);
    // Noise floor was NOT inflated by music or impact spike
    expect(getNoiseFloor()).toBeLessThanOrEqual(initialFloor + 0.008);

    // Scenario 11b: Brief candidate speech (< confirmMs) enters SPEECH_CANDIDATE then logs SPEECH_REJECTED
    proc.step({ now: 6000, volume: 0.18, neuralProb: 0.80, highBandRatio: 0.5, providerName: "silero" });
    proc.step({ now: 6250, volume: 0.01, neuralProb: 0.02, highBandRatio: 0.1, providerName: "silero" });
    expect(getVoiceEvents("SPEECH_REJECTED").length).toBeGreaterThanOrEqual(1);
  });

  it("12 & 13. Rejects TTS bleed without encoding idle WAVs while confirming genuine near-field barge-in", async () => {
    resetVAD();
    seedNoiseFloor([0.010, 0.010, 0.010, 0.010, 0.010, 0.010]);
    let bargeCount = 0;
    const proc = createVadSessionProcessor({
      onSpeechDetected: ({ playbackActive }) => { if (playbackActive) bargeCount++; },
    });

    // TTS echo bleed during playback (playbackLevel=0.22 -> threshold >= 0.12; bleed RMS=0.075, prob=0.88)
    for (let t = 0; t < 1500; t += 32) {
      proc.step({ now: 1000 + t, volume: 0.075, playbackActive: true, playbackLevel: 0.22, neuralProb: 0.88, providerName: "silero" });
    }
    expect(bargeCount).toBe(0);

    // Genuine loud near-field customer barge-in (RMS 0.24 > threshold, prob 0.92 >= 0.74 for 260ms)
    for (let t = 2000; t <= 2300; t += 32) {
      proc.step({ now: t + 1000, volume: 0.24, playbackActive: true, playbackLevel: 0.22, neuralProb: 0.92, providerName: "silero" });
    }
    expect(bargeCount).toBe(1);
    expect(getVoiceEvents("BARGE_IN_CONFIRMED").length).toBeGreaterThanOrEqual(1);

    // Deferred recorder skips idle playback WAV encoding
    await startRecording({ deferCaptureUntilSpeech: true, onComplete: () => {} });
    emitAudioFrame(0.05); // Playback echo frame while deferred -> must not commit WAV on rearm!
    const res = await stopRecording("playback_completed_rearm");
    expect(res.blob).toBeNull();
    expect(res.durationMs).toBe(0);
  });

  it("14. Supports selectable Silero and Cobra providers, single active instance, and clean keyless fallback", async () => {
    // Missing AccessKey falls back gracefully to Silero/acoustic without running Cobra
    window.__PRASADAM_VOICE_CONFIG__ = { vadProvider: "cobra" };
    expect(getActiveVadProviderName()).toBe("cobra");
    const fallbackProv = await acquireVadProvider({ vadProvider: "cobra", picovoiceAccessKey: "" });
    expect(fallbackProv.name).not.toBe("cobra");
    expect(getVoiceEvents("VAD_PROVIDER_FALLBACK").length).toBeGreaterThanOrEqual(1);

    // With explicit AccessKey, Cobra provider initializes cleanly and destroys previous active provider
    const cobraProv = await createVadProvider({ vadProvider: "cobra", picovoiceAccessKey: "TEST_VALID_KEY_RUNTIME_ONLY" });
    expect(cobraProv.name).toBe("cobra");
    const silentRes = await cobraProv.processFrame(new Float32Array(512).fill(0.005));
    const speechRes = await cobraProv.processFrame(new Float32Array(512).fill(0.15));
    expect(silentRes.probability).toBeLessThan(0.2);
    expect(speechRes.probability).toBeGreaterThan(0.7);
    await cobraProv.destroy();

    // Switching providers via voiceService leaves only one active instance
    await setVadProvider("cobra", { picovoiceAccessKey: "TEST_VALID_KEY_RUNTIME_ONLY" });
    expect(getVadProviderStatus().activeProvider).toBe("cobra");
    expect(getActiveVadProvider()?.name).toBe("cobra");
    expect(getVoiceRuntimeConfig().vadProvider).toBe("cobra");
  });

  it("16 & 17. Handles mic disconnect -> LOGS MIC_TRACK_ENDED -> recovers cleanly, and handles permission denial without hanging", async () => {
    await startListening(vi.fn(), vi.fn());
    expect(isListening()).toBe(true);
    expect(tracks).toHaveLength(1);

    // Simulate OS / hardware unplug -> triggers MIC_TRACK_ENDED & recovery -> re-acquires track #2 & logs VOICE_STATE_RECOVERED
    act(() => {
      tracks[0].dispatchEnded();
    });

    await waitFor(() => expect(getVoiceEvents("MIC_TRACK_ENDED").length).toBe(1));
    await waitFor(() => expect(getVoiceEvents("VOICE_STATE_RECOVERED").length).toBe(1));
    await waitFor(() => expect(navigator.mediaDevices.getUserMedia).toHaveBeenCalledTimes(2));

    // Permission denial after teardown surfaces clean error & does not stick Listening
    stopVoiceSession();
    navigator.mediaDevices.getUserMedia.mockRejectedValueOnce(
      Object.assign(new Error("Denied by user"), { name: "NotAllowedError" })
    );
    const errors = [];
    await startListening(vi.fn(), (e) => errors.push(e));
    expect(errors).toHaveLength(1);
    expect(errors[0].message).toMatch(/permission was denied/i);
    expect(isListening()).toBe(false);
  });

  it("20 & preprocessing. Typed flow parity preserved + 85Hz high-pass removes HVAC rumble without erasing 1kHz speech", async () => {
    // 85Hz HPF attenuates 50Hz fan hum sharply while preserving 600Hz speech formant
    const sr = 16000;
    const makeTone = (freq, n = 512) => {
      const a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = 0.2 * Math.sin((2 * Math.PI * freq * i) / sr);
      return a;
    };
    const rmsOf = (arr) => Math.sqrt(arr.reduce((s, x) => s + x * x, 0) / arr.length);

    const hum = makeTone(40);
    const humHp = applyHighPassForVad(hum, sr, 85);
    expect(rmsOf(humHp)).toBeLessThan(rmsOf(hum) * 0.55);

    const speechTone = makeTone(650);
    const speechHp = applyHighPassForVad(speechTone, sr, 85);
    expect(rmsOf(speechHp)).toBeGreaterThan(rmsOf(speechTone) * 0.90);

    // Typed sendTextMessage still works alongside voice provider cleanly
    sessionStorage.setItem("session_id", "typed-parity-s1");
    sessionStorage.setItem("kiosk_greeting_played_typed-parity-s1", "true");

    render(
      <MemoryRouter>
        <VoiceConversationProvider>
          <Harness />
        </VoiceConversationProvider>
      </MemoryRouter>
    );

    await act(async () => {
      screen.getByTestId("btn-send-typed").click();
    });
    await waitFor(() => expect(conversationApi.sendCustomerMessage).toHaveBeenCalledTimes(1));
    expect(conversationApi.sendCustomerMessage.mock.calls[0][0]).toBe("Add two idlis");
    expect(VOICE_CALIBRATION.PREPROCESSING.micConstraints.audio.echoCancellation).toBe(true);
  });
});
