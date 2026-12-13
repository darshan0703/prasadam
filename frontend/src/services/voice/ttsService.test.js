import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { speakText, stopSpeaking, isSpeaking, resumeBlockedAudio, createStreamAudioPlayer } from "./ttsService";
import { downsampleFloat32 } from "./recorderService";

describe("TTS Service - Overlap Prevention and In-Flight Cancellation", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    stopSpeaking();

    // Mock window.speechSynthesis
    if (typeof window !== "undefined") {
      window.speechSynthesis = {
        speak: vi.fn(),
        cancel: vi.fn(),
        getVoices: vi.fn().mockReturnValue([]),
      };
    }
  });

  afterEach(() => {
    stopSpeaking();
  });

  it("stops speaking and resets state on stopSpeaking", () => {
    stopSpeaking();
    expect(isSpeaking()).toBe(false);
    expect(window.speechSynthesis.cancel).toHaveBeenCalled();
  });

  it("aborts previous in-flight speech requests when a new request arrives", async () => {
    let abortCount = 0;

    // Mock fetch with delayed response and AbortSignal support
    global.fetch = vi.fn().mockImplementation((url, options) => {
      const signal = options?.signal;
      return new Promise((resolve, reject) => {
        if (signal) {
          signal.addEventListener("abort", () => {
            abortCount++;
            const err = new Error("The operation was aborted");
            err.name = "AbortError";
            reject(err);
          });
        }
      });
    });

    // Fire first speech request (will stay pending)
    const firstPromise = speakText("First speech utterance that takes time");

    // Fire second speech request immediately
    const secondPromise = speakText("Second speech utterance that supersedes first");

    // Expect the first request's AbortSignal to have fired
    expect(abortCount).toBe(1);

    // Ensure first request resolves gracefully without starting speech
    await expect(firstPromise).resolves.toBeUndefined();

    // Browser speech synthesis fallback should NOT have been called for aborted requests
    expect(window.speechSynthesis.speak).not.toHaveBeenCalled();
  });

  it("does not call browser fallback speech synthesis on intentional cancellation", async () => {
    global.fetch = vi.fn().mockImplementation((url, options) => {
      const signal = options?.signal;
      return new Promise((resolve, reject) => {
        signal.addEventListener("abort", () => {
          const err = new Error("The user aborted a request.");
          err.name = "AbortError";
          reject(err);
        });
      });
    });

    const speakPromise = speakText("Utterance to be aborted by stopSpeaking");
    stopSpeaking();

    await expect(speakPromise).resolves.toBeUndefined();
    expect(window.speechSynthesis.speak).not.toHaveBeenCalled();
  });

  it("discards stale out-of-order TTS responses and prevents stale audio from playing", async () => {
    let resolveFirst;
    let resolveSecond;

    global.URL.createObjectURL = vi.fn().mockReturnValue("blob:mock-audio-url");
    global.URL.revokeObjectURL = vi.fn();

    const mockAudioInstances = [];
    global.Audio = vi.fn().mockImplementation(function () {
      const audioInstance = {
        play: vi.fn().mockResolvedValue(undefined),
        pause: vi.fn(),
        src: "",
        currentTime: 0,
        onplay: null,
        onended: null,
        onerror: null,
      };
      mockAudioInstances.push(audioInstance);
      return audioInstance;
    });

    global.fetch = vi.fn().mockImplementation((url, options) => {
      const body = JSON.parse(options.body);
      if (body.text === "First slow response") {
        return new Promise((resolve) => {
          resolveFirst = () =>
            resolve({
              ok: true,
              blob: () => Promise.resolve(new Blob(["audio1"], { type: "audio/wav" })),
              headers: { get: vi.fn().mockReturnValue("google-cloud-tts") },
            });
        });
      } else {
        return new Promise((resolve) => {
          resolveSecond = () =>
            resolve({
              ok: true,
              blob: () => Promise.resolve(new Blob(["audio2"], { type: "audio/wav" })),
              headers: { get: vi.fn().mockReturnValue("google-cloud-tts") },
            });
        });
      }
    });

    const p1 = speakText("First slow response");
    const p2 = speakText("Second quick response");

    // Second request finishes first
    resolveSecond();
    await p2;

    // Verify second audio started
    expect(mockAudioInstances.length).toBe(1);
    expect(mockAudioInstances[0].play).toHaveBeenCalled();

    // Now first (stale) response finally resolves
    resolveFirst();
    await p1;

    // Stale response must NOT instantiate another Audio or start playing
    expect(mockAudioInstances.length).toBe(1);
  });

  it("stops currently playing HTML5 audio before starting newer speech", async () => {
    global.URL.createObjectURL = vi.fn().mockReturnValue("blob:mock-audio-url");
    global.URL.revokeObjectURL = vi.fn();

    const mockAudioInstances = [];
    global.Audio = vi.fn().mockImplementation(function () {
      const audioInstance = {
        play: vi.fn().mockResolvedValue(undefined),
        pause: vi.fn(),
        src: "",
        currentTime: 0,
        onplay: null,
        onended: null,
        onerror: null,
      };
      mockAudioInstances.push(audioInstance);
      return audioInstance;
    });

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn().mockReturnValue("google-cloud-tts") },
    });

    // Start first utterance and wait for it to start playing
    await speakText("First playing utterance");
    expect(mockAudioInstances.length).toBe(1);
    const firstAudio = mockAudioInstances[0];

    // Trigger second utterance while first is active
    await speakText("Second interrupting utterance");

    // Verify first audio was paused and reset
    expect(firstAudio.pause).toHaveBeenCalled();
    expect(firstAudio.currentTime).toBe(0);

    // Verify second audio was created and played
    expect(mockAudioInstances.length).toBe(2);
    expect(mockAudioInstances[1].play).toHaveBeenCalled();
  });

  it("preserves blob URL and handlers when autoplay is blocked and replays cleanly via resumeBlockedAudio", async () => {
    global.URL.createObjectURL = vi.fn().mockReturnValue("blob:blocked-greeting-url");
    global.URL.revokeObjectURL = vi.fn();

    let blockedAudioInstance = null;
    let shouldBlockFirstPlay = true;
    global.Audio = vi.fn().mockImplementation(function () {
      const audioInstance = {
        play: vi.fn().mockImplementation(() => {
          if (shouldBlockFirstPlay) {
            shouldBlockFirstPlay = false;
            const err = new Error("play() failed because the user didn't interact with the document first.");
            err.name = "NotAllowedError";
            return Promise.reject(err);
          }
          audioInstance.onplay?.();
          return Promise.resolve(undefined);
        }),
        pause: vi.fn(),
        src: "",
        currentTime: 0,
        volume: 1,
        onplay: null,
        onended: null,
        onerror: null,
      };
      if (!blockedAudioInstance && audioInstance.src === "") {
        blockedAudioInstance = audioInstance;
      }
      return audioInstance;
    });

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      blob: () => Promise.resolve(new Blob(["mock-kannada-wav"], { type: "audio/wav" })),
      headers: { get: vi.fn().mockReturnValue("google-cloud-tts") },
    });

    const onAutoplayBlocked = vi.fn();
    const onStart = vi.fn();
    const onComplete = vi.fn();

    await speakText("ನಮಸ್ಕಾರ! ಪ್ರಸಾದಂಗೆ ಸ್ವಾಗತ. ನಿಮಗೆ ಏನು ಬೇಕು?", {
      onAutoplayBlocked,
    });

    expect(onAutoplayBlocked).toHaveBeenCalledTimes(1);
    const queuedAudio = onAutoplayBlocked.mock.calls[0][0];
    expect(queuedAudio.src).toBe("blob:blocked-greeting-url");
    // Must NOT revoke URL before user gesture replay
    expect(global.URL.revokeObjectURL).not.toHaveBeenCalledWith("blob:blocked-greeting-url");
    expect(isSpeaking()).toBe(false);

    // Replay synchronously on first user gesture
    const started = resumeBlockedAudio(queuedAudio, { onStart, onComplete });
    expect(started).toBe(true);
    expect(onStart).toHaveBeenCalledTimes(1);
    expect(isSpeaking()).toBe(true);
  });

  it("downsamples 48 kHz PCM to 16 kHz cleanly and preempts waiting_ack when meaningful audio arrives", async () => {
    const src48k = new Float32Array(4800);
    for (let i = 0; i < src48k.length; i++) src48k[i] = Math.sin((2 * Math.PI * 440 * i) / 48000);
    const dst16k = downsampleFloat32(src48k, 48000, 16000);
    expect(dst16k.length).toBe(1600);
    const passthrough = downsampleFloat32(dst16k, 16000, 16000);
    expect(passthrough).toBe(dst16k);

    global.URL.createObjectURL = vi.fn().mockImplementation((b) => `blob:${b.size}`);
    global.URL.revokeObjectURL = vi.fn();
    const instances = [];
    global.Audio = vi.fn().mockImplementation(function () {
      const a = {
        play: vi.fn().mockImplementation(() => {
          a.onplay?.();
          return Promise.resolve();
        }),
        pause: vi.fn(),
        src: "",
        preload: "",
        currentTime: 0,
        onplay: null,
        onended: null,
        onerror: null,
      };
      instances.push(a);
      return a;
    });

    const chunkTexts = [];
    const player = createStreamAudioPlayer({
      interactionId: null,
      onChunkText: (txt, meta) => chunkTexts.push({ txt, isWaitingAck: meta?.isWaitingAck }),
    });
    const fakeB64 = btoa("RIFF0000WAVEfmt ");
    player.enqueueAudioChunk({ chunk_index: -1, text: "One moment please.", audio_b64: fakeB64, isWaitingAck: true });
    expect(instances.length).toBe(1);
    const waitingAudio = instances[0];

    // Meaningful chunk arrives while waiting_ack is playing -> must pause waiting_ack and start meaningful chunk immediately
    player.enqueueAudioChunk({ chunk_index: 0, text: "Added 1x Idli.", audio_b64: fakeB64 });
    expect(waitingAudio.pause).toHaveBeenCalled();
    expect(instances.length).toBe(2);
    expect(chunkTexts).toEqual([
      { txt: "One moment please.", isWaitingAck: true },
      { txt: "Added 1x Idli.", isWaitingAck: false },
    ]);
    player.markStreamEnded();
  });
});

