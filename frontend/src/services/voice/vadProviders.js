/**
 * Selectable Neural Voice Activity Detection Provider Abstraction
 * Supports:
 * - "silero": Local Silero VAD v5 ONNX via onnxruntime-web/wasm (zero CDN, zero API key)
 * - "cobra":  Picovoice Cobra WebAssembly VAD via @picovoice/cobra-web (requires runtime AccessKey)
 * - Graceful deterministic acoustic fallback only when WASM/assets cannot initialize (e.g. jsdom tests)
 *
 * Enforces single active neural VAD engine instance in memory at any time.
 */

import {
  VOICE_CALIBRATION,
  getActiveVadProviderName,
  getPicovoiceAccessKey,
  getVoiceRuntimeConfig,
} from "./voiceCalibrationConfig";
import { logVoiceEvent } from "./voiceLogger";

let cachedSileroModelBytes = null;
let cachedOrtModule = null;
let activeProviderInstance = null;
let activeProviderInitPromise = null;

function createAcousticFallbackProvider(reason = "wasm_unavailable") {
  let noiseEstimate = VOICE_CALIBRATION.NOISE_FLOOR.defaultNoiseFloor;
  return {
    name: "acoustic_fallback",
    requestedName: "acoustic_fallback",
    backend: "acoustic_fallback",
    frameSamples: VOICE_CALIBRATION.VAD_PROVIDER.frameSamples,
    sampleRate: VOICE_CALIBRATION.VAD_PROVIDER.targetSampleRate,
    ready: true,
    fallbackReason: reason,
    async processFrame(samples, context = {}) {
      if (!samples || samples.length === 0) return { probability: 0 };
      let sumSq = 0;
      let zeroCrossings = 0;
      for (let i = 0; i < samples.length; i++) {
        const v = samples[i];
        sumSq += v * v;
        if (i > 0 && ((samples[i - 1] >= 0 && v < 0) || (samples[i - 1] < 0 && v >= 0))) {
          zeroCrossings++;
        }
      }
      const rms = Math.sqrt(sumSq / samples.length);
      const floor = context.noiseFloor ?? noiseEstimate;
      if (rms < floor * 1.4) {
        noiseEstimate = noiseEstimate * 0.92 + rms * 0.08;
      }
      const snr = rms / Math.max(floor, 0.008);
      // Human voice @ 16kHz in 512 samples (32ms) typically has 8..130 zero-crossings
      const zcRate = zeroCrossings / samples.length;
      const speechBandPlausible = zcRate >= 0.01 && zcRate <= 0.35;
      let prob = 0;
      if (snr >= 1.25) {
        const energyScore = Math.min(1, Math.max(0, (snr - 1.25) / 2.2));
        prob = speechBandPlausible ? Math.min(0.95, 0.35 + energyScore * 0.6) : energyScore * 0.45;
      }
      return { probability: Number(prob.toFixed(4)) };
    },
    reset() {
      noiseEstimate = VOICE_CALIBRATION.NOISE_FLOOR.defaultNoiseFloor;
    },
    async destroy() {},
    getMetadata() {
      return {
        provider: "acoustic_fallback",
        backend: "acoustic_fallback",
        fallbackReason: reason,
        license: "internal",
      };
    },
  };
}

async function createSileroProvider(config) {
  if (typeof fetch !== "function" && typeof config.sileroModelBytesLoader !== "function") {
    throw new Error("Fetch API unavailable for Silero ONNX model.");
  }
  if (!cachedOrtModule) {
    cachedOrtModule = await import("onnxruntime-web/wasm");
    cachedOrtModule.env.wasm.numThreads = 1;
    cachedOrtModule.env.wasm.proxy = false;
    const base = String(config.wasmBasePath || "/vad/");
    cachedOrtModule.env.wasm.wasmPaths = base.startsWith("/") && !base.startsWith("/Users/")
      ? { wasm: `${base.endsWith("/") ? base : `${base}/`}ort-wasm-simd-threaded.wasm` }
      : base;
  }
  const ort = cachedOrtModule;

  if (!cachedSileroModelBytes) {
    if (typeof config.sileroModelBytesLoader === "function") {
      cachedSileroModelBytes = await config.sileroModelBytesLoader();
    } else {
      const resp = await fetch(config.modelAssetPath);
      if (!resp.ok) {
        throw new Error(`Failed to fetch Silero ONNX model (${resp.status}): ${config.modelAssetPath}`);
      }
      cachedSileroModelBytes = new Uint8Array(await resp.arrayBuffer());
    }
  }

  const session = await ort.InferenceSession.create(cachedSileroModelBytes, {
    executionProviders: ["wasm"],
  });

  const CONTEXT_SAMPLES = 64;
  const FRAME_SAMPLES = VOICE_CALIBRATION.VAD_PROVIDER.frameSamples;
  const srTensor = new ort.Tensor("int64", BigInt64Array.from([16000n]));
  let stateTensor = new ort.Tensor("float32", new Float32Array(2 * 128), [2, 1, 128]);
  let contextTail = new Float32Array(CONTEXT_SAMPLES);
  let frameQueue = Promise.resolve();
  let released = false;

  return {
    name: "silero",
    requestedName: "silero",
    backend: "neural_wasm",
    frameSamples: FRAME_SAMPLES,
    sampleRate: 16000,
    ready: true,
    fallbackReason: null,
    processFrame(samples) {
      if (released || !samples || samples.length !== FRAME_SAMPLES) {
        return Promise.resolve({ probability: 0 });
      }
      const frameCopy = new Float32Array(samples);
      const task = frameQueue.then(async () => {
        if (released) return { probability: 0 };
        const combined = new Float32Array(CONTEXT_SAMPLES + FRAME_SAMPLES);
        combined.set(contextTail, 0);
        combined.set(frameCopy, CONTEXT_SAMPLES);
        contextTail = frameCopy.slice(-CONTEXT_SAMPLES);
        const inputTensor = new ort.Tensor("float32", combined, [1, combined.length]);
        const out = await session.run({
          input: inputTensor,
          state: stateTensor,
          sr: srTensor,
        });
        if (out?.stateN) {
          stateTensor = out.stateN;
        }
        const prob = Number(out?.output?.data?.[0] ?? 0);
        return { probability: Number.isFinite(prob) ? Math.max(0, Math.min(1, prob)) : 0 };
      });
      frameQueue = task.catch(() => {});
      return task;
    },
    reset() {
      contextTail = new Float32Array(CONTEXT_SAMPLES);
      if (ort && !released) {
        stateTensor = new ort.Tensor("float32", new Float32Array(2 * 128), [2, 1, 128]);
      }
    },
    async destroy() {
      if (released) return;
      released = true;
      await frameQueue.catch(() => {});
      try {
        await session.release();
      } catch {
        // Ignore release errors
      }
    },
    getMetadata() {
      return {
        provider: "silero",
        backend: "neural_wasm",
        modelAssetPath: config.modelAssetPath,
        frameSamples: FRAME_SAMPLES,
        sampleRate: 16000,
        license: "MIT / Apache-2.0 (fully offline commercial-friendly)",
      };
    },
  };
}

async function createCobraProvider(config, accessKey) {
  if (!accessKey) {
    throw new Error("Picovoice Cobra AccessKey is missing (set VITE_PICOVOICE_ACCESS_KEY).");
  }
  const mod = await import("@picovoice/cobra-web/dist/esm/index.js");
  const CobraClass = mod.Cobra;
  if (!CobraClass || typeof CobraClass.create !== "function") {
    throw new Error("@picovoice/cobra-web Cobra.create API unavailable.");
  }

  let latestProb = 0;
  let lastProcessErr = null;
  let released = false;

  const cobra = await CobraClass.create(
    accessKey,
    (prob) => {
      latestProb = Number.isFinite(prob) ? Math.max(0, Math.min(1, prob)) : 0;
    },
    {
      processErrorCallback: (err) => {
        lastProcessErr = err;
      },
    }
  );

  const frameLen = cobra.frameLength || VOICE_CALIBRATION.VAD_PROVIDER.frameSamples;
  let frameQueue = Promise.resolve();

  return {
    name: "cobra",
    requestedName: "cobra",
    backend: "neural_wasm",
    frameSamples: frameLen,
    sampleRate: cobra.sampleRate || 16000,
    ready: true,
    fallbackReason: null,
    processFrame(samples) {
      if (released || !samples || samples.length !== frameLen) {
        return Promise.resolve({ probability: 0 });
      }
      const int16 = new Int16Array(frameLen);
      for (let i = 0; i < frameLen; i++) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        int16[i] = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
      }
      const task = frameQueue.then(async () => {
        if (released) return { probability: 0 };
        lastProcessErr = null;
        await cobra.process(int16);
        if (lastProcessErr) throw lastProcessErr;
        return { probability: latestProb };
      });
      frameQueue = task.catch(() => {});
      return task;
    },
    reset() {
      latestProb = 0;
    },
    async destroy() {
      if (released) return;
      released = true;
      await frameQueue.catch(() => {});
      try {
        await cobra.release();
      } catch {
        // Ignore Cobra release errors
      }
    },
    getMetadata() {
      return {
        provider: "cobra",
        backend: "neural_wasm",
        version: cobra.version || "3.0.1",
        frameSamples: frameLen,
        sampleRate: cobra.sampleRate || 16000,
        license: "Apache-2.0 JS wrapper + Picovoice Proprietary Engine (AccessKey required)",
      };
    },
  };
}

export async function createVadProvider(options = {}) {
  const runtimeCfg = getVoiceRuntimeConfig(options);
  const requested = getActiveVadProviderName(options.vadProvider || runtimeCfg.vadProvider);

  if (requested === "cobra") {
    const accessKey = getPicovoiceAccessKey(options.picovoiceAccessKey);
    try {
      const cobra = await createCobraProvider(runtimeCfg, accessKey);
      logVoiceEvent("VAD_PROVIDER_INITIALIZED", cobra.getMetadata());
      return cobra;
    } catch (cobraErr) {
      logVoiceEvent("VAD_PROVIDER_FALLBACK", {
        requestedProvider: "cobra",
        fallbackProvider: runtimeCfg.fallbackToSileroOnError ? "silero" : "acoustic_fallback",
        reason: cobraErr?.message || "cobra_init_failed",
      });
      if (!runtimeCfg.fallbackToSileroOnError) {
        throw cobraErr;
      }
    }
  }

  try {
    const silero = await createSileroProvider({
      ...runtimeCfg,
      sileroModelBytesLoader: options.sileroModelBytesLoader,
    });
    logVoiceEvent("VAD_PROVIDER_INITIALIZED", silero.getMetadata());
    return silero;
  } catch (sileroErr) {
    const fallback = createAcousticFallbackProvider(sileroErr?.message || "silero_init_failed");
    fallback.requestedName = requested;
    logVoiceEvent("VAD_PROVIDER_INITIALIZED", fallback.getMetadata());
    return fallback;
  }
}

export async function acquireVadProvider(options = {}) {
  const requested = getActiveVadProviderName(options.vadProvider);
  if (activeProviderInstance && !options.forceRecreate && activeProviderInstance.requestedName === requested) {
    return activeProviderInstance;
  }
  if (activeProviderInitPromise) {
    await activeProviderInitPromise.catch(() => {});
  }

  const initTask = (async () => {
    await releaseVadProvider();
    activeProviderInstance = await createVadProvider(options);
    return activeProviderInstance;
  })();

  activeProviderInitPromise = initTask;
  try {
    return await initTask;
  } finally {
    if (activeProviderInitPromise === initTask) {
      activeProviderInitPromise = null;
    }
  }
}

export function getActiveVadProvider() {
  return activeProviderInstance;
}

export async function releaseVadProvider() {
  const current = activeProviderInstance;
  activeProviderInstance = null;
  if (current) {
    try {
      await current.destroy();
    } catch {
      // Ignore provider destroy errors
    }
  }
}
