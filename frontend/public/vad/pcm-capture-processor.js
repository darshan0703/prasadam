/**
 * Low-latency AudioWorkletProcessor for off-main-thread mono PCM capture.
 * Streams fixed-size Float32 frames to the main thread for neural VAD + WAV capture.
 */
class PrasadamPcmCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const processorOpts = options?.processorOptions || {};
    this._chunkSize = Number(processorOpts.chunkSize) > 0 ? Number(processorOpts.chunkSize) : 256;
    this._buffer = new Float32Array(this._chunkSize);
    this._offset = 0;
    this._stopped = false;

    this.port.onmessage = (event) => {
      if (event?.data?.type === "stop") {
        this._stopped = true;
      }
    };
  }

  process(inputs) {
    if (this._stopped) {
      return false;
    }

    const inputGroup = inputs?.[0];
    const channelData = inputGroup?.[0];
    if (!channelData || channelData.length === 0) {
      return true;
    }

    let readIndex = 0;
    while (readIndex < channelData.length) {
      const remaining = this._chunkSize - this._offset;
      const toCopy = Math.min(remaining, channelData.length - readIndex);
      this._buffer.set(channelData.subarray(readIndex, readIndex + toCopy), this._offset);
      this._offset += toCopy;
      readIndex += toCopy;

      if (this._offset >= this._chunkSize) {
        const packet = new Float32Array(this._buffer);
        this.port.postMessage({ type: "pcm", samples: packet }, [packet.buffer]);
        this._offset = 0;
      }
    }

    return true;
  }
}

registerProcessor("prasadam-pcm-capture", PrasadamPcmCaptureProcessor);
