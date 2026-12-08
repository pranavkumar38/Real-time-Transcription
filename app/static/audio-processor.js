/**
 * AudioWorkletProcessor that downsamples browser mic input to 16 kHz mono float32 PCM
 * and emits ~250ms (4000-sample) chunks to the main thread for WebSocket streaming.
 */
class PCM16kDownsamplerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetRate = 16000;
    this._chunkSize = 4000; // 250 ms at 16 kHz
    this._outBuffer = new Float32Array(this._chunkSize);
    this._outIndex = 0;
    this._phase = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0]) {
      return true;
    }

    const channel = input[0];
    const ratio = sampleRate / this._targetRate;

    if (Math.abs(ratio - 1.0) < 1e-3) {
      for (let i = 0; i < channel.length; i++) {
        this._pushSample(channel[i]);
      }
      return true;
    }

    // Linear interpolation resampler from AudioContext sampleRate -> 16 kHz
    let pos = this._phase;
    while (pos < channel.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = channel[idx];
      const s1 = idx + 1 < channel.length ? channel[idx + 1] : s0;
      this._pushSample(s0 + frac * (s1 - s0));
      pos += ratio;
    }
    this._phase = pos - channel.length;
    return true;
  }

  _pushSample(sample) {
    this._outBuffer[this._outIndex++] = sample;
    if (this._outIndex >= this._chunkSize) {
      const payload = this._outBuffer.slice(0);
      this.port.postMessage(payload.buffer, [payload.buffer]);
      this._outIndex = 0;
    }
  }
}

registerProcessor("pcm-16k-downsampler", PCM16kDownsamplerProcessor);
