// Microphone -> 8 kHz 16-bit packets of 20 ms, the format of a phone line.
class Mic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 8000;
    this.position = 0;
    this.sum = 0;
    this.count = 0;
    this.packet = new Int16Array(160);
    this.filled = 0;
  }
  process([input]) {
    const samples = input[0];
    if (!samples) return true;
    for (const x of samples) {
      this.sum += x; // averaging over each step is the low-pass filter
      this.count++;
      if (++this.position >= this.step) {
        this.position -= this.step;
        const value = Math.max(-1, Math.min(1, this.sum / this.count));
        this.packet[this.filled++] = value * 32767;
        this.sum = this.count = 0;
        if (this.filled === 160) {
          this.port.postMessage(this.packet.slice().buffer);
          this.filled = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("mic", Mic);
