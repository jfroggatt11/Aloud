// Microphone → 16 kHz mono WAV in the browser (no server-side ffmpeg needed).
// Usage: const r = new AloudRecorder(); await r.start(level => ...); const blob = await r.stop();
class AloudRecorder {
  async start(onLevel) {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false},
    });
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    this.src = this.ctx.createMediaStreamSource(this.stream);
    this.node = this.ctx.createScriptProcessor(4096, 1, 1);
    this.chunks = [];
    this.node.onaudioprocess = (e) => {
      const x = e.inputBuffer.getChannelData(0);
      this.chunks.push(new Float32Array(x));
      if (onLevel) {
        let peak = 0;
        for (let i = 0; i < x.length; i++) peak = Math.max(peak, Math.abs(x[i]));
        onLevel(peak);
      }
    };
    this.src.connect(this.node);
    this.node.connect(this.ctx.destination);
    this.t0 = Date.now();
  }
  get seconds() { return this.t0 ? (Date.now() - this.t0) / 1000 : 0; }
  async stop() {
    this.node.disconnect(); this.src.disconnect();
    this.stream.getTracks().forEach((t) => t.stop());
    const rate = this.ctx.sampleRate;
    await this.ctx.close();
    const n = this.chunks.reduce((a, c) => a + c.length, 0), all = new Float32Array(n);
    let o = 0;
    for (const c of this.chunks) { all.set(c, o); o += c.length; }
    this.t0 = 0;
    return AloudRecorder.wav(AloudRecorder.resample(all, rate, 16000), 16000);
  }
  static resample(x, from, to) {
    if (from === to) return x;
    const r = from / to, n = Math.floor(x.length / r), y = new Float32Array(n);
    for (let i = 0; i < n; i++) {  // mean over each output sample's span: simple anti-aliasing
      const a = Math.floor(i * r), b = Math.min(x.length, Math.floor((i + 1) * r));
      let s = 0;
      for (let j = a; j < b; j++) s += x[j];
      y[i] = s / Math.max(1, b - a);
    }
    return y;
  }
  static wav(x, rate) {
    const buf = new ArrayBuffer(44 + x.length * 2), v = new DataView(buf);
    const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    str(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); str(8, "WAVE"); str(12, "fmt ");
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
    v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    str(36, "data"); v.setUint32(40, x.length * 2, true);
    for (let i = 0; i < x.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 0x7fff, true);
    return new Blob([buf], {type: "audio/wav"});
  }
}
