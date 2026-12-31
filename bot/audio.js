// Discord sends 48 kHz stereo 16-bit PCM (after Opus decoding).
// The speech model wants 16 kHz mono, so average each 3 stereo frames into 1 sample.
export function to16kMono(buf) {
  const frames = Math.floor(buf.length / 4);
  const outLen = Math.floor(frames / 3);
  const out = Buffer.alloc(outLen * 2);
  for (let i = 0; i < outLen; i++) {
    let sum = 0;
    for (let k = 0; k < 3; k++) {
      const p = (i * 3 + k) * 4;
      sum += buf.readInt16LE(p) + buf.readInt16LE(p + 2);
    }
    out.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(sum / 6))), i * 2);
  }
  return out;
}

// Rough loudness (0..1) so silence and background hiss are not sent for transcription.
export function rms(pcm16) {
  const n = Math.floor(pcm16.length / 2);
  if (!n) return 0;
  let s = 0;
  for (let i = 0; i < n; i++) { const v = pcm16.readInt16LE(i * 2) / 32768; s += v * v; }
  return Math.sqrt(s / n);
}

// Clean-up for quiet or muffled speech (16 kHz mono 16-bit in, same format out):
// 1. high-pass around 80 Hz removes rumble and handling noise,
// 2. a gentle treble lift restores some of the consonant detail muffling removes,
// 3. the level is raised so the loudest moment sits near full scale.
// It cannot restore sounds the microphone never captured.
export function enhance(pcm16) {
  const n = Math.floor(pcm16.length / 2);
  if (!n) return pcm16;
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = pcm16.readInt16LE(i * 2) / 32768;
  const a = 0.969; // one-pole high-pass, ~80 Hz at 16 kHz
  let prevIn = 0, prevOut = 0, prevHp = 0, peak = 0;
  for (let i = 0; i < n; i++) {
    const hp = a * (prevOut + x[i] - prevIn);
    prevIn = x[i]; prevOut = hp;
    const y = hp + 0.45 * (hp - prevHp); // treble lift
    prevHp = hp;
    x[i] = y;
    const m = Math.abs(y); if (m > peak) peak = m;
  }
  const gain = peak > 0 ? Math.min(0.7 / peak, 40) : 1; // cap so pure hiss is not blown up endlessly
  const out = Buffer.alloc(n * 2);
  for (let i = 0; i < n; i++) out.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(x[i] * gain * 32767))), i * 2);
  return out;
}
