import { describe, expect, it } from 'vitest';
import { encodeWav16k, speechHealthRetryDelay } from './useSpeech';

describe('speech health retry schedule', () => {
  it('backs off while speech initializes and caps polling at 15 seconds', () => {
    expect([0, 1, 2, 3, 4, 5].map(speechHealthRetryDelay)).toEqual([
      1_000,
      2_000,
      4_000,
      8_000,
      15_000,
      15_000,
    ]);
  });

  it('uses the first retry interval for negative attempt values', () => {
    expect(speechHealthRetryDelay(-1)).toBe(1_000);
  });
});

describe('encodeWav16k', () => {
  it('encodes Float32 PCM chunks into a 16 kHz mono RIFF WAV blob', async () => {
    const chunk = new Float32Array(4800).fill(0.25);
    const blob = encodeWav16k([chunk], 48_000);
    expect(blob.type).toBe('audio/wav');
    // 4800 samples at 48 kHz -> 1600 samples at 16 kHz -> 44 + 3200 bytes
    expect(blob.size).toBe(44 + 1600 * 2);
    const header = new Uint8Array(await blob.slice(0, 12).arrayBuffer());
    expect(String.fromCharCode(...header.slice(0, 4))).toBe('RIFF');
    expect(String.fromCharCode(...header.slice(8, 12))).toBe('WAVE');
  });
});
