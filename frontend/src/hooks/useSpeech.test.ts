import { describe, expect, it } from 'vitest';
import { speechHealthRetryDelay } from './useSpeech';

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
