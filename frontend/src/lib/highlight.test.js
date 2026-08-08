import { describe, expect, it } from 'vitest';

import { probColor, probAlpha, highlightStyle } from './highlight.js';

// Pin the exact color math so the highlight rendering is not a moving target.
describe('probColor', () => {
  it('returns green for human-leaning scores', () => {
    expect(probColor(0)).toEqual([34, 197, 94]);
    expect(probColor(0.2)).toEqual([118, 181, 61]); // lerp green -> amber
  });

  it('returns amber around the uncertain middle', () => {
    expect(probColor(0.5)).toEqual([245, 158, 11]);
  });

  it('returns red for AI-leaning scores', () => {
    expect(probColor(0.9)).toEqual([240, 86, 57]); // lerp amber -> red
    expect(probColor(1)).toEqual([239, 68, 68]);
  });

  it('clamps out-of-range probabilities', () => {
    expect(probColor(-1)).toEqual([34, 197, 94]);
    expect(probColor(2)).toEqual([239, 68, 68]);
  });
});

describe('probAlpha', () => {
  it('scales intensity with the score', () => {
    expect(probAlpha(0)).toBeCloseTo(0.1);
    expect(probAlpha(0.5)).toBeCloseTo(0.3);
    expect(probAlpha(1)).toBeCloseTo(0.5);
  });
});

describe('highlightStyle', () => {
  it('emits an rgba background', () => {
    expect(highlightStyle(0.9).backgroundColor).toBe('rgba(240, 86, 57, 0.460)');
  });
});
