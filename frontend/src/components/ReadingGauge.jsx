import { useEffect, useState } from 'react';

import { signalColor } from '../lib/highlight.js';

/**
 * Instrument-style confidence reading for the aggregate score.
 *
 * On mount the fill sweeps from 0% and the needle settles into the final
 * position (one clean motion, ~800ms ease-out). If the user prefers reduced
 * motion the reading renders directly at its final value with no animation.
 * The numeric value is announced by the adjacent text, so this block is
 * decorative (aria-hidden) rather than double-announcing the percentage.
 */
function prefersReducedMotion() {
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
    return false;
  }
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

const EASE = '800ms cubic-bezier(0.2, 0.8, 0.2, 1)';

export default function ReadingGauge({ value }) {
  const reduceMotion = prefersReducedMotion();
  const pct = Math.round(value * 100);
  const [settled, setSettled] = useState(reduceMotion);

  useEffect(() => {
    if (typeof requestAnimationFrame !== 'function') {
      setSettled(true);
      return undefined;
    }
    const id = requestAnimationFrame(() => setSettled(true));
    return () => cancelAnimationFrame(id);
  }, []);

  const pos = settled ? pct : 0;
  const needleColor = signalColor(value);
  const ticks = Array.from({ length: 11 }, (_, i) => i * 10);

  return (
    <div aria-hidden="true" className="mt-6 select-none">
      <div className="flex items-baseline justify-between font-mono text-[10px] tracking-[0.2em] text-mist/70">
        <span>HUMAN</span>
        <span>{String(pct).padStart(3, '0')}%</span>
        <span>AI</span>
      </div>

      {/* tick scale */}
      <div className="relative mt-2 flex h-3 items-start justify-between">
        {ticks.map((t) => (
          <span key={t} className="w-px bg-mist/30" style={{ height: t % 50 === 0 ? '100%' : '55%' }} />
        ))}
      </div>

      {/* track + sweeping fill + settling needle */}
      <div className="relative mt-1">
        <div className="h-1.5 rounded-full border border-white/10 bg-ink/60" />
        <div
          className="absolute left-0 top-0 h-1.5 rounded-full"
          style={{
            width: `${pos}%`,
            background: 'linear-gradient(to right, var(--color-phosphor), var(--color-coral))',
            transition: reduceMotion ? 'none' : `width ${EASE}`,
          }}
        />
        <div
          className="absolute -top-2 bottom-0 w-0.5"
          style={{
            left: `${pos}%`,
            backgroundColor: needleColor,
            boxShadow: '0 0 6px currentColor',
            color: needleColor,
            transition: reduceMotion ? 'none' : `left ${EASE}`,
          }}
        />
        <div
          className="absolute -top-[7px] h-2.5 w-2.5 -translate-x-1/2 rounded-full"
          style={{
            left: `${pos}%`,
            backgroundColor: needleColor,
            boxShadow: `0 0 0 2px var(--color-ink), 0 0 10px 1px ${needleColor}`,
            transition: reduceMotion ? 'none' : `left ${EASE}`,
          }}
        />
      </div>
    </div>
  );
}
