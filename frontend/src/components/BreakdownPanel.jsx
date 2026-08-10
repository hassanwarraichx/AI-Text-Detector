import { signalColor } from '../lib/highlight.js';

const SIGNAL_LABELS = {
  classifier: 'Classifier (DeBERTa)',
  statistical: 'Statistical (GPT-2 perplexity/burstiness)',
  linguistic: 'Linguistic (rules, no model)',
};

const pct = (v) => `${(v * 100).toFixed(1)}%`;

/**
 * Explainability panel: shows the selected/hovered segment's per-signal
 * breakdown. This is the "why does this segment look the way it does" view —
 * the three individual votes behind the weighted aggregate, rendered as a
 * multi-trace instrument readout: one horizontal channel bar per signal,
 * each scaled to its value on the phosphor->amber->coral scale.
 */
export default function BreakdownPanel({ segment, index }) {
  return (
    <div
      data-testid="breakdown-panel"
      className="rounded-md border border-white/10 bg-panel p-4"
    >
      {segment ? (
        <>
          <h3 className="font-mono text-sm font-semibold text-paper">
            Segment {index + 1} — {(segment.ai_probability * 100).toFixed(1)}% AI
          </h3>
          <ul className="mt-3 space-y-3">
            {Object.entries(segment.signal_breakdown).map(([signal, value]) => (
              <li key={signal}>
                <div className="flex items-baseline justify-between gap-3">
                  <span className="font-mono text-xs text-mist">
                    {SIGNAL_LABELS[signal] ?? signal}
                  </span>
                  <span className="font-mono text-sm font-semibold text-paper">
                    {pct(value)}
                  </span>
                </div>
                <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-ink/60">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${(value * 100).toFixed(1)}%`,
                      backgroundColor: signalColor(value),
                    }}
                  />
                </div>
              </li>
            ))}
          </ul>
          <p className="mt-3 font-mono text-[11px] text-mist/70">
            Weighted aggregate: classifier 0.5 · statistical 0.3 · linguistic 0.2.
          </p>
        </>
      ) : (
        <p className="text-sm text-mist">
          Hover or click a highlighted segment to see its per-signal breakdown.
        </p>
      )}
    </div>
  );
}
