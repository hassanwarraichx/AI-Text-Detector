const SIGNAL_LABELS = {
  classifier: 'Classifier (DeBERTa)',
  statistical: 'Statistical (GPT-2 perplexity/burstiness)',
  linguistic: 'Linguistic (rules, no model)',
};

const pct = (v) => `${(v * 100).toFixed(1)}%`;

/**
 * Explainability panel: shows the selected/hovered segment's per-signal
 * breakdown. This is the "why does this segment look the way it does" view —
 * the three individual votes behind the weighted aggregate.
 */
export default function BreakdownPanel({ segment, index }) {
  return (
    <div
      data-testid="breakdown-panel"
      className="rounded-lg border border-blue-200 bg-blue-50 p-4"
    >
      {segment ? (
        <>
          <h3 className="text-sm font-semibold text-blue-900">
            Segment {index + 1} — {(segment.ai_probability * 100).toFixed(1)}% AI
          </h3>
          <ul className="mt-2 space-y-1 text-sm text-blue-900">
            {Object.entries(segment.signal_breakdown).map(([signal, value]) => (
              <li key={signal} className="flex items-center justify-between gap-4">
                <span>{SIGNAL_LABELS[signal] ?? signal}</span>
                <span className="font-mono font-semibold">{pct(value)}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-xs text-blue-700">
            Weighted aggregate: classifier 0.5 · statistical 0.3 · linguistic 0.2.
          </p>
        </>
      ) : (
        <p className="text-sm text-blue-800">
          Hover or click a highlighted segment to see its per-signal breakdown.
        </p>
      )}
    </div>
  );
}
