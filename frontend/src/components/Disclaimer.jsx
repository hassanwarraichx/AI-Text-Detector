/**
 * Persistent, non-dismissible framing note shown next to results.
 * Pulls from the project's own honest positioning: the confidence thresholds
 * are now CALIBRATED (Phase 5c — isotonic regression fit on 300 real labeled
 * examples, validated on 200 held-out), though the raw signal weights
 * (classifier 0.5 / statistical 0.3 / linguistic 0.2) remain reasonable-guess
 * constants. The classifier keeps a documented false-positive risk on some
 * human writing styles.
 */
export default function Disclaimer() {
  return (
    <aside
      data-testid="disclaimer"
      className="rounded-md border border-amber/30 border-l-2 border-l-amber bg-amber/10 p-4 text-sm text-paper"
    >
      <p className="font-mono text-xs font-semibold tracking-[0.08em] text-amber">
        Probabilistic estimate — not a verdict.
      </p>
      <p className="mt-2 text-mist">
        Scores reflect a weighted blend of a DeBERTa classifier, GPT-2
        perplexity/burstiness, and text-statistics heuristics. The confidence
        thresholds (low &lt; 0.4, moderate 0.4–0.7, high &gt; 0.7) are now
        calibrated — an isotonic regression fit against real labeled examples
        and checked on held-out data (300 fitted, 200 validated): a solid
        first calibration, not yet the full dataset. The classifier still
        carries a false-positive risk on certain human writing — casual-smooth
        prose and formal/archaic historical prose. Treat a high-confidence
        reading as a reason to investigate, not proof.
      </p>
    </aside>
  );
}
