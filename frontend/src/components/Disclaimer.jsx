/**
 * Persistent, non-dismissible framing note shown next to results.
 * Pulls from the project's own honest positioning: the ensemble weights are
 * REASONABLE-GUESS PLACEHOLDERs pending Phase 5 calibration, and the
 * confidence thresholds are a documented decision, not validated science.
 */
export default function Disclaimer() {
  return (
    <aside
      data-testid="disclaimer"
      className="rounded-lg border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900"
    >
      <p className="font-semibold">Probabilistic estimate — not a verdict.</p>
      <p className="mt-1">
        Scores reflect a weighted blend of a DeBERTa classifier, GPT-2
        perplexity/burstiness, and text-statistics heuristics. The ensemble
        weights and the confidence thresholds (low &lt; 0.4, moderate 0.4–0.7,
        high &gt; 0.7) are provisional pending calibration, and the classifier
        has a known false-positive risk on casual human writing. Treat a
        high-confidence reading as a reason to investigate, not proof.
      </p>
    </aside>
  );
}
