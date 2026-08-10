/**
 * Honest loading state: tells the user how long to expect, shows a live
 * elapsed counter, and warns when the first request is loading models.
 */
export default function LoadingState({ elapsedSeconds }) {
  const modelLoadHint = elapsedSeconds < 15;
  return (
    <div
      data-testid="loading-state"
      className="rounded-md border border-white/10 bg-panel p-4"
      role="status"
    >
      <p className="flex items-center gap-2 text-sm font-semibold text-paper">
        <span className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-phosphor/25 border-t-phosphor" />
        Analyzing…
      </p>
      <p className="mt-1 text-sm text-mist">
        This can take up to ~30 seconds for longer text — the DeBERTa
        classifier runs per chunk, and 3+ chunks each take several seconds.
      </p>
      {modelLoadHint && (
        <p className="mt-1 text-xs text-mist/70">
          On the very first request after a backend restart, the models also
          need to load (~10–15s), so expect the first job to be slower.
        </p>
      )}
      <p className="mt-2 font-mono text-sm text-phosphor">
        Elapsed: {Math.round(elapsedSeconds)}s
      </p>
    </div>
  );
}
