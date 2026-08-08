/**
 * Honest loading state: tells the user how long to expect, shows a live
 * elapsed counter, and warns when the first request is loading models.
 */
export default function LoadingState({ elapsedSeconds }) {
  const modelLoadHint = elapsedSeconds < 15;
  return (
    <div
      data-testid="loading-state"
      className="rounded-lg border border-blue-200 bg-blue-50 p-4"
      role="status"
    >
      <p className="flex items-center gap-2 text-sm font-semibold text-blue-900">
        <span className="inline-block h-3 w-3 animate-spin rounded-full border-2 border-blue-300 border-t-blue-900" />
        Analyzing…
      </p>
      <p className="mt-1 text-sm text-blue-800">
        This can take up to ~30 seconds for longer text — the DeBERTa
        classifier runs per chunk, and 3+ chunks each take several seconds.
      </p>
      {modelLoadHint && (
        <p className="mt-1 text-xs text-blue-700">
          On the very first request after a backend restart, the models also
          need to load (~10–15s), so expect the first job to be slower.
        </p>
      )}
      <p className="mt-2 font-mono text-sm text-blue-900">
        Elapsed: {Math.round(elapsedSeconds)}s
      </p>
    </div>
  );
}
