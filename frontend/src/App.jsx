import { useEffect, useRef, useState } from 'react';

import TextInput from './components/TextInput.jsx';
import LoadingState from './components/LoadingState.jsx';
import HighlightedText from './components/HighlightedText.jsx';
import BreakdownPanel from './components/BreakdownPanel.jsx';
import Disclaimer from './components/Disclaimer.jsx';
import { createDetectionJob, pollUntilDone, MAX_TEXT_LENGTH } from './lib/api.js';

const pct = (v) => `${(v * 100).toFixed(1)}%`;

const LABEL_BADGE = {
  low: 'bg-green-100 text-green-800',
  moderate: 'bg-amber-100 text-amber-800',
  high: 'bg-red-100 text-red-800',
};

export default function App({
  pollIntervalMs = 2000,
  pollTimeoutMs = 90_000,
}) {
  const [text, setText] = useState('');
  const [phase, setPhase] = useState('idle'); // idle|submitting|polling|done|error
  const [result, setResult] = useState(null);
  const [jobId, setJobId] = useState(null);
  const [error, setError] = useState(null);
  const [lastStatus, setLastStatus] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const [hoveredIndex, setHoveredIndex] = useState(null);
  const [pinnedIndex, setPinnedIndex] = useState(null);
  const activeIndex = pinnedIndex ?? hoveredIndex;

  const cancelRef = useRef(null);
  const timerRef = useRef(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      cancelRef.current?.();
      clearInterval(timerRef.current);
    };
  }, []);

  async function pollJob(id) {
    cancelRef.current?.();
    setPhase('polling');
    setLastStatus(null);
    setElapsed(0);
    const started = Date.now();
    timerRef.current = setInterval(
      () => setElapsed((Date.now() - started) / 1000),
      1000,
    );
    const { promise, cancel } = pollUntilDone(id, {
      intervalMs: pollIntervalMs,
      timeoutMs: pollTimeoutMs,
      onUpdate: (status) => setLastStatus(status.status),
    });
    cancelRef.current = cancel;
    try {
      const final = await promise;
      clearInterval(timerRef.current);
      if (!mountedRef.current) return;
      if (final.status === 'completed') {
        setResult(final.result);
        setPhase('done');
      } else {
        setPhase('error');
        setError(
          final.error || 'The job failed without an error message. Check the server logs.',
        );
      }
    } catch (err) {
      clearInterval(timerRef.current);
      if (!mountedRef.current) return;
      setPhase('error');
      setError(err.message);
    }
  }

  async function handleSubmit() {
    if (!text.trim() || text.length > MAX_TEXT_LENGTH) return;
    setResult(null);
    setError(null);
    setHoveredIndex(null);
    setPinnedIndex(null);
    setPhase('submitting');
    let job;
    try {
      job = await createDetectionJob(text);
    } catch (err) {
      setPhase('error');
      setError(err.message);
      return;
    }
    setJobId(job.job_id);
    await pollJob(job.job_id);
  }

  function reset() {
    cancelRef.current?.();
    clearInterval(timerRef.current);
    setPhase('idle');
    setResult(null);
    setJobId(null);
    setError(null);
    setLastStatus(null);
    setElapsed(0);
    setHoveredIndex(null);
    setPinnedIndex(null);
  }

  const busy = phase === 'submitting' || phase === 'polling';

  return (
    <div className="min-h-screen bg-gray-50 text-gray-900">
      <main className="mx-auto flex max-w-3xl flex-col gap-6 px-4 py-10">
        <header>
          <h1 className="text-2xl font-bold text-gray-900">AI Text Detector</h1>
          <p className="mt-1 text-sm text-gray-600">
            Submits to a background job, then polls until the ensemble finishes.
          </p>
        </header>

        <section aria-label="Input" className="flex flex-col gap-2">
          <TextInput
            value={text}
            onChange={setText}
            onSubmit={handleSubmit}
            disabled={busy}
          />
        </section>

        {busy && <LoadingState elapsedSeconds={elapsed} />}

        {error && (
          <div
            data-testid="error-banner"
            className="rounded-lg border border-red-300 bg-red-50 p-4"
            role="alert"
          >
            <p className="text-sm font-semibold text-red-800">
              {jobId ? `Job ${jobId.slice(0, 8)}… failed` : 'Submission failed'}
            </p>
            <p className="mt-1 text-sm text-red-800">{error}</p>
            {jobId && lastStatus === null && (
              <p className="mt-1 text-xs text-red-700">
                If the backend is healthy, try again — it will start a fresh job.
              </p>
            )}
            <div className="mt-3 flex gap-2">
              <button
                type="button"
                onClick={handleSubmit}
                className="rounded-lg bg-red-700 px-4 py-2 text-sm font-semibold text-white hover:bg-red-800"
              >
                Try again
              </button>
              <button
                type="button"
                onClick={reset}
                className="rounded-lg border border-red-300 px-4 py-2 text-sm font-semibold text-red-800 hover:bg-red-100"
              >
                Start over
              </button>
            </div>
          </div>
        )}

        {phase === 'done' && result && (
          <section data-testid="results" className="flex flex-col gap-4">
            <div className="flex items-center gap-3">
              <span className="text-3xl font-bold">
                {pct(result.aggregate_ai_probability)}
              </span>
              <span
                className={`rounded-full px-3 py-1 text-sm font-semibold ${
                  LABEL_BADGE[result.confidence_label] ?? 'bg-gray-100 text-gray-700'
                }`}
              >
                {result.confidence_label} confidence
              </span>
            </div>

            <div className="flex items-center gap-3 text-xs text-gray-600">
              <span
                className="h-3 w-3 rounded-full"
                style={{ backgroundColor: 'rgba(34, 197, 94, 0.55)' }}
              />
              <span>human</span>
              <span className="flex-1">
                {/* gradient bar matching probColor stops */}
                <span
                  className="block h-1.5 rounded-full"
                  style={{
                    backgroundImage:
                      'linear-gradient(to right, rgb(34,197,94), rgb(245,158,11), rgb(239,68,68))',
                  }}
                />
              </span>
              <span>AI</span>
            </div>

            <HighlightedText
              result={result}
              activeIndex={activeIndex}
              onHover={setHoveredIndex}
              onPinned={setPinnedIndex}
            />

            <BreakdownPanel
              segment={
                activeIndex === null ? null : result.segments[activeIndex] ?? null
              }
              index={activeIndex ?? -1}
            />

            <Disclaimer />

            <button
              type="button"
              onClick={reset}
              className="w-fit rounded-lg border border-gray-300 px-4 py-2 text-sm font-semibold text-gray-700 hover:bg-gray-100"
            >
              Analyze another text
            </button>
          </section>
        )}
      </main>
    </div>
  );
}
