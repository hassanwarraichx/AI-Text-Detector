import { useEffect, useRef, useState } from 'react';

import TextInput from './components/TextInput.jsx';
import LoadingState from './components/LoadingState.jsx';
import HighlightedText from './components/HighlightedText.jsx';
import BreakdownPanel from './components/BreakdownPanel.jsx';
import ReadingGauge from './components/ReadingGauge.jsx';
import Disclaimer from './components/Disclaimer.jsx';
import { createDetectionJob, pollUntilDone, MAX_TEXT_LENGTH } from './lib/api.js';

const pct = (v) => `${(v * 100).toFixed(1)}%`;

const LABEL_BADGE = {
  low: 'border border-phosphor/30 bg-phosphor/10 text-phosphor',
  moderate: 'border border-amber/40 bg-amber/10 text-amber',
  high: 'border border-coral/40 bg-coral/10 text-coral',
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
    <div className="min-h-screen bg-ink text-paper">
      <main className="mx-auto flex max-w-3xl flex-col gap-6 px-4 py-10">
        <header>
          <p className="font-mono text-[11px] font-medium tracking-[0.24em] text-phosphor">
            ENSEMBLE SIGNAL ANALYSIS
          </p>
          <h1 className="mt-2 text-2xl font-bold tracking-tight text-paper">
            AI Text Detector
          </h1>
          <p className="mt-1 text-sm text-mist">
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
            className="rounded-md border border-coral/40 bg-coral/10 p-4"
            role="alert"
          >
            <p className="text-sm font-semibold text-coral">
              {jobId ? `Job ${jobId.slice(0, 8)}… failed` : 'Submission failed'}
            </p>
            <p className="mt-1 text-sm text-paper">{error}</p>
            {jobId && lastStatus === null && (
              <p className="mt-1 text-xs text-mist">
                If the backend is healthy, try again — it will start a fresh job.
              </p>
            )}
            <div className="mt-3 flex gap-2">
              <button
                type="button"
                onClick={handleSubmit}
                className="rounded-md bg-coral px-4 py-2 text-sm font-semibold text-ink transition hover:bg-coral/90"
              >
                Try again
              </button>
              <button
                type="button"
                onClick={reset}
                className="rounded-md border border-coral/40 px-4 py-2 text-sm font-semibold text-coral transition hover:bg-coral/10"
              >
                Start over
              </button>
            </div>
          </div>
        )}

        {phase === 'done' && result && (
          <section data-testid="results" className="flex flex-col gap-4">
            <div className="rounded-md border border-white/10 bg-panel p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <p className="font-mono text-[10px] font-medium tracking-[0.22em] text-mist">
                    CALIBRATED READING
                  </p>
                  <p className="mt-1 font-mono text-display font-semibold text-paper">
                    {pct(result.aggregate_ai_probability)}
                  </p>
                </div>
                <span
                  className={`rounded-full px-3 py-1 font-mono text-sm font-semibold ${
                    LABEL_BADGE[result.confidence_label] ??
                    'border border-white/10 bg-white/5 text-mist'
                  }`}
                >
                  {result.confidence_label} confidence
                </span>
              </div>

              <ReadingGauge value={result.aggregate_ai_probability} />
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
              className="w-fit rounded-md border border-white/10 px-4 py-2 text-sm font-semibold text-mist transition hover:bg-panel hover:text-paper"
            >
              Analyze another text
            </button>
          </section>
        )}
      </main>
    </div>
  );
}
