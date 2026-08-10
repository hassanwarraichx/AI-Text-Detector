import { MAX_TEXT_LENGTH } from '../lib/api.js';

/**
 * Textarea with a live counter against the backend's real 50,000-char limit.
 * Submit is disabled past the limit and for empty/whitespace-only input —
 * mirroring DetectRequest's validation (Phase 2) rather than trusting users
 * to stay under it.
 */
export default function TextInput({ value, onChange, onSubmit, disabled }) {
  const overLimit = value.length > MAX_TEXT_LENGTH;
  const empty = !value.trim();
  const cannotSubmit = disabled || overLimit || empty;

  return (
    <div className="flex flex-col gap-2">
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        rows={10}
        placeholder="Paste or type the text you want to analyze…"
        aria-label="Text to analyze"
        aria-invalid={overLimit}
        className="w-full rounded-md border border-white/10 bg-panel p-3 text-sm leading-relaxed text-paper placeholder:text-mist/50 focus:border-phosphor/60 focus:outline-none focus:ring-2 focus:ring-phosphor/25"
      />
      <div className="flex items-center justify-between gap-4">
        <span
          data-testid="char-counter"
          className={
            overLimit
              ? 'font-mono text-sm font-semibold text-coral'
              : 'font-mono text-sm text-mist/70'
          }
        >
          {value.length.toLocaleString()} / {MAX_TEXT_LENGTH.toLocaleString()}{' '}
          characters
        </span>
        <button
          type="button"
          onClick={onSubmit}
          disabled={cannotSubmit}
          className="rounded-md bg-phosphor px-5 py-2 text-sm font-semibold text-ink transition hover:bg-phosphor/90 disabled:cursor-not-allowed disabled:bg-panel disabled:text-mist/40"
        >
          {overLimit
            ? 'Over the character limit'
            : empty
              ? 'Enter some text'
              : 'Analyze'}
        </button>
      </div>
      {overLimit && (
        <p className="text-sm text-coral" role="alert">
          This text is {value.length - MAX_TEXT_LENGTH} characters over the{' '}
          {MAX_TEXT_LENGTH.toLocaleString()} limit. Trim it and try again.
        </p>
      )}
    </div>
  );
}
