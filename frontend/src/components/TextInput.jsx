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
        className="w-full rounded-lg border border-gray-300 bg-white p-3 text-sm leading-relaxed text-gray-900 focus:border-blue-500 focus:outline-none focus:ring-2 focus:ring-blue-200"
      />
      <div className="flex items-center justify-between gap-4">
        <span
          data-testid="char-counter"
          className={
            overLimit
              ? 'text-sm font-semibold text-red-600'
              : 'text-sm text-gray-500'
          }
        >
          {value.length.toLocaleString()} / {MAX_TEXT_LENGTH.toLocaleString()}{' '}
          characters
        </span>
        <button
          type="button"
          onClick={onSubmit}
          disabled={cannotSubmit}
          className="rounded-lg bg-blue-600 px-5 py-2 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-gray-300 disabled:text-gray-500"
        >
          {overLimit
            ? 'Over the character limit'
            : empty
              ? 'Enter some text'
              : 'Analyze'}
        </button>
      </div>
      {overLimit && (
        <p className="text-sm text-red-600" role="alert">
          This text is {value.length - MAX_TEXT_LENGTH} characters over the{' '}
          {MAX_TEXT_LENGTH.toLocaleString()} limit. Trim it and try again.
        </p>
      )}
    </div>
  );
}
