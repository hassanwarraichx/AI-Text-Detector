import { highlightStyle, signalColor } from '../lib/highlight.js';

/**
 * Render the analyzed text with each segment highlighted by its
 * ai_probability.
 *
 * The backend's start/end indices point into the CLEANED text, which is
 * exactly the contiguous concatenation of the returned segment texts
 * (verified in Phase 2: segments tile the cleaned text with no gaps). So we
 * rebuild that full text and slice it at [start_index, end_index) — the same
 * slicing the backend itself does — to place each highlight. The slice is
 * guaranteed to equal segment.text.
 *
 * Marking (visual only): each segment keeps the pinned backgroundColor wash
 * (highlight.test.js asserts it) and gains a thin underline — the precise
 * "marked signal" — whose color runs phosphor->amber->coral and whose
 * thickness scales with ai_probability. The draw-in animation lives in
 * index.css and is disabled under prefers-reduced-motion.
 *
 * Hover shows a segment's breakdown; clicking pins it (so it stays visible
 * when the mouse leaves). The active index shown is `pinned ?? hovered`.
 * Segments are also keyboard-activatable (Tab to focus, Enter/Space to pin)
 * so the interaction is not mouse-only.
 */
export default function HighlightedText({ result, activeIndex, onHover, onPinned }) {
  const { segments } = result;
  const fullText = segments.map((s) => s.text).join('');

  return (
    <div
      data-testid="highlighted-text"
      className="rounded-md border border-white/10 bg-panel p-4 text-sm leading-relaxed text-paper"
    >
      {segments.map((segment, i) => {
        const slice = fullText.slice(segment.start_index, segment.end_index);
        const isActive = i === activeIndex;
        const markWidth = (1 + 2 * segment.ai_probability).toFixed(2);
        return (
          <span
            key={segment.start_index}
            data-testid="segment"
            data-index={i}
            data-ai-probability={segment.ai_probability.toFixed(4)}
            tabIndex={0}
            role="button"
            aria-label={`Segment ${i + 1}: ${(segment.ai_probability * 100).toFixed(
              1,
            )}% AI — click for signal breakdown`}
            onMouseEnter={() => onHover(i)}
            onMouseLeave={() => onHover(null)}
            onClick={() => onPinned(i)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onPinned(i);
              }
            }}
            className={`cursor-help rounded-[2px] transition ${
              isActive ? 'ring-1 ring-phosphor/80' : ''
            }`}
            style={{
              backgroundColor: highlightStyle(segment.ai_probability).backgroundColor,
              ['--mark-color']: signalColor(segment.ai_probability),
              ['--mark-width']: `${markWidth}px`,
            }}
            title={`Segment ${i + 1}: ${(segment.ai_probability * 100).toFixed(
              1,
            )}% AI — click for signal breakdown`}
          >
            {slice}
          </span>
        );
      })}
    </div>
  );
}
