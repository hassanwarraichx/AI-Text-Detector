import { highlightStyle } from '../lib/highlight.js';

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
 * Hover shows a segment's breakdown; clicking pins it (so it stays visible
 * when the mouse leaves). The active index shown is `pinned ?? hovered`.
 */
export default function HighlightedText({ result, activeIndex, onHover, onPinned }) {
  const { segments } = result;
  const fullText = segments.map((s) => s.text).join('');

  return (
    <div
      data-testid="highlighted-text"
      className="rounded-lg border border-gray-200 bg-white p-4 text-sm leading-relaxed text-gray-900"
    >
      {segments.map((segment, i) => {
        const slice = fullText.slice(segment.start_index, segment.end_index);
        const isActive = i === activeIndex;
        return (
          <span
            key={segment.start_index}
            data-testid="segment"
            data-index={i}
            data-ai-probability={segment.ai_probability.toFixed(4)}
            onMouseEnter={() => onHover(i)}
            onMouseLeave={() => onHover(null)}
            onClick={() => onPinned(i)}
            className={`cursor-help transition ${
              isActive ? 'ring-2 ring-blue-500 rounded-sm' : ''
            }`}
            style={highlightStyle(segment.ai_probability)}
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
