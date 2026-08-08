// Segment highlighting: map a segment's ai_probability (0 = human, 1 = AI)
// to a background color whose HUE and INTENSITY both encode the score.

// Color stops for the hue: green (confident human) -> amber (uncertain) ->
// red (confident AI). ai_probability is interpolated piecewise across these.
const STOPS = [
  { p: 0.0, rgb: [34, 197, 94] }, // green-500
  { p: 0.5, rgb: [245, 158, 11] }, // amber-500
  { p: 1.0, rgb: [239, 68, 68] }, // red-500
];

/** RGB [r,g,b] for a probability via piecewise-linear interpolation. */
export function probColor(prob) {
  const clamped = Math.max(0, Math.min(1, prob));
  for (let i = 0; i < STOPS.length - 1; i += 1) {
    const [a, b] = [STOPS[i], STOPS[i + 1]];
    if (clamped <= b.p) {
      const t = (clamped - a.p) / (b.p - a.p || 1);
      return [
        Math.round(a.rgb[0] + (b.rgb[0] - a.rgb[0]) * t),
        Math.round(a.rgb[1] + (b.rgb[1] - a.rgb[1]) * t),
        Math.round(a.rgb[2] + (b.rgb[2] - a.rgb[2]) * t),
      ];
    }
  }
  return STOPS[STOPS.length - 1].rgb;
}

/**
 * Background alpha also scales with the score (faint at 0, strong at 1), so
 * the overall visual weight tracks how "extreme" the model's reading is.
 */
export function probAlpha(prob) {
  return 0.1 + 0.4 * Math.max(0, Math.min(1, prob));
}

/** CSS background style for a segment span. */
export function highlightStyle(prob) {
  const [r, g, b] = probColor(prob);
  return { backgroundColor: `rgba(${r}, ${g}, ${b}, ${probAlpha(prob).toFixed(3)})` };
}
