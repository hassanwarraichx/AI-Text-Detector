"""Phase 5c: calibrated P(AI) mapping for the ensemble's raw score.

The ensemble's aggregate (a weighted average of three normalized signals) is
not a probability: the Phase 5b evaluation measured it to over-predict AI
below ~0.5 and under-predict above ~0.5 (e.g. a raw 0.25 score turned out to
be ~2% AI, a raw 0.67 score ~100% AI). ``eval/fit_calibration.py`` fit an
isotonic-regression mapping (raw score -> calibrated P(AI)) on a stratified
300-example calibration batch and validated it on a fresh 200-example batch;
see README.md for the measured before/after calibration tables.

That mapping is exported as a small JSON lookup table of the isotonic
regression's fitted threshold points, committed at ``calibration_points.json``
next to this module, and interpolated here. No scikit-learn and no pickle in
production code — the runtime only needs a monotone lookup.

The transform is monotone, so it preserves score ordering and therefore
cannot change rank-based metrics (ROC-AUC is identical before/after); it only
re-calibrates the probability scale so that "0.6" means ~60% likely AI.
"""

import json
from bisect import bisect_left
from pathlib import Path

_POINTS_PATH = Path(__file__).resolve().with_name("calibration_points.json")


def _load_points() -> tuple[list[float], list[float]]:
    if not _POINTS_PATH.exists():
        raise FileNotFoundError(
            f"calibration points missing at {_POINTS_PATH}. Re-run "
            "eval/fit_calibration.py to regenerate them."
        )
    with open(_POINTS_PATH, encoding="utf-8") as fh:
        data = json.load(fh)
    points = data["points"]
    return [float(p["x"]) for p in points], [float(p["y"]) for p in points]


_XS, _YS = _load_points()


def calibrate(raw_score: float) -> float:
    """Map a raw ensemble score to a calibrated P(AI) in [0, 1].

    Linear interpolation over the fitted isotonic points with scores outside
    the fitted range clipped to the nearest endpoint value — equivalent to
    sklearn's ``IsotonicRegression(out_of_bounds="clip")``. ``_XS`` is
    strictly increasing, so ``bisect_left`` gives the correct bracket.
    """
    if raw_score <= _XS[0]:
        return _YS[0]
    if raw_score >= _XS[-1]:
        return _YS[-1]
    idx = bisect_left(_XS, raw_score)
    x0, x1 = _XS[idx - 1], _XS[idx]
    y0, y1 = _YS[idx - 1], _YS[idx]
    if x1 == x0:  # defensive; threshold points are unique in practice
        return y1
    t = (raw_score - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)
