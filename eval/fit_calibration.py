"""Phase 5c: fit an isotonic-regression calibration mapping on the 300-run.

Reads eval/results/run_20260809_0641.jsonl (the Phase 5b calibration run:
raw ``predicted_probability`` per row + ``true_label``), fits
``sklearn.isotonic.IsotonicRegression`` (raw ensemble score -> P(AI),
``out_of_bounds="clip"``) on those 300 rows, and:

  - saves the fitted calibrator to eval/results/calibrator.pkl — a pickle of
    the sklearn object. Pickle is acceptable here because this artifact is
    INTERNAL to eval/ (re-producible from the committed JSON points on
    demand) and is never loaded by the app;
  - exports the isotonic regression's fitted threshold points (X_thresholds_,
    y_thresholds_) as eval/results/calibration_points.json AND copies them to
    backend/app/detection/calibration_points.json, the committed JSON lookup
    table that ``app.detection.calibration`` interpolates at runtime — no
    sklearn, no pickle, in production code;
  - prints the corrected curve at the calibration-table bin midpoints so it
    sits next to the broken Phase 5b table;
  - prints the observed (Phase 5b) table next to what the fitted mapping
    predicts at each bin's mean raw score, so the correction is visible;
  - reports the raw ensemble scores at which the CALIBRATED probability
    crosses 0.4 and 0.7 — "what raw score now means actually-40% AI" and
    "actually-70% AI" — the numbers the API's confidence bands are documented
    against (routes.py applies the calibrator and thresholds the CALIBRATED
    value at 0.4/0.7; the raw crossings are the inverted mapping for
    reference, since the isotonic transform is monotone and preserves order).

Usage:
    python fit_calibration.py                  # latest run_*.jsonl
    python fit_calibration.py --file run_20260809_0641.jsonl
"""

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

from eval_common import (
    RESULTS_DIR,
    calibration_table,
    latest_run_file,
    load_rows,
    resolve_run_file,
)

BACKEND_DETECTION_DIR = (
    Path(__file__).resolve().parent.parent / "backend" / "app" / "detection"
)

POSITIVE_LABEL = "ai"
PICKLE_PATH = RESULTS_DIR / "calibrator.pkl"
JSON_POINTS_PATH = RESULTS_DIR / "calibration_points.json"
APP_POINTS_PATH = BACKEND_DETECTION_DIR / "calibration_points.json"

# Confidence-label bands documented on DetectResponse.confidence_label.
LOW_HIGH_BOUNDARY = 0.4
HIGH_BOUNDARY = 0.7

# Bin midpoints of the 10 calibration-table bins (0.05, 0.15, ... 0.95); the
# 0.15..0.85 subset is the range the Phase 5b sample actually covered.
BIN_MIDPOINTS = np.linspace(0.05, 0.95, 10)


def fmt_pct(x):
    return "n/a" if x != x else f"{x:.1%}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", type=Path, default=None,
        help="Phase 5b results file (default: latest run_*.jsonl in eval/results)",
    )
    args = parser.parse_args()

    path = resolve_run_file(args.file) if args.file else latest_run_file()
    rows = load_rows(path)
    scored = [r for r in rows if r["predicted_probability"] is not None]
    if not scored:
        raise SystemExit("no scored (non-error) rows in the results file")

    y_true = np.array([1 if r["true_label"] == POSITIVE_LABEL else 0 for r in scored])
    y_score = np.array([r["predicted_probability"] for r in scored])

    iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
    iso.fit(y_score, y_true)
    xs = [float(x) for x in iso.X_thresholds_]
    ys = [float(y) for y in iso.y_thresholds_]

    # --- raw-score crossings of the calibrated 0.4 / 0.7 boundaries ---
    grid = np.linspace(0.0, 1.0, 10_001)
    cal_grid = iso.predict(grid)
    crossings = {}
    for boundary, name in (
        (LOW_HIGH_BOUNDARY, "0.4 (low/moderate)"),
        (HIGH_BOUNDARY, "0.7 (moderate/high)"),
    ):
        hits = np.where(cal_grid >= boundary)[0]
        crossings[name] = float(grid[hits[0]]) if len(hits) else None

    # --- export artifacts ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(PICKLE_PATH, "wb") as fh:
        pickle.dump(iso, fh)
    print(f"saved fitted calibrator -> {PICKLE_PATH}  (pickle, eval-internal only)")

    payload = {
        "meta": {
            "method": "sklearn.isotonic.IsotonicRegression",
            "out_of_bounds": "clip",
            "increasing": True,
            "fit_source": path.name,
            "fit_n": len(scored),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "note": "fitted points (x=raw ensemble score, y=calibrated P(AI)); "
                    "linear-interpolated with endpoint clipping by "
                    "app.detection.calibration.calibrate",
        },
        "points": [{"x": x, "y": y} for x, y in zip(xs, ys)],
    }
    for out_path in (JSON_POINTS_PATH, APP_POINTS_PATH):
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"exported calibration points ({len(xs)} fitted points) -> {out_path}")

    rule = "=" * 78
    print(rule)
    print(f"PHASE 5C CALIBRATION FIT — {path.name} ({len(scored)} rows)")
    print(rule)
    print("IsotonicRegression(out_of_bounds='clip', increasing=True)")
    print(f"  fit_n={len(scored)}  points={len(xs)}  "
          f"min_raw={xs[0]:.4f}->{ys[0]:.4f}  max_raw={xs[-1]:.4f}->{ys[-1]:.4f}")

    print()
    print("--- Corrected curve at the 10 bin midpoints (raw -> calibrated) ---")
    for mid in BIN_MIDPOINTS:
        cal = float(iso.predict(np.array([mid]))[0])
        tag = "   <-- the 0.15..0.85 range the Phase 5b sample covered"
        if float(mid) in (0.15, 0.85):
            tag = "   <-- user-flagged range"
        print(f"  raw {mid:.2f} -> calibrated {cal:.4f}{tag}")

    print()
    print("--- Before/after on the SAME 300 rows (fit data) ---")
    print(f"  {'bin':<11} {'n':>5}  {'mean_raw':>9}  {'obs AI(5b)':>10}  "
          f"{'fitted':>8}  {'|resid|':>7}")
    resid_sum = resid_n = 0.0
    for b in calibration_table(y_true, y_score):
        if b["count"]:
            fitted = float(iso.predict(np.array([b["mean_pred"]]))[0])
            resid = abs(b["frac_true"] - fitted)
            resid_sum += resid * b["count"]
            resid_n += b["count"]
            print(f"  {b['bin']:<11} {b['count']:>5}  {b['mean_pred']:>9.4f}  "
                  f"{fmt_pct(b['frac_true']):>10}  {fitted:>8.4f}  {resid:>7.3f}")
        else:
            print(f"  {b['bin']:<11} {0:>5}  {'-':>9}  {'-':>10}  {'-':>8}  {'-':>7}")
    print(f"  mean |resid| over rows: {resid_sum/resid_n:.4f}")

    print()
    print("--- Raw-score thresholds corresponding to calibrated 0.4 / 0.7 ---")
    print("  (the calibrator maps raw -> calibrated; routes.py thresholds the")
    print("   CALIBRATED value at 0.4/0.7. These are the inverted raw values,")
    print("   i.e. 'a raw score of X means the text is actually ~40% likely AI'.)")
    for name, raw in crossings.items():
        if raw is None:
            print(f"  calibrated {name}: never reached (clipped below boundary)")
        else:
            print(
                f"  calibrated {name} <=> raw {raw:.4f}  "
                f"(checked via {len(grid):,}-point grid)"
            )
    print()
    print("Raw confidence_label mapping for reference (if one wanted to label")
    print("from the raw score instead):")
    raw_lo, raw_hi = crossings["0.4 (low/moderate)"], crossings["0.7 (moderate/high)"]
    if raw_lo is not None and raw_hi is not None:
        print(f"  low: raw < {raw_lo:.4f}    moderate: {raw_lo:.4f} <= raw <= "
              f"{raw_hi:.4f}    high: raw > {raw_hi:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
