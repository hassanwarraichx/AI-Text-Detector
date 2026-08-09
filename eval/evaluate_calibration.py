"""Phase 5c: validate the fitted calibration on held-out validation data.

Reads the fresh validation run (eval/results/validation_run_*.jsonl — scored
from eval/dataset/validation.jsonl, rows the calibrator never saw during
fitting), applies the fitted calibrator to each raw ``predicted_probability``
using the SAME runtime function the app ships
(``app.detection.calibration.calibrate``), and prints:

  - the RAW-score calibration table and the CALIBRATED table sequentially on
    this fresh data, so the before/after improvement is directly visible on
    rows the fit never saw — the honest test of whether calibration
    generalizes or just memorized the 300 calibration rows;
  - the row-weighted mean-absolute calibration error on the fit data vs on
    the fresh validation data, with a direct overfitting verdict;
  - precision / recall / F1 / accuracy / FPR / FNR on the validation rows at
    the calibrated thresholds (0.4, 0.5, 0.7) plus the raw 0.5 reference;
  - ROC-AUC (≈ identical before and after: the isotonic map is monotone;
    plateau ties from score-collapse can shift it slightly).

Usage:
    python evaluate_calibration.py                        # latest validation_run_*.jsonl
    python evaluate_calibration.py --file validation_run_....jsonl
    python evaluate_calibration.py --fit-file run_....jsonl   # fit ECE baseline
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from eval_common import (
    RESULTS_DIR,
    calibration_table,
    load_rows,
    resolve_run_file,
)
from app.detection.calibration import calibrate

POSITIVE_LABEL = "ai"

# Decision thresholds to evaluate. The API's confidence bands live at
# calibrated 0.4 (low/moderate) and 0.7 (moderate/high); 0.5 is the natural
# binary decision midpoint between them.
THRESHOLDS = [0.4, 0.5, 0.7]


def fmt_pct(x):
    return "n/a" if x != x else f"{x:.1%}"


def latest_validation_run() -> Path:
    runs = sorted(RESULTS_DIR.glob("validation_run_*.jsonl"))
    if not runs:
        raise SystemExit(f"no validation_run_*.jsonl files in {RESULTS_DIR}")
    return runs[-1]


def mean_abs_cal_error(y_true, y_score) -> float:
    """Row-weighted mean |observed AI rate - mean predicted| across bins."""
    table = calibration_table(y_true, y_score)
    total = sum(b["count"] for b in table)
    if not total:
        return float("nan")
    return (
        sum(abs(b["frac_true"] - b["mean_pred"]) * b["count"]
            for b in table if b["count"])
        / total
    )


def threshold_metrics(y_true, y_score, threshold):
    y_pred = (y_score >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    fnr = fn / (fn + tp) if (fn + tp) else float("nan")
    acc = (tp + tn) / len(y_true) if y_true.size else float("nan")
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
        "fpr": fpr,
        "fnr": fnr,
        "confusion": (tn, fp, fn, tp),
    }


def print_table(y_true, y_score):
    print(f"  {'bin':<11} {'n':>5}  {'mean_pred':>9}  {'actual AI':>9}  {'gap':>7}")
    for b in calibration_table(y_true, y_score):
        if b["count"]:
            gap = b["mean_pred"] - b["frac_true"]
            print(
                f"  {b['bin']:<11} {b['count']:>5}  "
                f"{b['mean_pred']:>9.4f}  {fmt_pct(b['frac_true']):>9}  {gap:>+7.3f}"
            )
        else:
            print(f"  {b['bin']:<11} {0:>5}  {'-':>9}  {'-':>9}  {'-':>7}")
    print(f"  mean |resid| (row-weighted): {mean_abs_cal_error(y_true, y_score):.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", type=Path, default=None,
        help="validation results file (default: latest validation_run_*.jsonl)",
    )
    parser.add_argument(
        "--fit-file", type=Path, default=None,
        help="Phase 5b results file for the fit-data ECE baseline "
             "(default: latest run_*.jsonl)",
    )
    args = parser.parse_args()

    vpath = resolve_run_file(args.file) if args.file else latest_validation_run()
    val_rows = load_rows(vpath)
    scored = [r for r in val_rows if r["predicted_probability"] is not None]
    n_error = len(val_rows) - len(scored)
    if not scored:
        raise SystemExit("no scored (non-error) rows in the validation file")

    y_true = np.array([1 if r["true_label"] == POSITIVE_LABEL else 0 for r in scored])
    raw = np.array([r["predicted_probability"] for r in scored])
    cal = np.array([calibrate(float(s)) for s in raw])

    rule = "=" * 78
    print(rule)
    print(f"PHASE 5C CALIBRATION VALIDATION — {vpath.name}")
    print(rule)
    print(f"rows total: {len(val_rows)}  (scored: {len(scored)}, scoring errors: {n_error})")
    print("calibrator: app.detection.calibration.calibrate (fitted on the 300-row")
    print("            Phase 5b run; this validation sample was never seen by the fit)")
    print()

    # --- fit-data ECE baseline (overfitting check) ---
    # NB: the calibrator's ECE on the fit data is ~0 by construction — an
    # isotonic regression interpolates the training scores exactly. So "fit
    # ECE vs validation ECE" is not a meaningful overfitting ratio here. The
    # honest checks are: (a) absolute validation error, (b) how much error the
    # calibration removed on validation (calibrated ECE vs uncalibrated ECE).
    fit_path = (
        resolve_run_file(args.fit_file)
        if args.fit_file
        else max(
            (p for p in RESULTS_DIR.glob("run_*.jsonl")
             if p.name.startswith("run_") and "validation" not in p.name),
            default=None,
        )
    )
    val_ece_raw = mean_abs_cal_error(y_true, raw)
    val_ece_cal = mean_abs_cal_error(y_true, cal)
    print(f"uncalibrated mean-abs-cal-error on validation: {val_ece_raw:.4f}")
    print(f"calibrated   mean-abs-cal-error on validation: {val_ece_cal:.4f}")
    improvement = val_ece_raw / val_ece_cal if val_ece_cal else float("inf")
    print(f"calibration removed a factor {improvement:.1f}x of the error "
          f"({val_ece_raw:.4f} -> {val_ece_cal:.4f})")
    if fit_path is not None and fit_path.exists():
        fit_rows = [r for r in load_rows(fit_path)
                    if r["predicted_probability"] is not None]
        fit_true = np.array(
            [1 if r["true_label"] == POSITIVE_LABEL else 0 for r in fit_rows]
        )
        fit_raw = np.array([r["predicted_probability"] for r in fit_rows])
        fit_cal = np.array([calibrate(float(s)) for s in fit_raw])
        print(
            f"(fit data, {len(fit_rows)} rows: uncalibrated ECE "
            f"{mean_abs_cal_error(fit_true, fit_raw):.4f} -> calibrated ECE "
            f"{mean_abs_cal_error(fit_true, fit_cal):.4f}; the latter is ~0 "
            "because isotonic interpolation fits the training scores exactly)"
        )
    if val_ece_cal < 0.10 and val_ece_cal < 0.5 * val_ece_raw:
        verdict = "OK — validation calibration error is small and well below uncalibrated"
    else:
        verdict = "WARNING — validation calibration error is high / not much better than raw"
    print(f"validation calibration verdict: {verdict}")
    print()

    print(f"--- RAW (uncalibrated) calibration table on validation ---")
    print_table(y_true, raw)
    print()
    print(f"--- CALIBRATED calibration table on validation ---")
    print_table(y_true, cal)
    print()

    # --- thresholded metrics ---
    print("--- Thresholded classification metrics on validation ---")
    print(f"  {'threshold':<12} {'on':<11} {'P':>7} {'R':>7} {'F1':>7} "
          f"{'acc':>7} {'FPR':>6} {'FNR':>6}  confusion")
    for thr in THRESHOLDS:
        m = threshold_metrics(y_true, cal, thr)
        tn, fp, fn, tp = m["confusion"]
        print(
            f"  {thr:<12} {'calibrated':<11} {m['precision']:>7.4f} "
            f"{m['recall']:>7.4f} {m['f1']:>7.4f} {m['accuracy']:>7.4f} "
            f"{fmt_pct(m['fpr']):>6} {fmt_pct(m['fnr']):>6}  TN={tn} FP={fp} / FN={fn} TP={tp}"
        )
    m = threshold_metrics(y_true, raw, 0.5)
    tn, fp, fn, tp = m["confusion"]
    print(
        f"  {0.5:<12} {'raw (ref)':<11} {m['precision']:>7.4f} "
        f"{m['recall']:>7.4f} {m['f1']:>7.4f} {m['accuracy']:>7.4f} "
        f"{fmt_pct(m['fpr']):>6} {fmt_pct(m['fnr']):>6}  TN={tn} FP={fp} / FN={fn} TP={tp}"
    )

    auc_raw = roc_auc_score(y_true, raw)
    auc_cal = roc_auc_score(y_true, cal)
    print()
    print("--- ROC-AUC ---")
    print(f"  raw:        {auc_raw:.4f}")
    print(f"  calibrated: {auc_cal:.4f}")
    print("  (isotonic is monotone so AUC should be ~identical; plateau ties —")
    print("   many raw scores mapping to the same calibrated value — can shift")
    print("   it slightly, as here.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
