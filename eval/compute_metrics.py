"""Phase 5b: compute real classification metrics from a run_evaluation.py run.

Reads a results file (eval/results/run_*.jsonl) and prints:
  - Precision / Recall / F1 at a decision threshold (default 0.5, the
    effective boundary implied by confidence_label's "moderate" label
    pending real Phase 5c calibration)
  - ROC-AUC (threshold-independent ranking quality)
  - FPR and FNR at the threshold
  - a calibration table: 10 probability bins, each showing the ACTUAL
    fraction of AI rows vs the mean predicted probability — the real test
    of whether "70% confident" means ~70% likely to actually be AI
  - a breakdown of false positives and false negatives by domain and by
    source_model, so the failure modes are visible, not just aggregate

Positive class is "ai" (predicted_probability is P(text is AI)). Rows with
a scoring error (predicted_probability is null) are counted but excluded
from the metric calculations.

Usage:
    python compute_metrics.py                       # latest run_*.jsonl
    python compute_metrics.py --file run_20260101_1200.jsonl
    python compute_metrics.py --threshold 0.5
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
)

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

POSITIVE_LABEL = "ai"
DEFAULT_THRESHOLD = 0.5


def latest_run_file() -> Path:
    runs = sorted(RESULTS_DIR.glob("run_*.jsonl"))
    if not runs:
        raise SystemExit(f"no run_*.jsonl files in {RESULTS_DIR}")
    return runs[-1]


def resolve_run_file(name: Path) -> Path:
    """Resolve --file against eval/results/ (accept bare filenames)."""
    if name.is_absolute() or name.exists():
        return name
    return RESULTS_DIR / name


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def calibration_table(y_true, y_score):
    """Bin predicted probabilities 0-0.1 ... 0.9-1.0.

    Returns list of dicts: bin range label, count, mean predicted, fraction
    of rows that are actually AI (the calibration target).
    """
    edges = np.linspace(0.0, 1.0, 11)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = y_score >= lo
        else:
            mask = (y_score >= lo) & (y_score < hi)
        n = int(mask.sum())
        if n:
            mean_pred = float(np.mean(y_score[mask]))
            frac_true = float(np.mean(y_true[mask]))
        else:
            mean_pred = frac_true = float("nan")
        rows.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f})" if hi < 1.0 else f"[{lo:.1f},{hi:.1f}]",
                "count": n,
                "mean_pred": mean_pred,
                "frac_true": frac_true,
            }
        )
    return rows


def error_breakdown(rows, threshold):
    """Count FPs and FNs grouped by domain and by source_model."""
    by_domain = {}
    by_model = {}
    for r in rows:
        p = r["predicted_probability"]
        if p is None:
            continue
        label = r["true_label"]
        pred = p >= threshold
        true = label == POSITIVE_LABEL
        if not pred and true:
            err = "fn"
        elif pred and not true:
            err = "fp"
        else:
            continue
        by_domain.setdefault(r["domain"], {"fp": 0, "fn": 0})[err] += 1
        by_model.setdefault(r["source_model"], {"fp": 0, "fn": 0})[err] += 1
    return by_domain, by_model


def fmt_pct(x):
    return "n/a" if x != x else f"{x:.1%}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", type=Path, default=None,
        help="results file (default: latest run_*.jsonl in eval/results)",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"decision threshold for P/A/R/F1/FPR/FNR (default {DEFAULT_THRESHOLD})",
    )
    args = parser.parse_args()

    path = resolve_run_file(args.file) if args.file else latest_run_file()
    rows = load_rows(path)
    n_error = sum(1 for r in rows if r["predicted_probability"] is None)
    scored = [r for r in rows if r["predicted_probability"] is not None]
    if not scored:
        raise SystemExit("no scored (non-error) rows in the results file")

    y_true = np.array([1 if r["true_label"] == POSITIVE_LABEL else 0 for r in scored])
    y_score = np.array([r["predicted_probability"] for r in scored])
    y_pred = (y_score >= args.threshold).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    auc = roc_auc_score(y_true, y_score)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    fnr = fn / (fn + tp) if (fn + tp) else float("nan")
    accuracy = (tp + tn) / len(y_true) if y_true.size else float("nan")

    rule = "=" * 72
    print(rule)
    print(f"PHASE 5B METRICS — {path.name}")
    print(rule)
    print(f"rows total: {len(rows)}  (scored: {len(scored)}, scoring errors: {n_error})")
    print(f"decision threshold: {args.threshold}")
    print(f"positive class: {POSITIVE_LABEL!r} (predicted_probability >= threshold)")
    print()
    print("--- Thresholded metrics ---")
    print(f"  precision (P@thr) : {precision:.4f}")
    print(f"  recall    (R@thr) : {recall:.4f}")
    print(f"  F1        (F1@thr): {f1:.4f}")
    print(f"  accuracy         : {accuracy:.4f}")
    print(f"  ROC-AUC          : {auc:.4f}   (threshold-independent)")
    print(f"  FPR @{args.threshold}             : {fmt_pct(fpr)}   ({fp} false positives)")
    print(f"  FNR @{args.threshold}             : {fmt_pct(fnr)}   ({fn} false negatives)")
    print(f"  confusion matrix : TN={tn} FP={fp} / FN={fn} TP={tp}")

    print()
    print("--- Calibration table (10 probability bins) ---")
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

    by_domain, by_model = error_breakdown(scored, args.threshold)
    print()
    print("--- Errors by domain ---")
    print(f"  {'domain':<12} {'FP':>4} {'FN':>4}  {'total errors':>12}")
    for dom in sorted(by_domain):
        d = by_domain[dom]
        print(f"  {dom:<12} {d['fp']:>4} {d['fn']:>4}  {d['fp']+d['fn']:>12}")

    print()
    print("--- Errors by source_model ---")
    print(f"  {'source_model':<12} {'FP':>4} {'FN':>4}  {'total errors':>12}")
    for model in sorted(by_model, key=lambda m: (m is None, m or "")):
        d = by_model[model]
        print(f"  {(model or 'human'):<12} {d['fp']:>4} {d['fn']:>4}  {d['fp']+d['fn']:>12}")

    print()
    print("Note: threshold 0.5 is the boundary implied by confidence_label's")
    print("'moderate' (0.4-0.7) band pending real Phase 5c calibration.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
