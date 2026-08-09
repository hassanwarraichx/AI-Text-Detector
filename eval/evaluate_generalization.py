"""Phase 5d: honest generalization metrics on the held-out set (gpt4 + poetry).

Reads the Phase 5d held-out run (eval/results/held_out_run_*.jsonl — scored
through the FULL /detect pipeline including the Phase 5c calibrator, so
``predicted_probability`` is calibrated P(AI)) and the Phase 5c validation
run, and prints:

  - the metric suite at the calibrated confidence thresholds (0.4/0.7, plus
    0.5 for continuity): precision / recall / F1 / accuracy / FPR / FNR /
    AUC / mean-abs calibration error;
  - the SAME suite broken out separately for the gpt4 rows and the poetry
    rows — the whole point of the held-out design. NOTE: the gpt4 stratum is
    AI-only by construction (RAID has no human gpt4 rows), so precision and
    FPR are undefined there; recall/FNR are the meaningful quantities. Each
    category has only ~75 examples, so these breakdowns are noisier than the
    combined number or than the Phase 5b/5c runs — treat them as indicative,
    not precise.
  - a direct side-by-side of held-out vs validation (Phase 5c) AUC / F1 /
    accuracy / FPR / FNR / calibration-error with the real delta;
  - the held-out 10-bin calibration table (raw and calibrated).

Usage:
    python evaluate_generalization.py                        # latest held_out_run_*.jsonl
    python evaluate_generalization.py --file held_out_run_....jsonl
    python evaluate_generalization.py --val-file validation_run_....jsonl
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
THRESHOLDS = [0.4, 0.5, 0.7]


def fmt_pct(x):
    return "n/a" if x != x else f"{x:.1%}"


def fmt_num(x, width=6, digits=4):
    return " " * width if x != x else f"{x:.{digits}f}"


def latest(pattern) -> Path:
    runs = sorted(RESULTS_DIR.glob(pattern))
    if not runs:
        raise SystemExit(f"no files matching {pattern!r} in {RESULTS_DIR}")
    return runs[-1]


def ece(y_true, y_score) -> float:
    table = calibration_table(y_true, y_score)
    total = sum(b["count"] for b in table)
    if not total:
        return float("nan")
    return (
        sum(abs(b["frac_true"] - b["mean_pred"]) * b["count"]
            for b in table if b["count"])
        / total
    )


def metric_suite(y_true, y_score):
    """Thresholded metrics at 0.4/0.5/0.7 plus AUC and ECE.

    For single-class subsets (e.g. gpt4 is all-AI) precision and FPR are
    undefined — they are reported as nan and rendered as n/a downstream.
    """
    out = {"auc": roc_auc_score(y_true, y_score) if len(set(y_true)) > 1
           else float("nan"), "ece": ece(y_true, y_score)}
    for thr in THRESHOLDS:
        y_pred = (y_score >= thr).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", pos_label=1, zero_division=0
        )
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        fpr = fp / (fp + tn) if (fp + tn) else float("nan")
        fnr = fn / (fn + tp) if (fn + tp) else float("nan")
        acc = (tp + tn) / len(y_true) if len(y_true) else float("nan")
        out[thr] = {
            "precision": precision, "recall": recall, "f1": f1, "accuracy": acc,
            "fpr": fpr, "fnr": fnr, "confusion": (tn, fp, fn, tp),
        }
    return out


def print_metric_block(title, y_true, y_score, note=None):
    print(f"  {'thr':<5} {'P':>6} {'R':>6} {'F1':>6} {'acc':>6} "
          f"{'FPR':>6} {'FNR':>6}  confusion")
    m = metric_suite(y_true, y_score)
    for thr in THRESHOLDS:
        d = m[thr]
        tn, fp, fn, tp = d["confusion"]
        print(
            f"  {thr:<5} {fmt_num(d['precision']):>6} {fmt_num(d['recall']):>6} "
            f"{fmt_num(d['f1']):>6} {fmt_num(d['accuracy']):>6} "
            f"{fmt_pct(d['fpr']):>6} {fmt_pct(d['fnr']):>6}  "
            f"TN={tn} FP={fp} / FN={fn} TP={tp}"
        )
    print(f"  ROC-AUC: {fmt_num(m['auc'])}    mean-abs cal error (ECE): "
          f"{fmt_num(m['ece'], digits=4)}")
    if note:
        print(f"  note: {note}")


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
    print(f"  mean |resid| (row-weighted ECE): {ece(y_true, y_score):.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", type=Path, default=None,
        help="held-out results file (default: latest held_out_run_*.jsonl)",
    )
    parser.add_argument(
        "--val-file", type=Path, default=None,
        help="validation results file (default: latest validation_run_*.jsonl)",
    )
    args = parser.parse_args()

    hpath = resolve_run_file(args.file) if args.file else latest("held_out_run_*.jsonl")
    vpath = (
        resolve_run_file(args.val_file) if args.val_file
        else latest("validation_run_*.jsonl")
    )

    ho_rows = load_rows(hpath)
    ho_scored = [r for r in ho_rows if r["predicted_probability"] is not None]
    if not ho_scored:
        raise SystemExit("no scored rows in held-out file")

    # Held-out rows: predicted_probability is ALREADY calibrated (the scorer
    # ran the full /detect pipeline incl. calibrate). Validation rows store the
    # raw aggregate; calibrate() them here so both sides are calibrated probs.
    val_rows = [r for r in load_rows(vpath)
                if r["predicted_probability"] is not None]
    val_cal = np.array([calibrate(float(r["predicted_probability"])) for r in val_rows])
    val_true = np.array([1 if r["true_label"] == POSITIVE_LABEL else 0
                         for r in val_rows])

    rule = "=" * 82
    print(rule)
    print(f"PHASE 5D GENERALIZATION — {hpath.name}")
    print(rule)

    # --- dataset composition + per-stratum scoring arrays ---
    ho_true = np.array([1 if r["true_label"] == POSITIVE_LABEL else 0
                        for r in ho_scored])
    ho_cal = np.array([r["predicted_probability"] for r in ho_scored])
    has_raw = all("raw_predicted_probability" in r for r in ho_scored)
    ho_raw = np.array([r["raw_predicted_probability"] for r in ho_scored]) if has_raw \
        else ho_cal.copy()

    gpt4 = [(i, r) for i, r in enumerate(ho_scored) if r["source_model"] == "gpt4"]
    poetry = [(i, r) for i, r in enumerate(ho_scored) if r["domain"] == "poetry"]
    idx_gpt4 = np.array([i for i, _ in gpt4])
    idx_poetry = np.array([i for i, _ in poetry])

    n_human = int((ho_true == 0).sum())
    n_ai = int(ho_true.sum())
    print(f"held-out rows: {len(ho_scored)}  "
          f"(human={n_human}, ai={n_ai})  "
          f"gpt4={len(gpt4)} (all AI, by construction), poetry={len(poetry)}")
    print(f"validation rows (Phase 5c): {len(val_rows)}  "
          f"(human={int((val_true == 0).sum())}, ai={int(val_true.sum())})")
    print()

    print(">>> WARNING: each held-out stratum is ~75 examples. Per-category")
    print("    numbers carry much more statistical noise than the combined or")
    print("    Phase 5b/5c runs. Read them as indicative, not precise.")
    print()

    print("--- Combined held-out (calibrated probabilities) ---")
    print_metric_block("combined", ho_true, ho_cal)
    print()
    print("--- gpt4 rows only (source_model=='gpt4'; ALL AI — precision/FPR")
    print("    undefined, recall/FNR are the meaningful quantities) ---")
    print_metric_block(
        "gpt4", ho_true[idx_gpt4], ho_cal[idx_gpt4],
        note=f"only {len(idx_gpt4)} AI rows (no human gpt4 rows exist in RAID); "
             "recall/FNR meaningful, precision/FPR undefined",
    )
    print()
    print("--- poetry rows only (domain=='poetry'; human + 6 generators) ---")
    print_metric_block("poetry", ho_true[idx_poetry], ho_cal[idx_poetry])
    print()

    # --- validation vs held-out comparison ---
    vm = metric_suite(val_true, val_cal)
    hm = metric_suite(ho_true, ho_cal)
    print("--- Validation (Phase 5c) vs held-out (Phase 5d), calibrated probs ---")
    print(f"  {'metric':<22} {'validation':>10} {'held-out':>10} {'delta':>9}")
    comparisons = [
        ("ROC-AUC", vm["auc"], hm["auc"]),
        ("ECE (cal error)", vm["ece"], hm["ece"]),
        ("acc @0.4", vm[0.4]["accuracy"], hm[0.4]["accuracy"]),
        ("acc @0.7", vm[0.7]["accuracy"], hm[0.7]["accuracy"]),
        ("F1 @0.4", vm[0.4]["f1"], hm[0.4]["f1"]),
        ("F1 @0.7", vm[0.7]["f1"], hm[0.7]["f1"]),
        ("recall @0.4", vm[0.4]["recall"], hm[0.4]["recall"]),
        ("recall @0.7", vm[0.7]["recall"], hm[0.7]["recall"]),
        ("FPR @0.4", vm[0.4]["fpr"], hm[0.4]["fpr"]),
        ("FPR @0.7", vm[0.7]["fpr"], hm[0.7]["fpr"]),
        ("FNR @0.7", vm[0.7]["fnr"], hm[0.7]["fnr"]),
    ]
    for label, a, b in comparisons:
        delta = b - a if (a == a and b == b) else float("nan")
        print(f"  {label:<22} {fmt_num(a):>10} {fmt_num(b):>10} {fmt_num(delta, width=9, digits=4)}")
    print("  (delta = held-out minus validation; a held-out F1/AUC *drop* means")
    print("   generalization degraded on unseen model+domain, and by how much)")
    print()

    # --- held-out calibration tables ---
    print("--- Held-out RAW (pre-calibration) 10-bin table ---")
    print_table(ho_true, ho_raw)
    print()
    print("--- Held-out CALIBRATED 10-bin table (the /detect output) ---")
    print_table(ho_true, ho_cal)
    return 0


if __name__ == "__main__":
    sys.exit(main())
