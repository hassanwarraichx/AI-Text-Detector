"""Phase 5e: hard poetry-only held-out metrics + raw separation-gap analysis.

Reads the Phase 5e poetry-hard run (eval/results/poetry_hard_run_*.jsonl —
120 rows, 60 human / 60 AI across six non-gpt4 generators, degenerate AI
loops excluded; ``predicted_probability`` is calibrated, ``raw_predicted_probability``
is the pre-calibration aggregate) and prints:

  - the calibrated metric suite at 0.4/0.5/0.7 (precision/recall/F1/acc/FPR/
    FNR/confusion), AUC, ECE — per-generator breakdowns for the AI rows;
  - the RAW separation gap (max human vs min AI) compared directly against
    the Phase 5b calibration run (-0.463, heavy overlap) and the Phase 5d
    150-sample (+0.092, zero overlap). THAT number is the honest "how hard
    is this slice" test: a fair hard sample should look closer to -0.463
    than to +0.092;
  - a plain-language scope note: this run measures DOMAIN generalization over
    poetry only, not MODEL generalization over gpt4 (RAID's held-out design
    has no combined non-gpt4/non-poetry slice), plus a Wilson confidence
    interval on the observed error count at n=120.

Usage:
    python evaluate_poetry_hard.py                     # latest poetry_hard_run_*.jsonl
    python evaluate_poetry_hard.py --file poetry_hard_run_....jsonl
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from eval_common import RESULTS_DIR, load_rows, resolve_run_file
from evaluate_generalization import (
    ece,
    fmt_num,
    fmt_pct,
    metric_suite,
    print_metric_block,
)

POSITIVE_LABEL = "ai"

# Reference separation points (computed from the Phase 5b / 5d runs):
#   calibration (n=300):  human max raw 0.720, AI min raw 0.257 -> -0.463
#   Phase 5d 150-sample:  human max raw 0.460, AI min raw 0.552 -> +0.092
CALIB_HUMAN_MAX, CALIB_AI_MIN = 0.720, 0.257
P5D_HUMAN_MAX, P5D_AI_MIN = 0.460, 0.552


def wilson_error_upper(errors: int, n: int, z: float = 1.96) -> float:
    """Upper 95% Wilson bound on the true error rate for `errors`/`n`."""
    p = errors / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre + half) / denom)


def separation_block(raw_human: np.ndarray, raw_ai: np.ndarray) -> None:
    print("--- RAW (pre-calibration) separation — the 'how hard is this slice' test ---")
    print(f"  human: n={len(raw_human)}  mean={raw_human.mean():.3f}  "
          f"sd={raw_human.std(ddof=1):.3f}  min={raw_human.min():.3f}  "
          f"max={raw_human.max():.3f}")
    print(f"  ai:    n={len(raw_ai)}  mean={raw_ai.mean():.3f}  "
          f"sd={raw_ai.std(ddof=1):.3f}  min={raw_ai.min():.3f}  "
          f"max={raw_ai.max():.3f}")
    gap = raw_ai.min() - raw_human.max()
    print(f"  separation gap (human max vs AI min): {raw_human.max():.3f} vs "
          f"{raw_ai.min():.3f}  ->  gap={gap:+.3f}")
    print()
    print("  references:")
    print(f"    Phase 5b calibration (n=300):     {CALIB_HUMAN_MAX:.3f} vs "
          f"{CALIB_AI_MIN:.3f}  -> gap={CALIB_AI_MIN - CALIB_HUMAN_MAX:+.3f}"
          "  (heavy overlap — the hard, real-world regime)")
    print(f"    Phase 5d 150-sample (n=150):      {P5D_HUMAN_MAX:.3f} vs "
          f"{P5D_AI_MIN:.3f}  -> gap={P5D_AI_MIN - P5D_HUMAN_MAX:+.3f}"
          "  (zero overlap — the too-easy regime)")
    if gap > 0.09:
        verdict = "closer to the too-easy Phase 5d regime — still no overlap"
    elif gap >= 0:
        verdict = "some overlap, but weaker than calibration's"
    else:
        verdict = "heavy overlap — closest to calibration's hard regime"
    print(f"  verdict: {verdict}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", type=Path, default=None,
        help="poetry-hard results file (default: latest poetry_hard_run_*.jsonl)",
    )
    args = parser.parse_args()

    path = (
        resolve_run_file(args.file) if args.file
        else sorted(RESULTS_DIR.glob("poetry_hard_run_*.jsonl"))[-1]
    )
    rows = load_rows(path)
    scored = [r for r in rows if r["predicted_probability"] is not None]
    if not scored:
        raise SystemExit(f"no scored rows in {path}")

    cal = np.array([r["predicted_probability"] for r in scored])
    has_raw = all("raw_predicted_probability" in r for r in scored)
    raw = np.array([r["raw_predicted_probability"] for r in scored]) if has_raw \
        else cal.copy()
    true = np.array([1 if r["true_label"] == POSITIVE_LABEL else 0 for r in scored])

    rule = "=" * 82
    print(rule)
    print(f"PHASE 5E HARD POETRY HELD-OUT — {path.name}")
    print(rule)
    print(f"rows: {len(scored)}  human={int((true == 0).sum())}  "
          f"ai={int(true.sum())}  (60/60 by construction; degenerate AI loops "
          "excluded at sampling)")
    print()

    print("--- Combined (calibrated probabilities) ---")
    print_metric_block("combined", true, cal)
    print()

    n_errors = int((((cal >= 0.5) & (true == 0)).sum()) + (((cal < 0.5) & (true == 1)).sum()))
    upper = wilson_error_upper(n_errors, len(scored))
    print(f"  errors at calibrated 0.5: {n_errors}/{len(scored)}  ->  upper 95% "
          f"bound on error rate: {upper:.1%}  (Wilson interval for {n_errors}/{len(scored)})")
    print()

    # Per-generator raw-score summary for the AI rows.
    print("--- AI raw scores by generator (n=10 each) ---")
    print(f"  {'generator':<12} {'mean':>7} {'min':>7} {'max':>7}")
    gens = ["gpt2", "llama-chat", "mistral", "mistral-chat", "mpt", "mpt-chat"]
    all_ai_raw = []
    for gen in gens:
        g_raw = np.array([r["raw_predicted_probability"] for r in scored
                          if r["source_model"] == gen])
        if len(g_raw):
            all_ai_raw.append(g_raw)
            print(f"  {gen:<12} {g_raw.mean():>7.3f} {g_raw.min():>7.3f} {g_raw.max():>7.3f}")
    print()

    separation_block(
        np.array([r["raw_predicted_probability"] for r in scored
                  if r["true_label"] == "human"]),
        np.concatenate(all_ai_raw) if all_ai_raw else np.array([]),
    )
    print()

    print("--- Scope and sample-size honesty ---")
    print("  DOMAIN generalization only. This run covers poetry (a domain the")
    print("  calibrator never saw) across six non-gpt4 generators. It does NOT")
    print("  measure model generalization over gpt4: RAID's held-out split is")
    print("  structured so non-gpt4 rows are all poetry and non-poetry rows are")
    print("  all gpt4, so a combined non-gpt4/non-poetry slice does not exist")
    print("  within held_out — an inherent limitation of the dataset split.")
    print(f"  n={len(scored)} is enough to detect a gross failure (e.g. returning")
    print(f"  to calibration-like overlap would be obvious at this size), but a")
    print(f"  perfect score here only bounds the true error rate at ~{upper:.0%} "
          "(95% Wilson upper),")
    print("  and the separation-gap extremes are tail estimates from n=60 per class.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
