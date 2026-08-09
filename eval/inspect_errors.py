"""Phase 5b: print the full text of the worst confident misclassifications.

Reads a run_evaluation.py results file and prints the top 10 most
CONFIDENT WRONG predictions in each direction:
  - confident human predicted as AI  (true "human", highest predicted_probability)
  - confident AI predicted as human  (true "ai",    lowest predicted_probability)

Unlike compute_metrics.py this prints FULL text (the results file stores a
200-char preview only as a guard, but this tool joins the full text from
eval/dataset/calibration.jsonl via the stable row_id) so the misclassified
examples can be read by hand — the same way the local fixtures were.

Usage:
    python inspect_errors.py                        # latest run_*.jsonl
    python inspect_errors.py --file run_20260101_1200.jsonl --n 10
"""

import argparse
import json
import sys
from pathlib import Path

from ids import POSITIVE_LABEL, row_id

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
DATASET_DIR = HERE / "dataset"
CALIBRATION_PATH = DATASET_DIR / "calibration.jsonl"

DEFAULT_THRESHOLD = 0.5
DEFAULT_N = 10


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


def load_lines(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def full_text_index() -> dict[str, str]:
    """row_id -> full text, rebuilt from calibration.jsonl."""
    with open(CALIBRATION_PATH, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    return {row_id(r): r["text"] for r in rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=None,
                        help="results file (default: latest run_*.jsonl)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="decision threshold (default 0.5)")
    parser.add_argument("--n", type=int, default=DEFAULT_N,
                        help=f"number of examples to print per direction (default {DEFAULT_N})")
    args = parser.parse_args()

    path = resolve_run_file(args.file) if args.file else latest_run_file()
    records = load_lines(path)
    full = full_text_index()

    scored = [r for r in records if r["predicted_probability"] is not None]
    if not scored:
        raise SystemExit("no scored (non-error) rows in the results file")

    thr = args.threshold
    confident_human_as_ai = sorted(
        (r for r in scored
         if r["true_label"] != POSITIVE_LABEL and r["predicted_probability"] >= thr),
        key=lambda r: r["predicted_probability"],
        reverse=True,
    )
    confident_ai_as_human = sorted(
        (r for r in scored
         if r["true_label"] == POSITIVE_LABEL and r["predicted_probability"] < thr),
        key=lambda r: r["predicted_probability"],
        reverse=False,
    )

    def show(title, entries):
        print("=" * 78)
        print(title)
        print("=" * 78)
        if not entries:
            print("  (none)")
            return
        for i, r in enumerate(entries, 1):
            p = r["predicted_probability"]
            print(f"\n--- {i}/{len(entries)}  p(ai)={p:.4f}  "
                  f"domain={r['domain']}  source_model={r.get('source_model')} ---")
            text = full.get(r["row_id"], r["text"])
            print(text)
            print("-" * 78)

    show(
        f"TOP {args.n} CONFIDENT HUMAN-AS-AI (true=human, p>={thr})",
        confident_human_as_ai[: args.n],
    )
    show(
        f"TOP {args.n} CONFIDENT AI-AS-HUMAN (true=ai, p<{thr})",
        confident_ai_as_human[: args.n],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
