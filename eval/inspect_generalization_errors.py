"""Phase 5d: print the full text of held-out misclassifications.

Reads a Phase 5d held-out run (eval/results/held_out_run_*.jsonl;
``predicted_probability`` is calibrated P(AI)) and prints every
misclassification at threshold 0.5, separated into the two held-out strata:

  * gpt4 errors  — source_model == "gpt4". All gpt4 rows are AI, so these are
    exclusively AI-predicted-as-human (false negatives): texts a real frontier
    model produced that the detector called human.
  * poetry errors — domain == "poetry". Both directions occur: human poetry
    called AI (false positives) and AI poetry called human (false negatives).

Full text is joined from eval/dataset/held_out.jsonl via the stable row_id
(the run file stores only a 200-char preview).

Usage:
    python inspect_generalization_errors.py                # latest held_out_run_*.jsonl
    python inspect_generalization_errors.py --file held_out_run_....jsonl
"""

import argparse
import json
import sys
from pathlib import Path

from ids import POSITIVE_LABEL, row_id

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
DATASET_DIR = HERE / "dataset"
HELD_OUT_PATH = DATASET_DIR / "held_out.jsonl"

DEFAULT_THRESHOLD = 0.5


def latest_held_out_run() -> Path:
    runs = sorted(RESULTS_DIR.glob("held_out_run_*.jsonl"))
    if not runs:
        raise SystemExit(f"no held_out_run_*.jsonl files in {RESULTS_DIR}")
    return runs[-1]


def resolve_run_file(name: Path) -> Path:
    if name.is_absolute() or name.exists():
        return name
    return RESULTS_DIR / name


def load_lines(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def full_text_index() -> dict[str, str]:
    return {row_id(r): r["text"] for r in load_lines(HELD_OUT_PATH)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--file", type=Path, default=None,
        help="held-out results file (default: latest held_out_run_*.jsonl)",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    path = resolve_run_file(args.file) if args.file else latest_held_out_run()
    records = [r for r in load_lines(path)
               if r["predicted_probability"] is not None]
    if not records:
        raise SystemExit("no scored (non-error) rows in the results file")
    full = full_text_index()
    thr = args.threshold

    gpt4_errors = [
        r for r in records
        if r["source_model"] == "gpt4"
        and r["true_label"] == POSITIVE_LABEL
        and r["predicted_probability"] < thr
    ]
    poetry_fp = [
        r for r in records
        if r["domain"] == "poetry"
        and r["true_label"] != POSITIVE_LABEL
        and r["predicted_probability"] >= thr
    ]
    poetry_fn = [
        r for r in records
        if r["domain"] == "poetry"
        and r["true_label"] == POSITIVE_LABEL
        and r["predicted_probability"] < thr
    ]

    def show(title, entries, sort_key, reverse):
        print("=" * 78)
        print(title)
        print("=" * 78)
        if not entries:
            print("  (none)")
            return
        for i, r in enumerate(sorted(entries, key=sort_key, reverse=reverse), 1):
            p = r["predicted_probability"]
            raw = r.get("raw_predicted_probability")
            raw_s = f"  raw={raw:.4f}" if raw is not None else ""
            print(f"\n--- {i}/{len(entries)}  p(ai)={p:.4f}{raw_s}  "
                  f"domain={r['domain']}  source_model={r.get('source_model')} ---")
            print(full.get(r["row_id"], r["text"]))
            print("-" * 78)

    show(
        f"GPT4 errors — AI called human (p<{thr}; {len(gpt4_errors)} of {len(records)} rows)",
        gpt4_errors,
        sort_key=lambda r: r["predicted_probability"],
        reverse=False,
    )
    show(
        f"POETRY errors — human called AI (p>={thr}; {len(poetry_fp)})",
        poetry_fp,
        sort_key=lambda r: r["predicted_probability"],
        reverse=True,
    )
    show(
        f"POETRY errors — AI called human (p<{thr}; {len(poetry_fn)})",
        poetry_fn,
        sort_key=lambda r: r["predicted_probability"],
        reverse=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
