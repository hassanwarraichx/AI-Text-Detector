"""Phase 5c: score a fresh stratified validation sample for calibration checks.

Identical machinery to run_evaluation.py — the shared
``eval_common.run_scoring_batch`` — but pointed at eval/dataset/validation.jsonl,
a DIFFERENT split (654 rows) the Phase 5c calibrator is never fit on, with a
separate checkpoint (validation_checkpoint.jsonl) and output prefix
(validation_run_*.jsonl) so it cannot collide with the Phase 5b artifacts.

The sample is 200 rows by default: balanced 100 human / 100 AI, stratified
proportionally across every (label, domain, source_model) cell present in
validation (10 AI models + human x 3 domains). SEED is fixed (42) so the draw
is reproducible; the checkpoint makes it resumable exactly like Phase 5b.

Usage:
    python score_validation.py                              # 200 rows, seed 42
    EVAL_SAMPLE_SIZE=654 python score_validation.py        # whole validation set
"""

import os
import sys
from pathlib import Path

from eval_common import DATASET_DIR, RESULTS_DIR, run_scoring_batch

HERE = Path(__file__).resolve().parent

SAMPLE_SIZE = 200
SEED = 42

VALIDATION_PATH = DATASET_DIR / "validation.jsonl"
CHECKPOINT_PATH = RESULTS_DIR / "validation_checkpoint.jsonl"


def main() -> int:
    sample_size = int(os.environ.get("EVAL_SAMPLE_SIZE", SAMPLE_SIZE))
    run_scoring_batch(
        dataset_path=VALIDATION_PATH,
        sample_size=sample_size,
        seed=SEED,
        checkpoint_path=CHECKPOINT_PATH,
        out_prefix="validation_run",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
