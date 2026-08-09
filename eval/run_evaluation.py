"""Phase 5b: run the ensemble detector over a stratified calibration sample.

Reads ``eval/dataset/calibration.jsonl`` (built in Phase 5a; schema
{text, label, source_model, domain}), samples a reproducible STRATIFIED
subset (balanced human/AI, spread proportionally across every
(label, domain, source_model) cell present in calibration), and scores each
example through the REAL /detect pipeline by importing the app package:

    clean_text(text) -> chunk_text(cleaned) -> EnsembleSignal.score(chunk)
        -> aggregate = mean ai_probability over chunks

Nothing is reimplemented here: ``app.preprocessing.cleaning.clean_text``,
``app.preprocessing.chunking.chunk_text`` and
``app.detection.ensemble.EnsembleSignal`` are imported and called as-is, so
this measures exactly what the served API measures.

Every example is recorded as one JSON line with:
    row_id                  stable content hash (see below)
    text                    first 200 chars (storage-friendly; full text
                            lives in calibration.jsonl)
    true_label              "human" | "ai"
    predicted_probability   aggregate mean ai_probability across chunks
    source_model            null for human rows
    domain
    signal_breakdown        mean raw score per signal (classifier,
                            statistical, linguistic) across chunks
    timing_seconds          per-signal summed wall time + "total" wall time
    error                   non-null if scoring raised

Row ID / checkpoint matching
----------------------------
row_id = sha256(label | source_model | domain | normalized_text). It is a
function of CONTENT, not of array position or of sample size, so a record can
be matched across runs with different SAMPLE_SIZE values, different sample
orderings, or after calibration.jsonl is reordered. Checkpoint resumption
uses these IDs: any example whose ID is already in checkpoint.jsonl is
skipped, so an interrupted run picks up exactly where it left off.

Scaling to the full set
-----------------------
The whole sample is parameterized by SAMPLE_SIZE and SEED. Pointing this
same script at the full 2,160-example calibration set is a one-line change
(SAMPLE_SIZE = 2160); nothing else in the script cares about the size. The
stratifier is quota-based (largest-remainder allocation of a proportional
share of each cell), so for SAMPLE_SIZE == the full set the quota per cell
equals the cell size and every row is selected. An env override
(``EVAL_SAMPLE_SIZE``) exists for smoke-testing without editing the file.

Checkpointing
-------------
Progress is appended to eval/results/checkpoint.jsonl every
CHECKPOINT_EVERY (25) newly-scored examples and again at the end. The file
is append-only: records are never rewritten, only added. At startup the
existing records are indexed by row_id and already-scored sample members
are skipped. The final run file eval/results/run_YYYYMMDD_HHMM.jsonl is
written only after every sample member is scored (in sample order), and
contains exactly the current sample.

Implementation
--------------
All of the machinery above (stratify, checkpoint, scoring pipeline, the
batch driver) lives in ``eval_common.run_scoring_batch`` and is shared with
the Phase 5c validation runner (``score_validation.py``); this module only
points it at the calibration dataset and its own checkpoint file.
"""

import os
import sys
from pathlib import Path

from eval_common import DATASET_DIR, RESULTS_DIR, run_scoring_batch

HERE = Path(__file__).resolve().parent

# --- Sample configuration. Change SAMPLE_SIZE to run the full calibration
# set (2,160 rows) with no other code changes. SEED fixes the stratified
# draw so the sample is reproducible.
SAMPLE_SIZE = 300
SEED = 42

CALIBRATION_PATH = DATASET_DIR / "calibration.jsonl"
CHECKPOINT_PATH = RESULTS_DIR / "checkpoint.jsonl"


def main() -> int:
    sample_size = int(os.environ.get("EVAL_SAMPLE_SIZE", SAMPLE_SIZE))
    run_scoring_batch(
        dataset_path=CALIBRATION_PATH,
        sample_size=sample_size,
        seed=SEED,
        checkpoint_path=CHECKPOINT_PATH,
        out_prefix="run",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
