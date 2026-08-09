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
function of CONTENT, not of array position or sample size, so a record can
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
"""

import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from ids import row_id

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
BACKEND_DIR = REPO_ROOT / "backend"

# Make `import app` work regardless of CWD, and pin the app's model cache to
# backend/model_cache (the app setting defaults to a CWD-relative path).
# This does not modify anything in backend/ — it only sets import + env state
# for this process.
sys.path.insert(0, str(BACKEND_DIR))
os.environ.setdefault("MODEL_CACHE_DIR", str(BACKEND_DIR / "model_cache"))

from app.detection.ensemble import ensemble  # noqa: E402
from app.preprocessing.chunking import chunk_text  # noqa: E402
from app.preprocessing.cleaning import clean_text  # noqa: E402

DATASET_DIR = HERE / "dataset"
RESULTS_DIR = HERE / "results"
CALIBRATION_PATH = DATASET_DIR / "calibration.jsonl"
CHECKPOINT_PATH = RESULTS_DIR / "checkpoint.jsonl"

# --- Sample configuration. Change SAMPLE_SIZE to run the full calibration
# set (2,160 rows) with no other code changes. SEED fixes the stratified
# draw so the sample is reproducible.
SAMPLE_SIZE = 300
SEED = 42

CHECKPOINT_EVERY = 25
_TEXT_PREVIEW_CHARS = 200


def load_calibration() -> list[dict]:
    with open(CALIBRATION_PATH, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def stratify(rows: list[dict], sample_size: int, seed: int) -> list[dict]:
    """Deterministic stratified draw: balanced labels, cell-proportional.

    Cells are (label, domain, source_model). Within each label, every cell
    receives a quota proportional to its share of that label's total
    (largest-remainder method, so quotas sum exactly to the label's target),
    then rows are drawn from each cell with a seeded shuffle. For a target
    equal to the full set, quotas equal cell sizes and everything is taken.
    """
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        cells[(row["label"], row["domain"], row["source_model"])].append(row)

    rng = random.Random(seed)
    selected: list[dict] = []
    for label in ("ai", "human"):
        label_cells = {k: v for k, v in cells.items() if k[0] == label}
        label_total = sum(len(v) for v in label_cells.values())
        target = sample_size // 2 + (
            1 if (sample_size % 2 and label == "ai") else 0
        )

        raw = {k: target * len(v) / label_total for k, v in label_cells.items()}
        quota = {k: int(q) for k, q in raw.items()}
        remainder = target - sum(quota.values())
        for key in sorted(
            label_cells, key=lambda k: (raw[k] - int(raw[k]), k), reverse=True
        ):
            if remainder <= 0:
                break
            quota[key] += 1
            remainder -= 1

        for key, cell in label_cells.items():
            n = min(quota[key], len(cell))
            draw = list(cell)
            rng.shuffle(draw)
            selected.extend(draw[:n])

    rng.shuffle(selected)
    return selected


def load_checkpoint() -> dict[str, dict]:
    """Index existing checkpoint records by row_id.

    Only ERROR-FREE records count as scored: a row that previously failed
    (error set) is retried on the next run, and its later successful record
    overwrites the failed line in the index (append-only log still holds the
    old line; the dict is last-wins after loading all lines).
    """
    if not CHECKPOINT_PATH.exists():
        return {}
    out: dict[str, dict] = {}
    with open(CHECKPOINT_PATH, encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if record.get("error") is None:
                out[record["row_id"]] = record
    return out


def append_checkpoint(records: list[dict]) -> None:
    with open(CHECKPOINT_PATH, "a", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def score_example(text: str):
    """clean_text -> chunk_text -> EnsembleSignal per chunk, mean-aggregated.

    Mirrors app/api/routes.py::_run_detection exactly (aggregate is the mean
    of per-chunk ai_probability). Also returns the mean per-signal raw score
    across chunks and summed per-signal timings, which the API records per
    chunk but does not itself aggregate.
    """
    cleaned = clean_text(text)
    chunks = chunk_text(cleaned)
    segments = [ensemble.score(chunk) for _, _, chunk in chunks]
    n = len(segments)
    if n == 0:
        raise ValueError("text produced no chunks")

    aggregate = sum(seg.ai_probability for seg in segments) / n
    breakdown = {
        name: sum(seg.breakdown[name] for seg in segments) / n
        for name in ensemble.signal_names
    }
    signal_timing = {
        name: sum(seg.timing_seconds[name] for seg in segments)
        for name in ensemble.signal_names
    }
    return aggregate, breakdown, signal_timing


def make_record(row: dict, rid: str, started: float) -> dict:
    try:
        aggregate, breakdown, signal_timing = score_example(row["text"])
        error = None
    except Exception as exc:  # noqa: BLE001 - a bad row must not kill the run
        aggregate, breakdown, signal_timing = None, {}, {}
        error = f"{type(exc).__name__}: {exc}"

    signal_timing["total"] = time.perf_counter() - started
    return {
        "row_id": rid,
        "text": row["text"][:_TEXT_PREVIEW_CHARS],
        "true_label": row["label"],
        "predicted_probability": aggregate,
        "source_model": row["source_model"],
        "domain": row["domain"],
        "signal_breakdown": breakdown,
        "timing_seconds": signal_timing,
        "error": error,
    }


def main() -> int:
    sample_size = int(os.environ.get("EVAL_SAMPLE_SIZE", SAMPLE_SIZE))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = load_calibration()
    sample = stratify(rows, sample_size, SEED)
    checkpoint = load_checkpoint()
    to_score = [r for r in sample if row_id(r) not in checkpoint]
    print(
        f"sample={len(sample)}  already_scored(from checkpoint)="
        f"{len(sample) - len(to_score)}  to_score={len(to_score)}",
        flush=True,
    )
    if not to_score:
        print("nothing to score; sample already complete in checkpoint.jsonl",
              flush=True)

    # Singleton signals: the desklib classifier + gpt2 load lazily on the
    # first score() call and are cached for the whole process, so a
    # mid-run crash does not re-download weights, just re-runs scoring.

    results: list[dict] = []
    pending_checkpoint: list[dict] = []
    done = 0
    run_started = time.perf_counter()

    for row in sample:
        rid = row_id(row)
        if rid in checkpoint:
            record = checkpoint[rid]
        else:
            record = make_record(row, rid, time.perf_counter())
            pending_checkpoint.append(record)
            if len(pending_checkpoint) >= CHECKPOINT_EVERY:
                append_checkpoint(pending_checkpoint)
                pending_checkpoint = []
        results.append(record)

        done += 1
        prob = record["predicted_probability"]
        prob_str = f"{prob:.4f}" if prob is not None else "  ERROR"
        flag = " [resumed]" if rid in checkpoint else ""
        print(
            f"[{done}/{sample_size}] {record['true_label']:5s} "
            f"domain={record['domain']:<9s} p={prob_str}{flag}",
            flush=True,
        )

    if pending_checkpoint:
        append_checkpoint(pending_checkpoint)

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    run_path = RESULTS_DIR / f"run_{stamp}.jsonl"
    with open(run_path, "w", encoding="utf-8") as fh:
        for record in results:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    wall = time.perf_counter() - run_started
    scored_now = len(results) - (len(sample) - len(to_score))
    print(f"\nwrote {len(results)} rows -> {run_path}")
    print(
        f"total wall-clock: {wall:.1f}s ({wall/60:.1f} min) for "
        f"{scored_now} newly scored (+ {len(sample) - len(to_score)} resumed)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
