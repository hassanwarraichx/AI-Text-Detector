"""Shared Phase 5b/5c evaluation infrastructure.

The sample/score/checkpoint machinery that powered the Phase 5b calibration
run and powers the Phase 5c validation run lives in one parameterized
function here (``run_scoring_batch``); the two runners
(``run_evaluation.py`` and ``score_validation.py``) only supply a dataset
file, a checkpoint path and an output prefix. The small table/IO helpers the
metric and calibration scripts use (``latest_run_file``,
``resolve_run_file``, ``load_rows``, ``calibration_table``) live here too, so
every eval script reads result files the same way and can never drift.
"""

import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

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

from app.detection.calibration import calibrate
from app.detection.ensemble import ensemble  # noqa: E402
from app.preprocessing.chunking import chunk_text  # noqa: E402
from app.preprocessing.cleaning import clean_text  # noqa: E402

DATASET_DIR = HERE / "dataset"
RESULTS_DIR = HERE / "results"

POSITIVE_LABEL = "ai"
CHECKPOINT_EVERY = 25
_TEXT_PREVIEW_CHARS = 200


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


def load_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def repeated_line_stats(text: str) -> tuple[int, int]:
    """(max times a single line repeats, number of non-blank lines)."""
    from collections import Counter
    lines = [ln.strip().casefold() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0, 0
    return max(Counter(lines).values()), len(lines)


def is_degenerate_loop(text: str) -> bool:
    """True for generation-meltdown artifacts (e.g. a line repeated 24x).

    This is the same check that flagged the Phase 5d "A Deformed Angel" row:
    a single line appearing 3+ times in a text with 5+ lines. It is applied
    to AI rows only — human poetry legitimately repeats lines (refrains).
    """
    repeat, n_lines = repeated_line_stats(text)
    return n_lines >= 5 and repeat >= 3


def load_checkpoint(checkpoint_path: Path) -> dict[str, dict]:
    """Index existing checkpoint records by row_id.

    Only ERROR-FREE records count as scored: a row that previously failed
    (error set) is retried on the next run, and its later successful record
    overwrites the failed line in the index (append-only log still holds the
    old line; the dict is last-wins after loading all lines).
    """
    if not checkpoint_path.exists():
        return {}
    out: dict[str, dict] = {}
    with open(checkpoint_path, encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if record.get("error") is None:
                out[record["row_id"]] = record
    return out


def append_checkpoint(records: list[dict], checkpoint_path: Path) -> None:
    with open(checkpoint_path, "a", encoding="utf-8") as fh:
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


def make_record(
    row: dict, rid: str, started: float, *, calibrate_scores: bool = False
) -> dict:
    try:
        aggregate, breakdown, signal_timing = score_example(row["text"])
        error = None
    except Exception as exc:  # noqa: BLE001 - a bad row must not kill the run
        aggregate, breakdown, signal_timing = None, {}, {}
        error = f"{type(exc).__name__}: {exc}"

    signal_timing["total"] = time.perf_counter() - started
    record = {
        "row_id": rid,
        "text": row["text"][:_TEXT_PREVIEW_CHARS],
        "true_label": row["label"],
        "source_model": row["source_model"],
        "domain": row["domain"],
        "signal_breakdown": breakdown,
        "timing_seconds": signal_timing,
        "error": error,
    }
    if calibrate_scores and aggregate is not None:
        # Same final step as /detect: the raw mean aggregate is run through the
        # Phase 5c isotonic calibrator. The raw value is kept alongside so the
        # before/after effect stays inspectable and metrics can be recomputed
        # either way. Phase 5b/5c runs keep the default (raw only) behavior.
        record["raw_predicted_probability"] = aggregate
        record["predicted_probability"] = calibrate(aggregate)
    else:
        record["predicted_probability"] = aggregate
    return record


def run_scoring_batch(
    *,
    dataset_path: Path | None = None,
    sample_size: int,
    seed: int,
    checkpoint_path: Path,
    out_prefix: str = "run",
    calibrate_scores: bool = False,
    sample: list[dict] | None = None,
) -> Path:
    """Stratified sample + score + checkpoint + write a run file.

    Draws ``sample_size`` rows from ``dataset_path`` (seeded stratified draw,
    see ``stratify``) — unless a pre-built ``sample`` is passed, in which case
    those exact rows are scored instead. Scores each row through the real
    /detect pipeline (optionally including the Phase 5c ``calibrate`` step
    when ``calibrate_scores`` is set), appends progress to ``checkpoint_path``
    every CHECKPOINT_EVERY records, and writes the final ordered results to
    ``RESULTS_DIR / f"{out_prefix}_YYYYMMDD_HHMM.jsonl"``. Returns the written
    run file path.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if sample is None:
        assert dataset_path is not None, "dataset_path required when sample is None"
        rows = load_rows(dataset_path)
        sample = stratify(rows, sample_size, seed)
    else:
        sample = list(sample)
        sample_size = len(sample)

    checkpoint = load_checkpoint(checkpoint_path)
    to_score = [r for r in sample if row_id(r) not in checkpoint]
    print(
        f"sample={len(sample)}  already_scored(from checkpoint)="
        f"{len(sample) - len(to_score)}  to_score={len(to_score)}",
        flush=True,
    )
    if not to_score:
        print("nothing to score; sample already complete in checkpoint",
              flush=True)

    # Singleton signals: the classifier + gpt2 load lazily on the first
    # score() call and are cached for the whole process, so a mid-run crash
    # does not re-download weights, just re-runs scoring.

    results: list[dict] = []
    pending_checkpoint: list[dict] = []
    done = 0
    run_started = time.perf_counter()

    for row in sample:
        rid = row_id(row)
        if rid in checkpoint:
            record = checkpoint[rid]
        else:
            record = make_record(
                row, rid, time.perf_counter(), calibrate_scores=calibrate_scores
            )
            pending_checkpoint.append(record)
            if len(pending_checkpoint) >= CHECKPOINT_EVERY:
                append_checkpoint(pending_checkpoint, checkpoint_path)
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
        append_checkpoint(pending_checkpoint, checkpoint_path)

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    run_path = RESULTS_DIR / f"{out_prefix}_{stamp}.jsonl"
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
    return run_path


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
