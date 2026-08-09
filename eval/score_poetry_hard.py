"""Phase 5e: score a hard poetry-only sample from the remaining held-out rows.

Phase 5d's 150-row held-out run came back perfect, but the sample was skewed
easy: gpt4 abstracts are formulaic and ~13% of its poetry-AI rows were
degenerate generation loops ("A Deformed Angel" repeated 24x — trivially
flagged). This run draws a fresh, deliberately HARDER sample from the poetry
rows Phase 5d did NOT score, and excludes the degenerate-loop artifacts so the
result reflects real generalization rather than model meltdowns.

Why poetry only (and why that is an inherent limitation, not a bug):
--------------------------------------------------------------------
held_out.jsonl (648 rows) is structured so that the two holdout conditions
are DISJOINT: the only non-gpt4 rows are poetry (216 AI from six generators
+ 324 humans), and the only non-poetry rows are gpt4 (108 AI, no humans —
RAID has no human gpt4 rows). A combined non-gpt4/non-poetry slice therefore
does not exist within held_out. This run measures DOMAIN generalization over
poetry (a domain calibration never saw) across six non-gpt4 generators; it
cannot measure MODEL generalization over gpt4. That limitation is inherent
to the RAID split and is stated plainly in the write-up.

Sampling (fixed seed 42, deterministic):
----------------------------------------
From the 465 held-out poetry rows not scored in Phase 5d (287 human /
178 AI):

  * AI: exclude degenerate loops (is_degenerate_loop: a single line repeated
    3+ times in a 5+ line text — the Phase 5d "A Deformed Angel" check).
    From the remaining non-degenerate rows, draw exactly 10 per generator
    (gpt2, llama-chat, mistral, mistral-chat, mpt, mpt-chat) = 60 AI.
  * Human: draw 60 from the remaining 287. Human rows with repeated lines
    are kept — those are legitimate refrains, not generation artifacts.
  * Total 120 = 60 human / 60 AI, combined and shuffled with the seed.

Excluded degenerate AI rows are counted and reported; the full pool only
shrinks by them, so the sample is drawn from text that looks like real
poetry rather than model failure.

Full /detect pipeline including the Phase 5c calibrator
(``calibrate_scores=True``): stored ``predicted_probability`` is the
calibrated P(AI) the API returns, ``raw_predicted_probability`` is kept for
the separation-gap analysis.

Checkpointing: eval/results/poetry_hard_checkpoint.jsonl, appended every 25
rows, resumable exactly like Phase 5b/5c/5d.

Usage:
    python score_poetry_hard.py                # 120 rows, seed 42, calibrated
    python score_poetry_hard.py --n-ai 2       # smoke test (2/generator, 12 AI)
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from eval_common import (
    DATASET_DIR,
    RESULTS_DIR,
    is_degenerate_loop,
    load_checkpoint,
    run_scoring_batch,
)
from ids import row_id

HERE = Path(__file__).resolve().parent

SEED = 42
TARGET_HUMAN = 60
AI_PER_GENERATOR = 10
GENERATORS = ["gpt2", "llama-chat", "mistral", "mistral-chat", "mpt", "mpt-chat"]

HELD_OUT_PATH = DATASET_DIR / "held_out.jsonl"
CHECKPOINT_PATH = RESULTS_DIR / "poetry_hard_checkpoint.jsonl"
PHASE5D_CHECKPOINT = RESULTS_DIR / "held_out_checkpoint.jsonl"


def build_sample(rows: list[dict], scored_ids: set[str], n_human: int,
                 n_ai_per_generator: int, seed: int) -> list[dict]:
    """Draw 60 human + 60 AI (10/generator) from un-scored, non-degenerate poetry."""
    remaining = [r for r in rows if r["domain"] == "poetry" and row_id(r) not in scored_ids]
    humans = [r for r in remaining if r["label"] == "human"]
    ai = [r for r in remaining if r["label"] == "ai"]

    ai_clean = [r for r in ai if not is_degenerate_loop(r["text"])]
    degenerate = [r for r in ai if is_degenerate_loop(r["text"])]
    human_refrains = sum(1 for r in humans if is_degenerate_loop(r["text"]))

    rng = random.Random(seed)
    human_sample = rng.sample(humans, n_human)
    ai_sample: list[dict] = []
    per_generator: dict[str, int] = {}
    for gen in GENERATORS:
        cell = [r for r in ai_clean if r["source_model"] == gen]
        if len(cell) < n_ai_per_generator:
            raise SystemExit(
                f"not enough non-degenerate {gen} rows: have {len(cell)}, need "
                f"{n_ai_per_generator}"
            )
        draw = rng.sample(cell, n_ai_per_generator)
        per_generator[gen] = len(draw)
        ai_sample.extend(draw)

    sample = human_sample + ai_sample
    rng.shuffle(sample)

    print("--- poetry-hard sample composition ---", flush=True)
    print(f"  remaining poetry: {len(remaining)} (human={len(humans)}, "
          f"ai={len(ai)});  degenerate AI loops excluded: {len(degenerate)}",
          flush=True)
    print(f"  human rows with a repeated line (kept — legit refrains): "
          f"{human_refrains}", flush=True)
    print(f"  sample: {len(sample)}  label={dict(Counter(r['label'] for r in sample))}",
          flush=True)
    print(f"  AI by generator: {per_generator}  (per-generator pool sizes from "
          f"clean rows: {dict(Counter(r['source_model'] for r in ai_clean))})",
          flush=True)
    return sample


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-ai", type=int, default=AI_PER_GENERATOR,
        help=f"AI rows per generator (default {AI_PER_GENERATOR}); smoke-test "
             "with a small value",
    )
    args = parser.parse_args()

    with open(HELD_OUT_PATH, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    scored = load_checkpoint(PHASE5D_CHECKPOINT)
    sample = build_sample(rows, set(scored), TARGET_HUMAN, args.n_ai, SEED)

    run_scoring_batch(
        sample=sample,
        sample_size=len(sample),
        seed=SEED,
        checkpoint_path=CHECKPOINT_PATH,
        out_prefix="poetry_hard_run",
        calibrate_scores=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
