"""Phase 5d: score a stratified subset of the held-out set (gpt4 + poetry).

Same machinery as run_evaluation.py / score_validation.py (shared
``eval_common.run_scoring_batch``), but with a custom sample from
eval/dataset/held_out.jsonl and with the FULL /detect pipeline including the
Phase 5c calibration step (``calibrate_scores=True``): each row's stored
``predicted_probability`` is the calibrated P(AI), exactly what the API
returns. The raw pre-calibration aggregate is kept in ``raw_predicted_probability``.

Sampling logic (documented, fixed seed 42)
-------------------------------------------
held_out.jsonl holds 648 rows split into two disjoint strata:

  * gpt4 group   — source_model == "gpt4": 108 rows, ALL AI (36 each across
    abstracts / books / news). RAID has no human gpt4 rows, so this stratum
    cannot be human/AI balanced; it is sampled as AI-only.
  * poetry group — domain == "poetry": 540 rows (324 human + 216 AI from six
    non-gpt4 generators).

We draw a target of 75 per group:

  * gpt4: stratify(gpt4 group, 2*75) -> 75 AI rows, 25 per domain cell. The
    doubled size exploits stratify's "sample_size is the per-label total"
    contract: an AI-only stratum needs 2*n requested to land n rows on AI.
  * poetry: stratify(poetry group, 75) -> 37 human / 38 AI, spread across the
    human cell and the six generator cells by largest-remainder quota.

Total 150 rows = 75 gpt4 + 75 poetry (113 AI, 37 human overall — the
AI-skew is inherent to the strata: gpt4 is all-AI by construction). The two
sub-samples are combined and shuffled with the fixed seed. ``stratify`` is
eval_common's quota-based stratifier, so the draw is reproducible.

Checkpointing: eval/results/held_out_checkpoint.jsonl, appended every 25
rows, resumable exactly like Phase 5b/5c.

Usage:
    python score_held_out.py                 # 150 rows, seed 42, calibrated
    python score_held_out.py --n 25          # smoke test (25 per group)
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from eval_common import DATASET_DIR, RESULTS_DIR, run_scoring_batch, stratify

HERE = Path(__file__).resolve().parent

TARGET_PER_GROUP = 75
SEED = 42

HELD_OUT_PATH = DATASET_DIR / "held_out.jsonl"
CHECKPOINT_PATH = RESULTS_DIR / "held_out_checkpoint.jsonl"


def build_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Documented held-out sample: n gpt4 rows + n poetry rows.

    gpt4 group is AI-only by construction (no human gpt4 rows exist in RAID's
    held-out split); poetry group is balanced human/AI by ``stratify``. The
    groups are disjoint (verified) and are combined with a seeded shuffle.
    """
    gpt4_group = [r for r in rows if r["source_model"] == "gpt4"]
    poetry_group = [r for r in rows if r["domain"] == "poetry"]
    overlap = [r for r in gpt4_group if r in poetry_group]
    if overlap:
        raise SystemExit(
            f"gpt4/poetry strata are not disjoint ({len(overlap)} overlapping rows)"
        )

    # gpt4 stratum is AI-only by construction, so stratify's per-label target
    # must be doubled (2*n) to land n rows on the AI label; poetry is genuinely
    # two-class and balances to n directly. Groups are disjoint (verified).
    gpt4_sample = stratify(gpt4_group, 2 * n, seed)
    poetry_sample = stratify(poetry_group, n, seed)

    rng = random.Random(seed)
    sample = gpt4_sample + poetry_sample
    rng.shuffle(sample)

    print("--- held-out sample composition ---", flush=True)
    print(f"  total: {len(sample)} (gpt4: {len(gpt4_sample)}, "
          f"poetry: {len(poetry_sample)})", flush=True)
    print(f"  label: {dict(Counter(r['label'] for r in sample))}", flush=True)
    print(f"  gpt4 label: {dict(Counter(r['label'] for r in gpt4_sample))} "
          f"(AI-only by construction)", flush=True)
    print(f"  poetry label: {dict(Counter(r['label'] for r in poetry_sample))}",
          flush=True)
    print(f"  domain: {dict(Counter(r['domain'] for r in sample))}", flush=True)
    print(f"  source_model: {dict(Counter(r['source_model'] for r in sample))}",
          flush=True)
    return sample


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n", type=int, default=TARGET_PER_GROUP,
        help=f"rows per stratum (default {TARGET_PER_GROUP}); smoke-test with a "
             "small value",
    )
    args = parser.parse_args()

    rows = []
    with open(HELD_OUT_PATH, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    sample = build_sample(rows, args.n, SEED)

    run_scoring_batch(
        sample=sample,
        sample_size=len(sample),
        seed=SEED,
        checkpoint_path=CHECKPOINT_PATH,
        out_prefix="held_out_run",
        calibrate_scores=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
