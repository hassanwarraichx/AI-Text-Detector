"""Score the eval/manual_test set through the real /detect pipeline.

Builds a combined sample from the three manual-test files (human_50, ai_50,
mixed_50) in the schema run_scoring_batch expects, then scores every row with
the Phase 5c calibrator enabled (the same final step /detect applies) and
checkpoints progress to eval/results/manual_test_checkpoint.jsonl so the run
can be interrupted and resumed.

Resume by simply re-running this script: already-scored row_ids are skipped.

Usage:
    backend/.venv/bin/python eval/score_manual_test.py
"""

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval_common import RESULTS_DIR, run_scoring_batch  # noqa: E402

SEED = 42
CHECKPOINT = RESULTS_DIR / "manual_test_checkpoint.jsonl"


def build_sample() -> list[dict]:
    sample: list[dict] = []
    for name in ("human_50", "ai_50", "mixed_50"):
        path = HERE / "manual_test" / f"{name}.jsonl"
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if "mix_type" in r:
                    sample.append(
                        {
                            "text": r["text"],
                            "label": "mixed",
                            "source_model": r["source_model"],
                            "domain": r["domain"],
                        }
                    )
                else:
                    sample.append(
                        {
                            "text": r["text"],
                            "label": r["true_label"],
                            "source_model": r["source_model"],
                            "domain": r["source"],
                        }
                    )
    return sample


def main() -> int:
    sample = build_sample()
    run_path = run_scoring_batch(
        sample=sample,
        sample_size=len(sample),
        seed=SEED,
        checkpoint_path=CHECKPOINT,
        out_prefix="manual_test_run",
        calibrate_scores=True,
    )
    print(f"run file: {run_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
