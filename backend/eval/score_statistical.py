"""Score eval/fixtures through StatisticalSignal directly.

StatisticalSignal is NOT wired into routes.py yet (that happens in Phase 3c),
so this script exercises it standalone.

Usage:
    PYTHONPATH=backend .venv/bin/python eval/score_statistical.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.detection.statistical import statistical  # noqa: E402

FIXTURES_DIR = pathlib.Path(__file__).resolve().parent / "fixtures"


def main() -> None:
    results = []
    for name in ("ai_generated", "human_casual"):
        text = (FIXTURES_DIR / f"{name}.txt").read_text().strip()
        ppl = statistical.perplexity(text)
        burst = statistical.burstiness(text)
        score = statistical.score(text)
        results.append((name, ppl, burst, score))
        print(
            f"{name:14s} ppl={ppl:8.2f}  burstiness={burst:.3f}  "
            f"score={score:.4f}  (inference {statistical.last_inference_seconds:.2f}s)"
        )

    ai = next(r for r in results if r[0] == "ai_generated")
    human = next(r for r in results if r[0] == "human_casual")
    print(f"\ngap (AI - human): {ai[3] - human[3]:+.4f}")
    print(f"model load time : {statistical.load_seconds:.2f}s")


if __name__ == "__main__":
    main()
