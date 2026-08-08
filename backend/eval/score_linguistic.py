"""Score eval/fixtures through LinguisticSignal directly (no model needed).

LinguisticSignal is NOT wired into routes.py yet (ensemble comes in Phase 3d).
Compares against the on-record classifier (3a) and statistical (3b) scores.

Usage:
    PYTHONPATH=backend .venv/bin/python eval/score_linguistic.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.detection.linguistic import linguistic  # noqa: E402

FIXTURES_DIR = pathlib.Path(__file__).resolve().parent / "fixtures"

# On-record reference scores from Phase 3a / 3b testing.
REFERENCE = {
    "classifier": {"ai": 0.99998, "human": 0.43758},
    "statistical": {"ai": 0.6949, "human": 0.3178},
}


def main() -> None:
    results = {}
    for name in ("ai_generated", "human_casual"):
        text = (FIXTURES_DIR / f"{name}.txt").read_text().strip()
        mattr = linguistic.mattr(text)
        cv = linguistic.sentence_length_cv(text)
        dm = linguistic.discourse_marker_frequency(text)
        comma = linguistic.comma_to_sentence_ratio(text)
        score = linguistic.score(text)
        results[name] = score
        print(
            f"{name:14s} mattr={mattr:.4f}  sent_cv={cv:.4f}  "
            f"dm/100w={dm:.2f}  comma/sent={comma:.2f}  "
            f"score={score:.4f}  (inference {linguistic.last_inference_seconds*1000:.2f} ms)"
        )

    ai = results["ai_generated"]
    human = results["human_casual"]
    print(f"\ngap (AI - human)  : {ai - human:+.4f}")
    print("reference scores :")
    for signal, scores in REFERENCE.items():
        print(
            f"  {signal:11s}: AI={scores['ai']:.4f} human={scores['human']:.4f} "
            f"gap={scores['ai'] - scores['human']:+.4f}"
        )
    print(f"\nmodel load time  : {linguistic.load_seconds:.3f}s (no model, parity field)")


if __name__ == "__main__":
    main()
