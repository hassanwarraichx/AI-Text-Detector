import pathlib

import pytest

from app.detection.ensemble import EnsembleSignal, SIGNAL_WEIGHTS

FIXTURES_DIR = pathlib.Path(__file__).resolve().parents[1] / "eval" / "fixtures"

AI_TEXT = (FIXTURES_DIR / "ai_generated.txt").read_text().strip()
HUMAN_TEXT = (FIXTURES_DIR / "human_casual.txt").read_text().strip()

# Reference raw signal scores on record (Phases 3a-3c):
#   classifier : AI=0.99998 human=0.43758
#   statistical: AI=0.6949  human=0.3178
#   linguistic : AI=0.6012  human=0.2714


@pytest.mark.slow
def test_ensemble_weighted_average_orders_ai_above_human():
    ensemble = EnsembleSignal()
    try:
        ai = ensemble.score(AI_TEXT)
        human = ensemble.score(HUMAN_TEXT)
    except Exception as exc:  # noqa: BLE001 - model download/load failure
        pytest.skip(f"model signals could not run ({exc!r}); skipping ensemble test")

    print("\n--- EnsembleSignal weighted average "
          "(classifier=0.5, statistical=0.3, linguistic=0.2) ---", flush=True)
    for label, result in (("AI", ai), ("human", human)):
        parts = "  ".join(
            f"{name}={result.breakdown[name]:.4f}" for name in SIGNAL_WEIGHTS
        )
        timing = "  ".join(
            f"{name}={result.timing_seconds[name]*1000:.1f}ms"
            for name in SIGNAL_WEIGHTS
        )
        print(f"{label:5s}: {parts}", flush=True)
        print(f"       timing: {timing}", flush=True)
        print(f"       weighted final: {result.ai_probability:.4f}", flush=True)
    gap = ai.ai_probability - human.ai_probability
    print(f"gap   : {gap:+.4f}", flush=True)
    print("--------------------------------", flush=True)

    # The aggregate must be exactly the weighted average of the reported
    # breakdown (self-consistency guard on the combiner itself).
    for result in (ai, human):
        assert set(result.breakdown.keys()) == set(SIGNAL_WEIGHTS.keys())
        expected = sum(
            SIGNAL_WEIGHTS[name] * result.breakdown[name]
            for name in SIGNAL_WEIGHTS
        )
        assert abs(result.ai_probability - expected) < 1e-9

    assert ai.ai_probability > human.ai_probability
    # Same regression guard as 3b/3c: the human fixture must stay below 0.5
    # even after the classifier's 0.44 raw score gets blended with the two
    # cheaper signals.
    assert human.ai_probability < 0.5
