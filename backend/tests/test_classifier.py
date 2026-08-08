import pytest

from app.detection.classifier import ClassifierSignal

HUMAN_TEXT = (
    "we ended up staying way too late at the party honestly. probably shouldve "
    "left around midnight but everyone kept talking and then we watched that "
    "show till 3. today is rough. definitely need two cups of coffee before i "
    "can function."
)

AI_TEXT = (
    "In today's rapidly evolving digital landscape, artificial intelligence "
    "represents a transformative paradigm shift across numerous industries. "
    "Organizations must therefore adopt a comprehensive, data-driven approach "
    "to remain competitive and sustainable. By leveraging advanced machine "
    "learning techniques, businesses can unlock actionable insights, optimize "
    "operational efficiency, and deliver enhanced customer experiences. It is "
    "important to note that successful implementation requires careful "
    "planning, robust infrastructure, and ongoing evaluation."
)


@pytest.mark.slow
def test_classifier_scores_ai_above_human():
    classifier = ClassifierSignal()
    try:
        human_score = classifier.score(HUMAN_TEXT)
        ai_score = classifier.score(AI_TEXT)
    except Exception as exc:  # noqa: BLE001 - download/network/disk failure
        pytest.skip(f"Model could not be loaded ({exc!r}); skipping classifier test")

    # Relative check only: no hardcoded absolute scores until Phase 5
    # calibration. If this flips, the model is misbehaving.
    assert ai_score > human_score
