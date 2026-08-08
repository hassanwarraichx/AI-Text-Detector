import pathlib

from app.detection.linguistic import LinguisticSignal

FIXTURES_DIR = pathlib.Path(__file__).resolve().parents[1] / "eval" / "fixtures"

AI_TEXT = (FIXTURES_DIR / "ai_generated.txt").read_text().strip()
HUMAN_TEXT = (FIXTURES_DIR / "human_casual.txt").read_text().strip()

# Reference scores on record from earlier phases:
#   classifier  (Phase 3a): AI=0.99998  human=0.43758
#   statistical (Phase 3b): AI=0.6949   human=0.3178
CLASSIFIER_HUMAN_SCORE = 0.43758


def test_linguistic_signal_scores_and_reports_features():
    signal = LinguisticSignal()

    ai = {
        "mattr": signal.mattr(AI_TEXT),
        "cv": signal.sentence_length_cv(AI_TEXT),
        "dm": signal.discourse_marker_frequency(AI_TEXT),
        "comma": signal.comma_to_sentence_ratio(AI_TEXT),
        "score": signal.score(AI_TEXT),
    }
    human = {
        "mattr": signal.mattr(HUMAN_TEXT),
        "cv": signal.sentence_length_cv(HUMAN_TEXT),
        "dm": signal.discourse_marker_frequency(HUMAN_TEXT),
        "comma": signal.comma_to_sentence_ratio(HUMAN_TEXT),
        "score": signal.score(HUMAN_TEXT),
    }
    inference_s = signal.last_inference_seconds

    print("\n--- LinguisticSignal (no model) comparison ---", flush=True)
    print(
        f"AI    : mattr={ai['mattr']:.4f} sent_cv={ai['cv']:.4f} "
        f"dm_per100w={ai['dm']:.2f} comma/sent={ai['comma']:.2f} "
        f"score={ai['score']:.4f}",
        flush=True,
    )
    print(
        f"human : mattr={human['mattr']:.4f} sent_cv={human['cv']:.4f} "
        f"dm_per100w={human['dm']:.2f} comma/sent={human['comma']:.2f} "
        f"score={human['score']:.4f}",
        flush=True,
    )
    print(f"gap   : {ai['score'] - human['score']:+.4f}", flush=True)
    print(
        f"inference: {inference_s*1000:.2f} ms  "
        f"(classifier human was {CLASSIFIER_HUMAN_SCORE:.4f})",
        flush=True,
    )
    print(
        "directions observed on these fixtures: "
        "AI lower mattr? "
        f"{ai['mattr'] < human['mattr']} | AI lower sent_cv? {ai['cv'] < human['cv']} | "
        "AI higher dm? "
        f"{ai['dm'] > human['dm']} | AI higher comma ratio? {ai['comma'] > human['comma']}",
        flush=True,
    )
    print("---------------------------------------------", flush=True)

    assert ai["score"] > human["score"]
    # The classifier scored this same human paragraph 0.4376; the linguistic
    # signal must also keep it on the human side of 0.5 (no 0.99 failure mode).
    assert human["score"] < 0.5
