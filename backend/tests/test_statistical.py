import pathlib

import pytest

from app.detection.statistical import StatisticalSignal

FIXTURES_DIR = pathlib.Path(__file__).resolve().parents[1] / "eval" / "fixtures"

AI_TEXT = (FIXTURES_DIR / "ai_generated.txt").read_text().strip()
HUMAN_TEXT = (FIXTURES_DIR / "human_casual.txt").read_text().strip()

# Reference scores from Phase 3a live testing (deberta classifier, fp32).
CLASSIFIER_AI_SCORE = 0.99998
CLASSIFIER_HUMAN_SCORE = 0.43758


@pytest.mark.slow
def test_statistical_signal_orders_ai_above_human():
    signal = StatisticalSignal()
    try:
        ai_ppl = signal.perplexity(AI_TEXT)
        ai_burst = signal.burstiness(AI_TEXT)
        ai_score = signal.score(AI_TEXT)
        human_ppl = signal.perplexity(HUMAN_TEXT)
        human_burst = signal.burstiness(HUMAN_TEXT)
        human_score = signal.score(HUMAN_TEXT)
    except Exception as exc:  # noqa: BLE001 - download/network/disk failure
        pytest.skip(f"gpt2 could not be loaded ({exc!r}); skipping statistical test")

    print("\n--- StatisticalSignal (gpt2-124M) comparison ---", flush=True)
    print(
        f"AI    : ppl={ai_ppl:8.2f} burstiness={ai_burst:.3f} score={ai_score:.4f}",
        flush=True,
    )
    print(
        f"human : ppl={human_ppl:8.2f} burstiness={human_burst:.3f} score={human_score:.4f}",
        flush=True,
    )
    print(f"gap   : {ai_score - human_score:+.4f}", flush=True)
    print(
        f"classifier reference (Phase 3a): AI={CLASSIFIER_AI_SCORE:.4f} "
        f"human={CLASSIFIER_HUMAN_SCORE:.4f}",
        flush=True,
    )
    print("--------------------------------", flush=True)

    assert ai_score > human_score
    # The whole point of this signal is to NOT repeat the classifier's failure
    # mode where a clearly human text scored 0.99. The casual human paragraph
    # must land on the human side of 0.5.
    assert human_score < 0.5
