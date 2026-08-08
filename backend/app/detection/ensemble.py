import time
from dataclasses import dataclass

from app.detection.classifier import classifier
from app.detection.linguistic import linguistic
from app.detection.statistical import statistical

# --- Signal weights. REASONABLE-GUESS PLACEHOLDER — calibrate in Phase 5,
# same caveat as the Phase 2/3 normalization constants.
# Rationale (documented decision):
#   - classifier (0.5): historically the largest gap between AI and human
#     fixtures, but carries the known false-positive risk (it once scored a
#     clearly human paragraph 0.99). Weighted highest, but NOT dominant — the
#     other two signals keep it from running away.
#   - statistical (0.3): separated better than linguistic in the Phase 3b/3c
#     numbers (gap +0.377 vs +0.330), so it outranks linguistic.
#   - linguistic (0.2): weakest separator, but free (sub-ms, no model) and a
#     useful sanity signal, so it keeps a non-zero seat.
SIGNAL_WEIGHTS: dict[str, float] = {
    "classifier": 0.5,
    "statistical": 0.3,
    "linguistic": 0.2,
}


@dataclass(frozen=True)
class EnsembleResult:
    """Structured output of a single-chunk ensemble evaluation.

    ``breakdown`` holds each signal's raw 0.0-1.0 score keyed by signal name;
    ``ai_probability`` is their weighted average. ``timing_seconds`` holds the
    wall-clock time spent in each signal's ``score()`` call for this chunk
    (includes one-time model load and tokenization — unlike each signal's
    ``last_inference_seconds``, which only covers the model forward pass and
    omits tokenization).
    """

    ai_probability: float
    breakdown: dict[str, float]
    timing_seconds: dict[str, float]


class EnsembleSignal:
    """Combiner over the three signals — weighted average, not a mean.

    Not a lazy singleton (nothing to load itself): it delegates to the shared
    ``ClassifierSignal`` / ``StatisticalSignal`` singletons, which own their
    own lazy model loading. ``score(text)`` returns an ``EnsembleResult`` so
    the per-signal breakdown survives to the API schema instead of being
    averaged away.
    """

    signal_names = ("classifier", "statistical", "linguistic")

    def __init__(self) -> None:
        self._impl = {
            "classifier": classifier,
            "statistical": statistical,
            "linguistic": linguistic,
        }

    def score(self, text: str) -> EnsembleResult:
        breakdown: dict[str, float] = {}
        timing_seconds: dict[str, float] = {}
        for name, signal in self._impl.items():
            started = time.perf_counter()
            breakdown[name] = signal.score(text)
            timing_seconds[name] = time.perf_counter() - started
        weighted = sum(
            SIGNAL_WEIGHTS[name] * breakdown[name] for name in self.signal_names
        )
        return EnsembleResult(
            ai_probability=weighted,
            breakdown=breakdown,
            timing_seconds=timing_seconds,
        )


ensemble = EnsembleSignal()
