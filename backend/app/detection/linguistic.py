import logging
import math
import re
import statistics
import time

from app.preprocessing.chunking import SENTENCE_RE
from app.preprocessing.cleaning import clean_text

logger = logging.getLogger(__name__)

# --- Normalization constants. REASONABLE-GUESS PLACEHOLDER — calibrate in
# Phase 5, same caveat as Phase 3b's statistical constants and Phase 2's
# confidence_label thresholds. Each feature is normalized independently with a
# sigmoid, then the components are averaged.
#
# Feature directions (documented, same convention as Phase 3b):
#   - MATTR: LOWER vocabulary variety  -> AI  (higher score)
#   - sentence-length CV: LOWER variance -> AI (uniform style)
#   - discourse-marker frequency: HIGHER -> AI (formulaic transitions)
#   - comma-to-sentence ratio: HIGHER   -> AI (longer, more complex sentences)
MATTR_MIDPOINT = 0.75  # typical MATTR(50) range for English ~ 0.6-0.9
MATTR_SCALE = 0.1
SENT_LEN_CV_MIDPOINT = 0.4  # same quantity family as 3b's burstiness midpoint
SENT_LEN_CV_SCALE = 0.3
DISCOURSE_MARKER_MIDPOINT = 0.3  # occurrences per 100 words
DISCOURSE_MARKER_SCALE = 0.5
COMMA_MIDPOINT = 1.5  # commas per sentence
COMMA_SCALE = 1.0

MATTR_WINDOW = 50

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Short, documented heuristic list of "AI-sounding" discourse markers. NOT
# exhaustive — a deliberate sample of formulaic transitions that human casual
# writing rarely produces. Case-insensitive, word-boundary matched.
DISCOURSE_MARKERS = [
    r"moreover",
    r"furthermore",
    r"in conclusion",
    r"additionally",
    r"in today's",
    r"it's important to note",
    r"it is important to note",
]
_DISCOURSE_PATTERNS = [
    re.compile(rf"\b{m}\b", re.IGNORECASE) for m in DISCOURSE_MARKERS
]


def _sigmoid(x: float) -> float:
    """Stable sigmoid with argument clamping (math.exp can't overflow)."""
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _split_sentences(text: str) -> list[str]:
    """Split cleaned text on sentence boundaries (reuses chunking's regex)."""
    sentences = []
    start = 0
    for match in SENTENCE_RE.finditer(text):
        end = match.end()
        sentences.append(text[start:end])
        start = end
    if start < len(text):
        sentences.append(text[start:])
    return [s for s in sentences if s.strip()]


def _words(text: str) -> list[str]:
    """Lowercased word tokens (case-folded for vocabulary measurement)."""
    return [w.lower() for w in _WORD_RE.findall(text)]


class LinguisticSignal:
    """Pure text-statistics signal — no model, no download, near-instant.

    Deliberately NOT a lazy singleton (unlike ClassifierSignal /
    StatisticalSignal): there is no model to load once. It keeps the same
    ``score(text: str) -> float`` interface so the Phase 3d ensemble can treat
    all three signals uniformly. ``load_seconds`` is kept as 0.0 for interface
    parity; ``last_inference_seconds`` reports the actual compute time.
    """

    def __init__(self) -> None:
        self.load_seconds: float = 0.0  # no model to load
        self.last_inference_seconds: float = 0.0

    def mattr(self, text: str) -> float:
        """Moving-average type-token ratio over a 50-word window.

        WHY not raw TTR: raw TTR is length-sensitive — a text's type count
        saturates as word count grows (frequent function words repeat), so raw
        TTR systematically DROPS with length. Comparing raw TTR across texts
        of different lengths is therefore misleading (a long varied text can
        look "less diverse" than a short repetitive one). MATTR averages raw
        TTR over fixed-size windows, giving a length-normalized vocabulary
        measure. For texts under the window size it falls back to raw TTR.
        """
        words = _words(clean_text(text))
        n = len(words)
        if n == 0:
            return 0.0
        if n <= MATTR_WINDOW:
            return len(set(words)) / n
        ttrs = []
        for i in range(n - MATTR_WINDOW + 1):
            window = words[i : i + MATTR_WINDOW]
            ttrs.append(len(set(window)) / MATTR_WINDOW)
        return sum(ttrs) / len(ttrs)

    def sentence_length_cv(self, text: str) -> float:
        """Coefficient of variation of word counts across sentences.

        Formula: CV = population_stdev(sentence_word_counts) / mean — the same
        statistic as Phase 3b's burstiness, but on word count instead of
        perplexity. Human writing tends to vary sentence length (some short
        fragments, some long runs); AI text tends to be uniform. Low CV pushes
        toward AI. Population stdev for small samples, matching 3b.
        """
        sentences = _split_sentences(clean_text(text))
        counts = [len(_words(s)) for s in sentences]
        if len(counts) <= 1:
            return 0.0
        mean = statistics.fmean(counts)
        if mean == 0:
            return 0.0
        return statistics.pstdev(counts) / mean

    def discourse_marker_frequency(self, text: str) -> float:
        """Occurrences of the heuristic discourse-marker list per 100 words."""
        cleaned = clean_text(text)
        words = _words(cleaned)
        if not words:
            return 0.0
        count = sum(
            len(pattern.findall(cleaned)) for pattern in _DISCOURSE_PATTERNS
        )
        return count / len(words) * 100.0

    def comma_to_sentence_ratio(self, text: str) -> float:
        """Total commas divided by number of sentences."""
        cleaned = clean_text(text)
        sentences = _split_sentences(cleaned)
        if not sentences:
            return 0.0
        return cleaned.count(",") / len(sentences)

    def score(self, text: str) -> float:
        """Combine the four features into a 0.0-1.0 AI-probability.

        Each feature is sigmoid-normalized around its REASONABLE-GUESS
        midpoint (see module constants for the direction of each), then the
        four components are averaged. Pending Phase 5 calibration.
        """
        started = time.perf_counter()

        m = self.mattr(text)
        cv = self.sentence_length_cv(text)
        dm = self.discourse_marker_frequency(text)
        comma = self.comma_to_sentence_ratio(text)

        self.last_inference_seconds = time.perf_counter() - started
        logger.info(
            "LinguisticSignal scored in %.4fs (mattr=%.3f cv=%.3f dm=%.2f comma=%.2f)",
            self.last_inference_seconds,
            m,
            cv,
            dm,
            comma,
        )

        mattr_component = _sigmoid((MATTR_MIDPOINT - m) / MATTR_SCALE)
        cv_component = _sigmoid(
            (SENT_LEN_CV_MIDPOINT - cv) / SENT_LEN_CV_SCALE
        )
        dm_component = _sigmoid(
            (dm - DISCOURSE_MARKER_MIDPOINT) / DISCOURSE_MARKER_SCALE
        )
        comma_component = _sigmoid(
            (comma - COMMA_MIDPOINT) / COMMA_SCALE
        )
        return (
            mattr_component + cv_component + dm_component + comma_component
        ) / 4.0


linguistic = LinguisticSignal()
