import logging
import math
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.core.config import settings
from app.preprocessing.chunking import SENTENCE_RE
from app.preprocessing.cleaning import clean_text

logger = logging.getLogger(__name__)

MODEL_NAME = "gpt2"  # small 124M causal LM, deliberately NOT gpt2-medium/large

# --- Normalization constants. REASONABLE-GUESS PLACEHOLDER — calibrate in
# Phase 5, same caveat as the Phase 2 confidence_label thresholds.
# These map unbounded (perplexity) / unbounded-above (burstiness) quantities
# into [0, 1] AI-probability-like scores via sigmoids.
PERPLEXITY_MIDPOINT = 60.0  # gpt2-124M perplexity of ordinary English ~ 20-100
PERPLEXITY_SCALE = 40.0
BURSTINESS_MIDPOINT = 0.4  # typical coefficient of variation of sentence ppl
BURSTINESS_SCALE = 0.3

# Perplexity is capped at 1e6 (mean NLL <= ln(1e6)) so exp() can never
# overflow and the downstream sigmoid stays well-behaved.
_MAX_PPL = 1e6
_MAX_MEAN_NLL = math.log(_MAX_PPL)


def _sigmoid(x: float) -> float:
    """Stable sigmoid with argument clamping (math.exp can't overflow)."""
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


class StatisticalSignal:
    """Perplexity + burstiness signal using gpt2 (124M) as a causal LM.

    Lazy-loaded singleton, mirroring ``ClassifierSignal``: importing the
    module (or instantiating) does NOT download/load the model — that happens
    on the first ``score()``/``perplexity()``/``burstiness()`` call, and the
    model is cached for the life of the process. CPU-only, always.
    """

    _instance: "StatisticalSignal | None" = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if not getattr(self, "_initialized", False):
            self._initialized = True
            self._tokenizer = None
            self._model = None
            self._device = None
            self._inference_seconds_acc = 0.0
            self.load_seconds: float | None = None
            self.last_inference_seconds: float | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        started = time.perf_counter()
        # Explicit CPU: targeting free-tier hosting, never assume CUDA.
        self._device = torch.device("cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME, cache_dir=settings.MODEL_CACHE_DIR
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, cache_dir=settings.MODEL_CACHE_DIR
        )
        self._model.to(self._device)
        self._model.eval()
        self.load_seconds = time.perf_counter() - started
        logger.info(
            "Statistical model %s loaded on CPU in %.2fs (%.1f MB)",
            MODEL_NAME,
            self.load_seconds,
            self._model.get_memory_footprint() / (1024 * 1024),
        )

    @staticmethod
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

    def _mean_nll(self, text: str) -> float:
        """Mean per-token negative log-likelihood (nats/token) under gpt2.

        Standard causal-LM evaluation: predict each token given its preceding
        context, drop the first token (it has no context). Computed entirely in
        log-space; no probabilities are materialized, so nothing can overflow.
        """
        encoded = self._tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )
        input_ids = encoded["input_ids"].to(self._device)
        if input_ids.numel() <= 1:
            return 0.0

        started = time.perf_counter()
        with torch.no_grad():
            logits = self._model(input_ids).logits  # [B, T, V]
        self._inference_seconds_acc += time.perf_counter() - started

        log_probs = torch.log_softmax(logits.float(), dim=-1)
        token_log_probs = (
            log_probs[0, :-1, :]
            .gather(1, input_ids[0, 1:].unsqueeze(1))
            .squeeze(1)
        )
        return float((-token_log_probs).mean())

    def perplexity(self, text: str) -> float:
        """Perplexity = exp(mean per-token NLL). Lower = more predictable."""
        self._load()
        self._inference_seconds_acc = 0.0
        cleaned = clean_text(text)
        mean_nll = self._mean_nll(cleaned)
        self.last_inference_seconds = self._inference_seconds_acc
        return math.exp(min(max(mean_nll, 0.0), _MAX_MEAN_NLL))

    def burstiness(self, text: str) -> float:
        """Coefficient of variation (CV) of per-sentence perplexity.

        Formula (documented): CV = population_std(sentence_ppls) / mean.
        Each sentence is scored in isolation (its tokens predicted with no
        cross-sentence context), which is the standard burstiness setup.
        Population stdev (``pstdev``) is used rather than sample stdev because
        sentence counts are small and we want raw dispersion. AI text tends to
        be stylistically uniform (low CV); human text varies (high CV).
        """
        self._load()
        self._inference_seconds_acc = 0.0
        sentences = self._split_sentences(clean_text(text))
        pps: list[float] = []
        for sentence in sentences:
            mean_nll = self._mean_nll(sentence)
            if mean_nll > 0:
                pps.append(math.exp(min(mean_nll, _MAX_MEAN_NLL)))
        self.last_inference_seconds = self._inference_seconds_acc
        if len(pps) <= 1:
            return 0.0
        mean = statistics.fmean(pps)
        std = statistics.pstdev(pps)
        return std / mean if mean > 0 else 0.0

    def score(self, text: str) -> float:
        """Combine perplexity + burstiness into a 0.0-1.0 AI-probability.

        Lower perplexity and lower burstiness push toward AI (higher score);
        higher / more bursty push toward human. Both components are sigmoid
        normalized around the REASONABLE-GUESS placeholders above, then
        averaged. Pending Phase 5 calibration.
        """
        self._load()
        self._inference_seconds_acc = 0.0
        started = time.perf_counter()

        cleaned = clean_text(text)
        mean_nll = self._mean_nll(cleaned)
        ppl = math.exp(min(max(mean_nll, 0.0), _MAX_MEAN_NLL))

        sentences = self._split_sentences(cleaned)
        pps: list[float] = []
        for sentence in sentences:
            sentence_nll = self._mean_nll(sentence)
            if sentence_nll > 0:
                pps.append(math.exp(min(sentence_nll, _MAX_MEAN_NLL)))
        if len(pps) > 1:
            mean = statistics.fmean(pps)
            std = statistics.pstdev(pps)
            burst = std / mean if mean > 0 else 0.0
        else:
            burst = 0.0

        self.last_inference_seconds = time.perf_counter() - started
        logger.info(
            "StatisticalSignal scored %d sentences in %.3fs (ppl=%.2f burstiness=%.3f)",
            len(sentences),
            self.last_inference_seconds,
            ppl,
            burst,
        )

        ppl_component = _sigmoid((PERPLEXITY_MIDPOINT - ppl) / PERPLEXITY_SCALE)
        burst_component = _sigmoid(
            (BURSTINESS_MIDPOINT - burst) / BURSTINESS_SCALE
        )
        return (ppl_component + burst_component) / 2.0


statistical = StatisticalSignal()
