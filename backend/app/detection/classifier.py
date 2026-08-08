import logging
import time

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

from app.core.config import settings

logger = logging.getLogger(__name__)

MODEL_NAME = "desklib/ai-text-detector-v1.01"

# Truncation limit, verified from the model card's usage example
# (`predict_single_text(..., max_len=768)`). It is NOT the stock DeBERTa
# default of 512 — do not "fix" this back to 512.
MODEL_MAX_LENGTH = 768


class DesklibAIDetectionModel(PreTrainedModel):
    """Custom wrapper required by desklib/ai-text-detector-v1.01.

    The repo ships no modeling code, only weights + config
    (``architectures: ["DesklibAIDetectionModel"]``), so the class must be
    defined locally, mirroring the model card: DeBERTa-v3-large base, mean
    pooling weighted by attention mask, then a single-logit linear head.
    ``forward`` returns ``{"logits": ...}`` like the card's version.
    """

    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.model(input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs[0]

        input_mask_expanded = (
            attention_mask.unsqueeze(-1)
            .expand(last_hidden_state.size())
            .to(last_hidden_state.dtype)
        )
        sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
        sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
        pooled_output = sum_embeddings / sum_mask

        logits = self.classifier(pooled_output)

        output = {"logits": logits}
        if labels is not None:
            loss_fct = nn.BCEWithLogitsLoss()
            output["loss"] = loss_fct(logits.view(-1), labels.float())
        return output


class ClassifierSignal:
    """Lazy-loaded singleton wrapper around the HF classifier.

    Importing this module (or creating the instance) does NOT download the
    model — that only happens on the first ``score()`` call. The loaded
    tokenizer/model are cached for the life of the process so subsequent
    requests skip the load.
    """

    _instance: "ClassifierSignal | None" = None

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
        # fp32 on purpose. fp16 was tried (torch_dtype=torch.float16) and cut
        # memory to ~828 MB but made CPU inference ~30x SLOWER (205s vs ~7s
        # per forward) because this CPU has no fp16 acceleration — torch fell
        # back to a slow emulated path. Revisit only on a CPU with
        # AVX512-BF16/AMX, or if the model moves to GPU.
        self._model = DesklibAIDetectionModel.from_pretrained(
            MODEL_NAME, cache_dir=settings.MODEL_CACHE_DIR
        )
        self._model.to(self._device)
        self._model.eval()
        self.load_seconds = time.perf_counter() - started
        param_dtype = next(self._model.parameters()).dtype
        logger.info(
            "Model %s loaded on CPU in %.2fs (%.1f MB cached, dtype=%s)",
            MODEL_NAME,
            self.load_seconds,
            self._model.get_memory_footprint() / (1024 * 1024),
            param_dtype,
        )

    def score(self, text: str) -> float:
        """Return AI-probability in ``[0.0, 1.0]`` for ``text``."""
        self._load()
        encoded = self._tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=MODEL_MAX_LENGTH,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded["attention_mask"].to(self._device)

        started = time.perf_counter()
        with torch.no_grad():
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            probability = torch.sigmoid(outputs["logits"]).item()
        self.last_inference_seconds = time.perf_counter() - started
        logger.info(
            "Inference for %d tokens took %.3fs",
            int(input_ids.numel()),
            self.last_inference_seconds,
        )
        return float(probability)


classifier = ClassifierSignal()
