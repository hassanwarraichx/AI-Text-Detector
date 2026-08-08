import logging
import time

from fastapi import APIRouter

from app.detection.ensemble import EnsembleSignal
from app.models.schemas import DetectRequest, DetectResponse, SegmentScore
from app.preprocessing.chunking import chunk_text
from app.preprocessing.cleaning import clean_text

logger = logging.getLogger(__name__)

router = APIRouter()

ensemble = EnsembleSignal()

_SIGNAL_NAMES = ensemble.signal_names


def _confidence_label(probability: float) -> str:
    # Thresholds documented on DetectResponse.confidence_label in schemas.py.
    if probability < 0.4:
        return "low"
    if probability <= 0.7:
        return "moderate"
    return "high"


@router.post("/detect", response_model=DetectResponse)
def detect(request: DetectRequest) -> DetectResponse:
    started = time.perf_counter()
    cleaned = clean_text(request.text)
    chunks = chunk_text(cleaned)

    signal_timing = {name: 0.0 for name in _SIGNAL_NAMES}
    segments = []
    for start, end, chunk in chunks:
        result = ensemble.score(chunk)
        for name in _SIGNAL_NAMES:
            signal_timing[name] += result.timing_seconds[name]
        segments.append(
            SegmentScore(
                start_index=start,
                end_index=end,
                text=chunk,
                ai_probability=result.ai_probability,
                signal_breakdown=result.breakdown,
            )
        )

    aggregate = (
        sum(segment.ai_probability for segment in segments) / len(segments)
        if segments
        else 0.0
    )

    total_seconds = time.perf_counter() - started
    logger.info(
        "detect request: %d chunks in %.2fs total (classifier=%.2fs "
        "statistical=%.2fs linguistic=%.2fs; aggregate=%.4f)",
        len(segments),
        total_seconds,
        signal_timing["classifier"],
        signal_timing["statistical"],
        signal_timing["linguistic"],
        aggregate,
    )

    return DetectResponse(
        aggregate_ai_probability=aggregate,
        confidence_label=_confidence_label(aggregate),
        segments=segments,
        input_length_chars=len(request.text),
    )
