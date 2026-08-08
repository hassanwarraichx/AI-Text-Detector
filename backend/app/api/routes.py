from fastapi import APIRouter

from app.detection.classifier import classifier
from app.models.schemas import DetectRequest, DetectResponse, SegmentScore
from app.preprocessing.chunking import chunk_text
from app.preprocessing.cleaning import clean_text

router = APIRouter()


def _confidence_label(probability: float) -> str:
    # Thresholds documented on DetectResponse.confidence_label in schemas.py.
    if probability < 0.4:
        return "low"
    if probability <= 0.7:
        return "moderate"
    return "high"


@router.post("/detect", response_model=DetectResponse)
def detect(request: DetectRequest) -> DetectResponse:
    cleaned = clean_text(request.text)
    chunks = chunk_text(cleaned)

    segments = [
        SegmentScore(
            start_index=start,
            end_index=end,
            text=chunk,
            ai_probability=classifier.score(chunk),
        )
        for start, end, chunk in chunks
    ]

    aggregate = (
        sum(segment.ai_probability for segment in segments) / len(segments)
        if segments
        else 0.0
    )

    return DetectResponse(
        aggregate_ai_probability=aggregate,
        confidence_label=_confidence_label(aggregate),
        segments=segments,
        input_length_chars=len(request.text),
    )
