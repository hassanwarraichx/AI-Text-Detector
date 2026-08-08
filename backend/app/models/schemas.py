from pydantic import BaseModel, Field, field_validator

MAX_TEXT_LENGTH = 50_000


class DetectRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        if len(value) > MAX_TEXT_LENGTH:
            raise ValueError(
                f"text must be at most {MAX_TEXT_LENGTH} characters "
                f"(received {len(value)})"
            )
        return value


class SegmentScore(BaseModel):
    start_index: int = Field(ge=0)
    end_index: int = Field(ge=0)
    text: str
    # ai_probability is the Phase 3d ensemble's weighted output (classifier
    # 0.5, statistical 0.3, linguistic 0.2), not a single signal.
    ai_probability: float = Field(ge=0.0, le=1.0)
    # Per-signal raw scores for this segment, keyed by signal name:
    # {"classifier": float, "statistical": float, "linguistic": float}.
    # Kept separate from ai_probability so callers can see the vote breakdown.
    signal_breakdown: dict[str, float]


class DetectResponse(BaseModel):
    # Confidence-label thresholds (documented decision):
    #   low       p <  0.4
    #   moderate  0.4 <= p <= 0.7
    #   high      p >  0.7
    aggregate_ai_probability: float = Field(ge=0.0, le=1.0)
    confidence_label: str
    segments: list[SegmentScore]
    input_length_chars: int = Field(ge=0)


class JobCreatedResponse(BaseModel):
    job_id: str
    status: str  # always "pending" — the job hasn't started yet


class JobStatusResponse(BaseModel):
    job_id: str
    status: str  # one of: pending, running, completed, failed
    result: DetectResponse | None = None
    error: str | None = None
