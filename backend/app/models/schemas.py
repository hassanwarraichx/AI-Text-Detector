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
    ai_probability: float = Field(ge=0.0, le=1.0)


class DetectResponse(BaseModel):
    # Confidence-label thresholds (documented decision):
    #   low       p <  0.4
    #   moderate  0.4 <= p <= 0.7
    #   high      p >  0.7
    aggregate_ai_probability: float = Field(ge=0.0, le=1.0)
    confidence_label: str
    segments: list[SegmentScore]
    input_length_chars: int = Field(ge=0)
