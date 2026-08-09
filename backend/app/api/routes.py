import logging
import time

from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from app.core.jobs import job_store
from app.detection.calibration import calibrate
from app.detection.ensemble import EnsembleSignal
from app.models.schemas import (
    DetectRequest,
    DetectResponse,
    JobCreatedResponse,
    JobStatusResponse,
    SegmentScore,
)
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


def _run_detection(job_id: str, text: str) -> None:
    """Background task: run clean_text -> chunk_text -> per-chunk ensemble.

    This is Phase 3d's synchronous pipeline, moved into the background. Marks
    the job ``running``, then ``completed`` (with the DetectResponse) or
    ``failed`` (with the error message). An unhandled exception must never
    leave a job hanging in ``running`` forever — multi-model pipelines can
    fail in many ways, and those failures must be visible to the caller.
    """
    job_store.update(job_id, status="running")
    started = time.perf_counter()
    try:
        cleaned = clean_text(text)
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
        # Phase 5c: the ensemble's weighted average is not a probability
        # (Phase 5b measured it mis-calibrated at both ends of the scale), so
        # map it through the fitted isotonic calibrator. Only the aggregate is
        # calibrated; per-segment ai_probability stays the raw ensemble output
        # (the calibrator was fit and validated on aggregate scores).
        calibrated = calibrate(aggregate)

        total_seconds = time.perf_counter() - started
        logger.info(
            "detect job %s: %d chunks in %.2fs total (classifier=%.2fs "
            "statistical=%.2fs linguistic=%.2fs; raw=%.4f calibrated=%.4f)",
            job_id,
            len(segments),
            total_seconds,
            signal_timing["classifier"],
            signal_timing["statistical"],
            signal_timing["linguistic"],
            aggregate,
            calibrated,
        )

        job_store.update(
            job_id,
            status="completed",
            result=DetectResponse(
                aggregate_ai_probability=calibrated,
                confidence_label=_confidence_label(calibrated),
                segments=segments,
                input_length_chars=len(text),
            ),
        )
    except Exception as exc:  # noqa: BLE001 - surface any pipeline failure
        logger.exception("detect job %s failed", job_id)
        job_store.update(job_id, status="failed", error=str(exc))


@router.post(
    "/detect",
    response_model=JobCreatedResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_detect_job(
    request: DetectRequest, background_tasks: BackgroundTasks
) -> JobCreatedResponse:
    """Validate the request, enqueue detection, and return a job ID at once.

    Detection runs in the background (multi-chunk requests measured at
    20-25s); the caller polls GET /detect/{job_id} for the result.
    """
    job_id = job_store.create()
    background_tasks.add_task(_run_detection, job_id, request.text)
    return JobCreatedResponse(job_id=job_id, status="pending")


@router.get("/detect/{job_id}", response_model=JobStatusResponse)
def get_detect_job(job_id: str) -> JobStatusResponse:
    job = job_store.fetch(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"job {job_id} not found",
        )
    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        result=job["result"],
        error=job["error"],
    )
