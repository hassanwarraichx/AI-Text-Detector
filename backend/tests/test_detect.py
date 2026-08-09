import pathlib
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.cleaning import clean_text

client = TestClient(app)

FIXTURES_DIR = pathlib.Path(__file__).resolve().parents[1] / "eval" / "fixtures"

EXPECTED_SIGNALS = {"classifier", "statistical", "linguistic"}

SHORT_TEXT = (
    "This is the first sentence. And here is a second one! "
    "Is this a third sentence? Yes, indeed."
)


def _assert_signal_breakdown(segment: dict) -> None:
    breakdown = segment["signal_breakdown"]
    assert set(breakdown.keys()) == EXPECTED_SIGNALS
    for value in breakdown.values():
        assert 0.0 <= value <= 1.0


def _post_job(text: str) -> dict:
    response = client.post("/detect", json={"text": text})
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "pending"
    assert body["job_id"]
    return body


def _poll_until_terminal(job_id: str, timeout: float = 60.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/detect/{job_id}")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] in {"pending", "running", "completed", "failed"}
        if body["status"] in {"completed", "failed"}:
            return body
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not reach a terminal state within {timeout}s")


def _assert_detect_result_shape(result: dict, original_text: str) -> None:
    assert 0.0 <= result["aggregate_ai_probability"] <= 1.0
    assert result["confidence_label"] in {"low", "moderate", "high"}
    assert result["input_length_chars"] == len(original_text)

    cleaned = clean_text(original_text)
    for segment in result["segments"]:
        assert 0 <= segment["start_index"] <= segment["end_index"] <= len(cleaned)
        assert cleaned[segment["start_index"] : segment["end_index"]] == segment["text"]
        assert 0.0 <= segment["ai_probability"] <= 1.0
        _assert_signal_breakdown(segment)


@pytest.mark.slow
def test_detect_job_completes_with_shaped_response():
    created = _post_job(SHORT_TEXT)
    status = _poll_until_terminal(created["job_id"])

    assert status["status"] == "completed"
    assert status["error"] is None

    result = status["result"]
    _assert_detect_result_shape(result, SHORT_TEXT)

    cleaned = clean_text(SHORT_TEXT)
    starts = [segment["start_index"] for segment in result["segments"]]
    ends = [segment["end_index"] for segment in result["segments"]]
    assert starts[0] == 0
    assert ends[-1] == len(cleaned)
    for i in range(1, len(starts)):
        assert starts[i] == ends[i - 1]


def test_detect_empty_text_returns_422():
    for payload in ({"text": ""}, {"text": "   \n\t  "}):
        response = client.post("/detect", json=payload)
        assert response.status_code == 422
        assert "text" in response.json()["detail"][0]["loc"]


def test_detect_over_max_length_returns_422():
    response = client.post("/detect", json={"text": "a" * 50_001})
    assert response.status_code == 422


@pytest.mark.slow
def test_detect_exact_max_length_is_allowed():
    # 50,000 chars -> ~25 chunks, each scored by the full ensemble
    # (classifier ~8s/chunk). Give this job a long poll timeout.
    text = "a" * 50_000
    created = _post_job(text)
    status = _poll_until_terminal(created["job_id"], timeout=300.0)
    assert status["status"] == "completed"
    assert len(status["result"]["segments"]) >= 1


@pytest.mark.slow
def test_detect_short_single_sentence_returns_one_segment():
    text = "Just one short sentence here."
    created = _post_job(text)
    status = _poll_until_terminal(created["job_id"])
    assert status["status"] == "completed"

    segments = status["result"]["segments"]
    assert len(segments) == 1
    segment = segments[0]
    assert segment["start_index"] == 0
    assert segment["end_index"] == len(clean_text(text))
    assert segment["text"] == clean_text(text)
    # The aggregate is the single segment's raw ensemble score run through the
    # Phase 5c isotonic calibrator (segments themselves stay raw).
    from app.detection.calibration import calibrate
    assert status["result"]["aggregate_ai_probability"] == calibrate(
        segment["ai_probability"]
    )


@pytest.mark.slow
def test_detect_multichunk_reports_total_wallclock():
    """End-to-end multi-chunk job; the reported wall-clock (POST + poll until
    completed) is the real end-to-end latency a client experiences."""
    text = (FIXTURES_DIR / "long_document.txt").read_text().strip()

    started = time.perf_counter()
    created = _post_job(text)
    status = _poll_until_terminal(created["job_id"])
    elapsed = time.perf_counter() - started

    assert status["status"] == "completed"
    result = status["result"]
    _assert_detect_result_shape(result, text)

    segments = result["segments"]
    assert len(segments) >= 2
    print(
        f"\n[timing] /detect job {created['job_id'][:8]} multi-chunk: "
        f"{len(segments)} chunks, {len(text)} chars -> end-to-end wall-clock "
        f"{elapsed:.2f}s (aggregate={result['aggregate_ai_probability']:.4f}, "
        f"label={result['confidence_label']})",
        flush=True,
    )


def test_detect_nonexistent_job_returns_404():
    response = client.get(f"/detect/{uuid.uuid4()}")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


def test_detect_pipeline_failure_marks_job_failed(monkeypatch):
    from app.detection.classifier import classifier

    def _boom(text: str) -> float:
        raise RuntimeError("simulated classifier failure")

    # The ensemble holds the same ClassifierSignal singleton, so patching this
    # method fails the real pipeline — no model is loaded, so the test is fast.
    monkeypatch.setattr(classifier, "score", _boom)

    created = _post_job("This is a short test sentence.")
    status = _poll_until_terminal(created["job_id"], timeout=30.0)
    assert status["status"] == "failed"
    assert status["result"] is None
    assert "simulated classifier failure" in status["error"]
