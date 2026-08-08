import pathlib
import time

from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.cleaning import clean_text

client = TestClient(app)

FIXTURES_DIR = pathlib.Path(__file__).resolve().parents[1] / "eval" / "fixtures"

EXPECTED_SIGNALS = {"classifier", "statistical", "linguistic"}


def _assert_signal_breakdown(segment: dict) -> None:
    breakdown = segment["signal_breakdown"]
    assert set(breakdown.keys()) == EXPECTED_SIGNALS
    for value in breakdown.values():
        assert 0.0 <= value <= 1.0


def test_detect_normal_multisentence_returns_shaped_response():
    text = (
        "This is the first sentence. And here is a second one! "
        "Is this a third sentence? Yes, indeed."
    )
    response = client.post("/detect", json={"text": text})

    assert response.status_code == 200
    body = response.json()

    assert body["confidence_label"] in {"low", "moderate", "high"}
    assert 0.0 <= body["aggregate_ai_probability"] <= 1.0
    assert body["input_length_chars"] == len(text)
    assert len(body["segments"]) >= 1

    cleaned = clean_text(text)
    for segment in body["segments"]:
        assert 0 <= segment["start_index"] <= segment["end_index"] <= len(cleaned)
        assert cleaned[segment["start_index"] : segment["end_index"]] == segment["text"]
        assert 0.0 <= segment["ai_probability"] <= 1.0
        _assert_signal_breakdown(segment)

    starts = [segment["start_index"] for segment in body["segments"]]
    ends = [segment["end_index"] for segment in body["segments"]]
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


def test_detect_exact_max_length_is_allowed():
    response = client.post("/detect", json={"text": "a" * 50_000})
    assert response.status_code == 200


def test_detect_short_single_sentence_returns_one_segment():
    text = "Just one short sentence here."
    response = client.post("/detect", json={"text": text})

    assert response.status_code == 200
    body = response.json()

    assert len(body["segments"]) == 1
    segment = body["segments"][0]
    assert segment["start_index"] == 0
    assert segment["end_index"] == len(clean_text(text))
    assert segment["text"] == clean_text(text)
    assert body["aggregate_ai_probability"] == segment["ai_probability"]
    _assert_signal_breakdown(segment)


def test_detect_multichunk_reports_total_wallclock():
    """End-to-end multi-chunk request; the reported wall-clock is the number
    that matters for real-latency judgment. Synthetic fixture: the AI and
    human paragraphs repeated to exceed one 2000-char chunk."""
    text = (FIXTURES_DIR / "long_document.txt").read_text().strip()

    started = time.perf_counter()
    response = client.post("/detect", json={"text": text})
    elapsed = time.perf_counter() - started

    assert response.status_code == 200
    body = response.json()
    segments = body["segments"]
    assert len(segments) >= 2

    aggregate = body["aggregate_ai_probability"]
    assert 0.0 <= aggregate <= 1.0
    assert body["confidence_label"] in {"low", "moderate", "high"}
    assert body["input_length_chars"] == len(text)
    for segment in segments:
        _assert_signal_breakdown(segment)

    print(
        f"\n[timing] /detect multi-chunk: {len(segments)} chunks, "
        f"{len(text)} chars -> total wall-clock {elapsed:.2f}s "
        f"(aggregate={aggregate:.4f}, label={body['confidence_label']})",
        flush=True,
    )
