from fastapi.testclient import TestClient

from app.main import app
from app.preprocessing.cleaning import clean_text

client = TestClient(app)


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
