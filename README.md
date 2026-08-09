# AI Text Detector

Scaffolding for an AI-generated text detection service.

## Project structure

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI app, GET /health
│   ├── api/routes.py      # POST /detect (async job), GET /detect/{job_id}
│   ├── core/
│   │   ├── config.py      # pydantic-settings config from .env
│   │   └── jobs.py        # in-memory job store (see limitation below)
│   ├── detection/         # classifier, statistical, linguistic + ensemble
│   ├── preprocessing/     # text preprocessing
│   └── models/schemas.py  # pydantic request/response models
├── tests/                 # pytest suite
├── requirements.txt
├── .env.example
└── Dockerfile
```

## Setup

```bash
cd backend

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
```

## Run the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Verify it works:

```bash
curl http://127.0.0.1:8000/health
# {"status":"ok"}
```

## API

`POST /detect` no longer blocks until scoring finishes — multi-chunk requests
take 20-25s (classifier inference dominates), so detection now runs in the
background. The endpoint returns immediately with a job ID, and you poll
`GET /detect/{job_id}` for the result.

### POST /detect — create a job

Request body: `{"text": "<text to analyze>"}` (1-50,000 characters).

Returns `202 Accepted`:

```json
{"job_id": "3f2a...", "status": "pending"}
```

The job progresses `pending -> running -> completed | failed`.

### GET /detect/{job_id} — poll for the result

While the job runs:

```json
{"job_id": "3f2a...", "status": "running", "result": null, "error": null}
```

On completion, `status` is `"completed"` and `result` holds the detection
response (the same shape as the old synchronous call):

```json
{
  "aggregate_ai_probability": 0.65,
  "confidence_label": "moderate",
  "segments": [
    {
      "start_index": 0,
      "end_index": 1918,
      "text": "...",
      "ai_probability": 0.848,
      "signal_breakdown": {"classifier": 0.99, "statistical": 0.76, "linguistic": 0.59}
    }
  ],
  "input_length_chars": 4318
}
```

On failure, `status` is `"failed"` and `error` carries the message (an
exception in any stage of the multi-model pipeline is caught and surfaced, not
silently dropped). Unknown job IDs return `404`.

```bash
# Create a job
curl -X POST http://127.0.0.1:8000/detect \
  -H "Content-Type: application/json" \
  -d '{"text":"Insert text to analyze here."}'
# {"job_id":"...","status":"pending"}

# Poll it
curl http://127.0.0.1:8000/detect/<job_id>
```

> **Job store limitation:** jobs live in an in-memory store. They do not
> survive a server restart and do not work across processes or worker
> replicas. This is an explicit, accepted limitation of the current design.

> **Confidence labels & calibration (Phase 5c):** `aggregate_ai_probability`
> and `confidence_label` are now **calibrated**, not placeholders. The raw
> ensemble weighted average (which Phase 5b measured to over-predict AI below
> ~0.5 and under-predict above ~0.5) is passed through an isotonic-regression
> calibrator — `app/detection/calibration.py`, fit by `eval/fit_calibration.py`
> on a stratified 300-example calibration batch and validated on a held-out
> 200-example batch — so the reported probability is an honest P(text is AI).
> The confidence bands are real, calibrated values:
>
> | label    | calibrated P(AI) |
> | -------- | ---------------- |
> | low      | < 0.4            |
> | moderate | 0.4 – 0.7        |
> | high     | > 0.7            |
>
> Measured on the held-out validation batch (calibrated threshold 0.5):
> accuracy **0.92**, F1 **0.924**, ROC-AUC **0.985** (raw 0.989; ROC-AUC is
> ~unchanged by calibration — the isotonic map is monotone and preserves
> ranking up to plateau ties). Calibration cut the mean-absolute calibration
> error on validation from 0.209 (raw) to 0.054 (calibrated), a 3.9x
> improvement on data the fit never saw. Honest scope: the calibrator is fit
> on 300 examples and validated on a fresh 200 — real validation of this
> detector's calibration, but a small sample, not a full-dataset fit.
> Per-segment `ai_probability` is intentionally left as the raw ensemble
> output (the calibrator was fit and validated on aggregate scores).

## Run tests

```bash
pytest                 # full suite (loads real ML models; several minutes)
pytest -m "not slow"   # fast subset (no model loads)
```

## Run with Docker

```bash
docker build -t ai-text-detector backend/
docker run -p 8000:8000 ai-text-detector
```
