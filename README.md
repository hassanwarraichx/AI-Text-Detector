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
