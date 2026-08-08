# AI Text Detector

Scaffolding for an AI-generated text detection service.

## Project structure

```
backend/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI app, GET /health
│   ├── api/               # API routes (future)
│   ├── core/config.py     # pydantic-settings config from .env
│   ├── detection/         # detection logic (future)
│   ├── preprocessing/     # text preprocessing (future)
│   └── models/            # ML models (future)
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

## Run tests

```bash
pytest
```

## Run with Docker

```bash
docker build -t ai-text-detector backend/
docker run -p 8000:8000 ai-text-detector
```
