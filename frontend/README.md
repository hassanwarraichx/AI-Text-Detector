# Frontend — AI Text Detector

Vite + React (JavaScript) + Tailwind CSS UI for the detector backend. Submits
text as a background job, polls for the ensemble result, and shows per-segment
highlights plus a per-signal breakdown.

## Requirements

- Node 24 (installed via nvm here). Ensure it is on your PATH, e.g.:

  ```bash
  export PATH="/home/hassan/.nvm/versions/node/v24.19.0/bin:$PATH"
  ```

## Setup

```bash
npm install
```

## Run (development)

With the backend running on `http://localhost:8000` (see the backend README —
it must be started with the project's Python venv), run:

```bash
npm run dev
```

Open http://localhost:5173. The backend allows requests from this origin via
CORS (see `backend/app/core/config.py` → `CORS_ORIGINS`).

### API base URL

The frontend defaults to `http://localhost:8000`. To point elsewhere, create
`.env` from `.env.example`:

```bash
cp .env.example .env
# VITE_API_BASE_URL=http://localhost:8000
```

Then restart `npm run dev`.

## Test

```bash
npm test          # vitest run (23 tests)
```

## Production build

```bash
npm run build     # outputs to dist/
```

## How it works

1. **Submit**: `POST {base}/detect` with `{text}` → HTTP 202
   `{job_id, status: "pending"}`. The backend runs classification on a
   background thread (the model takes seconds to warm up and per-chunk work is
   slow), so the UI never blocks on the request.
2. **Poll**: `GET {base}/detect/{job_id}` every 2s until the job reaches
   `completed` or `failed`, or a 90s timeout elapses. The poll can be cancelled
   (used when the component unmounts or the user starts over).
3. **Render**: `DetectResponse` contains an aggregate AI probability, a
   confidence label, and segments. Each segment is highlighted green→amber→red
   by its own `ai_probability`, with opacity scaled by the same value. Hovering
   a segment shows its per-signal breakdown (classifier / statistical /
   linguistic votes); clicking pins it. The breakdown panel explains the
   weighted aggregate: classifier 0.5 · statistical 0.3 · linguistic 0.2.

### Segment indices

The backend's `start_index`/`end_index` point into the **cleaned** text, which
is exactly the contiguous concatenation of the returned segment texts (verified
in backend Phase 2: segments tile the cleaned text with no gaps). The frontend
rebuilds that full text and slices at `[start_index, end_index)` to place each
highlight — the same slicing the backend itself does. See
`src/components/HighlightedText.jsx`.

### Layout

- `src/lib/api.js` — API client + polling (`createDetectionJob`, `getJobStatus`,
  `pollUntilDone`, limits). Max text length is 50,000 chars, matching the
  backend.
- `src/lib/highlight.js` — deterministic color math for the heatmap
  (`probColor`, `probAlpha`, `highlightStyle`).
- `src/components/` — `TextInput`, `LoadingState`, `HighlightedText`,
  `BreakdownPanel`, `Disclaimer`.
- `src/App.jsx` — state machine (`idle|submitting|polling|done|error`).
- `src/App.test.jsx`, `src/lib/api.test.js`, `src/lib/highlight.test.js` —
  unit tests (Vitest + Testing Library, fetch is mocked).
