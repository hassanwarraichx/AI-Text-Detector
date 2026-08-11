# AI Text Detector — Architecture

## 1. Overview

This service scores a single piece of text and returns an estimate of the
probability that it is machine-generated (`aggregate_ai_probability` in
`[0, 1]`), plus a coarse confidence label. The number is a **probabilistic
estimate, not a verdict**: it is an isotonic-calibrated blend of three
independent signals, and the evaluation below shows it is trustworthy in the
regimes that were tested and deliberately silent about the regimes that could
not be tested (Section 4). The API is intentionally asynchronous — a
multi-chunk request takes ~20–25 s to score, so `POST /detect` returns a
`job_id` immediately and the caller polls `GET /detect/{job_id}`.

The system has three parts: a FastAPI backend (`backend/`), a React frontend
(`frontend/`), and a self-contained evaluation harness (`eval/`) used to build
a RAID-based labeled dataset, fit the calibrator, and measure honest
generalization.

## 2. System architecture

```mermaid
flowchart LR
    subgraph UI["Frontend (React 19 + Vite + Tailwind 4, :5173)"]
        I["Text input"]
        G["ReadingGauge / BreakdownPanel / HighlightedText"]
    end

    subgraph API["Backend (FastAPI, :8000, single uvicorn worker)"]
        P["POST /detect (202 + job_id)"]
        J["JobStore (in-memory, threading.Lock)"]
        R["GET /detect/{job_id} (poll)"]
    end

    subgraph BG["Background task: _run_detection (routes.py)"]
        C["clean_text"]
        CH["chunk_text (2,000 chars, sentence-aligned)"]
        E["EnsembleSignal.score per chunk<br/>classifier 0.5 + statistical 0.3 + linguistic 0.2"]
        A["aggregate = mean of per-chunk ai_probability"]
        CAL["calibrate() — linear interpolation over<br/>calibration_points.json (18 isotonic points)"]
    end

    I --> P
    P -->|"background_tasks.add_task"| BG
    BG --> J
    J --> R
    R --> G
```

The concrete request flow, exactly as implemented:

1. `POST /detect` validates the request, creates a job in `pending` state, and
   enqueues scoring as a FastAPI background task. It returns `202` immediately
   with `{job_id, status: "pending"}` (`backend/app/api/routes.py:109-124`).
2. The background task runs `clean_text` → `chunk_text` → per-chunk
   `EnsembleSignal.score` → mean aggregate → `calibrate`, then marks the job
   `completed` with a `DetectResponse` (`backend/app/api/routes.py:37-103`).
3. The frontend polls `GET /detect/{job_id}` every 2 s (90 s timeout) until the
   job is `completed` or `failed` (`frontend/src/lib/api.js`).
4. The frontend renders the calibrated aggregate, the confidence label, the
   per-signal channel breakdown, and per-segment highlighting against the
   original text.

## 3. Component breakdown

### 3.1 Preprocessing (`backend/app/preprocessing/`)

**`cleaning.clean_text`** normalizes whitespace and line endings only. It is
deliberately conservative:

> "Deliberately does NOT strip punctuation and does NOT lowercase. Case and
> punctuation patterns are intended detection signals in later phases"
> (`cleaning.py:15-17`)

**`chunking.chunk_text`** splits cleaned text into ≤2,000-character chunks,
breaking on sentence boundaries when one exists in the window and falling back
to a hard character break. It returns `(start_index, end_index, text)` tuples
into the original text so chunks tile contiguously — required for the
frontend's highlight feature (`chunking.py:6-23`). It is a regex splitter by
design; abbreviations are not special-cased (an accepted limitation).

### 3.2 Classifier signal (`backend/app/detection/classifier.py`)

The heavyweight signal. Exact model identifier:

```python
MODEL_NAME = "desklib/ai-text-detector-v1.01"
MODEL_MAX_LENGTH = 768
```

The repo ships only weights + config (`architectures: ["DesklibAIDetectionModel"]`),
so the model class is defined locally. The base architecture is confirmed by
the downloaded model's `config.json`:
`"_name_or_path": "microsoft/deberta-v3-large"` (24 layers, hidden size 1024,
16 heads, vocab 128,100, `model_type: "deberta-v2"`). The wrapper mirrors the
model card — DeBERTa-v3-large backbone, mean pooling weighted by the attention
mask, then a single-logit linear head:

```python
self.model = AutoModel.from_config(config)
self.classifier = nn.Linear(config.hidden_size, 1)
...
logits = self.classifier(pooled_output)
```

`score(text)` returns `torch.sigmoid(outputs["logits"]).item()`. Inference is
explicitly CPU-only and fp32 — fp16 was tried and made CPU inference ~30×
slower because this CPU has no fp16 acceleration (`classifier.py:88-97`). The
model is a lazy-loaded singleton, cached for the process lifetime.

**Known limitation (documented in code):** the classifier has a real
false-positive failure mode — `ensemble.py:12-14` records that it "once scored
a clearly human paragraph 0.99", and `tests/test_statistical.py:48-50` states
the statistical signal exists precisely so the ensemble does not repeat that
failure ("The whole point of this signal is to NOT repeat the classifier's
failure mode where a clearly human text scored 0.99"). In the Phase 5b run the
3 observed false positives were all human **abstracts** scored at 0.56–0.72
(raw).

### 3.3 Statistical signal (`backend/app/detection/statistical.py`)

A causal-LM perplexity + burstiness signal. Exact model:

```python
MODEL_NAME = "gpt2"  # small 124M causal LM, deliberately NOT gpt2-medium/large
```

Confirmed by the downloaded `config.json`: `model_type: "gpt2"`, 12 layers,
hidden size 768 — the base 124M GPT-2. Two features:

**Perplexity** = `exp(mean per-token negative log-likelihood)` under gpt2,
computed entirely in log-space with a `1e6` cap so `exp()` cannot overflow:

```python
log_probs = torch.log_softmax(logits.float(), dim=-1)
token_log_probs = (log_probs[0, :-1, :].gather(1, input_ids[0, 1:].unsqueeze(1)).squeeze(1))
return float((-token_log_probs).mean())
...
return math.exp(min(max(mean_nll, 0.0), _MAX_MEAN_NLL))
```

**Burstiness** = coefficient of variation of per-sentence perplexities, each
sentence scored in isolation with no cross-sentence context:

```python
mean = statistics.fmean(pps)
std = statistics.pstdev(pps)
return std / mean if mean > 0 else 0.0
```

The final score is the average of two sigmoid-normalized components with
explicitly-flagged placeholder constants:

```python
ppl_component = _sigmoid((PERPLEXITY_MIDPOINT - ppl) / PERPLEXITY_SCALE)
burst_component = _sigmoid((BURSTINESS_MIDPOINT - burst) / BURSTINESS_SCALE)
return (ppl_component + burst_component) / 2.0
```

The direction is: lower perplexity and lower burstiness (uniform style) push
toward AI. All normalization constants are marked "REASONABLE-GUESS
PLACEHOLDER — calibrate in Phase 5".

### 3.4 Linguistic signal (`backend/app/detection/linguistic.py)

**This signal is pure text statistics — it loads NO model, downloads nothing,
and takes sub-milliseconds.** The class docstring is explicit:

> "Pure text-statistics signal — no model, no download, near-instant."
> (`linguistic.py:77`)

It is deliberately not a lazy singleton, and `load_seconds` is kept as `0.0`
"for interface parity" (`linguistic.py:86-88`). Four features, each
sigmoid-normalized around placeholder midpoints and then averaged:

- `mattr(text)` — moving-average type-token ratio over a 50-word window
  (length-normalized vocabulary variety; lower → AI);
- `sentence_length_cv(text)` — population CV of per-sentence word counts
  (uniform sentence lengths → AI);
- `discourse_marker_frequency(text)` — occurrences per 100 words of a short,
  documented heuristic list (`moreover`, `furthermore`, `in conclusion`,
  `additionally`, `in today's`, `it's/It is important to note`) matched
  case-insensitively at word boundaries;
- `comma_to_sentence_ratio(text)` — total commas divided by sentence count.

```python
return (mattr_component + cv_component + dm_component + comma_component) / 4.0
```

### 3.5 Ensemble (`backend/app/detection/ensemble.py`)

The combiner is exactly a **weighted average** — nothing more sophisticated.
Exact weights and formula:

```python
SIGNAL_WEIGHTS: dict[str, float] = {
    "classifier": 0.5,
    "statistical": 0.3,
    "linguistic": 0.2,
}
...
weighted = sum(SIGNAL_WEIGHTS[name] * breakdown[name] for name in self.signal_names)
```

The rationale is documented in the module header: classifier weighted highest
(historically the largest AI/human gap) but not dominant, so the other two
signals contain its false-positive risk; statistical outranks linguistic on
measured Phase 3b/3c separation (gap +0.377 vs +0.330); linguistic keeps a
non-zero seat because it is free. The weights themselves are still labeled
"REASONABLE-GUESS PLACEHOLDER — calibrate in Phase 5"; only the *output* of
the ensemble (not the weights) was calibrated in Phase 5c. `score(text)`
returns an `EnsembleResult` carrying each signal's raw score so the breakdown
survives to the API instead of being averaged away.

### 3.6 Calibration (`backend/app/detection/calibration.py`)

The ensemble's weighted average is not a probability (Phase 5b measured it to
over-predict AI below ~0.5 and under-predict above ~0.5). `eval/fit_calibration.py`
fit a monotone **isotonic regression** (raw score → calibrated P(AI),
`out_of_bounds="clip"`) on a stratified 300-example run and exported the fitted
threshold points as the committed `calibration_points.json` (18 points, x = raw
score, y = calibrated P(AI)). At runtime:

- `_load_points()` reads the JSON at module import (`calibration.py:25-40`);
- `calibrate(raw_score)` does linear interpolation via `bisect_left` with
  endpoint clipping (`calibration.py:43-61`), "equivalent to sklearn's
  `IsotonicRegression(out_of_bounds='clip')`".

There is **no sklearn and no pickle in production code** — the runtime only
needs a monotone lookup table. Because the transform is monotone it cannot
change rank-based metrics; it only re-scales the probability so "0.6" means
~60% likely AI.

**Only the aggregate is calibrated.** Per-segment `ai_probability` stays the
raw weighted average, because the calibrator was fit and validated on
aggregate scores (`routes.py:73-78`, `schemas.py:26-31`).

### 3.7 API and job store (`backend/app/api/routes.py`, `backend/app/core/jobs.py`)

- `POST /detect` → `202` + `JobCreatedResponse(job_id, status="pending")`; the
  job runs via `background_tasks.add_task(_run_detection, ...)` (`routes.py:109-124`).
- `GET /detect/{job_id}` → `JobStatusResponse(status, result, error)`; unknown
  IDs return `404` (`routes.py:127-140`).
- Job states: `pending → running → completed | failed`. Any exception in the
  multi-model pipeline is caught and surfaced as `failed` with the error
  message — a job can never hang in `running` (`routes.py:46,104-106`).
- `_confidence_label(p)`: `< 0.4` → `"low"`, `0.4–0.7` → `"moderate"`,
  `> 0.7` → `"high"`, applied to the **calibrated** value (`routes.py:28-34`).
- Input is validated by `DetectRequest`: non-empty, ≤ 50,000 chars
  (`schemas.py:6-19`).
- `JobStore` is a plain `dict` guarded by a `threading.Lock`, keyed by UUID.
  **It is in-memory only and explicitly does not survive restarts or multiple
  workers** — a documented, accepted limitation for the single-worker target
  deployment (`jobs.py:1-10,26-73`).

### 3.8 Frontend (`frontend/`)

React 19 + Vite + Tailwind 4. `src/lib/api.js` is the only module that talks
to the backend: `createDetectionJob(text)` (POST) and `getDetectionJob(jobId)`
(GET), polling every `POLL_INTERVAL_MS = 2000` up to `POLL_TIMEOUT_MS = 90000`
(`frontend/src/lib/api.js`). The UI renders the calibrated score on an
animated `ReadingGauge`, the three signal channels in `BreakdownPanel`, and
per-segment highlighting via `HighlightedText`/`highlight.js`. CORS is opened
for the Vite dev server origin in `app/core/config.py:13`.

## 4. The evaluation story

All numbers below are recomputed from the actual run files in `eval/results/`
via `compute_metrics.py`, `evaluate_calibration.py`, `evaluate_generalization.py`,
and `evaluate_poetry_hard.py`. Split composition was verified directly against
`eval/dataset/*.jsonl`.

### Phase 5a — dataset (RAID)

Splits built from **RAID** (`liamdugan/raid`, ACL 2024), Hugging Face parquet
revision, filtered to non-adversarial generations (`attack == "none"`). The
auto-converted parquet subset exposes only 4 of 8 domains — `abstracts`,
`books`, `news`, `poetry` — and only 6 of 10 poetry generators
(`build_dataset.py:18-27`). Verified counts:

| split | rows | domains | generators (AI) | gpt4? |
|---|---|---|---|---|
| `calibration.jsonl` | 1,506 | abstracts, books, news | chatgpt, cohere, cohere-chat, gpt2, gpt3, llama-chat, mistral, mistral-chat, mpt, mpt-chat | no |
| `validation.jsonl` | 654 | abstracts, books, news | same 10 | no |
| `held_out.jsonl` | 648 | abstracts, books, news, poetry | gpt4 (108) + poetry from gpt2, llama-chat, mistral, mistral-chat, mpt, mpt-chat | **yes — 108 rows, all AI** |

Two things were held out of calibration/validation **entirely**: the model
family `gpt4` and the domain `poetry` (`build_dataset.py:31-32`). Total
2,808 rows, exactly 50/50 human/AI.

**Critical structural fact:** RAID contains **no human-authored gpt4 text** —
humans are not generated by a model. So the gpt4 stratum is AI-only by
construction (`score_held_out.py:14-16`). This is why model-family
generalization over gpt4 is only partially testable (see 5d/5e below).

### Phase 5b — calibration run (300 rows)

Stratified 300-example run over `calibration.jsonl` (`run_20260809_0641.jsonl`).
Raw ensemble scores, threshold 0.5: **AUC 0.989, P 0.979, R 0.947, F1 0.963,
acc 0.963, FPR 2.0% (3 FP), FNR 5.3% (8 FN)** — but calibration was badly
non-linear. The raw scores were overconfident at both ends of the scale; the
human/AI raw-score ranges overlapped heavily (human max 0.720 vs AI min 0.257,
gap −0.463). This is the *hard, real-world* regime.

### Phase 5c — isotonic calibration (fit 300 / validate 200)

Fit isotonic regression on the 300-run, exported to `calibration_points.json`
(18 points). Validated on a **fresh 200-example** sample from `validation.jsonl`
(`validation_run_20260809_0731.jsonl`) that the fit never saw:

- **Mean-abs calibration error: 0.209 (raw) → 0.054 (calibrated)** — a 3.9×
  reduction.
- At calibrated threshold 0.5: P 0.882, R 0.970, F1 **0.924**, acc 0.920,
  FPR 13% (13 FP), FNR 3% (3 FN). At 0.7: F1 0.941, acc 0.940, FPR 8%,
  FNR 4%.
- ROC-AUC raw 0.9886 → calibrated 0.9845 (the monotone map preserves ranking;
  the small shift comes from plateau ties).
- The calibrated 0.4 and 0.7 boundaries sit at raw scores ≈ 0.47 and ≈ 0.50
  respectively — i.e. the calibrated "moderate" band (0.4–0.7) is very narrow
  in raw terms, because the real data transitions sharply around raw 0.5.

The mid bins are sparse and noisy (the calibrated `[0.5,0.6)` bin had only 6
rows), so the calibration is least trustworthy where the fit had few examples.

### Phase 5d — held-out generalization (150 rows)

`score_held_out.py` scored 75 gpt4 rows (AI-only, 25 per domain) + 75 poetry
rows (37 human / 38 AI) through the full `/detect` pipeline **including the
calibrator** (`held_out_run_20260809_2325.jsonl`).

Result: **0 misclassifications in 150; P/R/F1/acc = 1.000 at 0.4/0.5/0.7,
AUC = 1.000, ECE 0.0083** (raw 0.231). The sample was fully separable in raw
score: humans ≤ 0.460, AI ≥ 0.552.

**What 5d actually tested, precisely:**
- The **gpt4 stratum** measures only whether gpt4-generated text is *flagged*
  (recall/FNR: 75/75 correct, 0 FN). Because it is AI-only, precision and FPR
  are **undefined** there — 5d could not measure gpt4 false positives.
- The **poetry stratum** measures domain generalization (poetry was never in
  calibration) across six non-gpt4 generators: 37/37 human + 38/38 AI correct.

The perfect score was then **audited and found artificially easy**: ~13% of
the poetry-AI rows were degenerate generation loops ("A Deformed Angel"
repeated 24×), and the gpt4 rows were formulaic ("This paper presents…" opens
~21% of abstracts) with zero score overlap between classes.

### Phase 5e — hard poetry-only retest (120 rows)

`score_poetry_hard.py` re-tested on the poetry rows Phase 5d had *not* scored,
excluding the 47 degenerate-loop AI rows, drawing **60 human + 60 AI with
exactly 10 AI per generator** (gpt2, llama-chat, mistral, mistral-chat, mpt,
mpt-chat) — a balanced sample with no loop artifacts
(`poetry_hard_run_20260810_0007.jsonl`).

Result: **0 misclassifications in 120; P/R/F1/acc = 1.000 at every threshold,
AUC = 1.000, ECE = 0.0199.** Raw separation actually *widened*: human max
0.357 vs AI min 0.567, gap **+0.210** (vs 5d's +0.092, and calibration's
−0.463). mpt is the weakest generator (AI raw mean 0.632, min 0.567); the
closest pair was a rhythmically repetitive human poem (anaphora, raw 0.357)
against an mpt poem mimicking 19th-century verse (raw 0.567).

**Scope of 5e — get this exactly right:** 5e measures **domain generalization
over poetry only**, across six non-gpt4 generators. It does **not** include
gpt4. It cannot measure model generalization over gpt4 because the combined
non-gpt4/non-poetry slice **does not exist** within `held_out.jsonl` — the
non-gpt4 rows are all poetry and the non-poetry rows are all gpt4. This is an
inherent limitation of the RAID split, documented in code
(`score_poetry_hard.py:10-19`) and in the evaluator's plain-language scope note.

**Sample-size honesty:** 0 errors in 120 gives a 95% Wilson upper bound of
~3.1% on the true error rate — enough to rule out a gross failure, not enough
to estimate a small error rate precisely.

### The honest bottom line

- On the calibration/validation prose data (the hard, overlapping regime): the
  detector errs — F1 0.924, FPR 13% at calibrated 0.5. **This is the real
  performance ceiling.**
- On every held-out slice (5d, 5e), the score is perfect — because the
  held-out humans are all poetry and poetry humans are uniformly easy for this
  detector (mean raw 0.230, max 0.357). No held-out slice reproduces the hard
  regime.
- **gpt4 model-family generalization is untested.** 5d showed the detector
  flags gpt4 AI text (75/75), but RAID has no human gpt4 text to test false
  positives against, and 5e deliberately excludes gpt4. This is a genuine,
  structural gap, not an oversight.

## 5. Tech stack

| Choice | Why |
|---|---|
| FastAPI + uvicorn | Async job pattern (202 + background task + poll) with native pydantic validation |
| pydantic-settings | `.env`-driven config (model cache dir, CORS origins, log level) |
| torch 2.5.1 + transformers 4.48.2 | Loading the two HF models (desklib DeBERTa-v3-large wrapper, gpt2-124M); 4.48.2 matches the desklib checkpoint's saved `transformers_version` |
| scikit-learn (eval only) | `IsotonicRegression` fit in `eval/fit_calibration.py`; never imported by the app |
| pytest / vitest | Backend unit tests (fast + slow split); frontend component/API tests |
| React 19 + Vite 8 + Tailwind 4 | SPA frontend with per-segment highlighting and async job polling |
| Docker (python:3.11-slim) | Single uvicorn worker image; eval tooling deliberately excluded |
| RAID (`liamdugan/raid`) | Labeled human/AI benchmark with per-model provenance, enabling the held-out design |

## 6. Known limitations

1. **CPU inference latency.** The classifier dominates: across the 300-row
   calibration run the summed classifier time per row was median **~7.3 s**
   (mean ~10.6 s), matching the ~7 s/forward documented in
   `classifier.py:93-97`. fp16 was tried and made CPU inference ~30× slower.
   Multi-chunk requests take ~20–25 s end to end.
2. **In-memory job store.** Jobs do not survive a server restart and do not
   work across processes/worker replicas (`jobs.py:3-9`).
3. **Small calibration/validation samples.** Calibrator fit on 300, validated
   on 200; held-out runs are 150 and 120 rows. 0/120 only bounds the true
   error rate at ~3.1% (95% Wilson). The calibration is least trustworthy in
   its sparse mid bins.
4. **gpt4 model-family generalization is untested** (see Section 4): RAID has
   no human-authored gpt4 text, so gpt4 false positives cannot be measured;
   5e excludes gpt4 by design.
5. **Classifier false-positive risk.** Documented in code: the classifier once
   scored a clearly human paragraph 0.99. The other two signals exist to
   contain this, and the 5b FPR at raw 0.5 was 2.0% — but a dedicated
   human-writing stress test (beyond the 3 observed abstract FPs) has not been
   run.
6. **Narrow domain coverage.** The parquet RAID subset exposes only 4 domains;
   the casual/chatty register originally planned as a holdout (`reddit`) is
   absent. All human test data here is prose/verse from academic/news/book/
   poetry sources.
7. **The signal weights are uncalibrated placeholders.** Only the ensemble's
   *output* was isotonic-calibrated; the 0.5/0.3/0.2 weights are still
   "REASONABLE-GUESS" constants per `ensemble.py:8-23`.

## 7. What I'd build next

1. **Full-dataset calibration.** `run_evaluation.py` already supports
   `SAMPLE_SIZE = 2160` as a one-line change; refitting the isotonic mapping
   on the full calibration set would replace the 300-example fit with ~7× more
   data and shrink the noisy mid bins.
2. **A real gpt4 model-family test.** The blocker is data, not code: we need
   gpt4 outputs paired with comparable human-authored text to measure gpt4
   false positives. Candidates: collect gpt4 completions over human-written
   documents in abstracts/news style and score them against the human originals,
   or adopt a dataset with explicit human-vs-gpt4 pairs.
3. **Back the job store with Redis/a DB** so jobs survive restarts and scale
   to multiple workers (the `JobStore` interface is already isolated for this
   swap).
4. **Expand domain coverage** by loading RAID's full CSV (the parquet
   auto-conversion exposes only 4 of 8 domains) to add reddit/reviews/recipes/
   wikipedia — including the casual register the detector has never been
   tested on.
5. **Latency work:** GPU or a quantized/INT8 DeBERTa on CPU (AVX512-BF16/AMX
   machines) to bring the classifier below ~1 s/chunk; the fp16-on-this-CPU
   path is confirmed 30× slower and is not the lever.
6. **Tighten the error bound:** run the full 648-example held-out set and a
   larger hard sample so the "perfect score" is backed by a tighter Wilson
   bound than 3.1%.
7. **Calibrate the weights themselves** (not just the output) using the
   Phase 5b/5c runs — e.g. fit the three weights as a constrained logistic
   model on the calibration split — and re-validate, rather than keeping the
   Phase 3 placeholder weights.
