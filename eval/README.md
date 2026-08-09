# Evaluation dataset (Phase 5a)

Labeled evaluation data for calibrating and validating the ensemble detector.
This directory is intentionally separate from `backend/` — the build tooling
does **not** ship in the app image (backend `Dockerfile` does `COPY . .`, so
anything under `backend/` would be baked in).

## Provenance

The splits are built from **RAID** — *RAID: A Shared Benchmark for Robust
Evaluation of Machine-Generated Text Detectors* (Dugan et al., ACL 2024),
downloaded from Hugging Face as `liamdugan/raid`:

- Dataset: https://huggingface.co/datasets/liamdugan/raid
- Paper: https://aclanthology.org/2024.acl-long.674/ (arXiv:2405.07940)
- Code: https://github.com/liamdugan/raid

We use the **labeled** `train` split (config `default`, parquet revision),
restricted to **non-adversarial** generations (`attack == "none"`), i.e. clean
outputs, one per (source document, model, decoding strategy, repetition
penalty). The label comes from the `model` column (`human` vs. the 11
generator models). RAID's adversarial attack variants are deliberately
excluded from these splits; the separate `adversarial_cases.jsonl` holds our
own hand-written hard cases instead.

> **Schema caveat (verified against the loaded data):** the auto-converted
> parquet revision exposes a *partial* train — 2.27M rows over 4 domains
> (`abstracts`, `books`, `news`, `poetry`) instead of the 8 the dataset card
> lists. `reddit`/`recipes`/`reviews`/`wikipedia` are absent, and within
> `poetry` only 6 of the 10 generators have rows (no
> `chatgpt`/`cohere`/`cohere-chat`/`gpt3`/`gpt4`). The full 8-domain train
> exists only in the repo's ~11.8 GB CSV, too large to load in memory here,
> so the build uses the parquet revision as-is and the held-out domain is
> chosen from the domains that actually exist.

## Held-out design (and why it matters)

Two things are excluded from calibration and validation *entirely*:

- **Model family `gpt4`** — every GPT-4 generation, across every present domain.
- **Domain `poetry`** — every human and AI row in the poetry domain.

Rationale: a detector will realistically be confronted with generators and
text styles it has not been fitted against. GPT-4 is the frontier model in the
benchmark (hardest to spot), and poetry is the most stylistically distinct of
the available domains (verse vs. prose; varied lineation and lexicon). Keeping
one complete model family and one complete domain fully unseen means Phase 5d
can measure **honest generalization**: the thresholds/weights fitted in Phase
5c against calibration data are then tested on a family and a domain that
calibration never saw. `dataset_report.py` asserts this disjointness
programmatically. (The casual-domain holdout originally planned — `reddit` —
cannot be built because those rows are absent from the auto-converted subset;
`poetry` is the honest stand-in.)

## Splits

| File                          | Purpose                                              |
| ----------------------------- | ---------------------------------------------------- |
| `dataset/calibration.jsonl`   | ~70% of non-held-out data; Phase 5c fits on this     |
| `dataset/validation.jsonl`    | ~30% of non-held-out data; checks for overfitting    |
| `dataset/held_out.jsonl`      | GPT-4 + Poetry rows only; Phase 5d evaluates on this |
| `adversarial_cases.jsonl`     | local fixture texts, tracked individually            |

Every row has the same shape:

```json
{"text": "...", "label": "human" | "ai",
 "source_model": "gpt4" | null, "domain": "poetry"}
```

`source_model` is set only for AI rows (`null` for human). Sampling is
per-cell reservoir sampling with a fixed seed, so results are unbiased by
RAID's on-disk ordering and fully reproducible.

## Reproduce the build

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python build_dataset.py   # first run downloads ~2.4 GB to the HF cache
.venv/bin/python dataset_report.py  # prints stats + asserts zero held-out overlap
```

Re-running `build_dataset.py` reuses the cached download and reproduces the
same splits. `human_smooth.txt` is a placeholder until the real paragraph is
provided; until then it is skipped and must not be confused with the built
splits.

## Phase 5b: run the detector over the calibration set

`run_evaluation.py` scores a reproducible STRATIFIED sample (default
`SAMPLE_SIZE = 300`, balanced human/AI, cell-proportional across every
(label, domain, source_model) cell) through the REAL `/detect` pipeline by
importing the app package — `clean_text` → `chunk_text` →
`EnsembleSignal.score` per chunk → mean aggregate. Set `SAMPLE_SIZE = 2160`
to run the full calibration set; nothing else changes.

```bash
# Must run with the BACKEND venv: the pipeline imports the torch-based app
# package (eval/.venv has no torch). Results land in eval/results/.
cd ..                       # repo root
backend/.venv/bin/python eval/run_evaluation.py       # 300-example run
backend/.venv/bin/python eval/run_evaluation.py       # resumes from checkpoint
EVAL_SAMPLE_SIZE=3 backend/.venv/bin/python eval/run_evaluation.py  # smoke test

backend/.venv/bin/python eval/compute_metrics.py        # metrics from latest run
backend/.venv/bin/python eval/inspect_errors.py         # worst confident errors, full text
```

- **Checkpointing:** progress appends to `eval/results/checkpoint.jsonl`
  every 25 examples. On startup, rows already scored (matched by a stable
  content `row_id`, not position) are skipped, so an interrupted run resumes
  in place.
- **Row IDs** are content hashes (`label | source_model | domain |
  normalized_text`), so checkpointing and `inspect_errors.py`'s full-text
  join stay valid across different sample sizes and reordered input.
- `eval/results/` is gitignored: the run files and checkpoint contain text.
  The distilled metric summary (no raw text) is deliberately NOT ignored, so
  a `METRICS` file can be committed later for the portfolio writeup.

## Phase 5c: calibration (fit + validate)

Phase 5b measured that the ensemble's raw weighted average is *not* a
probability (over-predicts AI below ~0.5, under-predicts above ~0.5). Phase
5c fits an **isotonic regression** (raw score → calibrated P(AI),
`out_of_bounds="clip"`) on the Phase 5b 300-example run and validates it on a
**fresh** 200-example batch from `validation.jsonl` — rows the fit never saw.

```bash
# 1. Fit the calibrator on the 300-row calibration run.
#    Writes eval/results/calibrator.pkl (eval-internal), and the committed
#    lookup table backend/app/detection/calibration_points.json (runtime).
backend/.venv/bin/python eval/fit_calibration.py

# 2. Score a NEW 200-example stratified sample from validation.jsonl
#    (separate checkpoint, resumable, ~35 min — pipeline imports the app).
backend/.venv/bin/python eval/score_validation.py

# 3. Validate the calibration on that held-out data (before/after tables,
#    P/R/F1/AUC, ECE-based overfitting check).
backend/.venv/bin/python eval/evaluate_calibration.py
```

- **`fit_calibration.py`** also prints the raw ensemble scores at which the
  *calibrated* probability crosses 0.4 and 0.7 (the low/moderate and
  moderate/high boundaries). For the 300-run fit those were raw ≈ 0.47 and
  raw ≈ 0.50 — i.e. the calibrated "moderate" band is very narrow, because
  the real data transitions sharply around raw 0.5. The API thresholds the
  **calibrated** value at 0.4/0.7 (constants in `routes.py`); the raw
  crossings are the inverted mapping for reference.
- **Portable format:** the isotonic fit is exported as its fitted threshold
  points (`X_thresholds_`, `y_thresholds_`) into a JSON lookup table that
  `app.detection.calibration.calibrate` interpolates at runtime (verified
  identical to sklearn's `predict` to 1e-16). The pickle stays internal to
  `eval/` — production never loads it.
- **Only the aggregate is calibrated.** Per-segment `ai_probability` in the
  API stays raw; the calibrator was fit and validated on aggregate scores.

### Phase 5c measured results (run_20260809_0641 fit, validation_run_20260809_0731)

- Fit (300 rows): isotonic mapping is steep — calibrated P(AI) jumps from
  ~0.22 at raw 0.45 to ~0.75 at raw 0.55; the raw scores corresponding to
  calibrated 0.4 and 0.7 are ~0.47 and ~0.50. The calibrated "moderate" band
  (0.4–0.7) is therefore very narrow in raw terms.
- Validation (200 fresh rows): mean-abs calibration error **0.209 (raw) →
  0.054 (calibrated)**, a 3.9x reduction. The large bins are well-calibrated
  ([0,0.1) 83 rows: pred 0.021 vs actual 3.6%; [0.9,1] 98 rows: pred 0.993 vs
  actual 94.9%). Mid bins have few rows and are noisy (e.g. 6 rows in the
  calibrated [0.5,0.6) bin: pred 0.507 vs actual 16.7%) — the small-sample
  calibration is least trustworthy exactly where the fit had few examples.
- Classification at calibrated threshold 0.5 on validation: P 0.882, R 0.970,
  F1 0.924, acc 0.920, FPR 13%, FNR 3% (raw 0.5 reference: F1 0.941).
- ROC-AUC: raw 0.9886 vs calibrated 0.9845 (≈ unchanged; plateau ties shift
  it slightly).
