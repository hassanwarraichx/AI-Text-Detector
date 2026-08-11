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

## Generalization (Phase 5d)

Evaluates the FULL /detect pipeline — including the Phase 5c calibrator — on
the held-out set (`gpt4` + `poetry`), the two things calibration never saw.
`score_held_out.py` scores a **stratified 150-example subset** (75 gpt4 rows
+ 75 poetry rows) with the calibrated probability stored per row; the full
648-example held-out set remains available if a statistically more confident
re-run is wanted later.

```bash
backend/.venv/bin/python eval/score_held_out.py              # 150 rows, seed 42
backend/.venv/bin/python eval/evaluate_generalization.py     # metrics + validation comparison
backend/.venv/bin/python eval/inspect_generalization_errors.py  # full-text errors by stratum
```

**Sampling (documented):** the gpt4 stratum is AI-only by construction (RAID
has no human gpt4 rows — humans are not generated by a model), so it is
sampled as 75 AI rows (25 per domain: abstracts/books/news). The poetry
stratum (324 human + 216 AI) is sampled to 75 balanced 37 human / 38 AI.
Total 150 rows = 113 AI / 37 human; the AI-skew is inherent to the strata.

**Measured results** (run `held_out_run_20260809_2325.jsonl`, 34.0 min):

| metric (calibrated) | validation (Phase 5c, n=200) | held-out (Phase 5d, n=150) | delta |
|---|---|---|---|
| ROC-AUC | 0.9845 | 1.0000 | +0.016 |
| ECE (mean-abs cal error) | 0.0536 | 0.0083 | −0.045 |
| F1 @0.7 | 0.9412 | 1.0000 | +0.059 |
| accuracy @0.7 | 0.9400 | 1.0000 | +0.060 |
| FPR @0.7 | 8.0% | 0.0% | −8.0pt |
| FNR @0.7 | 4.0% | 0.0% | −4.0pt |

Held-out: **0 misclassifications in 150** (75/75 gpt4-AI correct, 37/37
poetry-human correct, 38/38 poetry-AI correct); combined P/R/F1/acc = 1.000,
AUC = 1.000. ECE drops from 0.231 (raw) to 0.008 (calibrated) on held-out
data the calibrator never saw. Per-category breakdowns are reported
separately in `evaluate_generalization.py` output.

**Honest scope caveats:** this is a 150-example subset, not the full 648.
The perfect score reflects a genuinely clean sample — the 150 rows are fully
separable in raw score (humans ≤ 0.460, AI ≥ 0.552; a 0.09 gap with no
borderline rows), and only 37 human rows exist in the subset. It shows
generalization **held up** (nothing degraded on the unseen model+domain),
but it is not a proof that the detector is error-free — a larger held-out
run would be needed to bound the error rate tightly.

## Hard poetry-only held-out (Phase 5e)

Phase 5d's perfect 150/150 drew justified skepticism: the gpt4 rows are
formulaic ("This paper presents…" opens ~21% of abstracts), and ~13% of its
scored poetry-AI rows were degenerate generation loops ("A Deformed Angel"
repeated 24× — trivially flagged by any repetition/perplexity signal). Phase
5e re-tests with a deliberately harder, artifact-free poetry sample.

**Why poetry only — an inherent limitation of the split (not a bug):**
`held_out.jsonl` is structured so the two holdout conditions are **disjoint**:
non-gpt4 rows are all poetry (216 AI + 324 humans), and non-poetry rows are
all gpt4 (108 AI, no humans — RAID has no human gpt4 rows). A combined
non-gpt4/non-poetry slice therefore **does not exist** within held_out. This
run measures **domain generalization over poetry** (a domain calibration
never saw) across six non-gpt4 generators; it cannot measure **model
generalization over gpt4**. That is a real, documented gap in this dataset
split, not something a bigger run would fix.

```bash
backend/.venv/bin/python eval/score_poetry_hard.py       # 120 rows, seed 42, calibrated
backend/.venv/bin/python eval/evaluate_poetry_hard.py    # metrics + separation-gap comparison
```

**Sampling (`score_poetry_hard.py`, seed 42):** from the 465 held-out poetry
rows Phase 5d did *not* score (287 human / 178 AI), exclude the 47 AI rows
flagged by `is_degenerate_loop` (a single line repeated 3+ times in a 5+ line
text — the same check that caught "A Deformed Angel"), then draw **60 human +
60 AI** with exactly **10 AI per generator** (gpt2, llama-chat, mistral,
mistral-chat, mpt, mpt-chat). Human rows with repeated lines are kept —
those are legitimate refrains, not meltdowns. Result: a balanced sample with
no easy loop artifacts, fully reproducible.

**Measured results** (run `poetry_hard_run_20260810_0007.jsonl`, 23.5 min):

- **0 misclassifications in 120** (60/60 human, 60/60 AI); P/R/F1/acc = 1.000
  at every calibrated threshold (0.4/0.5/0.7), AUC = 1.000, ECE = 0.020.
- Even with the easy loops removed, the sample stayed *more* separable than
  Phase 5d, not less:

  | raw separation (human max vs AI min) | gap | regime |
  |---|---|---|
  | Phase 5b calibration (n=300) | 0.720 vs 0.257 | **−0.463 (heavy overlap)** |
  | Phase 5d 150-sample (n=150) | 0.460 vs 0.552 | +0.092 (zero overlap) |
  | **Phase 5e hard poetry (n=120)** | **0.357 vs 0.567** | **+0.210 (zero overlap)** |

  Poetry humans are uniformly easy for this detector (mean raw 0.230, max
  0.357), so no held-out slice — Phase 5d or 5e — reproduces calibration's
  hard overlapping regime. The closest pair was a rhythmically repetitive
  human poem (anaphora "I'll … you …", raw 0.357) vs an mpt poem mimicking
  19th-century verse (raw 0.567), still 0.21 apart. mpt is the weakest
  generator (AI raw mean 0.632, min 0.567).

- **Sample-size honesty:** 0 errors in 120 puts a 95% Wilson upper bound of
  ~3.1% on the true error rate. That is enough to *rule out a gross failure*
  (a return to calibration-like overlap would be obvious at this size), but
  not to precisely estimate a small error rate — and the separation-gap
  extremes are tail estimates from n=60 per class.

**Bottom line:** the detector generalizes cleanly to poetry from six unseen
generators, and excluding the degenerate-loop artifacts did not make the
slice harder. But every held-out slice scores *too* easy precisely because
held_out's humans are all poetry; the genuinely hard, overlapping regime
(where the detector actually errs — Phase 5c validation: F1 0.924, FPR 13%)
is only observable in the calibration/validation splits, which is exactly
where the real performance ceiling lives.

## Phase 6: manual validation on fully unseen datasets (informal)

Phases 5a–5e all score RAID. Phase 6 adds an informal, single-pass check on
**two datasets the project has never used**, including a held-out frontier
generator, so the numbers are not an artifact of one benchmark:

- **HC3** (`Hello-SimpleAI/HC3`, cc-by-sa-4.0) — real human Q&A answers vs
  ChatGPT answers, across five sources (reddit_eli5/finance/medicine/
  open_qa/wiki_csai).
- **OpAI-Bench** (`OpAI-Bench1/OpAI-Bench`, apache-2.0) — the **test** split,
  whose rows are human-drafted texts that a generator then *revised* (edit
  ops: polish/paraphrase/style/compress/expand, versions v1..v8 with
  escalating AI-sentence coverage). We sample versions **v1..v7** so every
  mixed row is a genuine human/AI mixture, and skew the draw toward
  **qwen3-8b** (the requested held-out generator) with gpt-5.4 as a second
  unseen frontier model.

Three files under `eval/manual_test/` (150 rows total, all verified
near-duplicate-free against the RAID splits, `adversarial_cases.jsonl` and
`eval/fixtures/`):

| File | n | content |
|---|---|---|
| `human_50.jsonl` | 50 | human HC3 answers, one per distinct question |
| `ai_50.jsonl` | 50 | ChatGPT HC3 answers, one per distinct question |
| `mixed_50.jsonl` | 50 | OpAI-Bench human→AI revisions (38 qwen3-8b + 12 gpt-5.4), with `mix_type`, `ai_sentence_ratio` and the dataset's per-sentence AI labels |

```bash
# 1. Build the set (raw downloads stay in /tmp/opencode/manual_test_data)
backend/.venv/bin/python eval/build_manual_test.py

# 2. Score all 150 rows through the real /detect pipeline (calibrated),
#    checkpointed + resumable (~28 min on first run)
backend/.venv/bin/python eval/score_manual_test.py

# 3. Analyze: human-vs-AI, mixed correlation, segment-level pass (cached)
backend/.venv/bin/python eval/evaluate_manual_test.py   # -> eval/results/manual_test_report.md
```

**Measured results** (run `manual_test_run_20260812_0109.jsonl`, 150 rows, 0 errors):

- **Human vs AI (HC3):** AUROC 0.999 (raw 1.000), 91% correct at the 0.5
  threshold (9 false positives, all well-formatted expert human answers from
  finance/medicine/open_qa that are stylistically AI-like — honest near-misses,
  not contamination; zero false negatives).
- **Mixed (OpAI-Bench):** predicted probability tracks the true AI sentence
  share — Spearman 0.390 (p=5e-3); binned means rise 0.30 → 0.28 → 0.42 →
  0.81 across ratio quartiles. Operation medians line up with intuition
  (style 0.971 > paraphrase 0.750 > expand 0.522 > polish 0.222 > compress
  0.148). 23/50 mixed docs flagged AI (p>0.67), 26 human-looking, 1 ambiguous.
- **Segment-level (30 multi-chunk mixed docs):** the detector separates the
  AI vs human sentences *of the same document* — the AI-only sentence subset
  scored higher than the human-only subset in 20/30 docs (Wilcoxon p=6e-3,
  median raw diff +0.097); pooled chunk score vs chunk AI-sentence coverage
  Spearman 0.294 (p=1e-2, n=75). Weak-to-moderate but real: the aggregate
  does retain internal signal that a single document-level number hides.

Caveats: this is an informal 150-row sanity pass (not a benchmark — HC3 and
OpAI-Bench are not adversarial, and the segment alignment uses approximate
character offsets). It is a portfolio check, not a claim of error-free
performance; the honest error regime remains Phase 5c validation (F1 0.924,
FPR 13%).
