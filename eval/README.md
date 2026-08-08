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
