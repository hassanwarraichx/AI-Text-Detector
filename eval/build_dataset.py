"""Phase 5a: build a labeled, balanced evaluation dataset from RAID.

Downloads the RAID labeled train split from Hugging Face
(``liamdugan/raid``, config ``default``, split ``train``, parquet revision),
filters it to non-adversarial generations (``attack == "none"``), and writes
three JSONL splits into eval/dataset/:

    calibration.jsonl   ~70% of the non-held-out data  (fitted in Phase 5c)
    validation.jsonl    ~30% of the non-held-out data  (checks overfitting)
    held_out.jsonl      one full model family + one full domain (Phase 5d)

plus eval/adversarial_cases.jsonl: the local eval/fixtures/*.txt texts kept
apart from the main splits as individually-tracked known hard cases.

Schema of every output row: {text, label ("human"|"ai"), source_model
(ai rows only, else null), domain}.

Schema caveat (verified against the loaded data)
------------------------------------------------
The auto-converted parquet revision of ``liamdugan/raid`` exposes a
*partial* labeled train: 2.27M rows over 4 domains (abstracts, books, news,
poetry) rather than the 8 the dataset card lists. reddit/recipes/reviews/
wikipedia are absent, and within poetry only 6 of the 10 generators have
rows (no chatgpt/cohere/cohere-chat/gpt3/gpt4). The full 8-domain train
exists only in the repo's ~11.8 GB CSV and is too large to load in memory on
this machine, so the build deliberately uses the parquet revision and the
held-out domain is chosen from the domains that actually exist.

Held-out design
---------------
HELD_OUT_MODEL  = "gpt4"   : every gpt4 generation, across all present domains.
HELD_OUT_DOMAIN = "poetry" : every human AND AI row in the poetry domain.

Why these two:
- gpt4: the frontier model in the benchmark and the one a real detector is
  least likely to have been fitted against. An honest generalization test
  should show the detector holds up on a strong unseen generator, not just
  on the easy-to-spot models. Holding out an entire family (rather than a
  random slice of it) is what makes "unseen model" a real, verifiable
  property.
- poetry: the most stylistically distinct domain among those the partial
  parquet provides (verse vs. prose; varied lineation and lexicon). The
  casual-domain holdout originally planned (reddit) cannot be built because
  reddit rows are not in the auto-converted subset, so poetry is the honest
  stand-in for a domain that differs structurally from the calibration set.

Because these never appear in calibration/validation, Phase 5d measures how
the thresholds/weights chosen in Phase 5c generalize to a model family and a
domain the calibration data never saw. eval/dataset_report.py asserts this
disjointness programmatically (not by eyeballing).

Sampling
--------
RAID's shards are ordered by (domain, model), so blindly taking the first N
rows per cell would bias toward whatever documents happen to sort first.
Instead we reservoir-sample every (model, domain) cell (and every (domain)
cell for human text) with a fixed seed: each row in a cell has an equal
chance of inclusion, independent of dataset ordering. Per-cell caps give a
balanced result:

    AI rows:    36 per (model, domain) cell  -> main 30 cells + held 9 cells
    human rows: 360 per main domain, 324 in the held-out domain

where main = {abstracts, books, news} x {10 non-gpt4 AI models + human} and
held = gpt4 x 3 domains  +  poetry x {6 AI models + human}:

    calibration+validation:  30*36 AI + 3*360 human = 2160
    held-out:                9*36  AI + 1*324 human = 648  (gpt4 108 + poetry 540)
    total                     = 2808 (exactly 50/50 human/AI, 1404 each)

Every per-cell cap is within the observed supply (each held/main cell has at
least ~1.7k-7.1k rows available).

Exact/near duplicates are dropped via a normalized-text key (casefold +
collapsed whitespace), and any row that equals or contains a local
eval/fixtures/*.txt text is excluded so manually-tested text is never
double-counted into the dataset.

Reproducibility: the first run downloads and caches the parquet shards
(about 2.4 GB); later runs reuse the cache and re-execute the deterministic
sampling, so re-running build_dataset.py reproduces the same splits.
"""

import json
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset

HERE = Path(__file__).resolve().parent
FIXTURES_DIR = HERE / "fixtures"
DATASET_DIR = HERE / "dataset"

DATASET_ID = "liamdugan/raid"
# Under the auto-converted parquet revision the library exposes the labeled
# RAID train as config "default", split "train".
CONFIG = "default"
SPLIT = "train"
# Load from the auto-converted parquet revision: the repo's original data
# files are giant CSVs (train.csv alone is ~11.8 GB). The parquet conversion
# is a faithful, column-identical mirror that is ~2.4 GB total for train.
REVISION = "refs/convert/parquet"
SEED = 42

# One full model family and one full domain, excluded from calibration and
# validation entirely. See module docstring for rationale.
HELD_OUT_MODEL = "gpt4"
HELD_OUT_DOMAIN = "poetry"

# Per-cell sampling caps (see module docstring for the arithmetic).
AI_PER_CELL = 36                # calibration + validation combined, per (model, domain)
HUMAN_PER_DOMAIN = 360          # calibration + validation combined, per domain
HELD_OUT_AI_PER_CELL = 36       # per (held-out model, domain) and (model, held-out domain)
HELD_OUT_HUMAN_PER_DOMAIN = 324 # human rows in the held-out domain

CALIBRATION_FRACTION = 0.7

PLACEHOLDER_MARKER = "REPLACE_WITH_REAL_CONTENT"

# Metadata for the local fixture texts that become adversarial_cases.jsonl.
# long_document.txt is a mixed human+AI concatenation (used as a chunking
# edge case); it is labeled "ai" because it contains machine-generated
# content. Domains here are our own labels, not RAID's.
FIXTURE_META = {
    "ai_generated.txt": {"label": "ai", "source_model": "unknown", "domain": "marketing"},
    "human_casual.txt": {"label": "human", "source_model": None, "domain": "casual_chat"},
    "long_document.txt": {"label": "ai", "source_model": "unknown", "domain": "long_document_mixed"},
    "human_smooth.txt": {"label": "human", "source_model": None, "domain": "polished_prose"},
}

_WS = re.compile(r"\s+")


def normalize_text(text):
    """Near-duplicate key: casefold + collapse all whitespace."""
    return _WS.sub(" ", text.casefold()).strip()


def load_fixture_norms():
    """Normalized full texts of the ready fixtures (placeholders skipped)."""
    norms = []
    for path in sorted(FIXTURES_DIR.glob("*.txt")):
        raw = path.read_text(encoding="utf-8")
        if PLACEHOLDER_MARKER in raw:
            print(f"  skip fixture placeholder: {path.name}")
            continue
        norms.append(normalize_text(raw))
    return norms


def matches_fixture(norm, fixture_norm):
    """True if a row text equals or overlaps a fixture text (either direction)."""
    return norm == fixture_norm or norm in fixture_norm or fixture_norm in norm


def to_row(rec):
    is_ai = rec["model"] != "human"
    return {
        "text": rec["text"],
        "label": "ai" if is_ai else "human",
        "source_model": rec["model"] if is_ai else None,
        "domain": rec["domain"],
    }


def write_jsonl(path, rows):
    rows.sort(key=lambda r: (r["domain"], r["source_model"] or "", r["text"]))
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):,} rows -> {path.relative_to(HERE.parent)}")


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading {DATASET_ID} (config={CONFIG!r}, split={SPLIT!r}, "
          f"revision={REVISION!r})")
    print("      first run downloads the parquet shards (~2.4 GB); later runs use the cache")
    ds = load_dataset(DATASET_ID, CONFIG, split=SPLIT, revision=REVISION)

    print("[2/4] Filtering to non-adversarial rows (attack == 'none')")
    ds = ds.filter(lambda r: r["attack"] == "none")

    fixture_norms = load_fixture_norms()
    print(f"      {len(fixture_norms)} ready fixture text(s) loaded for exclusion")

    seen = set()
    pools = {}  # key -> {"rows": [...], "count": int, "rng": Random}

    def pool(key, cap):
        p = pools.get(key)
        if p is None:
            p = {"rows": [], "count": 0, "rng": random.Random(f"{SEED}:{key}")}
            pools[key] = p
        if "cap" not in p:
            p["cap"] = cap
        return p

    def offer(key, cap, rec):
        p = pool(key, cap)
        rows = p["rows"]
        p["count"] += 1
        if len(rows) < cap:
            rows.append(rec)
        else:
            j = p["rng"].randint(0, p["count"] - 1)
            if j < cap:
                rows[j] = rec

    print("[3/4] Reservoir-sampling per cell, deduplicating, routing held-out")
    scanned = 0
    for r in ds:
        scanned += 1
        if scanned % 1_000_000 == 0:
            print(f"      ... {scanned:,} rows scanned", flush=True)

        text = (r.get("generation") or "").strip()
        if not text:
            continue
        norm = normalize_text(text)
        if norm in seen:
            continue
        if any(matches_fixture(norm, f) for f in fixture_norms):
            continue
        seen.add(norm)

        model = r["model"]
        domain = r["domain"]
        rec = {"text": text, "model": model, "domain": domain}

        if model == HELD_OUT_MODEL:
            offer(("held", "model", HELD_OUT_MODEL, domain), HELD_OUT_AI_PER_CELL, rec)
        elif domain == HELD_OUT_DOMAIN:
            if model == "human":
                offer(("held", "human", HELD_OUT_DOMAIN), HELD_OUT_HUMAN_PER_DOMAIN, rec)
            else:
                offer(("held", "model", model, HELD_OUT_DOMAIN), HELD_OUT_AI_PER_CELL, rec)
        elif model == "human":
            offer(("main", "human", domain), HUMAN_PER_DOMAIN, rec)
        else:
            offer(("main", "ai", model, domain), AI_PER_CELL, rec)

    print(f"      scanned {scanned:,} rows total")

    calibration, validation, held_out = [], [], []
    for key, p in pools.items():
        rows = list(p["rows"])
        if key[0] == "held":
            held_out.extend(rows)
            continue
        p["rng"].shuffle(rows)
        n_calib = round(CALIBRATION_FRACTION * len(rows))
        calibration.extend(rows[:n_calib])
        validation.extend(rows[n_calib:])

    print("[4/4] Writing splits")
    write_jsonl(DATASET_DIR / "calibration.jsonl", [to_row(r) for r in calibration])
    write_jsonl(DATASET_DIR / "validation.jsonl", [to_row(r) for r in validation])
    write_jsonl(DATASET_DIR / "held_out.jsonl", [to_row(r) for r in held_out])

    # Adversarial cases: the local fixture texts, kept separate by design.
    adv_rows = []
    for path in sorted(FIXTURES_DIR.glob("*.txt")):
        raw = path.read_text(encoding="utf-8").strip()
        if PLACEHOLDER_MARKER in raw:
            print(f"  (adversarial_cases) skipping placeholder {path.name}")
            continue
        meta = FIXTURE_META.get(path.name)
        if meta is None:
            print(f"  (adversarial_cases) no metadata for {path.name}, skipping")
            continue
        adv_rows.append(
            {
                "text": raw,
                "label": meta["label"],
                "source_model": meta["source_model"],
                "domain": meta["domain"],
            }
        )
    write_jsonl(HERE / "adversarial_cases.jsonl", adv_rows)

    total = len(calibration) + len(validation) + len(held_out)
    print(f"\nDone. calibration={len(calibration):,} validation={len(validation):,} "
          f"held_out={len(held_out):,} total={total:,} (+{len(adv_rows)} adversarial cases)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
