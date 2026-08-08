"""Phase 5a: report summary statistics for the assembled evaluation dataset.

Prints, for each split:
  - total row count
  - human/AI balance (counts and percentage)
  - number of distinct model families (AI rows) and domains

Then asserts programmatically that the held-out *model* and the held-out
*domain* never appear in calibration+validation, and that no text is shared
between held-out and the rest. (Other generators and the prose domains
necessarily appear on both sides: the held-out domain poetry contains gpt2,
llama-chat, etc., which also appear in calib+val within the prose domains.
The disjointness that matters is on the held-out model family and on the
held-out domain itself.)
"""

import json
import sys
from pathlib import Path

import pandas as pd

from build_dataset import HELD_OUT_DOMAIN, HELD_OUT_MODEL

HERE = Path(__file__).resolve().parent
DATASET_DIR = HERE / "dataset"
SPLITS = ["calibration.jsonl", "validation.jsonl", "held_out.jsonl"]


def load_rows(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def balance(df):
    counts = df["label"].value_counts()
    n = len(df)
    human = counts.get("human", 0)
    ai = counts.get("ai", 0)
    pct_h = human / n * 100 if n else 0.0
    pct_a = ai / n * 100 if n else 0.0
    return human, ai, pct_h, pct_a


def distinct_models(df):
    return sorted(sm for sm in df["source_model"].dropna().unique())


def main():
    if not (DATASET_DIR / SPLITS[0]).exists():
        print("No splits found. Run build_dataset.py first.")
        return 1

    data = {name: load_rows(DATASET_DIR / name) for name in SPLITS}
    frames = {name: pd.DataFrame(rows) for name, rows in data.items()}

    print("=" * 72)
    print("EVALUATION DATASET REPORT")
    print("=" * 72)
    for name in SPLITS:
        df = frames[name]
        human, ai, pct_h, pct_a = balance(df)
        print(f"\n--- {name} ({len(df):,} rows) ---")
        print(f"  human: {human:,} ({pct_h:.1f}%)   ai: {ai:,} ({pct_a:.1f}%)")
        print(f"  distinct domains ({df['domain'].nunique()}): "
              f"{', '.join(sorted(df['domain'].unique()))}")
        if len(df):
            models = distinct_models(df)
            print(f"  distinct AI model families ({len(models)}): "
                  f"{', '.join(models)}")

    print("\n" + "=" * 72)
    print("HELD-OUT INTEGRITY CHECKS (programmatic asserts)")
    print("=" * 72)

    calib = frames["calibration.jsonl"]
    val = frames["validation.jsonl"]
    held = frames["held_out.jsonl"]
    main = pd.concat([calib, val], ignore_index=True)

    held_models = set(distinct_models(held))
    main_models = set(distinct_models(main))
    print(f"\n  held-out model families : {sorted(held_models)}")
    print(f"  calib+val model families: {sorted(main_models)}")

    held_domains = set(held["domain"].unique())
    main_domains = set(main["domain"].unique())
    print(f"  held-out domains : {sorted(held_domains)}")
    print(f"  calib+val domains: {sorted(main_domains)}")

    # Only the held-out *model* and the held-out *domain* must be fully
    # absent from calibration+validation. Other generators legitimately
    # appear on both sides: e.g. gpt2 is in held-out via the poetry domain
    # AND in calib+val via the prose domains.
    assert HELD_OUT_MODEL not in main_models, (
        f"held-out model {HELD_OUT_MODEL!r} appears in calibration+validation"
    )
    assert HELD_OUT_DOMAIN not in main_domains, (
        f"held-out domain {HELD_OUT_DOMAIN!r} appears in calibration+validation"
    )
    assert HELD_OUT_MODEL in held_models, (
        f"held-out model {HELD_OUT_MODEL!r} missing from the held-out split"
    )
    assert HELD_OUT_DOMAIN in held_domains, (
        f"held-out domain {HELD_OUT_DOMAIN!r} missing from the held-out split"
    )
    print(f"\n  [OK] held-out model {HELD_OUT_MODEL!r} appears in held-out and "
          f"nowhere in calibration+validation")
    print(f"  [OK] held-out domain {HELD_OUT_DOMAIN!r} appears in held-out and "
          f"nowhere in calibration+validation")

    held_texts = set(held["text"])
    main_texts = set(main["text"])
    assert not (held_texts & main_texts), "a text appears in both held-out and calib+val"
    print("  [OK] no exact text overlap between held-out and calibration+validation")

    # Overall human/AI balance across the three RAID-derived splits.
    all_rows = [r for rows in data.values() for r in rows]
    all_df = pd.DataFrame(all_rows)
    human, ai, pct_h, pct_a = balance(all_df)
    print(f"\n  combined RAID splits: {len(all_df):,} rows, "
          f"human {human:,} ({pct_h:.1f}%), ai {ai:,} ({pct_a:.1f}%)")

    adv_path = HERE / "adversarial_cases.jsonl"
    if adv_path.exists():
        adv = pd.DataFrame(load_rows(adv_path))
        human_a, ai_a, _, _ = balance(adv)
        print(f"  adversarial_cases.jsonl: {len(adv)} rows "
              f"(human {human_a}, ai {ai_a}) — kept apart from the splits by design")
        print(f"    domains: {', '.join(sorted(adv['domain'].unique()))}")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
