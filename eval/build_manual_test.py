"""Phase 6: build the informal manual-validation set from UNSEEN datasets.

Three files into eval/manual_test/:

  human_50.jsonl  50 human-written answers from HC3 (Hello-SimpleAI/HC3,
                  cc-by-sa-4.0), varied across its five sources.
  ai_50.jsonl     50 ChatGPT answers from HC3 (one per distinct question).
  mixed_50.jsonl  50 human->AI-revised texts from OpAI-Bench
                  (OpAI-Bench1/OpAI-Bench, apache-2.0), sampled from the TEST
                  split's v1..v7 revision versions so every text is a genuine
                  human/AI mix, dominated by the qwen3-8b generator (a
                  held-out generator not used anywhere else in this project).

Nothing in these files may overlap eval/dataset/*.jsonl, eval/fixtures/*.txt
or eval/adversarial_cases.jsonl (RAID is already used for calibration /
validation / held-out, so the manual set must be genuinely unseen). The
near-dup check is the same approach as build_dataset.py: casefold + collapse
whitespace, then exact match OR containment in either direction.

Every row also stores a stable row_id (ids.row_id over its content) so the
scored run file can be joined back to full text and mix metadata later.

Raw data is downloaded to an external cache dir (default /tmp/opencode/
manual_test_data, override with --data-dir); nothing but the small JSONL
outputs is written into the repo.

Usage:
    backend/.venv/bin/python eval/build_manual_test.py [--data-dir DIR]
"""

import argparse
import csv
import json
import pathlib
import random
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ids import normalize_text, row_id  # noqa: E402

SEED = 42
MANUAL_DIR = HERE / "manual_test"

HC3_FILE = "hc3_all.jsonl"
OPAI_FILES = {
    "abstracts": ["abstracts_qwen3-8b", "abstracts_gpt-5.4"],
    "essays": ["essays_qwen3-8b", "essays_gpt-5.4"],
    "news": ["news_qwen3-8b", "news_gpt-5.4"],
    "reports": ["reports_qwen3-8b", "reports_gpt-5.4"],
}

HC3_SOURCE_CAPS = {
    "reddit_eli5": 20,
    "finance": 10,
    "medicine": 7,
    "open_qa": 8,
    "wiki_csai": 5,
}
assert sum(HC3_SOURCE_CAPS.values()) == 50

MIN_ANSWER_CHARS = 100

# Mixed-set quotas: qwen3-8b is the explicitly requested held-out generator,
# gpt-5.4 provides a second unseen frontier generator across all four domains.
MIXED_QUOTAS = {
    "qwen3-8b": {"abstracts": 10, "essays": 10, "news": 9, "reports": 9},
    "gpt-5.4": {"abstracts": 3, "essays": 3, "news": 3, "reports": 3},
}


def load_hc3(data_dir: pathlib.Path) -> list[dict]:
    rows = []
    with open(data_dir / HC3_FILE, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if not rec["human_answers"] or not rec["chatgpt_answers"]:
                continue
            human = rec["human_answers"][0]
            chatgpt = rec["chatgpt_answers"][0]
            if len(human) < MIN_ANSWER_CHARS or len(chatgpt) < MIN_ANSWER_CHARS:
                continue
            rows.append(
                {
                    "question": rec["question"],
                    "source": rec["source"],
                    "human": human,
                    "chatgpt": chatgpt,
                }
            )
    return rows


def sample_hc3(rows: list[dict], key: str, used_questions: set[str],
               rng: random.Random) -> list[dict]:
    """Draw 50 answers, one per distinct question, capped per HC3 source."""
    chosen: list[dict] = []
    for source, cap in HC3_SOURCE_CAPS.items():
        pool = [r for r in rows if r["source"] == source]
        rng.shuffle(pool)
        taken = 0
        for r in pool:
            if taken >= cap:
                break
            if r["question"] in used_questions:
                continue
            chosen.append(
                {
                    "text": r[key],
                    "question": r["question"],
                    "source": r["source"],
                }
            )
            used_questions.add(r["question"])
            taken += 1
    return chosen


def load_opaibench(data_dir: pathlib.Path) -> list[dict]:
    rows = []
    for domain, gens in OPAI_FILES.items():
        for gen in gens:
            with open(data_dir / f"opaibench_test_{gen}.csv",
                      newline="", encoding="utf-8") as fh:
                for rec in csv.DictReader(fh):
                    rows.append(
                        {
                            "text": rec["text"],
                            "domain": rec["domain"],
                            "generator": rec["generator"],
                            "version": rec["version"],
                            "edit_operation": rec["edit_operation"] or "none",
                            "ai_sentence_ratio": float(rec["ai_sentence_ratio"]),
                            "sentences": json.loads(rec["sentences"]),
                            "sentence_labels": json.loads(rec["sentence_labels"]),
                            "record_id": rec["record_id"],
                        }
                    )
    return rows


def draw_mixed_cell(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Draw n rows from a (generator, domain) cell, covering every edit op."""
    rows = list(rows)
    rng.shuffle(rows)
    by_op: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_op[r["edit_operation"]].append(r)
    chosen: list[dict] = []
    seen: set[str] = set()
    ops = list(by_op)
    rng.shuffle(ops)
    for op in ops:  # guarantee at least one row per operation
        if len(chosen) >= n:
            break
        for r in by_op[op]:
            if r["record_id"] not in seen:
                chosen.append(r)
                seen.add(r["record_id"])
                break
    for r in rows:  # fill the rest
        if len(chosen) >= n:
            break
        if r["record_id"] not in seen:
            chosen.append(r)
            seen.add(r["record_id"])
    return chosen[:n]


def sample_mixed(rows: list[dict], rng: random.Random) -> list[dict]:
    pool = [r for r in rows if r["version"] != "v0" and r["version"] != "v8"]
    chosen: list[dict] = []
    for gen, domains in MIXED_QUOTAS.items():
        for domain, n in domains.items():
            cell = [r for r in pool if r["generator"] == gen and r["domain"] == domain]
            chosen.extend(draw_mixed_cell(cell, n, rng))
    return chosen


def load_reference_texts() -> set[str]:
    """Normalized texts from RAID splits + adversarial cases + fixtures."""
    texts: set[str] = set()
    for name in ("calibration", "validation", "held_out"):
        path = HERE / "dataset" / f"{name}.jsonl"
        if path.exists():
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    texts.add(normalize_text(json.loads(line)["text"]))
    adv = HERE / "adversarial_cases.jsonl"
    if adv.exists():
        with open(adv, encoding="utf-8") as fh:
            for line in fh:
                texts.add(normalize_text(json.loads(line)["text"]))
    for path in (HERE / "fixtures").glob("*.txt"):
        texts.add(normalize_text(path.read_text(encoding="utf-8")))
    return texts


def overlaps(norm: str, reference: set[str]) -> bool:
    """Exact match OR containment in either direction (build_dataset approach)."""
    if norm in reference:
        return True
    for ref in reference:
        if norm in ref or ref in norm:
            return True
    return False


def dedupe_vs_references(candidates: list[dict], reference: set[str]) -> tuple[list[dict], list[str]]:
    """Drop rows that overlap reference texts or duplicate each other."""
    kept: list[dict] = []
    rejected: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        norm = normalize_text(c["text"])
        if norm in seen:
            rejected.append(f"dup-in-set {c.get('question', c.get('record_id'))}")
            continue
        if overlaps(norm, reference):
            rejected.append(f"overlap-ref {c.get('question', c.get('record_id'))}")
            continue
        seen.add(norm)
        kept.append(c)
    return kept, rejected


def write_file(path: pathlib.Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows)} rows -> {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=pathlib.Path,
        default=pathlib.Path("/tmp/opencode/manual_test_data"),
        help="dir with the raw downloads (default /tmp/opencode/manual_test_data)",
    )
    args = parser.parse_args()

    MANUAL_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    reference = load_reference_texts()
    print(f"reference texts loaded: {len(reference)}")

    hc3 = load_hc3(args.data_dir)
    print(f"HC3 rows (usable): {len(hc3)}")
    used: set[str] = set()
    human = sample_hc3(hc3, "human", used, rng)
    ai = sample_hc3(hc3, "chatgpt", used, rng)

    human_rows = [
        {
            "text": r["text"],
            "true_label": "human",
            "source_dataset": "HC3 (Hello-SimpleAI/HC3, cc-by-sa-4.0)",
            "source_model": None,
            "source": r["source"],
            "question": r["question"],
        }
        for r in human
    ]
    ai_rows = [
        {
            "text": r["text"],
            "true_label": "ai",
            "source_dataset": "HC3 (Hello-SimpleAI/HC3, cc-by-sa-4.0)",
            "source_model": "chatgpt",
            "source": r["source"],
            "question": r["question"],
        }
        for r in ai
    ]

    opai = load_opaibench(args.data_dir)
    mixed = sample_mixed(opai, rng)
    mixed_rows = [
        {
            "text": r["text"],
            "mix_type": f"{r['edit_operation']}_v{r['version'][1:]}",
            "source_dataset": "OpAI-Bench (OpAI-Bench1/OpAI-Bench, apache-2.0)",
            "source_model": r["generator"],
            "domain": r["domain"],
            "version": r["version"],
            "edit_operation": r["edit_operation"],
            "ai_sentence_ratio": r["ai_sentence_ratio"],
            "sentences": r["sentences"],
            "sentence_labels": r["sentence_labels"],
        }
        for r in mixed
    ]

    # --- near-dup + in-set dedupe against RAID/fixtures and each other ---
    for name, rows in (("human_50", human_rows), ("ai_50", ai_rows), ("mixed_50", mixed_rows)):
        kept, rejected = dedupe_vs_references(rows, reference)
        print(f"{name}: {len(rows)} drawn, {len(rejected)} rejected "
              f"({', '.join(rejected[:5])})")
        rows[:] = kept

    # --- attach stable row_ids (same function the scorer uses) ---
    def attach(rows: list[dict]) -> None:
        for r in rows:
            label = r.get("true_label") or "mixed"
            src_model = r.get("source_model")
            domain = r.get("source") or r.get("domain") or "mixed"
            r["row_id"] = row_id(
                {"text": r["text"], "label": label,
                 "source_model": src_model, "domain": domain}
            )

    for rows in (human_rows, ai_rows, mixed_rows):
        attach(rows)

    write_file(MANUAL_DIR / "human_50.jsonl", human_rows)
    write_file(MANUAL_DIR / "ai_50.jsonl", ai_rows)
    write_file(MANUAL_DIR / "mixed_50.jsonl", mixed_rows)

    # summary
    from collections import Counter
    print("\n--- human_50 sources:", dict(Counter(r["source"] for r in human_rows)))
    print("--- ai_50 sources:   ", dict(Counter(r["source"] for r in ai_rows)))
    print("--- mixed_50 by generator:", dict(Counter(r["source_model"] for r in mixed_rows)))
    print("--- mixed_50 by domain:   ", dict(Counter(r["domain"] for r in mixed_rows)))
    print("--- mixed_50 by mix_type: ", dict(Counter(r["mix_type"] for r in mixed_rows)))
    print(f"--- mixed_50 ai_sentence_ratio range: "
          f"{min(r['ai_sentence_ratio'] for r in mixed_rows):.2f}.."
          f"{max(r['ai_sentence_ratio'] for r in mixed_rows):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
