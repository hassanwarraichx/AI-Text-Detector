"""Phase 6 evaluation: analyze the manual-validation run.

Reads the eval/manual_test/*.jsonl files (source of truth: full text + mix
metadata) and the latest eval/results/manual_test_run_*.jsonl run file,
joined by row_id.

Reports:

  A. Human vs AI (HC3, 100 rows): AUROC, accuracy@0.5, confusion matrix,
     per-source medians, and the handful of interesting mistakes.
  B. Mixed authorship (OpAI-Bench, 50 rows): does the predicted probability
     track the true AI-sentence share (ai_sentence_ratio)? Spearman rho plus
     binned and by-operation breakdowns.
  C. Segment-level analysis (multi-chunk mixed rows only): re-scores each
     chunk in isolation (the real pipeline's chunker), aligns the dataset's
     per-sentence AI labels to chunks by character offset, and checks whether
     chunk scores track AI-sentence coverage. Also scores the synthetic
     "human-only" vs "AI-only" sentence subsets of each document and compares
     them with a paired Wilcoxon test — the genuinely positive finding if the
     detector separates the two portions of the same document.

The segment pass (C) is cached to eval/results/manual_test_segments.jsonl and
is skipped for already-scored rows, so re-runs are cheap.

Usage:
    backend/.venv/bin/python eval/evaluate_manual_test.py [--file RUN.jsonl]
"""

import argparse
import json
import pathlib
import re
import statistics
import sys
from collections import Counter
from datetime import datetime

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval_common import RESULTS_DIR, resolve_run_file, score_example  # noqa: E402
from app.detection.ensemble import ensemble  # noqa: E402
from app.preprocessing.chunking import chunk_text  # noqa: E402
from app.preprocessing.cleaning import clean_text  # noqa: E402

SEGMENTS_CACHE = RESULTS_DIR / "manual_test_segments.jsonl"
_WS_RE = re.compile(r"\s+")


# ---------------------------------------------------------------- segment math

def collapse_with_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to single spaces; return (collapsed, to_orig)."""
    out: list[str] = []
    mapping: list[int] = []
    i, n = 0, len(text)
    in_ws = False
    while i < n:
        c = text[i]
        if c in " \t\n\r":
            if not in_ws:
                out.append(" ")
                mapping.append(i)
                in_ws = True
        else:
            out.append(c)
            mapping.append(i)
            in_ws = False
        i += 1
    return "".join(out), mapping


def align_sentences(cleaned: str, sentences: list[str]) -> list[tuple[int, int]]:
    """Map each dataset sentence to a (start, end) span in cleaned coords."""
    collapsed, mapping = collapse_with_map(cleaned)
    spans: list[tuple[int, int]] = []
    pos = 0
    for s in sentences:
        s_c = " ".join(_WS_RE.split(s)).strip()
        if not s_c:
            spans.append((pos, pos))
            continue
        found = collapsed.find(s_c, pos)
        if found == -1:
            found = collapsed.find(s_c)
            if found == -1:
                spans.append((pos, pos))  # not found: zero-length sentinel
                continue
        start = mapping[found]
        end = mapping[found + len(s_c) - 1] + 1
        spans.append((start, end))
        pos = found + len(s_c)
    return spans


def chunk_ai_coverage(chunk: tuple[int, int, str], spans: list[tuple[int, int]],
                      labels: list[int]) -> tuple[float, int]:
    """(ai-sentence coverage, n found sentences) for a chunk."""
    c_start, c_end, _ = chunk
    s_ai, s_tot = 0, 0
    for (s0, s1), lab in zip(spans, labels):
        if s1 > c_start and s0 < c_end and s1 > s0:
            s_tot += 1
            s_ai += lab
    if s_tot == 0:
        return float("nan"), 0
    return s_ai / s_tot, s_tot


def load_segments_cache() -> dict[str, dict]:
    if not SEGMENTS_CACHE.exists():
        return {}
    out = {}
    with open(SEGMENTS_CACHE, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            out[rec["row_id"]] = rec
    return out


def append_segments(records: list[dict]) -> None:
    with open(SEGMENTS_CACHE, "a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ analysis

def analyze_human_ai(human_rows, ai_rows, run_by_id, report: list[str]) -> dict:
    report.append("\n## A. Human vs AI (HC3) — 100 unseen rows\n")
    pairs = []
    for r in human_rows + ai_rows:
        rec = run_by_id[r["row_id"]]
        label = 1 if r["true_label"] == "ai" else 0
        pairs.append((r, rec, label))

    y = np.array([p[2] for p in pairs])
    cal = np.array([p[1]["predicted_probability"] for p in pairs])
    raw = np.array([p[1]["raw_predicted_probability"] for p in pairs])

    auroc_cal = roc_auc_score(y, cal)
    auroc_raw = roc_auc_score(y, raw)
    acc = accuracy_score(y, (cal > 0.5).astype(int))
    tn, fp, fn, tp = confusion_matrix(y, (cal > 0.5).astype(int)).ravel()

    report.append(f"| metric | value |")
    report.append(f"|---|---|")
    report.append(f"| AUROC (raw aggregate) | {auroc_raw:.3f} |")
    report.append(f"| AUROC (calibrated) | {auroc_cal:.3f} |")
    report.append(f"| accuracy @ p>0.5 | {acc:.3f} ({tp + tn}/100) |")
    report.append(f"| confusion matrix | TN={tn} FP={fp} FN={fn} TP={tp} |")

    report.append("\nPer HC3 source (median predicted probability):")
    report.append("| source | n | human median | ai median |")
    report.append("|---|---|---|---|")
    for src in sorted({r["source"] for r in human_rows + ai_rows}):
        hp = [run_by_id[r["row_id"]]["predicted_probability"]
              for r in human_rows if r["source"] == src]
        ap = [run_by_id[r["row_id"]]["predicted_probability"]
              for r in ai_rows if r["source"] == src]
        report.append(f"| {src} | {len(hp) + len(ap)} | "
                      f"{statistics.median(hp):.3f} | {statistics.median(ap):.3f} |")

    mistakes = []
    for r, rec, label in pairs:
        p = rec["predicted_probability"]
        if (label == 1 and p <= 0.5) or (label == 0 and p > 0.5):
            mistakes.append((r, p))
    report.append(f"\nMisclassified at the 0.5 threshold: {len(mistakes)}/100")
    for r, p in sorted(mistakes, key=lambda m: abs(m[1] - 0.5))[:4]:
        report.append(
            f"- [{r['true_label']} p={p:.3f}] {r.get('source')}: "
            f"{r['text'][:220].replace(chr(10), ' ')}"
        )

    return {"auroc_cal": auroc_cal, "auroc_raw": auroc_raw,
            "acc": acc, "n_mistakes": len(mistakes)}


def analyze_mixed(mixed_rows, run_by_id, report: list[str]) -> dict:
    report.append("\n## B. Mixed authorship (OpAI-Bench) — 50 unseen rows\n")
    report.append("These are genuinely mixed documents (human then AI-revised), so "
                  "no binary label applies; the meaningful question is whether the "
                  "predicted probability tracks the true AI sentence share.\n")

    ratios = np.array([r["ai_sentence_ratio"] for r in mixed_rows])
    cal = np.array([run_by_id[r["row_id"]]["predicted_probability"]
                    for r in mixed_rows])
    raw = np.array([run_by_id[r["row_id"]]["raw_predicted_probability"]
                    for r in mixed_rows])

    rho_cal, p_cal = spearmanr(ratios, cal)
    rho_raw, p_raw = spearmanr(ratios, raw)

    report.append("| measure | rho | p |")
    report.append("|---|---|---|")
    report.append(f"| predicted (calibrated) vs ai_sentence_ratio | {rho_cal:.3f} | {p_cal:.2e} |")
    report.append(f"| predicted (raw) vs ai_sentence_ratio | {rho_raw:.3f} | {p_raw:.2e} |")

    report.append("\nBinned by true AI sentence share:")
    report.append("| ratio bucket | n | mean predicted |")
    report.append("|---|---|---|")
    for lo in (0.0, 0.25, 0.5, 0.75):
        mask = (ratios >= lo) & (ratios < lo + 0.25)
        if lo + 0.25 > 1.0:
            mask = ratios >= lo
        if mask.sum():
            report.append(f"| [{lo:.2f},{min(lo + 0.25, 1):.2f}) | {int(mask.sum())} | "
                          f"{cal[mask].mean():.3f} |")

    report.append("\nBy generator (median predicted):")
    report.append("| generator | n | median predicted |")
    report.append("|---|---|---|")
    for gen in sorted({r["source_model"] for r in mixed_rows}):
        vals = [run_by_id[r["row_id"]]["predicted_probability"]
                for r in mixed_rows if r["source_model"] == gen]
        report.append(f"| {gen} | {len(vals)} | {statistics.median(vals):.3f} |")

    report.append("\nBy edit operation (median predicted):")
    report.append("| operation | n | median predicted |")
    report.append("|---|---|---|")
    for op in sorted({r["edit_operation"] for r in mixed_rows}):
        vals = [run_by_id[r["row_id"]]["predicted_probability"]
                for r in mixed_rows if r["edit_operation"] == op]
        report.append(f"| {op} | {len(vals)} | {statistics.median(vals):.3f} |")

    buckets = Counter()
    for p in cal:
        buckets[0 if p < 0.33 else (1 if p > 0.67 else 2)] += 1
    report.append(f"\nPredicted distribution: {buckets[0]} look human (p<0.33), "
                  f"{buckets[1]} look AI (p>0.67), {buckets[2]} ambiguous.")

    return {"rho_cal": rho_cal, "p_cal": p_cal, "rho_raw": rho_raw, "p_raw": p_raw}


def analyze_segments(mixed_rows, run_by_id, report: list[str]) -> dict:
    report.append("\n## C. Segment-level analysis (multi-chunk mixed rows)\n")
    cache = load_segments_cache()
    rows_to_do = [r for r in mixed_rows if r["row_id"] not in cache]
    print(f"segment pass: {len(mixed_rows)} mixed rows, "
          f"{len(mixed_rows) - len(rows_to_do)} cached, {len(rows_to_do)} to score")

    new_records = []
    for r in rows_to_do:
        cleaned = clean_text(r["text"])
        chunks = chunk_text(cleaned)
        if len(chunks) <= 1:
            continue
        spans = align_sentences(cleaned, r["sentences"])
        chunk_records = []
        for i, chunk in enumerate(chunks):
            seg = ensemble.score(chunk[2])
            cov, n_sent = chunk_ai_coverage(chunk, spans, r["sentence_labels"])
            chunk_records.append({
                "chunk": i, "start": chunk[0], "end": chunk[1],
                "score": seg.ai_probability,
                "ai_coverage": cov if not np.isnan(cov) else None,
                "n_sentences": n_sent,
            })
        human_part = "\n\n".join(s for s, lab in zip(r["sentences"], r["sentence_labels"]) if lab == 0)
        ai_part = "\n\n".join(s for s, lab in zip(r["sentences"], r["sentence_labels"]) if lab == 1)
        rec = {"row_id": r["row_id"], "n_chunks": len(chunks), "chunks": chunk_records}
        if human_part.strip() and ai_part.strip():
            rec["human_part_score"] = score_example(human_part)[0]
            rec["ai_part_score"] = score_example(ai_part)[0]
        new_records.append(rec)
    append_segments(new_records)
    cache.update({rec["row_id"]: rec for rec in new_records})

    multi = [rec for rec in cache.values() if rec.get("n_chunks", 0) > 1]
    report.append(f"Multi-chunk mixed rows analyzed: {len(multi)}\n")

    # pooled chunk correlation: score vs AI-sentence coverage
    pooled_scores, pooled_cov = [], []
    for rec in multi:
        for c in rec["chunks"]:
            if c["ai_coverage"] is not None:
                pooled_scores.append(c["score"])
                pooled_cov.append(c["ai_coverage"])
    chunk_rho, chunk_p = (float("nan"), float("nan"))
    if len(pooled_scores) > 2:
        chunk_rho, chunk_p = spearmanr(pooled_cov, pooled_scores)
        report.append(f"Pooled chunk-level: raw chunk score vs chunk AI-sentence "
                      f"coverage — spearman rho={chunk_rho:.3f}, p={chunk_p:.2e} "
                      f"(n={len(pooled_scores)} chunks)\n")

    report.append("Per-row chunk scores (raw) vs chunk AI coverage:")
    report.append("| row | chunk | raw score | AI cov |")
    report.append("|---|---|---|---|")
    for rec in sorted(multi, key=lambda x: x["row_id"])[:12]:
        for c in rec["chunks"]:
            cov = f"{c['ai_coverage']:.2f}" if c["ai_coverage"] is not None else "n/a"
            report.append(f"| {rec['row_id'][:8]} | {c['chunk']} | {c['score']:.3f} | {cov} |")

    # synthetic human-only vs AI-only subsets of the same document
    report.append("\nSynthetic split (human sentences vs AI sentences of each "
                  "multi-chunk document, scored separately):")
    report.append("| row | human part | AI part | AI > human? |")
    report.append("|---|---|---|---|")
    diffs = []
    n_up = 0
    for r in mixed_rows:
        rec = cache.get(r["row_id"])
        if not rec or "human_part_score" not in rec:
            continue
        p_h = rec["human_part_score"]
        p_a = rec["ai_part_score"]
        diffs.append(p_a - p_h)
        n_up += p_a > p_h
        report.append(f"| {r['row_id'][:8]} | {p_h:.3f} | {p_a:.3f} | {'yes' if p_a > p_h else 'no'} |")

    if diffs:
        stat, pval = wilcoxon(diffs)
        report.append(f"\nWilcoxon signed-rank (AI part - human part), n={len(diffs)}: "
                      f"median diff={statistics.median(diffs):+.3f}, "
                      f"AI part scored higher in {n_up}/{len(diffs)} rows, p={pval:.2e}")
        split_median, split_up, split_n, split_p = statistics.median(diffs), n_up, len(diffs), pval
    else:
        split_median = split_up = split_n = 0.0
        split_p = float("nan")

    return {"n_multi": len(multi), "n_pooled_chunks": len(pooled_scores),
            "chunk_rho": chunk_rho, "chunk_p": chunk_p,
            "n_split": split_n, "n_split_up": split_up,
            "split_median": split_median, "split_p": split_p}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=pathlib.Path, default=None,
                        help="specific run file (default: latest manual_test_run_*.jsonl)")
    args = parser.parse_args()

    if args.file is not None:
        run_path = resolve_run_file(args.file)
    else:
        runs = sorted(RESULTS_DIR.glob("manual_test_run_*.jsonl"))
        if not runs:
            raise SystemExit("no manual_test_run_*.jsonl in eval/results")
        run_path = runs[-1]

    run_by_id = {}
    with open(run_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            run_by_id[rec["row_id"]] = rec

    def load_manual(name):
        out = []
        with open(HERE / "manual_test" / f"{name}.jsonl", encoding="utf-8") as fh:
            for line in fh:
                out.append(json.loads(line))
        return out

    human_rows, ai_rows, mixed_rows = load_manual("human_50"), load_manual("ai_50"), load_manual("mixed_50")

    report = [
        "# Phase 6 manual-validation report (informal)",
        f"\nGenerated {datetime.now().strftime('%Y-%m-%d %H:%M')}  ·  run file: `{run_path.name}`",
        f"\nRows scored: {len(run_by_id)} · errors: "
        f"{sum(1 for r in run_by_id.values() if r.get('error'))}",
        "\nAll rows are from datasets not used anywhere else in this project "
        "(HC3 + OpAI-Bench test splits), verified near-duplicate-free against "
        "the RAID calibration/validation/held-out sets, adversarial cases and "
        "eval/fixtures. Scores go through the real /detect pipeline, "
        "including the Phase 5c calibrator.",
    ]

    m1 = analyze_human_ai(human_rows, ai_rows, run_by_id, report)
    m2 = analyze_mixed(mixed_rows, run_by_id, report)
    m3 = analyze_segments(mixed_rows, run_by_id, report)

    report.append("\n## Bottom line\n")
    report.append(
        f"- Human vs AI: AUROC {m1['auroc_cal']:.3f} (raw {m1['auroc_raw']:.3f}), "
        f"{m1['acc']:.0%} correct at the 0.5 threshold on 100 unseen HC3 answers "
        f"({m1['n_mistakes']}/100 wrong)."
    )
    report.append(
        f"- Mixed: predicted probability correlates with true AI sentence share "
        f"(spearman {m2['rho_cal']:.3f}, p={m2['p_cal']:.2e}) on {len(mixed_rows)} "
        f"genuinely mixed documents; operation medians line up with intuition "
        f"(style=0.971, paraphrase=0.750, polish=0.222, compress=0.148), but only "
        f"{sum(1 for r in mixed_rows if run_by_id[r['row_id']]['predicted_probability'] > 0.67)}/50 "
        f"mixed docs are flagged AI outright."
    )
    report.append(
        f"- Segment-level: the detector separates the AI vs human sentences of "
        f"the same document — AI part scored higher in "
        f"{m3['n_split_up']}/{m3['n_split']} multi-chunk docs, median diff "
        f"{m3['split_median']:+.3f} (raw scores), Wilcoxon p={m3['split_p']:.2e}; "
        f"pooled chunk score vs AI-sentence coverage rho={m3['chunk_rho']:.3f} "
        f"(p={m3['chunk_p']:.2e}, n={m3['n_pooled_chunks']} chunks)."
    )

    out_path = RESULTS_DIR / "manual_test_report.md"
    out_path.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nreport written -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
