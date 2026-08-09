"""Shared helpers: the stable row-ID scheme for evaluation records.

row_id is a function of CONTENT (label | source_model | domain |
normalized_text), not of array position or sample size, so records can be
matched across runs with different SAMPLE_SIZE values or reordered input.
Both run_evaluation.py (which assigns IDs) and inspect_errors.py (which
joins full text back via the ID) must use this one definition so they can
never drift.
"""

import hashlib

POSITIVE_LABEL = "ai"


def normalize_text(text: str) -> str:
    """Near-duplicate / matching key: casefold + collapse whitespace."""
    return " ".join(text.casefold().split())


def row_id(rec) -> str:
    """Stable content hash of a {text, label, source_model, domain} record."""
    key = (
        f"{rec['label']}|{rec['source_model'] or ''}|{rec['domain']}|"
        f"{normalize_text(rec['text'])}"
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()
