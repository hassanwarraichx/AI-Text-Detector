import hashlib


def stub_score(text: str) -> float:
    """UNUSED - kept for reference/testing only.

    Phase 3a replaced this placeholder with the real classifier
    (``app.detection.classifier.ClassifierSignal``). It is kept around so the
    pre-Phase-3 deterministic behavior remains reproducible for tests and
    offline development. Do not wire it back into routes.py.
    """
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return digest[0] / 255.0
