import re

SENTENCE_RE = re.compile(r"[.!?]+(?=\s|$)")


def chunk_text(text: str, chunk_size: int = 2000) -> list[tuple[int, int, str]]:
    """Split cleaned text into chunks of roughly ``chunk_size`` characters.

    Breaks on sentence boundaries (sentence-ending punctuation followed by
    whitespace or end of text) where possible, falling back to a hard
    character break mid-sentence when a chunk contains no boundary.

    Returns ``(start_index, end_index, chunk_text)`` tuples where the indices
    are positions into the ORIGINAL cleaned text. Chunks tile the text
    contiguously (``chunk[i].end == chunk[i+1].start``) and each chunk is at
    most ``chunk_size`` characters. This matters for the frontend's
    text-highlighting feature: segments can be rendered directly against the
    full text without overlap or gaps.

    Lightweight regex splitter by design — no heavy NLP dependency. It does
    not special-case abbreviations (e.g. "e.g."), which is acceptable: a
    missed boundary simply falls back to a hard character break.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    n = len(text)
    if not text:
        return []
    if n <= chunk_size:
        return [(0, n, text)]

    chunks: list[tuple[int, int, str]] = []
    start = 0
    while start < n:
        remaining = n - start
        if remaining <= chunk_size:
            chunks.append((start, n, text[start:]))
            break

        limit = start + chunk_size
        best: int | None = None
        for match in SENTENCE_RE.finditer(text, start, limit):
            end = match.end()
            if end <= limit:
                best = end
        if best is None:
            best = limit
        chunks.append((start, best, text[start:best]))
        start = best
    return chunks
