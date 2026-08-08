import pytest

from app.preprocessing.chunking import chunk_text


def test_chunk_text_shorter_than_chunk_size():
    text = "Short."
    chunks = chunk_text(text, chunk_size=2000)
    assert len(chunks) == 1
    start, end, chunk = chunks[0]
    assert (start, end, chunk) == (0, len(text), text)


def test_chunk_text_empty_returns_no_chunks():
    assert chunk_text("") == []


def test_chunk_text_breaks_on_sentence_boundaries_and_tiles():
    text = " ".join(f"Sentence {i} with some filler words ends here." for i in range(50))
    chunks = chunk_text(text, chunk_size=100)

    assert chunks[0][0] == 0
    assert chunks[-1][1] == len(text)
    assert all(len(chunk) <= 100 for _, _, chunk in chunks)

    for (start, end, chunk), (next_start, _, _) in zip(chunks, chunks[1:]):
        assert end == next_start, "chunks must tile contiguously"
    for start, end, chunk in chunks:
        assert text[start:end] == chunk, "indices must point into original text"

    for start, end, chunk in chunks[:-1]:
        assert text[end - 1] in ".!?", "interior chunks must end at a sentence boundary"


def test_chunk_text_falls_back_to_hard_break_without_boundaries():
    text = "a" * 5000
    chunks = chunk_text(text, chunk_size=2000)
    assert [end - start for start, end, _ in chunks] == [2000, 2000, 1000]
    assert chunks[0][1] == chunks[1][0] == 2000
    assert chunks[1][1] == chunks[2][0] == 4000
    assert chunks[0][2] == "a" * 2000


def test_chunk_text_rejects_nonpositive_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=0)
