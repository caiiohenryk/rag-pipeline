import pytest

from rag_chatbot.ingestion.chunk import chunk_text


def test_chunks_overlap_and_cover_the_text():
    text = "".join(chr(97 + index % 26) for index in range(100))
    chunks = chunk_text(text, chunk_size=40, overlap=10)

    assert chunks[0][-10:] == chunks[1][:10]
    assert chunks[0] + "".join(chunk[10:] for chunk in chunks[1:]) == text


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)
