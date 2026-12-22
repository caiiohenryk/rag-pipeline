from rag_chatbot.retrieval.hybrid import rrf_fuse


def item(source):
    return {"source": source, "chunk_index": 0, "text": source}


def test_item_in_both_rankings_comes_first():
    fused = rrf_fuse([[item("a"), item("b")], [item("b"), item("c")]])

    assert fused[0]["source"] == "b"
    assert len(fused) == 3


def test_empty_ranking_does_not_change_the_order():
    ranking = [item("a"), item("b")]

    assert [row["source"] for row in rrf_fuse([ranking, []])] == ["a", "b"]
