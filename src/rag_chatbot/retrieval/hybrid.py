import sys

from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.ingestion.embed import load_model
from rag_chatbot.retrieval.lexical import retrieve_lexical
from rag_chatbot.retrieval.vector import retrieve as retrieve_vector

DEFAULT_QUESTION = "O que significa o erro ERR-4032?"
TOP_K = 5
CANDIDATES = 10
RRF_K = 60


def chunk_key(item):
    return f"{item['source']}:{item['chunk_index']}"


def rrf_fuse(rankings, rrf_k=RRF_K):
    scores = {}
    items = {}

    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            key = chunk_key(item)
            items[key] = item
            scores[key] = scores.get(key, 0.0) + 1 / (rrf_k + rank)

    ordered = sorted(scores, key=scores.get, reverse=True)
    fused = []
    for key in ordered:
        item = dict(items[key])
        item["rrf_score"] = scores[key]
        fused.append(item)
    return fused


def retrieve_hybrid(question, model, conn, top_k=TOP_K, candidates=CANDIDATES):
    vector_results = retrieve_vector(question, model, conn, top_k=candidates)
    lexical_results = retrieve_lexical(question, conn, top_k=candidates)
    fused = rrf_fuse([vector_results, lexical_results])
    return fused[:top_k]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    try:
        conn = connect()
        ensure_schema(conn)
        model = load_model()
        results = retrieve_hybrid(question, model, conn)
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print(f"Pergunta: {question}")
    print("Busca: hibrida")
    print(f"Resultados: {len(results)}")
    print()

    for rank, item in enumerate(results, start=1):
        print(
            f"--- resultado {rank} "
            f"(fonte={item['source']}, chunk={item['chunk_index']}, "
            f"rrf={item['rrf_score']:.4f}) ---"
        )
        print(item["text"])
        print()

    conn.close()
