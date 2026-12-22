import sys

from sentence_transformers import CrossEncoder

from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.ingestion.embed import load_model
from rag_chatbot.retrieval.hybrid import retrieve_hybrid

DEFAULT_QUESTION = "O que acontece na reincidência de quem descumpre as regras de conduta?"
TOP_K = 5
CANDIDATES = 10
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def load_reranker(model_name=RERANK_MODEL):
    return CrossEncoder(model_name)


def rerank(question, candidates, reranker, top_k=TOP_K):
    if not candidates:
        return []

    pairs = [(question, item["text"]) for item in candidates]
    scores = reranker.predict(pairs)

    ranked = []
    for item, score in zip(candidates, scores):
        updated = dict(item)
        updated["rerank_score"] = float(score)
        ranked.append(updated)

    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_k]


def retrieve_rerank(question, model, conn, reranker, top_k=TOP_K, candidates=CANDIDATES):
    hybrid_results = retrieve_hybrid(
        question, model, conn, top_k=candidates, candidates=candidates
    )
    return rerank(question, hybrid_results, reranker, top_k=top_k)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    try:
        conn = connect()
        ensure_schema(conn)
        model = load_model()
        reranker = load_reranker()
        results = retrieve_rerank(question, model, conn, reranker)
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print(f"Pergunta: {question}")
    print("Busca: hibrida+rerank")
    print(f"Resultados: {len(results)}")
    print()

    for rank, item in enumerate(results, start=1):
        print(
            f"--- resultado {rank} "
            f"(fonte={item['source']}, chunk={item['chunk_index']}, "
            f"rerank={item['rerank_score']:.4f}) ---"
        )
        print(item["text"])
        print()

    conn.close()
