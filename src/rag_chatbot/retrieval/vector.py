import sys

from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.ingestion.embed import embed_chunks, load_model

DEFAULT_QUESTION = "Qual é o nome do wifi da biblioteca?"
TOP_K = 5


def retrieve(question, model, conn, top_k=TOP_K):
    stored = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if stored == 0:
        raise RuntimeError(
            "A tabela chunks está vazia. Rode python -m rag_chatbot.ingestion.store_pg antes de buscar."
        )

    query_vector = embed_chunks([question], model)[0].tolist()
    n_results = min(top_k, stored)
    rows = conn.execute(
        """
        SELECT source, chunk_index, text, embedding <=> %s::vector AS distance
        FROM chunks
        ORDER BY embedding <=> %s::vector, id
        LIMIT %s
        """,
        (query_vector, query_vector, n_results),
    ).fetchall()

    results = []
    for source, chunk_index, text, distance in rows:
        results.append(
            {
                "text": text,
                "source": source,
                "chunk_index": chunk_index,
                "distance": float(distance),
            }
        )
    return results


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    try:
        conn = connect()
        ensure_schema(conn)
        model = load_model()
        results = retrieve(question, model, conn)
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print(f"Pergunta: {question}")
    print(f"Busca: vetorial")
    print(f"Resultados: {len(results)}")
    print()

    for rank, item in enumerate(results, start=1):
        print(
            f"--- resultado {rank} "
            f"(fonte={item['source']}, chunk={item['chunk_index']}, "
            f"distância={item['distance']:.4f}) ---"
        )
        print(item["text"])
        print()

    conn.close()
