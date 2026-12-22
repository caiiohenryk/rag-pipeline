import sys

from rag_chatbot.db import connect, ensure_schema

DEFAULT_QUESTION = "O que significa o erro ERR-4032?"
TOP_K = 5


def build_or_query(conn, question):
    raw = conn.execute(
        "SELECT plainto_tsquery('portuguese', %s)::text",
        (question,),
    ).fetchone()[0]
    if not raw:
        return None
    return raw.replace(" & ", " | ")


def retrieve_lexical(question, conn, top_k=TOP_K):
    stored = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    if stored == 0:
        raise RuntimeError(
            "A tabela chunks está vazia. Rode python -m rag_chatbot.ingestion.store_pg antes de buscar."
        )

    or_query = build_or_query(conn, question)
    if not or_query:
        return []

    n_results = min(top_k, stored)
    rows = conn.execute(
        """
        SELECT source, chunk_index, text, ts_rank(tsv, query) AS score
        FROM chunks, to_tsquery('portuguese', %s) AS query
        WHERE tsv @@ query
        ORDER BY score DESC, id
        LIMIT %s
        """,
        (or_query, n_results),
    ).fetchall()

    results = []
    for source, chunk_index, text, score in rows:
        results.append(
            {
                "text": text,
                "source": source,
                "chunk_index": chunk_index,
                "score": float(score),
            }
        )
    return results


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    try:
        conn = connect()
        ensure_schema(conn)
        results = retrieve_lexical(question, conn)
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print(f"Pergunta: {question}")
    print("Busca: lexica")
    print(f"Resultados: {len(results)}")
    print()

    for rank, item in enumerate(results, start=1):
        print(
            f"--- resultado {rank} "
            f"(fonte={item['source']}, chunk={item['chunk_index']}, "
            f"score={item['score']:.4f}) ---"
        )
        print(item["text"])
        print()

    conn.close()
