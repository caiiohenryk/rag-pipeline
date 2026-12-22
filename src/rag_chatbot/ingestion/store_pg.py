from pathlib import Path

from rag_chatbot.config import CORPUS_DIR
from rag_chatbot.db import EMBEDDING_DIM, connect, ensure_schema
from rag_chatbot.ingestion.chunk import chunk_text
from rag_chatbot.ingestion.embed import embed_chunks, load_model
from rag_chatbot.ingestion.load import load_txt


def list_corpus_files(corpus_dir=CORPUS_DIR):
    files = sorted(Path(corpus_dir).glob("*.txt"))
    if not files:
        raise RuntimeError(f"Nenhum arquivo .txt encontrado em {corpus_dir}")
    return files


def upsert_chunks(conn, source_name, chunks, vectors):
    if vectors.shape[1] != EMBEDDING_DIM:
        raise RuntimeError(
            f"O modelo gerou vetor de dimensão {vectors.shape[1]}, "
            f"mas a tabela espera {EMBEDDING_DIM}."
        )

    with conn.cursor() as cursor:
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            cursor.execute(
                """
                INSERT INTO chunks (id, source, chunk_index, text, embedding)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    source = EXCLUDED.source,
                    chunk_index = EXCLUDED.chunk_index,
                    text = EXCLUDED.text,
                    embedding = EXCLUDED.embedding
                """,
                (
                    f"{source_name}:{index}",
                    source_name,
                    index,
                    chunk,
                    vector.tolist(),
                ),
            )
    conn.commit()


def count_chunks(conn):
    row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
    return row[0]


def ingest_corpus(conn, model, corpus_dir=CORPUS_DIR):
    stored_files = 0
    for path in list_corpus_files(corpus_dir):
        text = load_txt(path)
        chunks = chunk_text(text)
        vectors = embed_chunks(chunks, model)
        upsert_chunks(conn, path.name, chunks, vectors)
        stored_files += 1
        print(f"{path.name}: {len(chunks)} pedaços")
    return stored_files, count_chunks(conn)


if __name__ == "__main__":
    try:
        conn = connect()
        ensure_schema(conn)
        model = load_model()
        files, stored = ingest_corpus(conn, model)
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print()
    print(f"Arquivos: {files}")
    print(f"Pedaços armazenados: {stored}")
    conn.close()
