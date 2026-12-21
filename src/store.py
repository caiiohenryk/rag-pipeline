from pathlib import Path

import chromadb

from chunk import chunk_text
from embed import embed_chunks, load_model
from load import load_txt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "rag_chunks"


def open_collection(chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME):
    """Abre (ou cria) uma coleção persistente do Chroma em chroma_db/."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(name=collection_name)


def upsert_chunks(collection, source_name, chunks, vectors):
    """Grava ou atualiza os pedaços, com id estável, texto, vetor e metadados."""
    ids = [f"{source_name}:{index}" for index in range(len(chunks))]
    metadatas = [
        {"source": source_name, "chunk_index": index}
        for index in range(len(chunks))
    ]
    collection.upsert(
        ids=ids,
        documents=list(chunks),
        embeddings=vectors.tolist(),
        metadatas=metadatas,
    )
    return collection.count()


if __name__ == "__main__":
    sample_path = PROJECT_ROOT / "data" / "amostra.txt"
    text = load_txt(sample_path)
    chunks = chunk_text(text)

    model = load_model()
    vectors = embed_chunks(chunks, model)

    collection = open_collection()
    stored = upsert_chunks(collection, sample_path.name, chunks, vectors)

    print(f"Coleção: {collection.name}")
    print(f"Pedaços armazenados: {stored}")
