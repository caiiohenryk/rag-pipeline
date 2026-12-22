import chromadb

from rag_chatbot.config import CHROMA_DIR, SAMPLE_PATH
from rag_chatbot.ingestion.chunk import chunk_text
from rag_chatbot.ingestion.embed import embed_chunks, load_model
from rag_chatbot.ingestion.load import load_txt

COLLECTION_NAME = "rag_chunks"


def open_collection(chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME):
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(name=collection_name)


def upsert_chunks(collection, source_name, chunks, vectors):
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
    text = load_txt(SAMPLE_PATH)
    chunks = chunk_text(text)

    model = load_model()
    vectors = embed_chunks(chunks, model)

    collection = open_collection()
    stored = upsert_chunks(collection, SAMPLE_PATH.name, chunks, vectors)

    print(f"Coleção: {collection.name}")
    print(f"Pedaços armazenados: {stored}")
