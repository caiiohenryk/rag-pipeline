import sys

from rag_chatbot.chroma.store import open_collection
from rag_chatbot.ingestion.embed import embed_chunks, load_model

DEFAULT_QUESTION = "Qual é o nome do wifi da biblioteca?"
TOP_K = 3


def retrieve(question, model, collection, top_k=TOP_K):
    stored = collection.count()
    if stored == 0:
        raise RuntimeError(
            "A coleção está vazia. Rode python -m rag_chatbot.chroma.store antes de buscar."
        )

    query_vector = embed_chunks([question], model)[0].tolist()
    n_results = min(top_k, stored)
    raw = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    results = []
    for text, metadata, distance in zip(
        raw["documents"][0],
        raw["metadatas"][0],
        raw["distances"][0],
    ):
        results.append(
            {
                "text": text,
                "source": metadata["source"],
                "chunk_index": metadata["chunk_index"],
                "distance": distance,
            }
        )
    return results


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    collection = open_collection()
    try:
        model = load_model()
        results = retrieve(question, model, collection)
    except RuntimeError as error:
        print(error)
        sys.exit(1)

    print(f"Pergunta: {question}")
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
