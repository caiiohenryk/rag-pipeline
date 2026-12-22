from sentence_transformers import SentenceTransformer

from rag_chatbot.config import SAMPLE_PATH
from rag_chatbot.ingestion.chunk import chunk_text
from rag_chatbot.ingestion.load import load_txt

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_model(model_name=MODEL_NAME):
    return SentenceTransformer(model_name)


def embed_chunks(chunks, model):
    vectors = model.encode(chunks, convert_to_numpy=True)
    return vectors


if __name__ == "__main__":
    text = load_txt(SAMPLE_PATH)
    chunks = chunk_text(text)

    model = load_model()
    vectors = embed_chunks(chunks, model)

    print(f"Modelo: {MODEL_NAME}")
    print(f"Pedaços: {len(chunks)}")
    print(f"Dimensão do vetor: {vectors.shape[1]}")
