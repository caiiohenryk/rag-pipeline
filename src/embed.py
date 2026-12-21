from pathlib import Path

from sentence_transformers import SentenceTransformer

from chunk import chunk_text
from load import load_txt

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_model(model_name=MODEL_NAME):
    return SentenceTransformer(model_name)


def embed_chunks(chunks, model):
    vectors = model.encode(chunks, convert_to_numpy=True)
    return vectors


if __name__ == "__main__":
    sample_path = Path(__file__).resolve().parent.parent / "data" / "amostra.txt"
    text = load_txt(sample_path)
    chunks = chunk_text(text)

    model = load_model()
    vectors = embed_chunks(chunks, model)

    print(f"Modelo: {MODEL_NAME}")
    print(f"Pedaços: {len(chunks)}")
    print(f"Dimensão do vetor: {vectors.shape[1]}")
