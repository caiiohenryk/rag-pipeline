from pathlib import Path

from load import load_txt

CHUNK_SIZE = 400
OVERLAP = 80


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    if chunk_size <= 0:
        raise ValueError("chunk_size precisa ser maior que zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap precisa ser >= 0 e menor que chunk_size")

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end])
        if end == text_length:
            break
        start = end - overlap

    return chunks


if __name__ == "__main__":
    sample_path = Path(__file__).resolve().parent.parent / "data" / "amostra.txt"
    text = load_txt(sample_path)
    chunks = chunk_text(text)

    print(f"Arquivo: {sample_path}")
    print(f"Caracteres: {len(text)}")
    print(f"Pedaços: {len(chunks)} (tamanho={CHUNK_SIZE}, overlap={OVERLAP})")
    print()

    for index, chunk in enumerate(chunks):
        print(f"--- chunk {index} ({len(chunk)} caracteres) ---")
        print(chunk)
        print()
