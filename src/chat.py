from chunk import chunk_text
from embed import embed_chunks, load_model
from generate import OLLAMA_MODEL, format_sources, generate_answer
from load import load_txt
from retrieve import retrieve
from store import PROJECT_ROOT, open_collection, upsert_chunks

EXIT_WORDS = {"sair", "exit", "quit"}


def ingest_sample(collection, model):
    """Carrega data/amostra.txt, gera os embeddings e grava os pedaços no Chroma."""
    sample_path = PROJECT_ROOT / "data" / "amostra.txt"
    text = load_txt(sample_path)
    chunks = chunk_text(text)
    vectors = embed_chunks(chunks, model)
    return upsert_chunks(collection, sample_path.name, chunks, vectors)


def answer_question(question, model, collection):
    """Busca os pedaços da pergunta e gera a resposta com as fontes."""
    chunks = retrieve(question, model, collection)
    answer = generate_answer(question, chunks)
    return answer, chunks


if __name__ == "__main__":
    collection = open_collection()
    try:
        model = load_model()
        if collection.count() == 0:
            stored = ingest_sample(collection, model)
            print(f"Coleção vazia: indexei data/amostra.txt ({stored} pedaços).")
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print(f"Chat RAG. Modelo: {OLLAMA_MODEL}")
    print("Digite uma pergunta, ou sair / exit / quit para encerrar.")
    print()

    while True:
        try:
            question = input("Pergunta: ").strip()
        except EOFError:
            print()
            print("Encerrando.")
            break

        # Linha vazia: pede de novo, sem chamar o modelo.
        if not question:
            continue
        if question.lower() in EXIT_WORDS:
            print("Encerrando.")
            break

        try:
            answer, chunks = answer_question(question, model, collection)
        except RuntimeError as error:
            print(error)
            continue

        print()
        print("Resposta:")
        print(answer)
        print()
        print("Fontes usadas:")
        print(format_sources(chunks))
        print()
