from db import connect, ensure_schema
from embed import load_model
from generate import OLLAMA_MODEL, format_sources, generate_answer
from retrieve_hybrid import retrieve_hybrid
from store_pg import count_chunks, ingest_corpus

EXIT_WORDS = {"sair", "exit", "quit"}


def answer_question(question, model, conn):
    chunks = retrieve_hybrid(question, model, conn)
    answer = generate_answer(question, chunks)
    return answer, chunks


if __name__ == "__main__":
    try:
        conn = connect()
        ensure_schema(conn)
        model = load_model()
        if count_chunks(conn) == 0:
            files, stored = ingest_corpus(conn, model)
            print(f"Tabela vazia: indexei {files} arquivos ({stored} pedaços).")
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print(f"Chat RAG híbrido. Modelo: {OLLAMA_MODEL}")
    print("Digite uma pergunta, ou sair / exit / quit para encerrar.")
    print()

    while True:
        try:
            question = input("Pergunta: ").strip()
        except EOFError:
            print()
            print("Encerrando.")
            break

        if not question:
            continue
        if question.lower() in EXIT_WORDS:
            print("Encerrando.")
            break

        try:
            answer, chunks = answer_question(question, model, conn)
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

    conn.close()
