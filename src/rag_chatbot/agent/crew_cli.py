import os
import sys

os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from rag_chatbot.agent.crew import run_crew
from rag_chatbot.config import OLLAMA_MODEL
from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.graph.db import connect_graph
from rag_chatbot.ingestion.embed import load_model

DEFAULT_QUESTION = "Em que andar fica o acervo da Helena Duarte?"


def main():
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    try:
        conn = connect()
        ensure_schema(conn)
        driver = connect_graph()
        embed_model = load_model()
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    context = {"conn": conn, "driver": driver, "embed_model": embed_model}

    print(f"CrewAI: pesquisador e redator. Modelo: {OLLAMA_MODEL}")
    print(f"Pergunta: {question}")
    print()

    try:
        with driver:
            result = run_crew(question, context)
    except Exception as error:
        print(error)
        conn.close()
        raise SystemExit(1)

    print("Pesquisa:")
    print(result["research"])
    print()
    print("Resposta:")
    print(result["answer"])
    print()
    print("Resumo:")
    print(f"- tempo: {result['elapsed_s']:.1f} s")
    print(f"- tokens: {result['token_usage']}")
    conn.close()


if __name__ == "__main__":
    main()
