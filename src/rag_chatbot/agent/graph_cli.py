import sys

from rag_chatbot.agent.graph import run_graph_agent
from rag_chatbot.agent.loop import call_ollama
from rag_chatbot.agent.tools import execute_tool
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

    def chat_fn(messages):
        return call_ollama(messages)

    def execute_fn(name, arguments):
        return execute_tool(name, arguments, context)

    print(f"Agente em LangGraph. Modelo: {OLLAMA_MODEL}")
    print()

    try:
        with driver:
            result = run_graph_agent(question, chat_fn, execute_fn)
    except RuntimeError as error:
        print(error)
        conn.close()
        raise SystemExit(1)

    print("Resumo:")
    print(f"- passos: {result['steps']}")
    print(f"- parada: {result['stop_reason']}")
    print(f"- tokens de entrada: {result['prompt_tokens']}")
    print(f"- tokens de saída: {result['completion_tokens']}")
    print(f"- tempo: {result['elapsed_s']:.1f} s")
    conn.close()


if __name__ == "__main__":
    main()
