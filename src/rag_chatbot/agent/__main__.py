import sys

from rag_chatbot.agent.llm import call_llm
from rag_chatbot.agent.loop import run_agent
from rag_chatbot.agent.mcp_tools import McpToolSession
from rag_chatbot.config import LLM_FALLBACK, LLM_PRIMARY

DEFAULT_QUESTION = "Em que andar fica o acervo da Helena Duarte?"


def parse_args(argv):
    use_laya = False
    parts = []
    for item in argv:
        if item == "--laya":
            use_laya = True
        else:
            parts.append(item)
    question = " ".join(parts).strip() or DEFAULT_QUESTION
    return use_laya, question


def tools_for_route(tools, choice):
    return [tool for tool in tools if tool["function"]["name"] == choice]


def main():
    use_laya, question = parse_args(sys.argv[1:])
    route = None

    if use_laya:
        from rag_chatbot.agent.decide import decide_route

        route = decide_route(question)
        print("Laya:")
        print(f"- escolha: {route['choice']}")
        print(f"- probabilidades: {route['probabilities']}")
        print(f"- confidence: {route['confidence']}")
        print()
        if route["choice"] == "recusa":
            print("Decisão: recusar")
            print("Não encontrei a resposta.")
            return

    session = McpToolSession()

    try:
        session.start()
    except Exception as error:
        print(f"Não foi possível conectar ao servidor MCP: {error}")
        raise SystemExit(1)

    tools = session.tools
    if route is not None:
        tools = tools_for_route(session.tools, route["choice"])
        if not tools:
            session.close()
            print(f"O servidor MCP não oferece a tool {route['choice']}.")
            raise SystemExit(1)

    def chat_fn(messages):
        body = call_llm(messages, tools=tools)
        print(
            f"LiteLLM: modelo={body['model']} "
            f"fallbacks_tentados={body['attempted_fallbacks']}"
        )
        return body

    def execute_fn(name, arguments):
        return session.call(name, arguments)

    print("Agente em Python puro.")
    print(f"LiteLLM principal: {LLM_PRIMARY}")
    print(f"LiteLLM reserva: {LLM_FALLBACK}")
    print(f"MCP: {session.protocol_version}")
    print("Tools pelo MCP:", ", ".join(tool["function"]["name"] for tool in tools))
    print()

    try:
        result = run_agent(question, chat_fn, execute_fn)
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)
    finally:
        session.close()

    print("Resumo:")
    print(f"- passos: {result['steps']}")
    print(f"- parada: {result['stop_reason']}")
    print(f"- tokens de entrada: {result['prompt_tokens']}")
    print(f"- tokens de saída: {result['completion_tokens']}")
    print(f"- tempo: {result['elapsed_s']:.1f} s")


if __name__ == "__main__":
    main()
