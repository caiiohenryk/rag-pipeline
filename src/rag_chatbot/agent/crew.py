import time

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool

from rag_chatbot.agent.tools import execute_tool
from rag_chatbot.config import OLLAMA_HOST, OLLAMA_MODEL


def build_llm(model_name=OLLAMA_MODEL, host=OLLAMA_HOST):
    return LLM(
        model=model_name,
        custom_openai=True,
        base_url=f"{host}/v1",
        api_key="ollama",
        temperature=0,
    )


def build_tools(context):
    @tool("busca_hibrida")
    def busca_hibrida(consulta: str) -> str:
        """Busca trechos nos documentos da biblioteca por significado e por termos exatos. Use para telefones, preços, regras, horários, códigos como ERR-4032 e fatos escritos num único trecho."""
        print(f"Decisão: busca_hibrida")
        print(f"Argumento: {consulta}")
        result = execute_tool("busca_hibrida", {"consulta": consulta}, context)
        print("Observação:")
        print(result)
        print()
        return result

    @tool("consulta_grafo")
    def consulta_grafo(consulta: str) -> str:
        """Consulta o grafo de pessoas, locais, serviços e códigos. Use quando a resposta exige ligar fatos, por exemplo quem dirige um lugar ou em que andar fica o acervo de alguém."""
        print(f"Decisão: consulta_grafo")
        print(f"Argumento: {consulta}")
        result = execute_tool("consulta_grafo", {"consulta": consulta}, context)
        print("Observação:")
        print(result)
        print()
        return result

    return [busca_hibrida, consulta_grafo]


def run_crew(question, context, model_name=OLLAMA_MODEL):
    llm = build_llm(model_name=model_name)
    tools = build_tools(context)

    pesquisador = Agent(
        role="Pesquisador",
        goal="Encontrar nos documentos e no grafo os fatos necessários para responder à pergunta.",
        backstory=(
            "Você pesquisa a Biblioteca Aurora. Usa busca_hibrida para fatos escritos "
            "e consulta_grafo quando precisa ligar pessoas, locais, serviços e códigos. "
            "Não redige a resposta final."
        ),
        llm=llm,
        tools=tools,
        allow_delegation=False,
        max_iter=6,
        verbose=True,
    )
    redator = Agent(
        role="Redator",
        goal="Escrever a resposta final só com os fatos trazidos pelo pesquisador.",
        backstory=(
            "Você responde ao público da biblioteca. Se os fatos não bastarem, "
            "diga que não encontrou. Cite a fonte no formato fonte=... chunk=...."
        ),
        llm=llm,
        allow_delegation=False,
        max_iter=2,
        verbose=True,
    )

    pesquisa = Task(
        description=(
            f"Pesquise a pergunta: {question}\n"
            "Devolva os fatos encontrados, com fonte e índice do pedaço. "
            "Não invente telefone, preço, código, nome ou andar."
        ),
        expected_output="Lista de fatos com fonte=... chunk=....",
        agent=pesquisador,
    )
    redacao = Task(
        description=(
            f"Responda à pergunta: {question}\n"
            "Use somente o material da pesquisa. Se não houver fato suficiente, "
            "diga que não encontrou."
        ),
        expected_output="Resposta curta com a fonte citada.",
        agent=redator,
        context=[pesquisa],
    )

    crew = Crew(
        agents=[pesquisador, redator],
        tasks=[pesquisa, redacao],
        process=Process.sequential,
        verbose=True,
    )

    started = time.perf_counter()
    output = crew.kickoff()
    elapsed = time.perf_counter() - started
    usage = getattr(output, "token_usage", None) or getattr(crew, "usage_metrics", None)
    return {
        "answer": str(output),
        "research": str(pesquisa.output.raw) if pesquisa.output else "",
        "elapsed_s": elapsed,
        "token_usage": usage,
    }
