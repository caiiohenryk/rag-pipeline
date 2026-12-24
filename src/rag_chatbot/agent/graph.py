import json
import time
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from rag_chatbot.agent.loop import (
    MAX_STEPS,
    SYSTEM_PROMPT,
    assistant_message,
    first_tool_call,
)


class AgentState(TypedDict):
    messages: list
    steps: int
    max_steps: int
    seen: list
    trace: list
    prompt_tokens: int
    completion_tokens: int
    answer: str
    stop_reason: str
    pending_call: dict
    started: float


def build_graph(chat_fn, execute_fn, printer=print):
    def pensar(state: AgentState):
        step = state["steps"] + 1
        body = chat_fn(state["messages"])
        message = body.get("message") or {}
        call = first_tool_call(message)
        printer(f"--- passo {step}: pensar ---")

        update = {
            "steps": step,
            "prompt_tokens": state["prompt_tokens"] + int(body.get("prompt_eval_count") or 0),
            "completion_tokens": state["completion_tokens"]
            + int(body.get("eval_count") or 0),
            "pending_call": call or {},
        }

        if call is None:
            answer = (message.get("content") or "").strip() or "Não encontrei a resposta."
            printer("Decisão: responder")
            printer("Resultado:")
            printer(answer)
            printer()
            update["answer"] = answer
            update["stop_reason"] = "resposta"
            return update

        printer(f"Decisão: {call['name']}")
        printer(f"Argumento: {json.dumps(call['arguments'], ensure_ascii=False)}")
        messages = list(state["messages"])
        messages.append(assistant_message(message))
        update["messages"] = messages
        return update

    def agir(state: AgentState):
        call = state["pending_call"]
        name = call["name"]
        arguments = call["arguments"]
        key = f"{name}:{json.dumps(arguments, ensure_ascii=False, sort_keys=True)}"
        seen = list(state["seen"])

        if key in seen:
            result = (
                "Essa chamada já foi feita com os mesmos argumentos. "
                "Use o resultado anterior, mude a consulta ou responda."
            )
        else:
            seen.append(key)
            result = execute_fn(name, arguments)

        printer("Observação:")
        printer(result)
        printer()

        messages = list(state["messages"])
        messages.append({"role": "tool", "tool_name": name, "content": result})
        trace = list(state["trace"])
        trace.append(
            {
                "step": state["steps"],
                "tool": name,
                "arguments": arguments,
                "result": result,
            }
        )
        return {
            "messages": messages,
            "seen": seen,
            "trace": trace,
            "pending_call": {},
        }

    def parar(state: AgentState):
        answer = "Não encontrei a resposta dentro do limite de passos."
        printer("--- parada ---")
        printer("Decisão: parar")
        printer(answer)
        printer()
        return {"answer": answer, "stop_reason": "limite"}

    def depois_de_pensar(state: AgentState) -> Literal["agir", "__end__"]:
        if state.get("stop_reason") == "resposta":
            return END
        return "agir"

    def depois_de_agir(state: AgentState) -> Literal["pensar", "parar"]:
        if state["steps"] >= state["max_steps"]:
            return "parar"
        return "pensar"

    builder = StateGraph(AgentState)
    builder.add_node("pensar", pensar)
    builder.add_node("agir", agir)
    builder.add_node("parar", parar)
    builder.add_edge(START, "pensar")
    builder.add_conditional_edges("pensar", depois_de_pensar, ["agir", END])
    builder.add_conditional_edges("agir", depois_de_agir, ["pensar", "parar"])
    builder.add_edge("parar", END)
    return builder.compile()


def run_graph_agent(
    question,
    chat_fn,
    execute_fn,
    max_steps=MAX_STEPS,
    printer=print,
):
    printer(f"Pergunta: {question}")
    printer(f"Limite de passos: {max_steps}")
    printer()

    graph = build_graph(chat_fn, execute_fn, printer=printer)
    started = time.perf_counter()
    final_state = graph.invoke(
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "steps": 0,
            "max_steps": max_steps,
            "seen": [],
            "trace": [],
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "answer": "",
            "stop_reason": "",
            "pending_call": {},
            "started": started,
        },
        {"recursion_limit": max_steps * 2 + 2},
    )
    return {
        "answer": final_state["answer"],
        "steps": final_state["steps"],
        "trace": final_state["trace"],
        "prompt_tokens": final_state["prompt_tokens"],
        "completion_tokens": final_state["completion_tokens"],
        "elapsed_s": time.perf_counter() - started,
        "stop_reason": final_state["stop_reason"],
    }
