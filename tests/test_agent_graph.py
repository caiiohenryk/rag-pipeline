from rag_chatbot.agent.graph import run_graph_agent
from rag_chatbot.agent.loop import MAX_STEPS


def silent(_text=""):
    return None


def test_graph_agent_executes_tool_then_answers():
    calls = {"n": 0}

    def chat_fn(messages):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "busca_hibrida",
                                "arguments": {"consulta": "telefone da recepção"},
                            }
                        }
                    ],
                },
                "prompt_eval_count": 20,
                "eval_count": 8,
            }
        assert messages[-1]["role"] == "tool"
        return {
            "message": {
                "role": "assistant",
                "content": "O telefone é 3333-2040.",
            },
            "prompt_eval_count": 30,
            "eval_count": 12,
        }

    result = run_graph_agent(
        "Qual é o telefone da recepção?",
        chat_fn,
        lambda *_: "[fonte=01_apresentacao.txt chunk=0]\nTelefone 3333-2040",
        printer=silent,
    )

    assert result["stop_reason"] == "resposta"
    assert result["steps"] == 2
    assert result["trace"][0]["tool"] == "busca_hibrida"
    assert "3333-2040" in result["answer"]


def test_graph_agent_stops_at_step_limit():
    def chat_fn(_messages):
        return {
            "message": {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "consulta_grafo",
                            "arguments": {"consulta": "Helena Duarte"},
                        }
                    }
                ],
            }
        }

    result = run_graph_agent(
        "Onde fica o acervo?",
        chat_fn,
        lambda *_: "Relações:\n- Helena RESPONSAVEL_POR livros",
        printer=silent,
    )

    assert result["stop_reason"] == "limite"
    assert result["steps"] == MAX_STEPS
    assert len(result["trace"]) == MAX_STEPS
