from rag_chatbot.agent.loop import MAX_STEPS, parse_arguments, run_agent
from rag_chatbot.agent.tools import parse_consulta


def silent(_text=""):
    return None


def test_parse_arguments_accepts_dict_and_json():
    assert parse_arguments({"consulta": "ramal"}) == {"consulta": "ramal"}
    assert parse_arguments('{"consulta": "ramal"}') == {"consulta": "ramal"}
    assert parse_arguments("nao-e-json") == {}


def test_empty_consulta_is_rejected():
    assert parse_consulta({}) == ""
    assert parse_consulta({"consulta": "  "}) == ""
    assert parse_consulta({"consulta": "Helena Duarte"}) == "Helena Duarte"


def test_agent_answers_without_tool():
    def chat_fn(_messages):
        return {
            "message": {"role": "assistant", "content": "Não encontrei."},
            "prompt_eval_count": 10,
            "eval_count": 4,
        }

    result = run_agent("Oi", chat_fn, lambda *_: "nao-usar", printer=silent)

    assert result["stop_reason"] == "resposta"
    assert result["steps"] == 1
    assert result["trace"] == []
    assert result["answer"] == "Não encontrei."


def test_agent_executes_tool_then_answers():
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
        assert "3333-2040" in messages[-1]["content"]
        return {
            "message": {
                "role": "assistant",
                "content": "O telefone é 3333-2040. fonte=01_apresentacao.txt chunk=0",
            },
            "prompt_eval_count": 30,
            "eval_count": 12,
        }

    def execute_fn(name, arguments):
        assert name == "busca_hibrida"
        assert arguments["consulta"] == "telefone da recepção"
        return "[fonte=01_apresentacao.txt chunk=0]\nTelefone 3333-2040"

    result = run_agent(
        "Qual é o telefone da recepção?", chat_fn, execute_fn, printer=silent
    )

    assert result["stop_reason"] == "resposta"
    assert result["steps"] == 2
    assert result["trace"][0]["tool"] == "busca_hibrida"
    assert "3333-2040" in result["answer"]
    assert result["prompt_tokens"] == 50
    assert result["completion_tokens"] == 20


def test_repeated_tool_call_is_not_executed_again():
    calls = {"chat": 0, "tool": 0}

    def chat_fn(_messages):
        calls["chat"] += 1
        if calls["chat"] < 3:
            return {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "busca_hibrida",
                                "arguments": {"consulta": "wifi"},
                            }
                        }
                    ],
                }
            }
        return {"message": {"role": "assistant", "content": "Não encontrei."}}

    def execute_fn(_name, _arguments):
        calls["tool"] += 1
        return "Nenhum trecho encontrado."

    result = run_agent("Qual é a senha do wifi?", chat_fn, execute_fn, printer=silent)

    assert calls["tool"] == 1
    assert "já foi feita" in result["trace"][1]["result"]
    assert result["answer"] == "Não encontrei."


def test_agent_stops_at_step_limit():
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

    result = run_agent(
        "Onde fica o acervo?",
        chat_fn,
        lambda *_: "Relações:\n- Helena RESPONSAVEL_POR livros",
        printer=silent,
    )

    assert result["stop_reason"] == "limite"
    assert result["steps"] == MAX_STEPS
    assert len(result["trace"]) == MAX_STEPS
    assert "limite de passos" in result["answer"]
