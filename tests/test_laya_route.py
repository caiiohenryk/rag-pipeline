from rag_chatbot.agent.__main__ import parse_args, tools_for_route


def test_parse_args_reads_laya_flag():
    use_laya, question = parse_args(["--laya", "telefone", "da", "recepção"])
    assert use_laya is True
    assert question == "telefone da recepção"


def test_tools_for_route_keeps_only_chosen_tool():
    tools = [
        {"function": {"name": "busca_hibrida"}},
        {"function": {"name": "consulta_grafo"}},
    ]
    chosen = tools_for_route(tools, "consulta_grafo")
    assert [tool["function"]["name"] for tool in chosen] == ["consulta_grafo"]
