TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "busca_hibrida",
            "description": (
                "Busca trechos nos documentos da biblioteca por significado e por termos exatos. "
                "Use para telefones, preços, regras, horários, códigos como ERR-4032 e fatos escritos "
                "num único trecho. Não use para ligar fatos de documentos diferentes."
            ),
            "parameters": {
                "type": "object",
                "required": ["consulta"],
                "properties": {
                    "consulta": {
                        "type": "string",
                        "description": "Pergunta ou termos a buscar, por exemplo: telefone da recepção",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "consulta_grafo",
            "description": (
                "Consulta o grafo de pessoas, locais, serviços e códigos da biblioteca. "
                "Use quando a resposta exige ligar fatos, por exemplo quem dirige um lugar, "
                "em que andar fica o acervo de alguém, ou qual código um serviço usa."
            ),
            "parameters": {
                "type": "object",
                "required": ["consulta"],
                "properties": {
                    "consulta": {
                        "type": "string",
                        "description": (
                            "Pergunta com nomes e relações, por exemplo: "
                            "em que andar fica o acervo da Helena Duarte"
                        ),
                    }
                },
            },
        },
    },
]


def format_chunks(chunks):
    if not chunks:
        return "Nenhum trecho encontrado."
    parts = []
    for chunk in chunks:
        parts.append(
            f"[fonte={chunk['source']} chunk={chunk['chunk_index']}]\n{chunk['text']}"
        )
    return "\n\n".join(parts)


def parse_consulta(arguments):
    if not isinstance(arguments, dict):
        return ""
    value = arguments.get("consulta", "")
    if value is None:
        return ""
    return str(value).strip()


def execute_tool(name, arguments, context):
    consulta = parse_consulta(arguments)
    if not consulta:
        return "Erro: a consulta veio vazia. Chame de novo com uma consulta concreta."

    if name == "busca_hibrida":
        from rag_chatbot.retrieval.hybrid import retrieve_hybrid

        chunks = retrieve_hybrid(consulta, context["embed_model"], context["conn"])
        return format_chunks(chunks)

    if name == "consulta_grafo":
        from rag_chatbot.graph.retrieve import retrieve_graph

        chunks, facts = retrieve_graph(consulta, context["conn"], context["driver"])
        if not facts and not chunks:
            return "Nenhuma relação encontrada no grafo."
        lines = ["Relações:"]
        lines.extend(f"- {fact}" for fact in facts)
        lines.append("")
        lines.append("Trechos de origem:")
        lines.append(format_chunks(chunks))
        return "\n".join(lines)

    return f"Erro: ferramenta desconhecida: {name}"
