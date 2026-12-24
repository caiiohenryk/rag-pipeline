import laya

LAYA_MODEL = "convaiinnovations/laya-multilingual"

ROUTE_QUESTION = {
    "rota": {
        "type": "choice",
        "instructions": (
            "Escolha busca_hibrida para fato em um trecho, "
            "consulta_grafo para ligar pessoa e lugar, "
            "recusa se não for sobre a biblioteca."
        ),
        "criteria": {
            "busca_hibrida": "telefone, horário, preço, senha, código ERR-4032",
            "consulta_grafo": (
                "Helena Duarte, diretor, andar, responsável, "
                "relação entre pessoas e lugares"
            ),
            "recusa": "capital da França, piada, assunto fora da biblioteca",
        },
    }
}


def load_laya(model_name=LAYA_MODEL):
    return laya.Agent(model_name)


def decide_route(question, agent=None):
    model = agent or load_laya()
    state = f"Biblioteca Aurora. Pergunta: {question}"
    answer = model.predict(state, ROUTE_QUESTION)["answers"]["rota"]
    return {
        "choice": answer["choice"],
        "probabilities": answer.get("probabilities") or {},
        "confidence": answer.get("confidence"),
        "answer_confidence": answer.get("answer_confidence"),
    }
