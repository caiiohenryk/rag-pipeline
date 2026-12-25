import json
import time
from pathlib import Path

from rag_chatbot.agent.llm import call_llm
from rag_chatbot.config import LLM_CLOUD, LLM_PRIMARY
from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.generation.generate import build_prompt
from rag_chatbot.ingestion.embed import load_model
from rag_chatbot.retrieval.hybrid import retrieve_hybrid

from evaluation.answer_score import answer_cites_source, answer_has_fact
from evaluation.evaluate import first_hit_rank, load_questions

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "data" / "resultado_modelos.json"
TABLE_PATH = PROJECT_ROOT / "evaluation" / "data" / "comparacao_modelos.md"


def ask_model(question, chunks, model_name):
    prompt = build_prompt(question, chunks)
    started = time.perf_counter()
    result = call_llm(
        [{"role": "user", "content": prompt}],
        tools=[],
        primary=model_name,
        fallback=None,
        temperature=0,
        think=False,
    )
    elapsed = time.perf_counter() - started
    answer = (result["message"].get("content") or "").strip()
    return {
        "modelo_pedido": model_name,
        "modelo_usado": result["model"],
        "resposta": answer,
        "tokens_entrada": result["prompt_eval_count"],
        "tokens_saida": result["eval_count"],
        "tempo_s": round(elapsed, 4),
    }


def summarize(rows, model_key):
    n = len(rows)
    acertos = sum(1 for row in rows if row[model_key]["acerto"])
    fieis = sum(1 for row in rows if row[model_key]["fiel"])
    citacoes = sum(1 for row in rows if row[model_key]["cita_fonte"])
    tempo = sum(row[model_key]["tempo_s"] for row in rows) / n
    tokens_in = sum(row[model_key]["tokens_entrada"] for row in rows)
    tokens_out = sum(row[model_key]["tokens_saida"] for row in rows)
    return {
        "perguntas": n,
        "acertos": acertos,
        "fieis": fieis,
        "citacoes": citacoes,
        "tempo_medio_s": round(tempo, 4),
        "tokens_entrada": tokens_in,
        "tokens_saida": tokens_out,
    }


def write_table(local_summary, cloud_summary, local_name, cloud_name):
    lines = [
        "# Comparação de modelos do Dia 6",
        "",
        "15 perguntas do Dia 2, busca híbrida, 5 trechos, temperatura 0.",
        "Acerto: a resposta contém o trecho esperado.",
        "Fiel: o trecho esperado estava nos 5 resultados e aparece na resposta.",
        "",
        "| Modelo | Acertos | Fiéis | Cita fonte | Tempo médio | Tokens entrada | Tokens saída |",
        "|---|---|---|---|---|---|---|",
        (
            f"| {local_name} | {local_summary['acertos']}/15 | "
            f"{local_summary['fieis']}/15 | {local_summary['citacoes']}/15 | "
            f"{local_summary['tempo_medio_s']} s | {local_summary['tokens_entrada']} | "
            f"{local_summary['tokens_saida']} |"
        ),
        (
            f"| {cloud_name} | {cloud_summary['acertos']}/15 | "
            f"{cloud_summary['fieis']}/15 | {cloud_summary['citacoes']}/15 | "
            f"{cloud_summary['tempo_medio_s']} s | {cloud_summary['tokens_entrada']} | "
            f"{cloud_summary['tokens_saida']} |"
        ),
        "",
    ]
    TABLE_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    questions = load_questions()
    conn = connect()
    ensure_schema(conn)
    embed_model = load_model()
    rows = []

    try:
        for question in questions:
            chunks = retrieve_hybrid(question["pergunta"], embed_model, conn)
            rank = first_hit_rank(chunks, question)
            retrieval_hit = rank is not None

            local = ask_model(question["pergunta"], chunks, LLM_PRIMARY)
            cloud = ask_model(question["pergunta"], chunks, LLM_CLOUD)

            for item in (local, cloud):
                item["acerto"] = answer_has_fact(item["resposta"], question)
                item["cita_fonte"] = answer_cites_source(item["resposta"], question)
                item["fiel"] = retrieval_hit and item["acerto"]

            row = {
                "id": question["id"],
                "pergunta": question["pergunta"],
                "rank": rank,
                "busca_acertou": retrieval_hit,
                "local": local,
                "nuvem": cloud,
            }
            rows.append(row)
            print(
                f"{question['id']:02d} busca={'ok' if retrieval_hit else 'falhou'} "
                f"local={'ok' if local['acerto'] else 'erro'} "
                f"nuvem={'ok' if cloud['acerto'] else 'erro'} "
                f"{question['pergunta']}"
            )
    finally:
        conn.close()

    local_summary = summarize(rows, "local")
    cloud_summary = summarize(rows, "nuvem")
    payload = {
        "local": {"modelo": LLM_PRIMARY, "resumo": local_summary},
        "nuvem": {"modelo": LLM_CLOUD, "resumo": cloud_summary},
        "perguntas": rows,
    }
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_table(local_summary, cloud_summary, LLM_PRIMARY, LLM_CLOUD)

    print()
    print(TABLE_PATH.read_text(encoding="utf-8"))
    print(f"Resultado gravado em {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
