import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rag_chatbot.config import OLLAMA_MODEL
from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.ingestion.embed import load_model
from rag_chatbot.generation.generate import generate_answer
from rag_chatbot.graph.db import connect_graph
from rag_chatbot.graph.retrieve import retrieve_v3
from rag_chatbot.retrieval.hybrid import retrieve_hybrid

EVAL_DIR = Path(__file__).resolve().parent / "data"
QUESTIONS_PATH = EVAL_DIR / "perguntas_v3.json"
OUTPUT_PATH = EVAL_DIR / "resultado_v2_v3.json"
OPTIONS = {"temperature": 0, "seed": 42}
WORKERS = 3


def evidence_found(evidence, chunks):
    source, snippet = evidence
    return any(item["source"] == source and snippet in item["text"] for item in chunks)


def run_search(version, question, model, conn, driver):
    started = time.perf_counter()
    if version == "v3":
        chunks, facts = retrieve_v3(question["pergunta"], model, conn, driver)
    else:
        chunks, facts = retrieve_hybrid(question["pergunta"], model, conn), []
    elapsed = time.perf_counter() - started
    found = [evidence_found(item, chunks) for item in question["evidencias"]]
    return {
        "versao": version,
        "id": question["id"],
        "tipo": question["tipo"],
        "pergunta": question["pergunta"],
        "resposta_esperada": question["resposta_esperada"],
        "evidencias_ok": all(found),
        "tempo_busca_s": round(elapsed, 4),
        "pedacos": [f"{item['source']}:{item['chunk_index']}" for item in chunks],
        "relacoes": facts,
    }, chunks


def run_answer(job):
    row, chunks = job
    row["resposta"] = generate_answer(
        row["pergunta"], chunks, facts=row["relacoes"], options=OPTIONS
    )
    row["resposta_ok"] = row["resposta_esperada"].lower() in row["resposta"].lower()
    return row


def summarize(rows):
    summary = []
    for version in ("v2", "v3"):
        for kind in ("multi-hop", "simples"):
            group = [r for r in rows if r["versao"] == version and r["tipo"] == kind]
            summary.append(
                {
                    "versao": version,
                    "tipo": kind,
                    "perguntas": len(group),
                    "evidencias_completas": sum(r["evidencias_ok"] for r in group),
                    "respostas_certas": sum(r["resposta_ok"] for r in group),
                    "tempo_busca_medio_s": round(
                        sum(r["tempo_busca_s"] for r in group) / len(group), 4
                    ),
                }
            )
    return summary


if __name__ == "__main__":
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    try:
        conn = connect()
        ensure_schema(conn)
        driver = connect_graph()
        model = load_model()
        with driver:
            for version in ("v2", "v3"):
                run_search(version, questions[0], model, conn, driver)
            jobs = [
                run_search(version, question, model, conn, driver)
                for question in questions
                for version in ("v2", "v3")
            ]
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            rows = list(pool.map(run_answer, jobs))
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)
    conn.close()

    summary = summarize(rows)
    for row in rows:
        print(
            f"\n{row['id']:02d} {row['versao']} [{row['tipo']}] {row['pergunta']}\n"
            f"   evidências={row['evidencias_ok']} resposta_ok={row['resposta_ok']} "
            f"esperada={row['resposta_esperada']}\n   {row['resposta']!r}"
        )
    print()
    for item in summary:
        print(item)
    OUTPUT_PATH.write_text(
        json.dumps(
            {"modelo": OLLAMA_MODEL, "resumo": summary, "perguntas": rows},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
