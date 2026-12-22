import json
import sys
import time
from pathlib import Path

from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.ingestion.embed import load_model
from rag_chatbot.retrieval.hybrid import retrieve_hybrid
from rag_chatbot.retrieval.vector import retrieve
from rag_chatbot.retrieval.rerank import load_reranker, retrieve_rerank

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "data" / "perguntas.json"
TOP_K = 5


def load_questions(path=QUESTIONS_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def first_hit_rank(results, question):
    expected_source = question["fonte_esperada"]
    expected_snippet = question["trecho_esperado"]
    for rank, item in enumerate(results, start=1):
        same_source = item["source"] == expected_source
        has_snippet = expected_snippet in item["text"]
        if same_source and has_snippet:
            return rank
    return None


def evaluate_search(questions, model, conn, version, top_k=TOP_K, reranker=None):
    rows = []
    reciprocal_ranks = []
    hits = 0
    total_time = 0.0

    for question in questions:
        started = time.perf_counter()
        if version == "rerank":
            results = retrieve_rerank(
                question["pergunta"], model, conn, reranker, top_k=top_k
            )
        elif version == "hibrida":
            results = retrieve_hybrid(question["pergunta"], model, conn, top_k=top_k)
        else:
            results = retrieve(question["pergunta"], model, conn, top_k=top_k)
        elapsed = time.perf_counter() - started
        rank = first_hit_rank(results, question)

        hit = rank is not None and rank <= top_k
        if hit:
            hits += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)

        total_time += elapsed
        rows.append(
            {
                "id": question["id"],
                "tipo": question["tipo"],
                "pergunta": question["pergunta"],
                "rank": rank,
                "hit": hit,
                "tempo_s": round(elapsed, 4),
            }
        )

    n = len(questions)
    summary = {
        "versao": version,
        "perguntas": n,
        "recall_at_5": round(hits / n, 4),
        "mrr": round(sum(reciprocal_ranks) / n, 4),
        "tempo_medio_s": round(total_time / n, 4),
        "acertos": hits,
    }
    return summary, rows


if __name__ == "__main__":
    version = sys.argv[1] if len(sys.argv) > 1 else "vetorial"
    if version not in {"vetorial", "hibrida", "rerank"}:
        print("Use: python -m evaluation.evaluate vetorial|hibrida|rerank")
        raise SystemExit(1)

    questions = load_questions()
    try:
        conn = connect()
        ensure_schema(conn)
        model = load_model()
        reranker = load_reranker() if version == "rerank" else None
        summary, rows = evaluate_search(
            questions, model, conn, version, reranker=reranker
        )
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print(f"Versão: {summary['versao']}")
    print(f"Perguntas: {summary['perguntas']}")
    print(f"Recall@5: {summary['recall_at_5']} ({summary['acertos']}/{summary['perguntas']})")
    print(f"MRR: {summary['mrr']}")
    print(f"Tempo médio por pergunta: {summary['tempo_medio_s']} s")
    print()

    for row in rows:
        rank_text = row["rank"] if row["rank"] is not None else "-"
        status = "acerto" if row["hit"] else "erro"
        print(
            f"{row['id']:02d} [{row['tipo']:9}] {status:6} "
            f"rank={rank_text} tempo={row['tempo_s']:.4f}s  {row['pergunta']}"
        )

    output_path = PROJECT_ROOT / "evaluation" / "data" / f"resultado_{version}.json"
    output_path.write_text(
        json.dumps({"resumo": summary, "perguntas": rows}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print()
    print(f"Resultado gravado em {output_path.relative_to(PROJECT_ROOT)}")
    conn.close()
