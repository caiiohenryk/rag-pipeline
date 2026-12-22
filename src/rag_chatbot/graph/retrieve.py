import re
import sys
import unicodedata

from rag_chatbot.db import connect, ensure_schema
from rag_chatbot.ingestion.embed import load_model
from rag_chatbot.graph.db import connect_graph
from rag_chatbot.retrieval.hybrid import CANDIDATES, TOP_K, rrf_fuse
from rag_chatbot.retrieval.lexical import retrieve_lexical
from rag_chatbot.retrieval.vector import retrieve as retrieve_vector

DEFAULT_QUESTION = "Em que andar fica o acervo da Helena Duarte?"
STEM_SIZE = 5
MIN_NAME_MATCH = 0.5
MAX_HOPS = 2
HUB_DEGREE = 8
MAX_FACTS = 8
STOPWORDS = {
    "biblioteca", "aurora", "qual", "quais", "quem", "onde", "para", "como",
    "pela", "pelo", "esse", "essa", "usa", "usar", "fica", "codigo", "que", "dos", "das",
}
DIRECTOR_STEMS = {"diret", "dirig"}


def stems(text):
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", plain)
    return {
        word if "-" in word else word[:STEM_SIZE]
        for word in words
        if len(word) > 2 and word not in STOPWORDS
    }


def find_seeds(question, driver):
    question_stems = stems(question)
    records, _, _ = driver.execute_query(
        "MATCH (n:Entidade) "
        "RETURN n.chave AS chave, n.nome AS nome, "
        "EXISTS { (n)-[:DIRIGE]->() } AS dirige"
    )
    seeds = {}
    for record in records:
        name_stems = stems(record["nome"])
        if name_stems:
            score = len(name_stems & question_stems) / len(name_stems)
            if score >= MIN_NAME_MATCH:
                seeds[record["chave"]] = score
        if record["dirige"] and question_stems & DIRECTOR_STEMS:
            seeds[record["chave"]] = 1.0
    return seeds


def expand_seeds(seeds, driver):
    records, _, _ = driver.execute_query(
        f"""
        MATCH path = (s:Entidade)-[*1..{MAX_HOPS}]-(:Entidade)
        WHERE s.chave IN $seeds
          AND all(node IN nodes(path)[1..-1] WHERE COUNT {{ (node)--() }} <= $hub_degree)
        WITH s, length(path) AS hops, last(relationships(path)) AS r
        RETURN s.chave AS seed, hops, startNode(r).nome AS origem,
               type(r) AS relacao, endNode(r).nome AS destino, r.origens AS origens
        """,
        seeds=list(seeds),
        hub_degree=HUB_DEGREE,
    )
    facts = {}
    for record in records:
        key = (record["origem"], record["relacao"], record["destino"])
        score = seeds[record["seed"]] / record["hops"]
        if key not in facts or score > facts[key][0]:
            facts[key] = (score, record["origens"])
    return sorted(facts.items(), key=lambda entry: (-entry[1][0], entry[0]))


def load_chunks(keys, conn):
    rows = conn.execute(
        "SELECT id, source, chunk_index, text FROM chunks WHERE id = ANY(%s)", (keys,)
    ).fetchall()
    by_id = {
        row[0]: {"source": row[1], "chunk_index": row[2], "text": row[3]} for row in rows
    }
    return [by_id[key] for key in keys if key in by_id]


def retrieve_graph(question, conn, driver, top_k=CANDIDATES):
    seeds = find_seeds(question, driver)
    if not seeds:
        return [], []
    ranked = expand_seeds(seeds, driver)
    scores = {}
    for _, (score, origins) in ranked:
        for origin in origins:
            scores[origin] = scores.get(origin, 0.0) + score
    keys = sorted(scores, key=lambda key: (-scores[key], key))[:top_k]
    facts = [
        f"{origin} {relation} {target} (fonte={', '.join(origins)})"
        for (origin, relation, target), (_, origins) in ranked[:MAX_FACTS]
    ]
    return load_chunks(keys, conn), facts


def retrieve_v3(question, model, conn, driver, top_k=TOP_K, candidates=CANDIDATES):
    vector_results = retrieve_vector(question, model, conn, top_k=candidates)
    lexical_results = retrieve_lexical(question, conn, top_k=candidates)
    graph_results, facts = retrieve_graph(question, conn, driver, top_k=candidates)
    fused = rrf_fuse([vector_results, lexical_results, graph_results])
    return fused[:top_k], facts


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    try:
        conn = connect()
        ensure_schema(conn)
        driver = connect_graph()
        model = load_model()
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    with driver:
        results, facts = retrieve_v3(question, model, conn, driver)

    print(f"Pergunta: {question}")
    print("Busca: hibrida + grafo")
    print()
    print("Relações usadas:")
    for fact in facts:
        print(f"- {fact}")
    print()
    for rank, item in enumerate(results, start=1):
        print(
            f"{rank}. {item['source']}:{item['chunk_index']} "
            f"rrf={item['rrf_score']:.4f}  {item['text'][:80]!r}"
        )
    conn.close()
