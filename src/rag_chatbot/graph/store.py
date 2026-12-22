import json
import re

from rag_chatbot.graph.extract import ENTITY_TYPES, OUTPUT_PATH, RELATION_RULES
from rag_chatbot.graph.db import connect_graph

CORRECTIONS_PATH = OUTPUT_PATH.with_name("correcoes.json")
ALIASES = {
    "biblioteca municipal de recife aurora": "Biblioteca Aurora",
    "portal": "portal do leitor",
    "sala de estudos": "sala de estudos do terceiro andar",
    "consulta dessas obras": "consulta de obras raras",
    "títulos infantis": "acervo infantil",
}


def canonical_name(name):
    clean = re.sub(r"\s+", " ", name).strip()
    clean = re.sub(r"^(o|a|os|as)\s+", "", clean, flags=re.IGNORECASE)
    return ALIASES.get(clean.lower(), clean)


def load_relations(path=OUTPUT_PATH):
    if not path.exists():
        raise RuntimeError("Falta o arquivo de relações. Rode python -m rag_chatbot.graph.extract.")
    return json.loads(path.read_text(encoding="utf-8"))["aceitas"]


def relation_key(item):
    return (
        canonical_name(item["origem"]).lower(),
        item["relacao"],
        canonical_name(item["destino"]).lower(),
    )


def apply_corrections(relations, path=CORRECTIONS_PATH):
    if not path.exists():
        return relations
    corrections = json.loads(path.read_text(encoding="utf-8"))["correcoes"]
    by_key = {relation_key(item): item for item in corrections}
    unused = set(by_key) - {relation_key(item) for item in relations}
    if unused:
        raise RuntimeError(f"Correções sem relação correspondente: {sorted(unused)}")

    corrected = []
    for item in relations:
        correction = by_key.get(relation_key(item))
        if correction is None:
            corrected.append(item)
        elif correction["acao"] == "trocar":
            corrected.append({**item, "relacao": correction["nova_relacao"]})
        elif correction["acao"] != "remover":
            raise RuntimeError(f"Ação desconhecida: {correction['acao']}")
    return corrected


def merge_relation(tx, item):
    origin_type = item["tipo_origem"]
    target_type = item["tipo_destino"]
    relation = item["relacao"]
    if not {origin_type, target_type} <= set(ENTITY_TYPES) or relation not in RELATION_RULES:
        raise ValueError(f"Tipo desconhecido na relação: {item}")

    origin = canonical_name(item["origem"])
    target = canonical_name(item["destino"])
    tx.run(
        f"""
        MERGE (a:Entidade {{chave: $origin_key}})
        ON CREATE SET a.nome = $origin
        SET a:{origin_type}
        MERGE (b:Entidade {{chave: $target_key}})
        ON CREATE SET b.nome = $target
        SET b:{target_type}
        MERGE (a)-[r:{relation}]->(b)
        ON CREATE SET r.origens = [$chunk]
        ON MATCH SET r.origens =
            CASE WHEN $chunk IN r.origens THEN r.origens ELSE r.origens + $chunk END
        """,
        origin_key=origin.lower(),
        origin=origin,
        target_key=target.lower(),
        target=target,
        chunk=f"{item['source']}:{item['chunk_index']}",
    ).consume()


def rebuild_graph(tx, relations):
    tx.run("MATCH (n:Entidade) DETACH DELETE n").consume()
    for item in relations:
        merge_relation(tx, item)


def store_relations(driver, relations):
    driver.execute_query(
        "CREATE CONSTRAINT entidade_chave IF NOT EXISTS "
        "FOR (n:Entidade) REQUIRE n.chave IS UNIQUE"
    )
    with driver.session() as session:
        session.execute_write(rebuild_graph, relations)


def list_relations(driver):
    records, _, _ = driver.execute_query(
        """
        MATCH (a:Entidade)-[r]->(b:Entidade)
        RETURN a.nome AS origem, type(r) AS relacao, b.nome AS destino, r.origens AS origens
        ORDER BY relacao, origem, destino
        """
    )
    return [record.data() for record in records]


def count_entities(driver):
    records, _, _ = driver.execute_query(
        """
        MATCH (n:Entidade)
        UNWIND [label IN labels(n) WHERE label <> 'Entidade'] AS tipo
        RETURN tipo, count(*) AS total ORDER BY tipo
        """
    )
    return {record["tipo"]: record["total"] for record in records}


if __name__ == "__main__":
    try:
        relations = apply_corrections(load_relations())
        driver = connect_graph()
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    with driver:
        store_relations(driver, relations)
        stored = list_relations(driver)
        entities = count_entities(driver)

    print(f"Relações após correções: {len(relations)}")
    print(f"Relações no grafo: {len(stored)}")
    print(f"Entidades por tipo: {entities}")
    print()
    for number, item in enumerate(stored, start=1):
        print(
            f"{number:02d} ({item['origem']}) -{item['relacao']}-> "
            f"({item['destino']}) {item['origens']}"
        )
