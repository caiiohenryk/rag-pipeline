from rag_chatbot.graph.extract import find_chunk_index, rejection_reason
from rag_chatbot.graph.store import apply_corrections, canonical_name, load_relations


def relation(origin, origin_type, name, target, target_type):
    return {
        "origem": origin,
        "tipo_origem": origin_type,
        "relacao": name,
        "destino": target,
        "tipo_destino": target_type,
    }


def test_valid_relation_is_accepted():
    item = relation("reserva", "Servico", "USA_CODIGO", "RSV-SALA-3", "Codigo")

    assert rejection_reason(item, "A reserva usa o código RSV-SALA-3.") is None


def test_invalid_relations_are_rejected():
    text = "O diretor usa o ramal 214."

    assert rejection_reason(
        relation("diretor", "Pessoa", "DIRIGE", "Biblioteca Aurora", "Local"), text
    )
    assert rejection_reason(
        relation("ramal", "Servico", "USA_CODIGO", "214", "Codigo"), text
    )


def test_chunk_index_prefers_chunk_with_both_names():
    item = {"origem": "reserva", "destino": "RSV-SALA-3"}

    assert find_chunk_index(item, ["reserva", "reserva RSV-SALA-3"]) == 1


def test_equivalent_names_are_merged():
    assert canonical_name("A Biblioteca Municipal de Recife Aurora") == "Biblioteca Aurora"
    assert canonical_name("o portal") == "portal do leitor"


def test_corrections_match_the_extracted_relations():
    relations = load_relations()

    assert len(apply_corrections(relations)) < len(relations)
