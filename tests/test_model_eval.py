from evaluation.answer_score import answer_cites_source, answer_has_fact


QUESTION = {
    "trecho_esperado": "14 dias",
    "fonte_esperada": "02_emprestimos.txt",
}


def test_answer_has_fact_ignores_case_and_spaces():
    assert answer_has_fact("O prazo é de 14  dias.", QUESTION)
    assert not answer_has_fact("O prazo é de 30 dias.", QUESTION)


def test_answer_cites_source_by_filename_or_marker():
    assert answer_cites_source("Veja 02_emprestimos.txt", QUESTION)
    assert answer_cites_source("fonte=02_emprestimos.txt chunk=1", QUESTION)
    assert not answer_cites_source("O prazo é de 14 dias.", QUESTION)
