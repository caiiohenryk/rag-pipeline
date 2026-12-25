def normalize(text):
    return " ".join((text or "").casefold().split())


def answer_has_fact(answer, question):
    return normalize(question["trecho_esperado"]) in normalize(answer)


def answer_cites_source(answer, question):
    text = normalize(answer)
    source = normalize(question["fonte_esperada"])
    return source in text or "fonte=" in text
