import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chunk import chunk_text
from generate import OLLAMA_HOST
from load import load_txt
from store_pg import CORPUS_DIR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "grafo" / "relacoes.json"
SOURCE_FILES = [
    "01_apresentacao.txt",
    "02_emprestimos.txt",
    "03_sistemas.txt",
    "04_espacos.txt",
    "05_equipe.txt",
]

EXTRACTION_MODEL = os.environ.get("EXTRACTION_MODEL", "qwen3:8b")
WORKERS = 3
CONTEXT_ENTITY = "Biblioteca Aurora"
CODE_PATTERN = re.compile(r"[A-Z]+(-[A-Z0-9]+)+")
NAME_PATTERN = re.compile(r"[A-ZÀ-Ú][a-zà-ú]+( (d[aeo]s? )?[A-ZÀ-Ú][a-zà-ú]+)+")

ENTITY_TYPES = ["Pessoa", "Local", "Servico", "Codigo"]
RELATION_RULES = {
    "DIRIGE": ({"Pessoa"}, {"Local"}),
    "RESPONSAVEL_POR": ({"Pessoa"}, {"Local", "Servico"}),
    "FICA_EM": ({"Local", "Servico"}, {"Local"}),
    "OFERECE": ({"Local"}, {"Servico"}),
    "USA_CODIGO": ({"Local", "Servico"}, {"Codigo"}),
}

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "relacoes": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "origem": {"type": "string"},
                    "tipo_origem": {"type": "string", "enum": ENTITY_TYPES},
                    "relacao": {"type": "string", "enum": list(RELATION_RULES)},
                    "destino": {"type": "string"},
                    "tipo_destino": {"type": "string", "enum": ENTITY_TYPES},
                },
                "required": [
                    "origem",
                    "tipo_origem",
                    "relacao",
                    "destino",
                    "tipo_destino",
                ],
            },
        }
    },
    "required": ["relacoes"],
}

PROMPT = """Extraia relações do trecho para um grafo de conhecimento.

Tipos de entidade:
- Pessoa: nome próprio de alguém, nunca um cargo
- Local: prédio, sala, andar, rua ou bairro
- Servico: algo que se oferece ou se usa, como reserva, consulta ou portal
- Codigo: identificador em maiúsculas com hífen, inclusive código de erro

Relações permitidas:
- DIRIGE: Pessoa -> Local
- RESPONSAVEL_POR: Pessoa -> Local ou Servico
- FICA_EM: Local ou Servico -> Local
- OFERECE: Local -> Servico
- USA_CODIGO: Local ou Servico -> Codigo

Regras:
- Use só o que está escrito no trecho. Copie os nomes como aparecem nele.
- Quantidades, preços, prazos e horários não são entidades.
- Não repita relações.
- Se não houver relação clara, devolva a lista vazia.

Exemplo de trecho: "O Museu do Porto fica na Rua Azul. Ana Lima dirige o museu. A visita guiada usa o código VIS-01. A bilheteria mostra o erro ERRO-7."
Exemplo de resposta: {"relacoes": [
{"origem": "Museu do Porto", "tipo_origem": "Local", "relacao": "FICA_EM", "destino": "Rua Azul", "tipo_destino": "Local"},
{"origem": "Ana Lima", "tipo_origem": "Pessoa", "relacao": "DIRIGE", "destino": "Museu do Porto", "tipo_destino": "Local"},
{"origem": "visita guiada", "tipo_origem": "Servico", "relacao": "USA_CODIGO", "destino": "VIS-01", "tipo_destino": "Codigo"},
{"origem": "bilheteria", "tipo_origem": "Local", "relacao": "USA_CODIGO", "destino": "ERRO-7", "tipo_destino": "Codigo"}]}

O trecho vem de um documento da Biblioteca Aurora. Quando o trecho disser só "a biblioteca" ou "o diretor", o local é "Biblioteca Aurora".

Trecho:
"""


def ask_relations(text):
    payload = {
        "model": EXTRACTION_MODEL,
        "stream": False,
        "think": False,
        "format": RESPONSE_SCHEMA,
        "options": {"temperature": 0, "num_predict": 1500},
        "messages": [{"role": "user", "content": PROMPT + text}],
    }
    request = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            body = json.loads(response.read().decode("utf-8"))
        return json.loads(body["message"]["content"])["relacoes"]
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(f"Falha ao chamar o Ollama: {error}") from error
    except (KeyError, json.JSONDecodeError) as error:
        raise RuntimeError("O modelo não devolveu um JSON válido.") from error


def rejection_reason(relation, text):
    allowed_origins, allowed_targets = RELATION_RULES[relation["relacao"]]
    if relation["tipo_origem"] not in allowed_origins:
        return "tipo de origem não permitido"
    if relation["tipo_destino"] not in allowed_targets:
        return "tipo de destino não permitido"
    for field in ("origem", "destino"):
        name = relation[field].strip()
        kind = relation[f"tipo_{field}"]
        if not name or (name.lower() not in text.lower() and name != CONTEXT_ENTITY):
            return f"{field} não aparece no trecho"
        if kind == "Codigo" and not CODE_PATTERN.fullmatch(name):
            return f"{field} não tem formato de código"
        if kind == "Pessoa" and not NAME_PATTERN.fullmatch(name):
            return f"{field} não é nome próprio"
    if relation["origem"].strip().lower() == relation["destino"].strip().lower():
        return "origem igual ao destino"
    return None


def find_chunk_index(relation, chunks):
    origin = relation["origem"].strip().lower()
    target = relation["destino"].strip().lower()
    fallback = [(target,), (origin,)]
    if target == CONTEXT_ENTITY.lower():
        fallback.reverse()
    for names in [(origin, target), *fallback]:
        for index, chunk in enumerate(chunks):
            if all(name in chunk.lower() for name in names):
                return index
    return None


def split_paragraphs(text):
    return [part.strip() for part in text.split("\n\n") if part.strip()]


def extract_files(paths):
    jobs = []
    for path in paths:
        text = load_txt(path)
        chunks = chunk_text(text)
        for paragraph in split_paragraphs(text):
            jobs.append((path.name, chunks, paragraph))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        answers = list(pool.map(ask_relations, [job[2] for job in jobs]))

    accepted = []
    rejected = []
    for (source, chunks, paragraph), relations in zip(jobs, answers):
        for relation in relations:
            item = {
                **relation,
                "source": source,
                "chunk_index": find_chunk_index(relation, chunks),
                "trecho": paragraph,
            }
            reason = rejection_reason(relation, paragraph)
            if reason:
                rejected.append({**item, "motivo": reason})
            else:
                accepted.append(item)
    return accepted, rejected


def format_relation(item):
    return (
        f"({item['tipo_origem']}: {item['origem']}) -{item['relacao']}-> "
        f"({item['tipo_destino']}: {item['destino']}) "
        f"[{item['source']}:{item['chunk_index']}]"
    )


if __name__ == "__main__":
    started = time.perf_counter()
    try:
        all_accepted, all_rejected = extract_files(
            [CORPUS_DIR / name for name in SOURCE_FILES]
        )
    except RuntimeError as error:
        print(error)
        raise SystemExit(1)

    print(f"Modelo: {EXTRACTION_MODEL}")
    print(f"Aceitas: {len(all_accepted)}  Rejeitadas: {len(all_rejected)}")
    print("\nACEITAS")
    for number, item in enumerate(all_accepted, start=1):
        print(f"{number:02d} {format_relation(item)}")
    print("\nREJEITADAS")
    for item in all_rejected:
        print(f"-- {format_relation(item)} | {item['motivo']}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(
            {"modelo": EXTRACTION_MODEL, "aceitas": all_accepted, "rejeitadas": all_rejected},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nTempo: {time.perf_counter() - started:.1f} s")
    print(f"Gravado em {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
