import json
import os
import sys
import urllib.error
import urllib.request

from embed import load_model
from retrieve import DEFAULT_QUESTION, retrieve
from store import open_collection

# Lê host e modelo do ambiente; os padrões batem com .env.example.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")


def build_prompt(question, chunks):
    """Monta o prompt com a pergunta e os pedaços recuperados."""
    context_parts = []
    for chunk in chunks:
        context_parts.append(
            f"[fonte={chunk['source']} chunk={chunk['chunk_index']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)
    return (
        "Responda somente com base nos trechos abaixo. "
        "Se a resposta não estiver neles, diga que não encontrou. "
        "Cite a fonte e o índice do pedaço usados, no formato fonte=... chunk=....\n\n"
        f"Trechos:\n{context}\n\n"
        f"Pergunta: {question}"
    )


def generate_answer(question, chunks, host=OLLAMA_HOST, model_name=OLLAMA_MODEL):
    """Envia o prompt para a API de chat do Ollama e devolve o texto da resposta."""
    payload = {
        "model": model_name,
        "stream": False,
        "think": False,
        "messages": [
            {
                "role": "user",
                "content": build_prompt(question, chunks),
            }
        ],
    }
    request = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        if error.code == 404 or "not found" in detail.lower():
            raise RuntimeError(
                f"O modelo {model_name} não está disponível no Ollama. "
                "Rode ollama list e ajuste OLLAMA_MODEL."
            ) from error
        raise RuntimeError(f"Ollama retornou um erro HTTP {error.code}.") from error
    except urllib.error.URLError as error:
        raise RuntimeError(
            "Ollama não está em execução. Inicie o Ollama e tente de novo."
        ) from error
    except TimeoutError as error:
        raise RuntimeError(
            "Ollama demorou demais para responder. Tente de novo."
        ) from error

    error_text = str(body.get("error", ""))
    if error_text:
        if "not found" in error_text.lower():
            raise RuntimeError(
                f"O modelo {model_name} não está disponível no Ollama. "
                "Rode ollama list e ajuste OLLAMA_MODEL."
            )
        raise RuntimeError(f"Ollama retornou um erro: {error_text}")

    message = body.get("message") or {}
    answer = (message.get("content") or "").strip()
    if not answer:
        raise RuntimeError("Ollama não devolveu uma resposta de texto.")
    return answer


def format_sources(chunks):
    """Lista as fontes e os índices dos pedaços usados na geração."""
    lines = []
    for chunk in chunks:
        lines.append(f"- fonte={chunk['source']} chunk={chunk['chunk_index']}")
    return "\n".join(lines)


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip() or DEFAULT_QUESTION

    collection = open_collection()
    try:
        embed_model = load_model()
        chunks = retrieve(question, embed_model, collection)
        answer = generate_answer(question, chunks)
    except RuntimeError as error:
        print(error)
        sys.exit(1)

    print(f"Pergunta: {question}")
    print(f"Modelo: {OLLAMA_MODEL}")
    print()
    print("Resposta:")
    print(answer)
    print()
    print("Fontes usadas:")
    print(format_sources(chunks))
