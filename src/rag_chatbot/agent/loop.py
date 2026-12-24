import json
import time
import urllib.error
import urllib.request

from rag_chatbot.agent.tools import TOOL_SCHEMAS
from rag_chatbot.config import OLLAMA_HOST, OLLAMA_MODEL

MAX_STEPS = 6

SYSTEM_PROMPT = """Você é o assistente da Biblioteca Aurora.
Responda somente com base no que as ferramentas devolverem.
Você não executa ferramentas: peça uma ferramenta com o argumento consulta.
Se a pergunta cita pessoa, lugar, serviço ou código e precisa ligar fatos, use consulta_grafo.
Se a pergunta pede um fato escrito nos documentos, use busca_hibrida.
Se o resultado não bastar, reescreva a consulta ou tente a outra ferramenta.
Se as ferramentas não trouxerem a resposta, diga que não encontrou.
Não invente telefone, preço, código, nome ou andar.
Na resposta final, cite a fonte e o índice do pedaço no formato fonte=... chunk=....
"""


def parse_arguments(raw):
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def call_ollama(messages, host=OLLAMA_HOST, model_name=OLLAMA_MODEL, tools=None):
    payload = {
        "model": model_name,
        "stream": False,
        "think": False,
        "messages": messages,
        "tools": TOOL_SCHEMAS if tools is None else tools,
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
        raise RuntimeError(f"Ollama retornou um erro: {error_text}")
    return body


def assistant_message(message):
    packed = {"role": "assistant", "content": message.get("content") or ""}
    tool_calls = message.get("tool_calls")
    if tool_calls:
        packed["tool_calls"] = tool_calls
    return packed


def first_tool_call(message):
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return None
    function = tool_calls[0].get("function") or {}
    return {
        "id": tool_calls[0].get("id") or "",
        "name": function.get("name") or "",
        "arguments": parse_arguments(function.get("arguments")),
    }


def run_agent(
    question,
    chat_fn,
    execute_fn,
    max_steps=MAX_STEPS,
    printer=print,
):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    seen = set()
    trace = []
    prompt_tokens = 0
    completion_tokens = 0
    started = time.perf_counter()

    printer(f"Pergunta: {question}")
    printer(f"Limite de passos: {max_steps}")
    printer()

    for step in range(1, max_steps + 1):
        body = chat_fn(messages)
        prompt_tokens += int(body.get("prompt_eval_count") or 0)
        completion_tokens += int(body.get("eval_count") or 0)
        message = body.get("message") or {}
        call = first_tool_call(message)

        printer(f"--- passo {step}: pensar ---")

        if call is None:
            answer = (message.get("content") or "").strip()
            if not answer:
                answer = "Não encontrei a resposta."
            printer("Decisão: responder")
            printer("Resultado:")
            printer(answer)
            printer()
            elapsed = time.perf_counter() - started
            return {
                "answer": answer,
                "steps": step,
                "trace": trace,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "elapsed_s": elapsed,
                "stop_reason": "resposta",
            }

        name = call["name"]
        arguments = call["arguments"]
        printer(f"Decisão: {name}")
        printer(f"Argumento: {json.dumps(arguments, ensure_ascii=False)}")

        key = (name, json.dumps(arguments, ensure_ascii=False, sort_keys=True))
        if key in seen:
            result = (
                "Essa chamada já foi feita com os mesmos argumentos. "
                "Use o resultado anterior, mude a consulta ou responda."
            )
        else:
            seen.add(key)
            result = execute_fn(name, arguments)

        printer("Observação:")
        printer(result)
        printer()

        trace.append(
            {
                "step": step,
                "tool": name,
                "arguments": arguments,
                "result": result,
            }
        )
        messages.append(assistant_message(message))
        tool_message = {"role": "tool", "tool_name": name, "content": result}
        if call.get("id"):
            tool_message["tool_call_id"] = call["id"]
        messages.append(tool_message)

    answer = "Não encontrei a resposta dentro do limite de passos."
    printer("--- parada ---")
    printer("Decisão: parar")
    printer(answer)
    printer()
    elapsed = time.perf_counter() - started
    return {
        "answer": answer,
        "steps": max_steps,
        "trace": trace,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_s": elapsed,
        "stop_reason": "limite",
    }
