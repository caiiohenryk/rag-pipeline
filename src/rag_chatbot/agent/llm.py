import os

from litellm import completion

from rag_chatbot.agent.tools import TOOL_SCHEMAS
from rag_chatbot.config import LLM_FALLBACK, LLM_PRIMARY, OLLAMA_HOST


def is_local_model(model):
    return model.startswith("ollama/") or model.startswith("ollama_chat/")


def hide_secret(text):
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if key:
        return text.replace(key, "[chave omitida]")
    return text


def tool_calls_as_dicts(tool_calls):
    packed = []
    for call in tool_calls or []:
        function = call.function
        packed.append(
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": function.name,
                    "arguments": function.arguments,
                },
            }
        )
    return packed


def call_llm(
    messages,
    tools=None,
    primary=LLM_PRIMARY,
    fallback=LLM_FALLBACK,
    temperature=None,
    think=None,
):
    request = {
        "model": primary,
        "messages": messages,
    }
    if tools is None:
        request["tools"] = TOOL_SCHEMAS
    elif tools:
        request["tools"] = tools
    if temperature is not None:
        request["temperature"] = temperature
    if is_local_model(primary):
        request["api_base"] = OLLAMA_HOST
        if think is not None:
            request["think"] = think
        if fallback and is_local_model(fallback):
            request["fallbacks"] = [fallback]
    elif primary.startswith("openrouter/"):
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError("OPENROUTER_API_KEY ausente no ambiente")
    else:
        raise RuntimeError(f"Modelo não reconhecido: {primary}")

    try:
        response = completion(**request)
    except Exception as error:
        raise RuntimeError(
            f"LiteLLM não conseguiu chamar o modelo: {hide_secret(str(error))}"
        ) from error

    choice = response.choices[0].message
    message = {
        "role": "assistant",
        "content": choice.content or "",
    }
    tool_calls = tool_calls_as_dicts(choice.tool_calls)
    if tool_calls:
        message["tool_calls"] = tool_calls

    usage = response.usage
    headers = (response._hidden_params or {}).get("additional_headers") or {}
    return {
        "model": response.model,
        "message": message,
        "prompt_eval_count": int(getattr(usage, "prompt_tokens", 0) or 0),
        "eval_count": int(getattr(usage, "completion_tokens", 0) or 0),
        "attempted_fallbacks": int(headers.get("x-litellm-attempted-fallbacks") or 0),
    }
