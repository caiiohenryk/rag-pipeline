from litellm import completion

from rag_chatbot.agent.tools import TOOL_SCHEMAS
from rag_chatbot.config import LLM_FALLBACK, LLM_PRIMARY, OLLAMA_HOST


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


def call_llm(messages, tools=None, primary=LLM_PRIMARY, fallback=LLM_FALLBACK):
    try:
        response = completion(
            model=primary,
            messages=messages,
            tools=TOOL_SCHEMAS if tools is None else tools,
            api_base=OLLAMA_HOST,
            fallbacks=[fallback] if fallback else None,
        )
    except Exception as error:
        raise RuntimeError(f"LiteLLM não conseguiu chamar o modelo: {error}") from error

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
