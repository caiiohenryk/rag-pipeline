from rag_chatbot.agent.llm import hide_secret, is_local_model


def test_local_models_use_ollama_prefix():
    assert is_local_model("ollama_chat/qwen3:1.7b")
    assert is_local_model("ollama/qwen3:8b")
    assert not is_local_model("openrouter/meta-llama/llama-3.1-8b-instruct")


def test_hide_secret_removes_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-secret")
    assert hide_secret("falhou com sk-test-secret") == "falhou com [chave omitida]"
