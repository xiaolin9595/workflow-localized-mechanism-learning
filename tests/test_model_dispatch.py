import importlib


def test_deepseek_compat_routing(monkeypatch):
    import runners.model_dispatch as md

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.deepseek/v1")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    md = importlib.reload(md)

    client = md.get_client_for_model("deepseek-chat")
    assert client is not None
    assert md.get_model_class("deepseek-chat").__name__ == "OpenAIChatCompletionsModel"


def test_qwen_compat_requires_pair(monkeypatch):
    import runners.model_dispatch as md

    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.setenv("QWEN_CHAT_BASE_URL", "https://maas.example/v2")
    monkeypatch.delenv("QWEN_CHAT_API_KEY", raising=False)
    md = importlib.reload(md)

    try:
        md.get_client_for_model("astron-code-latest")
    except RuntimeError as exc:
        assert "QWEN_CHAT_API_KEY" in str(exc)
    else:
        raise AssertionError("expected partial QWEN/Astron configuration error")
