import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ai  # noqa: E402


def test_key_comes_from_server_only(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert ai.resolve_key({}) == ("", "none")
    monkeypatch.setenv("GEMINI_API_KEY", "envkey")
    assert ai.resolve_key({}) == ("envkey", "environment")
    assert ai.resolve_key({"GEMINI_API_KEY": "sec"}) == ("sec", "secrets")


def test_generate_without_key_fails_gracefully():
    text, err = ai.generate("hello", "")
    assert text == "" and "key" in err.lower()


def test_errors_never_leak_the_key(monkeypatch):
    class Boom:
        def __init__(self, api_key): raise RuntimeError(f"bad request for {api_key}")
    import types, sys as _s
    fake = types.ModuleType("google.genai"); fake.Client = Boom
    fake_types = types.ModuleType("google.genai.types"); fake_types.GenerateContentConfig = lambda **k: None
    fake.types = fake_types
    pkg = types.ModuleType("google"); pkg.genai = fake
    monkeypatch.setitem(_s.modules, "google", pkg); monkeypatch.setitem(_s.modules, "google.genai", fake)
    monkeypatch.setitem(_s.modules, "google.genai.types", fake_types)
    text, err = ai.generate("hi", "SECRET123")
    assert "SECRET123" not in err


def test_falls_back_when_a_model_is_retired(monkeypatch):
    import sys as _s, types
    calls = []

    class FakeModels:
        def generate_content(self, model, contents, config):
            calls.append(model)
            if model == ai.DEFAULT_MODEL:
                raise RuntimeError("404 NOT_FOUND: model is no longer available to new users")
            return types.SimpleNamespace(text="ok answer")

    class FakeClient:
        def __init__(self, api_key): self.models = FakeModels()

    fake = types.ModuleType("google.genai"); fake.Client = FakeClient
    ft = types.ModuleType("google.genai.types"); ft.GenerateContentConfig = lambda **k: None
    fake.types = ft
    pkg = types.ModuleType("google"); pkg.genai = fake
    monkeypatch.setitem(_s.modules, "google", pkg); monkeypatch.setitem(_s.modules, "google.genai", fake)
    monkeypatch.setitem(_s.modules, "google.genai.types", ft)
    text, err = ai.generate("hi", "k")
    assert text == "ok answer" and err is None and len(calls) == 2


def test_provider_selection(monkeypatch):
    for k in ("GEMINI_API_KEY", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"):
        monkeypatch.delenv(k, raising=False)
    assert ai.resolve_provider({}) is None
    assert ai.resolve_provider({"GEMINI_API_KEY": "g"}).name == "gemini"
    az = {"AZURE_OPENAI_ENDPOINT": "https://x.openai.azure.com/", "AZURE_OPENAI_API_KEY": "k", "AZURE_OPENAI_DEPLOYMENT": "gpt"}
    p = ai.resolve_provider({**az, "GEMINI_API_KEY": "g"})
    assert p.name == "azure-openai" and p.endpoint == "https://x.openai.azure.com" and p.model == "gpt"
    assert ai.resolve_provider({"AZURE_OPENAI_ENDPOINT": "https://x", "GEMINI_API_KEY": "g"}).name == "gemini"   # incomplete Azure config


def test_azure_generate_and_error_hygiene(monkeypatch):
    import sys as _s, types
    seen = {}

    class Chat:
        def create(self, model, messages, max_completion_tokens):
            seen.update(model=model, system=messages[0]["content"])
            if seen.get("fail"):
                raise RuntimeError("401 Access denied for key SECRETKEY")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="hello"))])

    class FakeAzure:
        def __init__(self, azure_endpoint, api_key, api_version):
            self.chat = types.SimpleNamespace(completions=Chat())

    mod = types.ModuleType("openai"); mod.AzureOpenAI = FakeAzure
    monkeypatch.setitem(_s.modules, "openai", mod)
    p = ai.Provider("azure-openai", "SECRETKEY", "my-deployment", "https://x", "2024-10-21")
    assert ai.generate_text(p, "hi") == ("hello", None) and seen["model"] == "my-deployment"
    seen["fail"] = True
    text, err = ai.generate_text(p, "hi")
    assert text == "" and "SECRETKEY" not in err and "credentials" in err
