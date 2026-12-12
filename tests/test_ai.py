import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ai  # noqa: E402


def test_key_resolution_order(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert ai.resolve_key({}, "")[1] == "none"
    assert ai.resolve_key({}, " abc ") == ("abc", "session")
    monkeypatch.setenv("GEMINI_API_KEY", "envkey")
    assert ai.resolve_key({}, "abc") == ("envkey", "environment")
    assert ai.resolve_key({"GEMINI_API_KEY": "sec"}, "abc") == ("sec", "secrets")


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
